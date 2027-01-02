//! One device producer and one terminal CPU consumer. A rendezvous admits
//! the next producer only after the previous tile has a consumer.
use super::*;
use crate::scratch::Transit;
use std::sync::mpsc::sync_channel;

pub(in crate::device) struct Handoff<'a> {
    pub consumer: &'a [bool],
    pub boundary: &'a [bool],
    pub results: Vec<Option<Scratch>>,
}

struct Stage<'g> {
    plan: Plan<'g>,
    consumer: Vec<bool>,
    boundary: Vec<bool>,
}

impl<'g> Stage<'g> {
    fn build<D: Device>(
        session: &DeviceSession<'_, D>,
        graph: &'g ResolvedGraph<'g>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        rows: usize,
        budget: usize,
    ) -> Result<Option<Self>, TensorError> {
        let plan = Plan::new(graph, rows, inputs, session.device.converts_matrices())?;
        let ir = graph.graph();
        let mut consumer = vec![false; plan.storage.len()];
        let mut boundary = consumer.clone();
        let mut steps = Vec::new();
        let placement = Placement::<()>::new(ir, &plan, budget);
        let retained = ir
            .inputs()
            .iter()
            .zip(keys)
            .filter_map(|(&v, key)| {
                (key.is_some() && ir.is_required(v) && ir.cardinality(v) == Cardinality::Shared)
                    .then_some(v)
            })
            .collect::<Vec<_>>();
        for (id, node) in ir.nodes() {
            let i = id.index();
            if !ir.is_required(id) || plan.skip[i] {
                continue;
            }
            let reads = plan.reads(id, node);
            let forced = reads.iter().any(|&v| matches!(*ir.node(v),Node::Input{index} if session.host_inputs.contains(&index)));
            let (selection, converted) = selection_of(&plan, node).unzip();
            let values = selection
                .into_iter()
                .flatten()
                .chain(node.operands().filter(|_| selection.is_none()));
            let operands = operands_of(graph, &plan, inputs, values, converted.flatten());
            let op = operation(graph, id, &operands, rows)?;
            let workspace = if forced {
                None
            } else if selection.is_some() {
                session.device.selected_workspace(&op)
            } else {
                session.device.workspace(&op)
            };
            if let Some(bytes) = workspace {
                // Other live owners may spill, but this operation's inputs
                // and output must coexist. Never force a producer onto CPU.
                let room = placement.room(&reads, plan.byte_len[i], bytes);
                if retained
                    .iter()
                    .filter(|v| !reads.contains(v))
                    .fold(room, |free, v| free?.checked_sub(plan.byte_len[v.index()]))
                    .is_none()
                {
                    return Ok(None);
                }
            } else {
                consumer[i] = true;
            }
            steps.push((i, reads));
        }
        // Reverse closure: a CPU node feeding a device node stays with
        // the producer. Views and repeated operands share one owner.
        for (i, reads) in steps.iter().rev() {
            if !consumer[*i] {
                for v in reads {
                    consumer[v.index()] = false;
                }
            }
        }
        if ir
            .outputs()
            .iter()
            .any(|id| !consumer[plan.storage[id.index()].index()])
        {
            return Ok(None);
        }
        for (i, reads) in steps {
            if consumer[i] {
                for v in reads {
                    if !consumer[v.index()] && !matches!(ir.node(v), Node::Input { .. }) {
                        boundary[v.index()] = true;
                    }
                }
            }
        }
        Ok(boundary.contains(&true).then_some(Self {
            plan,
            consumer,
            boundary,
        }))
    }
}

struct Job<'a> {
    start: usize,
    len: usize,
    args: Vec<TensorBatch<'a>>,
    results: Vec<Option<Transit>>,
    producer: (Instant, Instant),
}

impl<D: Device> DeviceSession<'_, D> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn overlap_rows(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        budget: usize,
        rows: usize,
    ) -> Result<Option<StreamStats>, TensorError> {
        if self.profile.is_some()
            || self.costs.is_some()
            || self.fusion.is_some()
            || self.k_tiling
            || self.matmul_tiling
        {
            return Ok(None);
        }
        let build = |n| Stage::build(self, graph, inputs, keys, n, budget);
        let count = largest(rows, |n| match build(n) {
            Err(e) if e.code() == ErrorCode::SizeOverflow => Ok(false),
            other => other.map(|s| s.is_some()),
        })?;
        // Both stages need their own host storage. Unless a full tile
        // can reuse the first handoff after both slots have been filled,
        // stay with serial streaming instead of allocating a second set.
        if count == 0 || rows / count < 3 {
            return Ok(None);
        }
        let Some(full) = build(count)? else {
            return Ok(None);
        };
        let tail = if rows.is_multiple_of(count) {
            None
        } else {
            let Some(tail) = build(rows % count)? else {
                return Ok(None);
            };
            Some(tail)
        };
        let stage = |n| {
            if n == count {
                &full
            } else {
                tail.as_ref().unwrap()
            }
        };
        let mut stats = StreamStats {
            tile_rows: count,
            ..Default::default()
        };
        let query = self.query.clone();
        let result = std::thread::scope(|scope| {
            let (tx, rx) = sync_channel::<Job<'_>>(0);
            // At most one completed set can wait for reuse. The next
            // rendezvous requires the worker to finish the previous set.
            let (recycle, reuse) = sync_channel(1);
            let worker = std::thread::Builder::new()
                .spawn_scoped(scope, move || {
                    let mut pool = Pool::default();
                    let mut previous = None;
                    let mut concurrent = Duration::ZERO;
                    for Job {
                        start,
                        len,
                        args,
                        results,
                        producer,
                    } in rx
                    {
                        let begin = Instant::now();
                        if let Some((start_cpu, end_cpu)) = previous {
                            concurrent += producer
                                .1
                                .min(end_cpu)
                                .saturating_duration_since(producer.0.max(start_cpu));
                        }
                        let s = stage(len);
                        let plan = &s.plan;
                        let mut host = State::new(graph, &args, &[], None, None, len);
                        host.results = results
                            .into_iter()
                            .map(|v| v.map(Scratch::receive))
                            .collect();
                        let mut out = outputs
                            .iter_mut()
                            .map(|o| {
                                let stride = o.data.byte_len() / rows;
                                TensorBatchOutput {
                                    descriptor: o.descriptor.clone(),
                                    rows: len,
                                    data: o.data.subview(start * stride, len * stride),
                                }
                            })
                            .collect::<Vec<_>>();
                        for (id, node) in graph.graph().nodes() {
                            if !s.consumer[id.index()] {
                                continue;
                            }
                            if let Some(q) = &query {
                                q.check()?;
                            }
                            host.compute_host(id, plan, &mut pool, &mut out)?;
                            if let Some(q) = &query {
                                q.submitted();
                            }
                            for v in plan.reads(id, node) {
                                if !s.boundary[v.index()] && plan.last_use[v.index()] == id.index()
                                {
                                    host.release(v, &mut pool);
                                }
                            }
                        }
                        host.finish(plan, &mut out)?;
                        previous = Some((begin, Instant::now()));
                        let buffers = host
                            .results
                            .into_iter()
                            .flatten()
                            .map(Scratch::send)
                            .collect::<Vec<_>>();
                        let _ = recycle.try_send(buffers);
                    }
                    Ok::<_, TensorError>(concurrent)
                })
                .map_err(|e| TensorError::new(ErrorCode::ResourceExhausted, e.to_string()))?;
            let produce = (|| {
                for start in (0..rows).step_by(count) {
                    let len = count.min(rows - start);
                    let s = stage(len);
                    let mut args = inputs.to_vec();
                    for a in &mut args {
                        a.rows = len;
                        if !a.is_constant {
                            let stride = a.data.byte_len() / rows;
                            a.data = a.data.subview(start * stride, len * stride);
                        }
                    }
                    let mut tile = Handoff {
                        consumer: &s.consumer,
                        boundary: &s.boundary,
                        results: reuse
                            .try_recv()
                            .unwrap_or_default()
                            .into_iter()
                            .map(|v| Some(Scratch::receive(v)))
                            .collect(),
                    };
                    let begin = Instant::now();
                    self.begin_host(budget);
                    self.finish(budget, |session| {
                        session.run_plan(
                            &s.plan,
                            &args,
                            keys,
                            &mut [],
                            None,
                            len,
                            budget,
                            false,
                            Some(&mut tile),
                            None,
                        )
                    })?;
                    let producer = (begin, Instant::now());
                    stats.add(&self.resources);
                    let results = tile
                        .results
                        .into_iter()
                        .map(|r| r.map(Scratch::send))
                        .collect();
                    if tx
                        .send(Job {
                            start,
                            len,
                            args,
                            results,
                            producer,
                        })
                        .is_err()
                    {
                        break;
                    }
                    stats.consumer_tiles += 1;
                }
                Ok(())
            })();
            drop(tx);
            stats.concurrent_time = worker
                .join()
                .unwrap_or_else(|p| std::panic::resume_unwind(p))?;
            produce
        });
        if result.is_err() {
            self.clear();
            self.resources = Default::default();
        }
        result.map(|()| Some(stats))
    }
}
