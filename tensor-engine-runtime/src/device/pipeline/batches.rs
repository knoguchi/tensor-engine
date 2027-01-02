//! Shape-specific resident projection programs. No tensor contents in the cache.
use super::{
    Device, Graph, Node, ResidentOutputs, ResidentPipeline, ResolvedGraph, Slot, equivalent,
};
use crate::plan::Plan;
use std::{collections::VecDeque, sync::Arc};
use tensor_engine_core::{TensorBatch, TensorDescriptor, TensorError};
use tensor_engine_ir::{BinaryOp, Limit, Loop, Program};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BatchDecision {
    #[default]
    Disabled,
    NoIndependentProducts,
    DiscreteConsumer,
    UnsupportedLoop,
    Budget,
    PackingCost,
    Selected,
}

/// Lifetime cache counters and estimates for the last submission. Bytes
/// describe the graph before backend-specific fusion and allocation reuse.
#[derive(Default, Debug, Clone, Copy)]
pub struct BatchStats {
    pub hits: usize,
    pub builds: usize,
    pub decision: BatchDecision,
    pub width: usize,
    pub packed_bytes: usize,
    pub products_saved: usize,
    pub matrix_reuses: usize,
    pub peak_bytes: usize,
    pub workspace_bytes: usize,
}

pub(super) struct Batcher {
    workspace: usize,
    dispatch: Option<(usize, usize)>,
    stats: BatchStats,
    loops: VecDeque<Expansion>,
}

struct Expansion {
    identity: u64,
    repeat: Loop,
    types: Vec<TensorDescriptor>,
    graph: Arc<Graph>,
}

pub(super) struct Variant {
    source: Arc<Graph>,
    types: Vec<TensorDescriptor>,
    bindings: Vec<(bool, bool)>,
    rows: usize,
    limits: Limits,
    stats: BatchStats,
    available: std::ops::RangeInclusive<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Limits {
    dispatch: Option<(usize, usize)>,
    available: usize,
    workspace: usize,
    unified: bool,
}

#[derive(Default)]
struct Cost {
    concats: usize,
    materialized: usize,
    peak: usize,
    stage: usize,
    weights: usize,
    operands: usize,
    slices: usize,
    packed: usize,
    copies: usize,
}

// Resident-only arguments use empty host views. Cache the distinction
// because only host-backed constants are candidates for the weight cache.
fn binding(input: &TensorBatch<'_>) -> (bool, bool) {
    (input.is_constant, input.data.byte_len() != 0)
}

// Charge each storage owner once through its last consumer. The shared
// ledger already reserves resident input roots. Exported views keep their complete owner alive.
fn cost(
    g: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    rows: usize,
    unified: bool,
) -> Option<Cost> {
    let p = Plan::new(g, rows, inputs, false).ok()?;
    let mut free = vec![0usize; p.storage.len()];
    let mut live = 0usize;
    let mut c = Cost::default();
    for (id, node) in g.graph().nodes() {
        let i = id.index();
        if (!p.skip[i] || (!unified && matches!(node, Node::Input { .. })))
            && g.graph().is_required(id)
        {
            let bytes = p.byte_len[i];
            live = live.checked_add(bytes)?;
            c.peak = c.peak.max(live);
            // Host-backed immutable weights remain pinned for the entire submission.
            // Scheduling their last consumer earlier cannot free them.
            if !matches!(node, Node::Input { index } if binding(&inputs[*index]) == (true,true))
                && let Some(slot) = free.get_mut(p.last_use[i])
            {
                *slot = slot.checked_add(bytes)?;
            }
            match *node {
                Node::MatMul { lhs, rhs } => {
                    c.operands = c
                        .operands
                        .checked_add(p.byte_len[lhs.index()])?
                        .checked_add(p.byte_len[rhs.index()])?;
                    c.weights = c.weights.checked_add(p.byte_len[rhs.index()])?;
                    if matches!(g.descriptor(lhs)?.shape.as_slice(), [m, _] if *m > 1) {
                        let owner = p.storage[lhs.index()];
                        let temporary = if matches!(g.node(owner), Node::Input { .. }) {
                            0
                        } else {
                            p.byte_len[owner.index()]
                        };
                        c.stage = c.stage.max(bytes.checked_add(temporary)?);
                    }
                }
                Node::Concat { .. } => {
                    c.concats += 1;
                    c.copies = c.copies.checked_add(bytes.checked_mul(2)?)?;
                    c.packed = c.packed.max(bytes);
                }
                Node::Slice { .. } if !p.skip[i] => {
                    c.materialized += 1;
                    c.slices = c.slices.checked_add(bytes.checked_mul(2)?)?;
                }
                _ => {}
            }
        }
        live = live.checked_sub(free[i])?;
    }
    Some(c)
}

// A different Float32 accumulation order may flip a branch or an index.
// A comparison on an unrelated branch need not prevent batching.
fn discrete_consumer(g: &ResolvedGraph<'_>) -> bool {
    let mut product = vec![false; g.graph().nodes().count()];
    for (id, node) in g
        .graph()
        .nodes()
        .filter(|(id, _)| g.graph().is_required(*id))
    {
        let affected = node.operands().any(|v| product[v.index()]);
        if affected
            && matches!(
                node,
                Node::TopKValues { .. }
                    | Node::TopKIndices { .. }
                    | Node::Convert { .. }
                    | Node::Binary {
                        op: BinaryOp::Less | BinaryOp::Equal | BinaryOp::Keep,
                        ..
                    }
            )
        {
            return true;
        }
        product[id.index()] = affected || matches!(node, Node::MatMul { .. });
    }
    false
}

fn choose(
    g: &ResolvedGraph<'_>,
    types: &[TensorDescriptor],
    inputs: &[TensorBatch<'_>],
    rows: usize,
    limits: Limits,
    stats: &mut BatchStats,
    available: &mut std::ops::RangeInclusive<usize>,
) -> Option<Graph> {
    stats.decision = BatchDecision::NoIndependentProducts;
    stats.width = 1;
    if rows == 0 {
        return None;
    }
    if discrete_consumer(g) {
        stats.decision = BatchDecision::DiscreteConsumer;
        return None;
    }
    let base = cost(g, inputs, rows, limits.unified)?;
    stats.peak_bytes = base.peak;

    let mut best = None;
    let mut benefit = 0;
    for projections in [false, true] {
        let mut width = usize::MAX;
        while width >= 2 {
            let candidate = if projections {
                g.shared_input_products(width)
            } else {
                g.batch_stages(width)
            };
            let Some((candidate, stage)) = candidate else {
                break;
            };
            width = stage.width.div_ceil(2);
            let Some(c) = candidate
                .resolve(types)
                .ok()
                .and_then(|cg| cost(&cg, inputs, rows, limits.unified))
            else {
                continue;
            };
            let extra = c.peak.saturating_sub(base.peak);
            let mut workspace = c.stage.max(extra);
            if projections {
                workspace = workspace.max(c.packed);
            }
            // All feasibility decisions are invariant within this interval.
            *available = if c.peak <= limits.available {
                (*available.start()).max(c.peak)..=*available.end()
            } else {
                *available.start()..=(*available.end()).min(c.peak - 1)
            };
            if limits.workspace == 0 || c.peak > limits.available || workspace > limits.workspace {
                if best.is_none() {
                    stats.decision = BatchDecision::Budget;
                }
                continue;
            }
            // A matrix replaces repeated reads of the shared RHS. Account for
            // all new concat reads/writes (including the intermediate tree)
            // and charge additional live storage once. This is a byte proxy.
            // Shared activations can appear on either side. Count both operands
            // so that the unchanged total weight payload cancels. Non-contiguous
            // output slices may need a full device read and write.
            let savings = if projections {
                base.operands.saturating_sub(c.operands)
            } else {
                base.weights.saturating_sub(c.weights)
            };
            let mut overhead = c.copies.saturating_sub(base.copies).saturating_add(extra);
            if projections {
                overhead = overhead.saturating_add(c.slices.saturating_sub(base.slices));
                if let Some((price, launches)) = limits.dispatch {
                    // Charge only net new launches. Slices of a prepacked
                    // input can disappear when its original bank is reused.
                    let maps = |cost: &Cost| {
                        cost.concats
                            .saturating_mul(launches)
                            .saturating_add(cost.materialized)
                    };
                    let added = maps(&c)
                        .saturating_sub(maps(&base))
                        .saturating_sub(stage.products_saved);
                    overhead = overhead.saturating_add(added.saturating_mul(price));
                }
            }
            let score = savings.saturating_sub(overhead);
            if score > benefit {
                benefit = score;
                stats.decision = BatchDecision::Selected;
                stats.width = stage.width;
                stats.packed_bytes =
                    stage
                        .packed_bytes
                        .checked_mul(if projections { 1 } else { rows })?;
                stats.matrix_reuses = stage.matrix_reuses;
                stats.products_saved = stage.products_saved;
                stats.peak_bytes = c.peak;
                stats.workspace_bytes = workspace;
                best = Some(candidate);
            } else if best.is_none() {
                stats.decision = BatchDecision::PackingCost;
            }
        }
    }
    best
}

impl<D: Device> ResidentPipeline<D> {
    /// Opt in to Float32 projection batching and shape-specific programs.
    /// Besides vector batches, consider W_i X and X W_i with shared matrix
    /// inputs and one common activation. Each submission packs selected
    /// weights on device. Only the plan is cached.
    /// Matrix kernels may round differently from individual vector products.
    pub fn with_batch_stages(mut self) -> Self {
        self.batch = Some(Box::new(Batcher {
            workspace: usize::MAX,
            dispatch: self.device.projection_dispatch_cost(),
            stats: BatchStats::default(),
            loops: VecDeque::new(),
        }));
        self
    }

    /// Override the backend dispatch estimate for shared-input products.
    /// Supply equivalent activation bytes per extra launch and the number
    /// of launches for a binary concat. None restores byte-only selection.
    /// Changing the estimate requires a distinct cached plan.
    pub fn set_projection_dispatch_cost(&mut self, cost: Option<(usize, usize)>) {
        if let Some(batch) = &mut self.batch {
            batch.dispatch = cost;
        }
    }

    /// Limit simultaneous matrix scratch and additional peak live bytes.
    /// The device budget also applies. Zero disables grouping.
    pub fn set_batch_workspace(&mut self, bytes: usize) {
        if let Some(batch) = &mut self.batch {
            batch.workspace = bytes;
        }
    }
    pub fn batch_stats(&self) -> BatchStats {
        self.batch
            .as_ref()
            .map_or_else(Default::default, |b| b.stats)
    }
    pub(super) fn track_batch_inputs(&mut self, resident: &[Option<Arc<D::Buffer>>]) {
        if self.batch.is_some()
            && let Some(m) = &mut self.ledger
        {
            m.collect(false);
            for b in resident.iter().flatten() {
                m.track(b, false);
            }
        }
    }
    pub(super) fn batch_slot(
        &mut self,
        id: u64,
        source: Arc<Graph>,
        inputs: &[TensorBatch<'_>],
        types: &[TensorDescriptor],
        rows: usize,
    ) -> Result<Slot<D>, TensorError> {
        let limit = self.ledger.as_ref().map_or_else(
            || self.weights.available(),
            |m| m.budget.saturating_sub(m.used()),
        );
        let batch = self.batch.as_mut().unwrap();
        let limits = Limits {
            dispatch: batch.dispatch,
            available: limit,
            workspace: batch.workspace,
            unified: self.ledger.is_some(),
        };
        // Separate execution identity from the model ID used to look up
        // weights. Keep captured command sequences private to each ID.
        let share = !self.device.region_replay_enabled();
        if let Some(i) = self.slots.iter().rposition(|s| {
            (s.id == id || share)
                && s.variant.as_ref().is_some_and(|v| {
                    v.rows == rows
                        && v.types == types
                        && v.bindings.iter().copied().eq(inputs.iter().map(binding))
                        && v.available.contains(&limit)
                        && v.limits
                            == (Limits {
                                available: v.limits.available,
                                ..limits
                            })
                        && (Arc::ptr_eq(&v.source, &source) || equivalent(&v.source, &source))
                })
        }) {
            let mut slot = self.slots.remove(i).unwrap();
            slot.id = id;
            batch.stats = BatchStats {
                hits: batch.stats.hits + 1,
                builds: batch.stats.builds,
                ..slot.variant.as_ref().unwrap().stats
            };
            return Ok(slot);
        }
        let resolved = source.resolve(types)?;
        crate::check_input_metadata(&resolved, inputs, rows)?;
        let mut stats = BatchStats {
            hits: batch.stats.hits,
            builds: batch.stats.builds + 1,
            ..Default::default()
        };
        let mut available = 0..=usize::MAX;
        let graph = choose(
            &resolved,
            types,
            inputs,
            rows,
            limits,
            &mut stats,
            &mut available,
        )
        .map_or_else(|| source.clone(), Arc::new);
        batch.stats = stats;
        Ok(Slot {
            id,
            graph,
            resolution: None,
            variant: Some(Box::new(Variant {
                source,
                available,
                types: types.to_vec(),
                bindings: inputs.iter().map(binding).collect(),
                rows,
                limits,
                stats,
            })),
            fusion: None,
        })
    }

    /// Try a fixed, unconditional loop. Supply all step inputs, including
    /// the initial states. Outputs are in step-major collect order. None
    /// submits nothing and leaves the caller free to run the original loop.
    pub fn try_submit_loop(
        &mut self,
        id: u64,
        program: &Program,
        inputs: &[TensorBatch<'_>],
        resident: &[Option<Arc<D::Buffer>>],
        rows: usize,
        working_set: usize,
    ) -> Result<Option<ResidentOutputs<D::Buffer>>, TensorError> {
        let Some(batch) = &mut self.batch else {
            return Ok(None);
        };
        batch.stats = BatchStats {
            decision: BatchDecision::UnsupportedLoop,
            hits: batch.stats.hits,
            builds: batch.stats.builds,
            ..Default::default()
        };
        let Some(repeat) = &program.repeat else {
            return Ok(None);
        };
        let Limit::Fixed(limit) = repeat.limit else {
            return Ok(None);
        };
        if repeat.until.is_some() {
            return Ok(None);
        }
        let types: Vec<_> = inputs.iter().map(|x| x.descriptor.clone()).collect();
        let identity = program.graph.identity();
        let expansion = if let Some(i) = batch
            .loops
            .iter()
            .position(|e| e.identity == identity && &e.repeat == repeat && e.types == types)
        {
            batch.loops.remove(i).unwrap()
        } else {
            let step = program.graph.resolve(&types)?;
            let Some(graph) = step.loop_stages(repeat, limit) else {
                return Ok(None);
            };
            Expansion {
                identity,
                repeat: repeat.clone(),
                types,
                graph: Arc::new(graph),
            }
        };
        let graph = expansion.graph.clone();
        if self.capacity > 0 {
            if batch.loops.len() == self.capacity {
                batch.loops.pop_front();
            }
            batch.loops.push_back(expansion);
        }
        self.track_batch_inputs(resident);
        self.with_region(id, graph, inputs, rows, |pipe, resolved, fusion| {
            if pipe.batch_stats().decision != BatchDecision::Selected {
                return Ok(None);
            }
            pipe.submit_resolved(
                None,
                id,
                resolved,
                fusion,
                inputs,
                resident,
                &[],
                rows,
                working_set,
            )
            .map(Some)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::{BufferView, DType};

    fn decision(n: usize, output: &str, workspace: usize) -> BatchStats {
        let g:Graph=format!("(graph (per_row x Float32) (shared w Float32)
           (let* ((p (matmul (slice x 0 1 1) w)) (q (matmul (slice x 0 0 1) w))) (output {output})))").parse().unwrap();
        let types = [[2, 32], [32, n]].map(|shape| TensorDescriptor::new(DType::Float32, shape));
        let inputs: [_; 2] = std::array::from_fn(|i| TensorBatch {
            rows: 1,
            is_constant: i == 1,
            descriptor: types[i].clone(),
            data: BufferView::from_slice(&[] as &[u8]),
        });
        let mut stats = BatchStats::default();
        let selected = choose(
            &g.resolve(&types).unwrap(),
            &types,
            &inputs,
            1,
            Limits {
                dispatch: None,
                available: 1 << 20,
                workspace,
                unified: false,
            },
            &mut stats,
            &mut (0..=usize::MAX),
        );
        assert_eq!(
            selected.is_some(),
            stats.decision == BatchDecision::Selected
        );
        stats
    }

    #[test]
    fn do_not_pack_when_the_copy_exceeds_saved_weight_reads() {
        assert_eq!(
            decision(1, "p q", 4096).decision,
            BatchDecision::PackingCost
        );
        let wide = decision(32, "p q", 4096);
        assert_eq!((wide.width, wide.packed_bytes), (2, 256));
        assert_eq!(decision(32, "p q", 128).decision, BatchDecision::Budget);
        assert_eq!(
            decision(32, "(top_k_indices (reshape p _) 1) q", 4096).decision,
            BatchDecision::DiscreteConsumer
        );
    }
}
