//! Ordered, device-only graph chains with explicit host boundaries.
mod batches;
pub use batches::{BatchDecision, BatchStats};
mod memory;
mod observation;
pub use observation::ObservationDevice;
mod repeat;
pub use memory::{ResidentMemory, ResidentStorage, StorageIdentity};
pub use repeat::{RepeatResult, RepeatedRegion, StepBoundary};
mod update;
use super::{Device, DeviceOp, Fusion, PlanCache, Replacement};
use crate::{DeviceResources, EvictionPolicy, ModelCache};
use std::{collections::VecDeque, sync::Arc};
use tensor_engine_core::{MutableBufferView, TensorBatch, TensorDescriptor, TensorError};
use tensor_engine_ir::{Graph, Node, ResolvedGraph, ValueId};
pub use update::SliceUpdate;

#[derive(Clone, Copy)]
pub(super) struct BinaryUpload {
    pub output: ValueId,
    pub source: ValueId,
    pub resident: ValueId,
    pub first: bool,
}

// A direct binary result has no other readers of the new upload.
// Never donate an existing allocation, even if its handle looks unique.
fn binary_upload<D: Device>(
    device: &D,
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    resident: &[Option<Arc<D::Buffer>>],
    keys: &[Option<[u8; 16]>],
    rows: usize,
) -> Option<BinaryUpload> {
    let ir = graph.graph();
    let &[output] = ir.outputs() else { return None };
    let Node::Binary { lhs, rhs, .. } = *ir.node(output) else {
        return None;
    };
    let [Node::Input { index: a }, Node::Input { index: b }] = [ir.node(lhs), ir.node(rhs)] else {
        return None;
    };
    let (source, other, first, index) = match (resident.get(*a)?, resident.get(*b)?) {
        (None, Some(_)) => (lhs, rhs, true, *a),
        (Some(_), None) => (rhs, lhs, false, *b),
        _ => return None,
    };
    if ir.cardinality(source) != tensor_engine_ir::Cardinality::Shared
        || !inputs.get(index)?.is_constant
        || keys.get(index)?.is_none()
    {
        return None;
    }
    let operands = [*a, *b].map(|i| super::Operand {
        descriptor: &inputs[i].descriptor,
        offset: 0,
        is_constant: inputs[i].is_constant,
        is_converted: false,
    });
    let op = super::operation(graph, output, &operands, rows).ok()?;
    device.supports_binary_upload(&op).then_some(BinaryUpload {
        output,
        source,
        resident: other,
        first,
    })
}

struct Slot<D: Device> {
    id: u64,
    graph: Arc<Graph>,
    resolution: Option<tensor_engine_ir::Resolution>,
    fusion: Option<Programs<D>>,
    variant: Option<Box<batches::Variant>>,
}

// The kernels are keyed by IR value IDs. Keep them with the same graph,
// shape and row count as the plan that refers to those IDs.
struct Programs<D: Device> {
    inputs: Vec<TensorDescriptor>,
    rows: usize,
    // Preserve Sync for pipelines with thread-safe devices. Access is
    // exclusive through &mut self, so no runtime locking is required.
    provider: std::sync::Mutex<Box<dyn Fusion<D> + Send>>,
}

struct Borrowed<'a, D: Device>(&'a dyn Fusion<D>);
impl<D: Device> Fusion<D> for Borrowed<'_, D> {
    fn select(&self, graph: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
        self.0.select(graph, id)
    }

    fn select_batch(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
    ) -> Option<Replacement> {
        self.0.select_batch(graph, id, rows)
    }

    fn stage_region(
        &self,
        device: &mut D,
        graph: u64,
        op: &DeviceOp<'_>,
        inputs: &[Arc<D::Buffer>],
    ) -> Result<Option<Arc<D::Buffer>>, TensorError> {
        self.0.stage_region(device, graph, op, inputs)
    }
    fn compute(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        inputs: &[&D::Buffer],
    ) -> Result<D::Buffer, TensorError> {
        self.0.compute(device, op, inputs)
    }

    fn enqueue(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        inputs: &[&D::Buffer],
    ) -> Result<D::Buffer, TensorError> {
        self.0.enqueue(device, op, inputs)
    }
}

// Builders may reconstruct the same program on every invocation. Compare
// all nodes including dead inputs, ordered outputs and signed scalar zeros.
fn equivalent(a: &Graph, b: &Graph) -> bool {
    a.inputs() == b.inputs()
        && a.outputs() == b.outputs()
        && a.nodes()
            .map(|(i, n)| (n, a.value_type(i), a.cardinality(i), bits(n)))
            .eq(b
                .nodes()
                .map(|(i, n)| (n, b.value_type(i), b.cardinality(i), bits(n))))
}

fn bits(node: &Node) -> Option<u64> {
    match node {
        Node::Scalar { value, .. } => Some(value.to_bits()),
        _ => None,
    }
}

/// Outputs may feed later submissions immediately. Discard all results
/// since the previous successful finish if any submission or finish fails.
pub struct ResidentOutputs<B> {
    pub buffers: Vec<Arc<B>>,
    pub descriptors: Vec<TensorDescriptor>,
    pub resources: DeviceResources,
}

/// One ordered device queue. Only strict, device-resident graphs can join.
/// Call [Self::finish] before publishing results or returning to a caller.
/// Backends without cross-graph ordering still drain after every graph.
pub struct ResidentPipeline<D: Device> {
    device: D,
    weights: ModelCache<D::Buffer>,
    slots: VecDeque<Slot<D>>,
    fusion: bool,
    batch: Option<Box<batches::Batcher>>,
    capacity: usize,
    plans: PlanCache,
    resolution_hits: u64,
    pending: bool,
    scan_dispatches: u64,
    ledger: Option<memory::Ledger<D::Buffer>>,
}

impl<D: Device> ResidentPipeline<D> {
    /// Keep up to `capacity` plans across all graph IDs and shapes.
    /// Zero disables plan caching. Budget excludes caller-owned live tensors.
    pub fn new(mut device: D, budget: usize, policy: EvictionPolicy, capacity: usize) -> Self {
        device.set_resident_pool_limit(Self::pool_limit(budget, capacity));
        Self {
            device,
            weights: ModelCache::new(budget, policy),
            slots: VecDeque::new(),
            fusion: false,
            batch: None,
            capacity,
            resolution_hits: 0,
            plans: PlanCache::with_capacity(capacity),
            pending: false,
            scan_dispatches: 0,
            ledger: None,
        }
    }

    /// Opt in to backend expression kernels. Each graph ID keeps programs
    /// for its most recent shape. Unsupported backends keep ordinary plans.
    pub fn with_fusion(mut self) -> Self {
        self.fusion = true;
        self
    }

    // Unlimited logical budgets must not create an unbounded scratch cache.
    fn pool_limit(bytes: usize, capacity: usize) -> Option<usize> {
        (capacity != 0 && bytes != usize::MAX).then_some(bytes)
    }

    /// Physical allocations for graph buffers, when exposed by the backend.
    pub fn pool_stats(&self) -> Option<super::ResidentPoolStats> {
        self.device.resident_pool_stats()
    }

    /// Encoded grouped products, excluding direct per-row kernels.
    pub fn grouped_row_dispatches(&self) -> Option<u64> {
        self.device.grouped_row_dispatches()
    }

    /// Number of fused rank-one scans submitted by successful graphs.
    pub fn scan_dispatches(&self) -> u64 {
        self.scan_dispatches
    }

    /// Whether this queue accepts standalone dense scan submissions.
    /// Unified accounting currently requires graph-owned outputs.
    pub fn supports_scan(&self) -> bool {
        self.ledger.is_none()
            && self.device.supports_resident_queue()
            && self.device.supports_rank_one_scan()
    }

    /// Enqueue an ordered scan between two graphs. Callers account for
    /// external inputs and subsequent live outputs through set_budget,
    /// just as for submit. The two outputs are state then projections.
    pub fn submit_scan(
        &mut self,
        scan: crate::RankOneScan<'_, D::Buffer>,
    ) -> Result<ResidentOutputs<D::Buffer>, TensorError> {
        use tensor_engine_core::{DType, ErrorCode};
        if !self.supports_scan() {
            return Err(TensorError::new(
                ErrorCode::InvalidGraph,
                "standalone pipeline scan unsupported",
            ));
        }
        let [t, b, r, c] = scan.shape;
        let [state, _, values, ..] = crate::RankOneScan::<D::Buffer>::input_bytes(scan.shape)?;
        let bytes = state
            .checked_add(values)
            .filter(|&n| n <= self.weights.available())
            .ok_or_else(|| {
                TensorError::new(
                    ErrorCode::ResourceExhausted,
                    "insufficient space for scan outputs",
                )
            })?;
        self.pending = true;
        let (next, projections) = self
            .device
            .enqueue_scan(scan.shape, &scan.inputs(), [0; 6])?;
        self.scan_dispatches += 1;
        Ok(ResidentOutputs {
            buffers: vec![Arc::new(next), Arc::new(projections)],
            descriptors: vec![
                TensorDescriptor::new(DType::Float32, [b, r, c]),
                TensorDescriptor::new(DType::Float32, [t, b, c]),
            ],
            resources: DeviceResources {
                peak_bytes: bytes,
                ..Default::default()
            },
        })
    }

    pub fn set_budget(&mut self, bytes: usize) {
        if let Some(m) = &mut self.ledger {
            m.budget = bytes;
            // Pending work is checked at the next fallible boundary.
            if !self.pending {
                self.trim_to(None, bytes);
            }
        } else {
            self.weights.set_budget(bytes);
        }
        self.device
            .set_resident_pool_limit(Self::pool_limit(bytes, self.capacity));
    }
    pub fn model_evictions(&self) -> u64 {
        self.weights.evictions()
    }
    pub fn cached_bytes(&self) -> usize {
        match &self.ledger {
            Some(m) => m.cached(self.weights.buffers(None)),
            None => self.weights.bytes(),
        }
    }
    /// Actual backend command reuse, independent of structural plan hits.
    pub fn region_stats(&self) -> super::RegionStats {
        self.device.region_stats()
    }
    /// Submissions that reused shape inference and fixed slice extents.
    pub fn resolution_hits(&self) -> u64 {
        self.resolution_hits
    }

    pub fn plan_hits(&self) -> u64 {
        self.plans.hits()
    }

    pub fn plan_stats(&self) -> super::PlanCacheStats {
        self.plans.stats()
    }

    /// Measure plan lookup and construction only when requested.
    pub fn set_plan_timing(&mut self, enabled: bool) {
        self.plans.set_timing(enabled);
    }

    /// IDs partition the weight cache. Keys must change when immutable
    /// contents change, even if a graph is rebuilt. See [ModelCache::with_session].
    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &mut self,
        id: u64,
        graph: Graph,
        inputs: &[TensorBatch<'_>],
        resident: &[Option<Arc<D::Buffer>>],
        keys: &[Option<[u8; 16]>],
        rows: usize,
        working_set: usize,
    ) -> Result<ResidentOutputs<D::Buffer>, TensorError> {
        self.submit_inner(None, id, graph, inputs, resident, keys, rows, working_set)
    }

    /// Execute a series of dependent graphs as one cancellable request.
    /// Keep intermediate handles private to the closure. Only the returned
    /// value is published after successful completion of the whole chain.
    /// Work submitted before this call is completed separately.
    pub fn run_cancellable<T>(
        &mut self,
        request: &crate::ModelRequest,
        run: impl FnOnce(&mut ResidentChain<'_, D>) -> Result<T, TensorError>,
    ) -> Result<T, TensorError> {
        self.finish()?;
        let result = request.run(|signal| {
            let mut chain = ResidentChain {
                pipeline: self,
                signal,
                observing: false,
                failed: None,
            };
            let value = run(&mut chain);
            let finished = chain.pipeline.finish();
            if let Some(err) = chain.failed.take() {
                return Err(err);
            }
            if chain.observing {
                // The request closure caught a panic in an observation.
                return Err(TensorError::new(
                    tensor_engine_core::ErrorCode::InvalidGraph,
                    "incomplete observation",
                ));
            }
            value.and_then(|v| finished.map(|_| v))
        });
        result.inspect_err(|_| self.weights.clear())
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_inner(
        &mut self,
        signal: Option<Arc<crate::query::Signal>>,
        id: u64,
        graph: Graph,
        inputs: &[TensorBatch<'_>],
        resident: &[Option<Arc<D::Buffer>>],
        keys: &[Option<[u8; 16]>],
        rows: usize,
        working_set: usize,
    ) -> Result<ResidentOutputs<D::Buffer>, TensorError> {
        self.track_batch_inputs(resident);
        self.with_region(id, graph, inputs, rows, |pipe, resolved, fusion| {
            pipe.submit_resolved(
                signal,
                id,
                resolved,
                fusion,
                inputs,
                resident,
                keys,
                rows,
                working_set,
            )
        })
    }

    fn with_region<T>(
        &mut self,
        id: u64,
        graph: impl std::borrow::Borrow<Graph> + Into<Arc<Graph>>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
        run: impl FnOnce(
            &mut Self,
            &ResolvedGraph<'_>,
            &mut Option<Programs<D>>,
        ) -> Result<T, TensorError>,
    ) -> Result<T, TensorError> {
        let types: Vec<_> = inputs.iter().map(|i| i.descriptor.clone()).collect();
        let mut slot = if self.batch.is_some() {
            self.batch_slot(id, graph.into(), inputs, &types, rows)
                .inspect_err(|_| {
                    let _ = self.finish();
                    self.weights.clear();
                })?
        } else {
            let previous = self
                .slots
                .iter()
                .position(|s| s.id == id)
                .and_then(|i| self.slots.remove(i));
            match previous {
                Some(slot)
                    if std::ptr::eq(slot.graph.as_ref(), graph.borrow())
                        || equivalent(&slot.graph, graph.borrow()) =>
                {
                    slot
                }
                old => {
                    if let Some(old) = old {
                        self.plans.forget(old.graph.identity());
                        self.device.forget_regions(old.graph.identity());
                    }
                    Slot {
                        id,
                        graph: graph.into(),
                        variant: None,
                        resolution: None,
                        fusion: None,
                    }
                }
            }
        };
        let resolved = if let Some(cached) = slot
            .resolution
            .take()
            .and_then(|r| r.bind(&slot.graph, &types))
        {
            self.resolution_hits += 1;
            Ok(cached)
        } else {
            slot.graph.resolve(&types)
        };
        let result = resolved.and_then(|resolved| {
            if self.fusion {
                if slot
                    .fusion
                    .as_ref()
                    .is_some_and(|p| p.rows != rows || p.inputs != types)
                {
                    self.plans.forget(slot.graph.identity());
                    slot.fusion = None;
                }
                if slot.fusion.is_none() {
                    slot.fusion = self
                        .device
                        .resident_fusion(&resolved, rows)
                        .map(|provider| Programs {
                            inputs: types,
                            rows,
                            provider: std::sync::Mutex::new(provider),
                        });
                }
            }
            let result = run(self, &resolved, &mut slot.fusion);
            slot.resolution = Some(resolved.into_resolution());
            result
        });
        if result.is_err() {
            self.device.forget_regions(slot.graph.identity());
            self.plans.forget(slot.graph.identity());
            let _ = self.finish();
            self.weights.clear();
        } else if self.capacity > 0 {
            if self.slots.len() == self.capacity {
                let old = self.slots.pop_front().unwrap();
                self.plans.forget(old.graph.identity());
                self.device.forget_regions(old.graph.identity());
            }
            self.slots.push_back(slot);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_resolved(
        &mut self,
        signal: Option<Arc<crate::query::Signal>>,
        id: u64,
        resolved: &ResolvedGraph<'_>,
        fusion: &mut Option<Programs<D>>,
        inputs: &[TensorBatch<'_>],
        resident: &[Option<Arc<D::Buffer>>],
        keys: &[Option<[u8; 16]>],
        rows: usize,
        working_set: usize,
    ) -> Result<ResidentOutputs<D::Buffer>, TensorError> {
        let queued = self.device.supports_resident_queue();
        let mut base = 0;
        let mut limit = None;
        let mut upload = None;
        if let Some(m) = &mut self.ledger {
            for b in resident.iter().flatten() {
                m.track(b, false);
            }
            // working_set describes one graph, including inputs. Remove
            // locally counted inputs already paid for by the ledger.
            let external = inputs
                .iter()
                .zip(resident)
                .filter(|(_, b)| b.is_some())
                .try_fold(0usize, |n, (input, _)| {
                    Ok::<_, TensorError>(
                        n.saturating_add(input.descriptor.byte_size(if input.is_constant {
                            1
                        } else {
                            rows
                        })?),
                    )
                })?;
            let cached = self.weights.retain_matching(id, |i, key, desc| {
                !resident.get(i).is_some_and(Option::is_some)
                    && keys.get(i) == Some(&Some(key))
                    && inputs.get(i).is_some_and(|x| x.descriptor == *desc)
                    && resolved.graph().inputs().get(i).is_some_and(|&v| {
                        resolved.graph().is_required(v)
                            && resolved.graph().cardinality(v)
                                == tensor_engine_ir::Cardinality::Shared
                    })
            });
            // A cache miss needs its own upload space. It does not
            // prevent a later GPU write from inheriting an ordered
            // output slot. Keep host inputs in the local working set.
            if self.pending && queued && rows != 0 {
                let outputs = resolved.graph().outputs();
                for (i, (&v, desc)) in outputs
                    .iter()
                    .zip(resolved.output_descriptors())
                    .enumerate()
                {
                    if !outputs[..i].contains(&v)
                        && !matches!(
                            resolved.graph().node(v),
                            Node::Input { .. } | Node::Slice { .. } | Node::Reshape { .. }
                        )
                    {
                        m.reuse_output(desc.byte_size(rows)?);
                    }
                }
            }
            let mut need = working_set.saturating_sub(external).saturating_sub(cached);
            // At a clean queue boundary a fresh upload can use an idle
            // slot. Prefer bypassing cache admission over evicting an
            // existing weight if the result fits in that same slot.
            if !self.pending
                && cached == 0
                && rows > 0
                && need > m.budget.saturating_sub(m.used())
                && let Some(candidate) =
                    binary_upload(&self.device, resolved, inputs, resident, keys, rows)
            {
                let bytes = resolved.output_descriptors()[0].byte_size(rows)?;
                if bytes <= m.budget.saturating_sub(m.used()) {
                    need = bytes;
                    upload = Some(candidate);
                }
            }
            base = self.reserve(Some(id), need)?;
            let m = self.ledger.as_mut().unwrap();
            limit = Some(m.budget - base);
            for b in resident
                .iter()
                .flatten()
                .chain(self.weights.buffers(Some(id)))
            {
                m.track(b, queued);
            }
        }
        self.pending |= queued;
        let result = self.weights.with_session(
            &mut self.device,
            id,
            if limit.is_some() { 0 } else { working_set },
            |session, available| {
                let available = limit.unwrap_or(available);
                session.unified = limit.is_some();
                session.binary_upload = upload;
                session.pipeline = true;
                session.query = signal;
                if let Some(programs) = fusion {
                    let provider = programs.provider.get_mut().unwrap();
                    session.set_fusion(Borrowed(&**provider));
                }
                session.set_plan_cache(&mut self.plans);
                let buffers = session
                    .execute_batch_resident(resolved, inputs, resident, keys, rows, available)?;
                self.scan_dispatches += session.scan_dispatches;
                Ok(ResidentOutputs {
                    buffers,
                    descriptors: resolved.output_descriptors().to_vec(),
                    resources: session.resources(),
                })
            },
        );
        let mut out = result?;
        if let Some(m) = &mut self.ledger {
            for b in out.buffers.iter().chain(self.weights.buffers(Some(id))) {
                m.track(b, queued);
            }
            let peak = (base + out.resources.peak_bytes).max(m.used());
            m.peak = m.peak.max(peak);
            out.resources.peak_bytes = peak;
            if peak > m.budget {
                return Err(TensorError::new(
                    tensor_engine_core::ErrorCode::ResourceExhausted,
                    "resident exports exceed the pipeline budget",
                ));
            }
        }
        Ok(out)
    }

    /// Wait once for the entire chain and surface delayed device errors.
    pub fn finish(&mut self) -> Result<(), TensorError> {
        let result = if std::mem::take(&mut self.pending) {
            self.device.finish().inspect_err(|_| self.weights.clear())
        } else {
            Ok(())
        };
        if let Some(m) = &mut self.ledger {
            m.collect(true);
            let budget = m.budget;
            if m.used() > budget {
                self.trim_to(None, budget);
            }
        }
        result
    }

    pub fn download_output(
        &mut self,
        buffer: &D::Buffer,
        data: &mut MutableBufferView<'_>,
    ) -> Result<(), TensorError> {
        self.finish()?;
        self.device.download_output(buffer, data)
    }
}

impl<D: Device> Drop for ResidentPipeline<D> {
    fn drop(&mut self) {
        let _ = self.finish();
        // Exported views may outlive this queue. Do not let those handles
        // retain idle scratch or return more buffers to a retired pool.
        self.device.set_resident_pool_limit(Some(0));
    }
}

/// Ordered submissions scoped to a single cancellable request.
pub struct ResidentChain<'a, D: Device> {
    pipeline: &'a mut ResidentPipeline<D>,
    signal: Arc<crate::query::Signal>,
    observing: bool,
    failed: Option<TensorError>,
}

impl<D: Device> ResidentChain<'_, D> {
    /// Submit as in [ResidentPipeline::submit], checking cancellation before
    /// admission and between operations.
    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &mut self,
        id: u64,
        graph: Graph,
        inputs: &[TensorBatch<'_>],
        resident: &[Option<Arc<D::Buffer>>],
        keys: &[Option<[u8; 16]>],
        rows: usize,
        working_set: usize,
    ) -> Result<ResidentOutputs<D::Buffer>, TensorError> {
        self.check_request()?;
        let result = self.pipeline.submit_inner(
            Some(self.signal.clone()),
            id,
            graph,
            inputs,
            resident,
            keys,
            rows,
            working_set,
        );
        if self.observing {
            self.record_failure(result)
        } else {
            result
        }
    }
}

impl<D: Device> Drop for ResidentChain<'_, D> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let _ = self.pipeline.finish();
            self.pipeline.weights.clear();
        }
    }
}
