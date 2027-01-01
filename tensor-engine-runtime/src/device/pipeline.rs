//! Ordered, device-only graph chains with explicit host boundaries.
mod update;
use super::{Device, PlanCache};
use crate::{DeviceResources, EvictionPolicy, ModelCache};
use std::{collections::VecDeque, sync::Arc};
use tensor_engine_core::{MutableBufferView, TensorBatch, TensorDescriptor, TensorError};
use tensor_engine_ir::{Graph, Node};
pub use update::SliceUpdate;

struct Slot {
    id: u64,
    graph: Graph,
    plan: PlanCache,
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
    slots: VecDeque<Slot>,
    capacity: usize,
    hits: u64,
    pending: bool,
}

impl<D: Device> ResidentPipeline<D> {
    /// Keep the latest shape per graph ID, up to `capacity` graph plans.
    /// Zero disables plan caching. Budget excludes caller-owned live tensors.
    pub fn new(device: D, budget: usize, policy: EvictionPolicy, capacity: usize) -> Self {
        Self {
            device,
            weights: ModelCache::new(budget, policy),
            slots: VecDeque::new(),
            capacity,
            hits: 0,
            pending: false,
        }
    }

    pub fn set_budget(&mut self, bytes: usize) {
        self.weights.set_budget(bytes);
    }
    pub fn cached_bytes(&self) -> usize {
        self.weights.bytes()
    }
    pub fn plan_hits(&self) -> u64 {
        self.hits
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
            };
            let value = run(&mut chain);
            let finished = chain.pipeline.finish();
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
        let mut slot = self
            .slots
            .iter()
            .position(|s| s.id == id)
            .and_then(|i| self.slots.remove(i))
            .filter(|s| equivalent(&s.graph, &graph))
            .unwrap_or_else(|| Slot {
                id,
                graph,
                plan: PlanCache::default(),
            });
        let types: Vec<_> = inputs.iter().map(|i| i.descriptor.clone()).collect();
        let before = slot.plan.hits();
        let result = slot.graph.resolve(&types).and_then(|resolved| {
            self.pending |= self.device.supports_resident_queue();
            self.weights
                .with_session(&mut self.device, id, working_set, |session, available| {
                    session.pipeline = true;
                    session.query = signal;
                    if self.capacity > 0 {
                        session.set_plan_cache(&mut slot.plan);
                    }
                    let buffers = session.execute_batch_resident(
                        &resolved, inputs, resident, keys, rows, available,
                    )?;
                    Ok(ResidentOutputs {
                        buffers,
                        descriptors: resolved.output_descriptors().to_vec(),
                        resources: session.resources(),
                    })
                })
        });
        if result.is_err() {
            let _ = self.finish();
            self.weights.clear();
        } else if self.capacity > 0 {
            self.hits += slot.plan.hits() - before;
            if self.slots.len() == self.capacity {
                self.slots.pop_front();
            }
            self.slots.push_back(slot);
        }
        result
    }

    /// Wait once for the entire chain and surface delayed device errors.
    pub fn finish(&mut self) -> Result<(), TensorError> {
        if std::mem::take(&mut self.pending) {
            self.device.finish().inspect_err(|_| self.weights.clear())?;
        }
        Ok(())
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
    }
}

/// Ordered submissions scoped to a single cancellable request.
pub struct ResidentChain<'a, D: Device> {
    pipeline: &'a mut ResidentPipeline<D>,
    signal: Arc<crate::query::Signal>,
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
        self.signal.check()?;
        self.pipeline.submit_inner(
            Some(self.signal.clone()),
            id,
            graph,
            inputs,
            resident,
            keys,
            rows,
            working_set,
        )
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
