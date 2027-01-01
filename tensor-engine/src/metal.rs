//! Metal implementation of the host-buffer and opaque-tensor C API.
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MatmulAccelerator, TensorBatch, TensorBatchOutput, TensorError,
};
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_metal::Expressions;
pub(crate) use tensor_engine_metal::GraphBuffer;
use tensor_engine_metal::{Device, DeviceMatrix};
use tensor_engine_runtime::{Device as _, DeviceSession, EvictionPolicy, ModelCache, PlanCache};

const LIMIT: usize = 4 << 30;

// Generated kernels contain shape-specific dispatch constants. Keep each
// provider paired with its own structural plans for the model lifetime.
#[derive(Default)]
struct ModelPlans {
    variants: VecDeque<(u64, Expressions, PlanCache)>,
    hits: u64,
}

impl ModelPlans {
    fn select(&mut self, graph: &ResolvedGraph<'_>, rows: usize) -> (&Expressions, &mut PlanCache) {
        let id = graph.graph().identity();
        let entry = self
            .variants
            .iter()
            .rposition(|(g, e, _)| *g == id && e.matches(graph, rows))
            .and_then(|i| self.variants.remove(i))
            .unwrap_or_else(|| (id, Expressions::new(graph, rows), PlanCache::default()));
        if self.variants.len() == 4 {
            self.variants.pop_front();
        }
        self.variants.push_back(entry);
        let (_, expressions, cache) = self.variants.back_mut().unwrap();
        (expressions, cache)
    }
}

pub(crate) struct Gpu {
    device: Device,
    trace: Option<HashMap<u64, (u64, u64, u64)>>,
    weights: ModelCache<GraphBuffer>,
    expressions: HashMap<u64, ModelPlans>,
    // Direct products have no model lifetime. Keep the most recent RHS.
    matrix: Option<([u8; 16], DeviceMatrix, usize)>,
}

pub(crate) fn read(buffer: &GraphBuffer, data: &mut [u8]) -> Result<(), TensorError> {
    // SAFETY: te_tensor holds only immutable uploads and results returned
    // after execute_resident finished the queue, even across device changes.
    unsafe { buffer.read_completed(data) }
}

impl Gpu {
    pub fn open(ordinal: usize) -> Result<Self, TensorError> {
        if ordinal != 0 {
            return Err(TensorError::new(
                ErrorCode::ResourceExhausted,
                "Metal supports only the default device (index 0)",
            ));
        }
        let mut device = Device::new()?;
        let trace = std::env::var_os("TE_METAL_TRACE").map(|_| HashMap::new());
        if trace.is_some() {
            device.trace_graph_memory();
        }
        Ok(Self {
            device,
            trace,
            weights: ModelCache::new(LIMIT, EvictionPolicy::Lru),
            matrix: None,
            expressions: HashMap::new(),
        })
    }
    pub fn constant_bytes(&self) -> usize {
        self.weights.bytes() + self.matrix.as_ref().map_or(0, |entry| entry.2)
    }
    pub fn release(&mut self, model: u64) {
        tensor_engine_metal::flush_timeline();
        self.weights.release(model);
        let entry = self.expressions.remove(&model);
        if entry.is_some() {
            self.device.trace_bindings(model);
            if self.expressions.is_empty() && self.device.persistent_bindings_enabled() {
                self.device.set_resident_pool_limit(Some(0));
            }
        }
        if let Some((calls, dispatches, products)) =
            self.trace.as_mut().and_then(|t| t.remove(&model))
        {
            let hits = entry.map_or(0, |m| m.hits);
            let (up, down, peak) = self.device.graph_memory();
            eprintln!(
                "metal,model={model},calls={calls},dispatches={dispatches},plan_hits={hits},device_up={up},device_down={down},device_peak={peak},mps_products={products},reduction_dispatches={}",
                self.device.reduction_dispatches()
            );
        }
    }
    pub fn execute(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        self.with_session(model, graph, inputs, keys, |session, budget| {
            // Input lookahead uses the existing placement budget. Metal
            // fills the final shared allocation without staging a second copy.
            session.set_input_prefetch_limit(budget);
            session.execute(graph, inputs, keys, outputs, budget)
        })
    }

    pub fn run(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        buffers: &[Option<Arc<GraphBuffer>>],
        keys: &[Option<[u8; 16]>],
    ) -> Result<Vec<Arc<GraphBuffer>>, TensorError> {
        self.with_session(model, graph, inputs, keys, |session, budget| {
            session.execute_resident(graph, inputs, buffers, keys, budget)
        })
    }

    fn with_session<R>(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        run: impl FnOnce(&mut DeviceSession<'_, Device>, usize) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        // The C device owns the graph pool across models. A finite limit
        // lets idle scratch survive intervening stages until pressure or
        // the last model release. Cached graph weights already use this
        // pool, while the standalone product matrix is allocated separately.
        if self.device.persistent_bindings_enabled() {
            let matrix = self.matrix.as_ref().map_or(0, |m| m.2);
            self.device
                .set_resident_pool_limit(Some(LIMIT.saturating_sub(matrix)));
        }
        let rows = inputs.first().map_or(1, |input| input.rows);
        let model_plans = self.expressions.entry(model).or_default();
        let (expressions, plans) = model_plans.select(graph, rows);
        let before = plans.hits();
        let start = self.device.dispatch_count();
        let products = self.device.mps_product_count();
        let result = self.weights.with_session(
            &mut self.device,
            model,
            working_set(inputs, keys),
            |s, budget| {
                s.set_fusion(expressions);
                s.set_plan_cache(plans);
                run(s, budget)
            },
        );
        model_plans.hits += plans.hits() - before;
        if let Some(trace) = self.trace.as_mut() {
            let entry = trace.entry(model).or_default();
            entry.0 += 1;
            entry.1 += self.device.dispatch_count() - start;
            entry.2 += self.device.mps_product_count() - products;
        }
        result
    }
    pub fn upload(&mut self, data: BufferView<'_>) -> Result<Arc<GraphBuffer>, TensorError> {
        tensor_engine_runtime::Device::upload(&mut self.device, data).map(Arc::new)
    }
    pub fn has(&self, buffer: &GraphBuffer) -> bool {
        buffer.is_on(&self.device)
    }
}

fn working_set(inputs: &[TensorBatch<'_>], keys: &[Option<[u8; 16]>]) -> usize {
    inputs
        .iter()
        .zip(keys)
        .filter(|(_, key)| key.is_some())
        .fold(LIMIT / 4, |n, (input, _)| {
            n.saturating_add(input.data.byte_len())
        })
}

impl MatmulAccelerator for Gpu {
    fn forget(&mut self, identity: &[u8; 16]) {
        if self
            .matrix
            .as_ref()
            .is_some_and(|entry| &entry.0 == identity)
        {
            self.matrix = None;
        }
    }
    fn matmul(
        &mut self,
        key: &[u8; 16],
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<bool, TensorError> {
        let bytes = rhs.data.byte_len();
        if rhs.descriptor.dtype == DType::Float64 || rhs.descriptor.rank() != 2 || bytes > LIMIT {
            return Ok(false);
        }
        if let Some((id, matrix, len)) = &self.matrix
            && id == key
            && *len == bytes
            && matrix.descriptor() == &rhs.descriptor
        {
            self.device.matmul(lhs, matrix, output)?;
        } else {
            let matrix = self.device.upload(rhs)?;
            self.device.matmul(lhs, &matrix, output)?;
            self.matrix = Some((*key, matrix, bytes));
        }
        Ok(true)
    }
}

// SAFETY: Only this private adapter moves between threads, under DEVICE's
// exclusive lock. No command encoder is shared with a caller. Graph sessions
// finish their queue before returning and direct products wait synchronously.
// Escaping tensors hold immutable, retained Metal buffers. Their recycled
// storage is protected by the pool mutex and the last Arc owns its release.
unsafe impl Send for Gpu {}

impl Gpu {
    pub fn with_backend<R>(
        &mut self,
        graph: &ResolvedGraph<'_>,
        rows: usize,
        run: impl FnOnce(&mut DeviceSession<'_, Device>, usize) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        let available = LIMIT.saturating_sub(self.constant_bytes());
        let expressions = Expressions::new(graph, rows);
        let mut session = DeviceSession::new(&mut self.device);
        session.set_fusion(&expressions);
        run(&mut session, available)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::{MutableBufferView, TensorDescriptor};

    #[test]
    fn dynamic_fusion_keeps_the_matching_provider_and_plan() {
        let graph: tensor_engine_ir::Graph =
            "(graph (per_row x Float32) (output (mul (add x x) x)))"
                .parse()
                .unwrap();
        let mut gpu = Gpu::open(0).unwrap();
        gpu.device = gpu.device.with_persistent_bindings();
        for (width, rows) in [(7, 1), (17, 2), (7, 1), (17, 2)] {
            let ty = TensorDescriptor::new(DType::Float32, [width]);
            let g = graph.resolve(std::slice::from_ref(&ty)).unwrap();
            let x: Vec<_> = (0..width * rows).map(|v| v as f32).collect();
            let input = TensorBatch {
                descriptor: ty.clone(),
                rows,
                is_constant: false,
                data: BufferView::from_slice(&x),
            };
            let mut output = vec![0f32; x.len()];
            gpu.execute(
                1,
                &g,
                &[input],
                &[],
                &mut [TensorBatchOutput {
                    descriptor: ty,
                    rows,
                    data: MutableBufferView::from_slice(&mut output),
                }],
            )
            .unwrap();
            for (a, b) in x.iter().zip(output) {
                assert_eq!(b, 2. * a * a);
            }
        }
        assert_eq!(gpu.expressions[&1].hits, 2);
        let stats = gpu.device.binding_stats();
        assert_eq!((stats.builds, stats.hits), (2, 2));
        let pool = gpu.device.resident_pool_stats().unwrap();
        assert_eq!(pool.allocations, 4);
        assert!(pool.free_bytes > 0);
        gpu.release(1);
        assert_eq!(gpu.device.resident_pool_stats().unwrap().reserved_bytes, 0);
        assert!(gpu.expressions.is_empty());
    }
}
