//! Whole graphs on the device that `te_gpu_set_device` selects.
use std::collections::HashMap;
use std::sync::Arc;

use tensor_engine_core::{
    BufferView, MatmulAccelerator, TensorBatch, TensorBatchOutput, TensorError,
};
use tensor_engine_cuda::{
    CachedDevice, Cones, DEFAULT_CACHE_BYTES, Device, DeviceProduct, Expressions, GraphBuffer,
};
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_runtime::{DeviceCache, DeviceSession};

/// Device bytes for graphs: the shared inputs of all models, and everything
/// that the running graph needs.
const LIMIT: usize = DEFAULT_CACHE_BYTES;

/// Of `LIMIT`, what a graph should have for its values. Shared inputs of other
/// models leave the device to make room for it.
const WORKING_BYTES: usize = LIMIT / 4;

pub(crate) struct Gpu {
    /// Runs products of graphs without shared inputs, and `te_matmul`.
    products: CachedDevice,
    models: HashMap<u64, Model>,
    /// Counts calls, to order uses for eviction.
    clock: u64,
}

struct Model {
    cones: Cones,
    cache: DeviceCache<GraphBuffer>,
    last_use: u64,
}

impl Gpu {
    pub fn new(products: CachedDevice) -> Self {
        Self {
            products,
            models: HashMap::new(),
            clock: 0,
        }
    }

    pub fn release(&mut self, model: u64) {
        self.models.remove(&model);
    }

    pub fn execute(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        self.with_session(model, graph, inputs, cache_keys, |session, budget| {
            session.execute(graph, inputs, cache_keys, outputs, budget)
        })
    }

    /// Runs a graph for one row. A buffer replaces the data of its input. The
    /// outputs stay on the device.
    pub fn run(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        buffers: &[Option<Arc<GraphBuffer>>],
        cache_keys: &[Option<[u8; 16]>],
    ) -> Result<Vec<Arc<GraphBuffer>>, TensorError> {
        self.with_session(model, graph, inputs, cache_keys, |session, budget| {
            session.execute_resident(graph, inputs, buffers, cache_keys, budget)
        })
    }

    pub fn upload(&mut self, data: BufferView<'_>) -> Result<Arc<GraphBuffer>, TensorError> {
        let device: &mut Device = self.products.device_mut();
        tensor_engine_runtime::Device::upload(device, data).map(Arc::new)
    }

    pub fn has(&mut self, buffer: &GraphBuffer) -> bool {
        buffer.is_on(self.products.device_mut())
    }

    fn with_session<R>(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        run: impl FnOnce(&mut DeviceSession<'_, Device>, usize) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        self.clock += 1;
        let (cones, cache) = match self.models.remove(&model) {
            Some(model) => (model.cones, model.cache),
            None => (Cones::new(graph.graph()), DeviceCache::default()),
        };
        let shared: usize = inputs
            .iter()
            .zip(cache_keys)
            .filter(|(_, key)| key.is_some())
            .map(|(input, _)| input.data.byte_len())
            .sum();
        let budget = loop {
            let others: usize = self.models.values().map(|model| model.cache.bytes()).sum();
            let budget = LIMIT.saturating_sub(others);
            if budget >= shared.saturating_add(WORKING_BYTES) {
                break budget;
            }
            let oldest = self.models.iter().min_by_key(|(_, model)| model.last_use);
            let Some((&oldest, _)) = oldest else {
                break budget;
            };
            self.models.remove(&oldest);
        };
        let mut session = DeviceSession::with_cache(self.products.device_mut(), cache);
        session.set_fusion(Expressions::new(&cones));
        let result = run(&mut session, budget);
        let cache = session.into_cache();
        let last_use = self.clock;
        self.models.insert(
            model,
            Model {
                cones,
                cache,
                last_use,
            },
        );
        result
    }
}

impl Gpu {
    /// See `CachedDevice::matmul_on_device`.
    ///
    /// # Safety
    ///
    /// As for `CachedDevice::matmul_on_device`.
    pub unsafe fn matmul_on_device(
        &mut self,
        cache_key: &[u8; 16],
        product: &DeviceProduct<'_>,
        rhs: &TensorBatch<'_>,
        cu_stream: *mut std::ffi::c_void,
    ) -> Result<(), TensorError> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            self.products
                .matmul_on_device(cache_key, product, rhs, cu_stream as _)
        }
    }
}

impl MatmulAccelerator for Gpu {
    fn forget(&mut self, identity: &[u8; 16]) {
        self.products.forget(identity);
    }

    fn matmul(
        &mut self,
        cache_key: &[u8; 16],
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<bool, TensorError> {
        self.products.matmul(cache_key, lhs, rhs, output)
    }
}
