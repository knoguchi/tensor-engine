//! Whole graphs on the device that `te_gpu_set_device` selects.
use std::collections::HashMap;

use tensor_engine_core::{MatmulAccelerator, TensorBatch, TensorBatchOutput, TensorError};
use tensor_engine_cuda::{CachedDevice, Cones, DEFAULT_CACHE_BYTES, Expressions, GraphBuffer};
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
        let device = self.products.device_mut();
        let mut session = DeviceSession::with_cache(device, cache);
        session.set_fusion(Expressions::new(&cones));
        let result = session.execute(graph, inputs, cache_keys, outputs, budget);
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
