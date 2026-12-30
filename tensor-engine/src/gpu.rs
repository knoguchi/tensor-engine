//! Whole graphs on the device that `te_gpu_set_device` selects.
use std::collections::HashMap;
use std::sync::Arc;

use tensor_engine_core::memory::{Space, hold};
use tensor_engine_core::{
    BufferView, ErrorCode, MatmulAccelerator, TensorBatch, TensorBatchOutput, TensorError,
};
use tensor_engine_cuda::{
    CachedDevice, Cones, DEFAULT_CACHE_BYTES, Device, DeviceProduct, Expressions, GraphBuffer,
};
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_runtime::{DeviceCache, DeviceSession, rows_per_batch};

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

    /// Device bytes that stay between calls.
    pub fn constant_bytes(&self) -> usize {
        let models: usize = self.models.values().map(|model| model.cache.bytes()).sum();
        self.products.cached_bytes() + models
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
        self.with_session(
            model,
            graph,
            inputs,
            cache_keys,
            Vec::new(),
            |session, budget| session.execute(graph, inputs, cache_keys, outputs, budget),
        )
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
        self.with_session(
            model,
            graph,
            inputs,
            cache_keys,
            Vec::new(),
            |session, budget| session.execute_resident(graph, inputs, buffers, cache_keys, budget),
        )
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
        destinations: Vec<(tensor_engine_ir::ValueId, GraphBuffer)>,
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
        let (result, cache) =
            self.products
                .device_mut()
                .with_graph_outputs(destinations, |device| {
                    let mut session = DeviceSession::with_cache(device, cache);
                    session.set_fusion(Expressions::new(&cones));
                    let result = run(&mut session, budget);
                    (result, session.into_cache())
                });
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
    /// Runs a graph between buffers in device memory. `inputs` are bound to the
    /// graph inputs, with an address instead of the data for those on the device.
    /// Large batches are computed in parts, which fit in `WORKING_BYTES`.
    /// `outputs` are addresses with their sizes.
    ///
    /// # Safety
    ///
    /// `cu_stream` is a stream of the primary context of the device. The addresses
    /// belong to it, have the sizes that the types tell, and stay valid until the
    /// work queued on `cu_stream` when this returns is done.
    pub unsafe fn execute_on_device(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[(TensorBatch<'_>, Option<u64>)],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &[(u64, usize)],
        cu_stream: *mut std::ffi::c_void,
    ) -> Result<(), TensorError> {
        let rows = inputs.first().map_or(0, |(batch, _)| batch.rows);
        let mut batches: Vec<_> = inputs.iter().map(|(batch, _)| batch.clone()).collect();
        let part = self.batch_rows(graph, &batches, rows)?;
        // SAFETY: the caller owns the stream through this call. One wait
        // covers all chunks, including writes to caller-owned destinations.
        unsafe { self.products.device_mut().wait_for_caller(cu_stream as _)? };
        for begin in (0..rows).step_by(part) {
            let count = part.min(rows - begin);
            let device: &mut Device = self.products.device_mut();
            let mut buffers = Vec::new();
            let mut held = hold(Space::Device, 0);
            for (batch, (_, address)) in batches.iter_mut().zip(inputs) {
                batch.rows = count;
                let Some(address) = *address else {
                    buffers.push(None);
                    continue;
                };
                let row = batch.descriptor.byte_size(1)?;
                let address = address + (begin * row) as u64;
                held.resize(held.bytes() + count * row);
                // SAFETY: guaranteed by the caller.
                let buffer = unsafe {
                    match device.borrow_graph_buffer(address, count * row) {
                        Some(buffer) => buffer,
                        None => device.copy_from(address, count * row, cu_stream as _)?,
                    }
                };
                buffers.push(Some(Arc::new(buffer)));
            }
            let mut destinations = Vec::new();
            for (&id, &(address, bytes)) in graph.graph().outputs().iter().zip(outputs) {
                let row = bytes / rows;
                // SAFETY: output regions are disjoint. Only shared model
                // inputs can enter the cache. DeviceSession drains all work
                // before returning, including on submission errors.
                if let Some(buffer) = unsafe {
                    device.borrow_graph_buffer(address + (begin * row) as u64, count * row)
                } {
                    destinations.push((id, buffer));
                }
            }
            let results = self.with_session(
                model,
                graph,
                &batches,
                cache_keys,
                destinations,
                |session, budget| {
                    session.execute_batch_resident(
                        graph, &batches, &buffers, cache_keys, count, budget,
                    )
                },
            )?;
            let device: &mut Device = self.products.device_mut();
            for (result, &(address, bytes)) in results.iter().zip(outputs) {
                let row = bytes / rows;
                // DeviceSession has synchronized the graph stream. Views,
                // pass-throughs and duplicate outputs may still need a copy.
                if result.is_at(address + (begin * row) as u64, count * row) {
                    continue;
                }
                // SAFETY: guaranteed by the caller.
                unsafe {
                    device.copy_to(
                        result,
                        address + (begin * row) as u64,
                        count * row,
                        cu_stream as _,
                    )?
                };
            }
        }
        Ok(())
    }

    /// Checks that the device can compute the graph, and returns how many rows
    /// at once. Uses only the types of the inputs.
    pub fn batch_rows(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
    ) -> Result<usize, TensorError> {
        let device: &mut Device = self.products.device_mut();
        rows_per_batch(device, graph, inputs, rows, WORKING_BYTES)?.ok_or_else(|| {
            TensorError::new(
                ErrorCode::InvalidGraph,
                "the device does not support an operation of the graph",
            )
        })
    }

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
