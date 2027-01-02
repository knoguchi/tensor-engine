//! Whole graphs on the device that `te_gpu_set_device` selects.
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) use crate::accelerator::GraphBuffer;
use crate::accelerator::{
    CachedDevice, Cones, DEFAULT_CACHE_BYTES, Device, DeviceProduct, Expressions,
};
use tensor_engine_core::memory::{Space, hold};
use tensor_engine_core::{
    BufferView, ErrorCode, MatmulAccelerator, TensorBatch, TensorBatchOutput, TensorError,
};
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_runtime::{
    Device as _, DeviceSession, EvictionPolicy, ModelCache, rows_per_batch,
};

pub(crate) fn read(buffer: &GraphBuffer, data: &mut [u8]) -> Result<(), TensorError> {
    buffer.read(data)
}

/// Device bytes for graphs: the shared inputs of all models, and everything
/// that the running graph needs.
const LIMIT: usize = DEFAULT_CACHE_BYTES;

/// Of `LIMIT`, what a graph should have for its values. Shared inputs of other
/// models leave the device to make room for it.
const WORKING_BYTES: usize = LIMIT / 4;

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
struct ObservedGraph {
    identity: u64,
    types: Vec<(tensor_engine_core::TensorDescriptor, bool)>,
    signature: Arc<str>,
    calls: u64,
}

pub(crate) struct Gpu {
    /// Runs products of graphs without shared inputs, and `te_matmul`.
    products: CachedDevice,
    // Direct execution on TE-owned CUDA streams can recycle graph buffers
    // without capturing commands or borrowing a caller's stream.
    pool_direct: bool,
    weights: ModelCache<GraphBuffer>,
    limit: usize,
    cones: HashMap<u64, (u64, Cones)>,
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    observed: HashMap<u64, ObservedGraph>,
}

impl Gpu {
    pub fn open(ordinal: usize) -> Result<Self, TensorError> {
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        let gpu = {
            let limit = LIMIT - crate::queued::TOTAL_BYTES;
            let mut legacy = Self::new(CachedDevice::with_limit(ordinal, limit)?);
            legacy.limit = limit;
            legacy.weights.set_budget(limit);
            legacy
        };
        #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
        let gpu = Self::new(CachedDevice::with_ordinal(ordinal)?);
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        let gpu = {
            let mut gpu = gpu;
            if std::env::var_os("TE_CUDA_REGION_REPLAY").as_deref() == Some("1".as_ref()) {
                gpu.products.device_mut().enable_region_replay();
            } else {
                gpu.pool_direct = true;
            }
            gpu
        };
        Ok(gpu)
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    pub fn queue_worker(ordinal: usize, limit: usize) -> Result<Self, TensorError> {
        // SAFETY: the queue leases this stream exclusively for synchronous
        // graph calls. Shared weights are published after upload completion
        // and pinned through every reader's completion or cancellation drain.
        // Tiled transfers and graph replay fence their own cross-stream work.
        let mut worker = Self::new(unsafe { CachedDevice::with_ordered_worker(ordinal, limit)? });
        worker.limit = limit;
        worker.weights.set_budget(limit);
        if std::env::var_os("TE_CUDA_REGION_REPLAY").as_deref() == Some("1".as_ref()) {
            worker.products.device_mut().enable_region_replay();
        } else {
            worker.pool_direct = true;
        }
        Ok(worker)
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    pub fn drain(&mut self) -> Result<(), TensorError> {
        self.products.device_mut().finish()
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    pub fn bind_weight(&mut self, weight: &Arc<GraphBuffer>) -> Option<Arc<GraphBuffer>> {
        // SAFETY: shared weights finish upload before publication. The queue
        // retains a pin outside its lease until the graph or drain completes.
        unsafe { self.products.device_mut().bind_shared_weight(weight) }
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_queued(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        context: tensor_engine_runtime::QueryContext,
        reserved: Vec<Option<Arc<GraphBuffer>>>,
        costs: Option<Arc<tensor_engine_runtime::CostModel>>,
        loader: &mut tensor_engine_runtime::ReservedInputLoader<'_, Device>,
    ) -> Result<tensor_engine_runtime::DeviceResources, TensorError> {
        let observed = costs
            .as_ref()
            .filter(|costs| costs.has_strategies())
            .map(|_| {
                let identity = graph.graph().identity();
                let signature = || ObservedGraph {
                    identity,
                    types: inputs
                        .iter()
                        .map(|b| (b.descriptor.clone(), b.is_constant))
                        .collect(),
                    signature: tensor_engine_runtime::execution_key(graph, inputs).into(),
                    calls: 0,
                };
                let entry = self.observed.entry(model).or_insert_with(signature);
                if entry.identity != identity
                    || entry.types.len() != inputs.len()
                    || !entry.types.iter().zip(inputs).all(|((ty, constant), b)| {
                        ty == &b.descriptor && *constant == b.is_constant
                    })
                {
                    *entry = signature();
                }
                entry.calls = entry.calls.saturating_add(1);
                let resident = (0..inputs.len())
                    .map(|i| {
                        if reserved.get(i).is_some_and(Option::is_some) {
                            '1'
                        } else {
                            '0'
                        }
                    })
                    .collect::<String>();
                (entry.signature.clone(), entry.calls, resident)
            });
        let replay_by_default = !self.pool_direct;
        self.with_session(model, graph, inputs, keys, Vec::new(), |session, budget| {
            context.attach(session);
            let policy = observed.as_ref().and_then(|(signature, calls, resident)| {
                costs.as_ref()?.execution_policy(
                    signature,
                    outputs.first()?.rows,
                    budget,
                    resident,
                    *calls,
                )
            });
            session.set_cost_model(costs);
            if let Some(policy) = policy {
                session.set_execution_policy(policy);
            } else {
                session.allow_execution_replay(replay_by_default);
            }
            // SAFETY: every supplied alias mirrors a validated immutable host
            // input and is bound to this worker in its CUDA context.
            unsafe {
                session.execute_with_shared_loader(
                    graph,
                    inputs,
                    keys,
                    outputs,
                    budget,
                    reserved,
                    Some(loader),
                )?;
            }
            Ok(session.resources())
        })
    }

    pub fn new(products: CachedDevice) -> Self {
        Self {
            products,
            pool_direct: false,
            weights: ModelCache::new(LIMIT, EvictionPolicy::Lru),
            limit: LIMIT,
            cones: HashMap::new(),
            #[cfg(all(feature = "cuda", not(feature = "rocm")))]
            observed: HashMap::new(),
        }
    }

    /// Device bytes that stay between calls.
    pub fn constant_bytes(&self) -> usize {
        self.products.cached_bytes() + self.weights.bytes()
    }

    pub fn release(&mut self, model: u64) {
        self.weights.release(model);
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        self.observed.remove(&model);
        let Some((identity, _)) = self.cones.remove(&model) else {
            return;
        };
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        if std::env::var_os("TE_CUDA_REGION_TRACE").as_deref() == Some("1".as_ref()) {
            let stats = self.products.device_mut().region_stats();
            let bindings = self.products.device_mut().binding_stats();
            eprintln!(
                "cuda_regions,model={model},captures={},replays={},invalidations={},reused={},updated={},reduction_dispatches={}",
                stats.captures,
                stats.replays,
                stats.invalidations,
                bindings.reused,
                bindings.updated,
                self.products.device_mut().reduction_dispatches()
            );
        }
        self.products.device_mut().forget_regions(identity);
        if self.cones.is_empty()
            && (self.pool_direct || self.products.device_mut().region_replay_enabled())
        {
            self.products.device_mut().set_resident_pool_limit(Some(0));
        }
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
        if self.pool_direct {
            // Graph weights already occupy this pool. The standalone
            // matrix cache allocates separately and shares the same limit.
            let limit = self.limit.saturating_sub(self.products.cached_bytes());
            self.products
                .device_mut()
                .set_resident_pool_limit(Some(limit));
        }
        // One model can alternate the step graph and a specialized loop.
        let identity = graph.graph().identity();
        let (key, cones) = self
            .cones
            .entry(model)
            .or_insert_with(|| (identity, Cones::new(graph.graph())));
        if *key != identity {
            self.products.device_mut().forget_regions(*key);
            *cones = Cones::new(graph.graph());
            *key = identity;
        }
        let working_set = inputs
            .iter()
            .zip(cache_keys)
            .filter(|(_, key)| key.is_some())
            .fold(self.limit / 4, |n, (input, _)| {
                n.saturating_add(input.data.byte_len())
            });
        self.products
            .device_mut()
            .with_graph_outputs(destinations, |device| {
                self.weights
                    .with_session(device, model, working_set, |session, budget| {
                        session.set_fusion(Expressions::new(cones));
                        run(session, budget)
                    })
            })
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
                    let borrowed = if address.is_multiple_of(batch.descriptor.align() as u64) {
                        device.borrow_graph_buffer(address, count * row)
                    } else {
                        None
                    };
                    match borrowed {
                        Some(buffer) => buffer,
                        None => device.copy_from(address, count * row, cu_stream as _)?,
                    }
                };
                buffers.push(Some(Arc::new(buffer)));
            }
            let mut destinations = Vec::new();
            for ((&id, &(address, bytes)), desc) in graph
                .graph()
                .outputs()
                .iter()
                .zip(outputs)
                .zip(graph.output_descriptors())
            {
                if !address.is_multiple_of(desc.align() as u64) {
                    continue;
                }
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

impl Gpu {
    pub fn with_backend<R>(
        &mut self,
        graph: &ResolvedGraph<'_>,
        _rows: usize,
        run: impl FnOnce(&mut DeviceSession<'_, Device>, usize) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        let available = self.limit.saturating_sub(self.constant_bytes());
        let cones = Cones::new(graph.graph());
        let mut session = DeviceSession::new(self.products.device_mut());
        session.set_fusion(Expressions::new(&cones));
        run(&mut session, available)
    }
}

#[cfg(all(test, feature = "cuda", not(feature = "rocm")))]
#[test]
#[ignore = "requires CUDA with TE_CUDA_REGION_REPLAY unset"]
fn direct_graphs_reuse_idle_storage_and_preserve_live_outputs() {
    use tensor_engine_core::{DType, MutableBufferView, TensorDescriptor};
    let mut gpu = Gpu::open(0).unwrap();
    assert!(!gpu.products.device_mut().region_replay_enabled());
    let g: tensor_engine_ir::Graph = "(graph (per_row x Float32) (output (mul (add x x) x)))"
        .parse()
        .unwrap();
    let ty = TensorDescriptor::new(DType::Float32, [32]);
    let graph = g.resolve(std::slice::from_ref(&ty)).unwrap();
    let mut snapshot = None;
    let mut cold = 0;
    for i in 1..=6 {
        let data = [i as f32; 32];
        let x = TensorBatch {
            descriptor: ty.clone(),
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(&data),
        };
        let y = gpu
            .run(if i == 1 { 1 } else { 2 }, &graph, &[x], &[None], &[None])
            .unwrap();
        let device = gpu.products.device_mut();
        let mut host = [0f32; 32];
        device
            .download_output(&y[0], &mut MutableBufferView::from_slice(&mut host))
            .unwrap();
        assert_eq!(host, [2. * (i * i) as f32; 32]);
        let stats = device.resident_pool_stats().unwrap();
        match i {
            1 => snapshot = Some(y[0].clone()),
            2 => cold = stats.allocations,
            _ => assert_eq!(stats.allocations, cold),
        }
    }
    gpu.release(1);
    assert!(
        gpu.products
            .device_mut()
            .resident_pool_stats()
            .unwrap()
            .free_bytes
            > 0
    );
    gpu.release(2);
    let device = gpu.products.device_mut();
    assert_eq!(device.resident_pool_stats().unwrap().reserved_bytes, 128);
    let mut host = [0f32; 32];
    device
        .download_output(
            &snapshot.unwrap(),
            &mut MutableBufferView::from_slice(&mut host),
        )
        .unwrap();
    assert_eq!(host, [2.; 32]);
    assert_eq!(device.resident_pool_stats().unwrap().reserved_bytes, 0);
}
