//! Metal implementation of the host-buffer and opaque-tensor C API.
use std::sync::Arc;
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MatmulAccelerator, TensorBatch, TensorBatchOutput, TensorError,
};
use tensor_engine_ir::ResolvedGraph;
pub(crate) use tensor_engine_metal::GraphBuffer;
use tensor_engine_metal::{Device, DeviceMatrix};
use tensor_engine_runtime::{EvictionPolicy, ModelCache};

const LIMIT: usize = 4 << 30;

pub(crate) struct Gpu {
    device: Device,
    weights: ModelCache<GraphBuffer>,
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
        Ok(Self {
            device: Device::new()?,
            weights: ModelCache::new(LIMIT, EvictionPolicy::Lru),
            matrix: None,
        })
    }
    pub fn constant_bytes(&self) -> usize {
        self.weights.bytes() + self.matrix.as_ref().map_or(0, |entry| entry.2)
    }
    pub fn release(&mut self, model: u64) {
        self.weights.release(model);
    }
    pub fn execute(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        self.weights.with_session(
            &mut self.device,
            model,
            working_set(inputs, keys),
            |s, budget| s.execute(graph, inputs, keys, outputs, budget),
        )
    }
    pub fn run(
        &mut self,
        model: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        buffers: &[Option<Arc<GraphBuffer>>],
        keys: &[Option<[u8; 16]>],
    ) -> Result<Vec<Arc<GraphBuffer>>, TensorError> {
        self.weights.with_session(
            &mut self.device,
            model,
            working_set(inputs, keys),
            |s, budget| s.execute_resident(graph, inputs, buffers, keys, budget),
        )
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
