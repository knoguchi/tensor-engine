use tensor_engine_core::{BufferView, TensorError};
use tensor_engine_cuda::Device as Cuda;
use tensor_engine_runtime::{Device, DeviceOp};

#[derive(Clone, Copy, Default)]
pub struct Counts {
    pub uploads: usize,
    pub downloads: usize,
    pub h2d: usize,
    pub d2h: usize,
    pub kernels: usize,
}

pub struct Meter {
    pub gpu: Cuda,
    pub counts: Counts,
}

impl Device for Meter {
    type Buffer = <Cuda as Device>::Buffer;

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        self.gpu.workspace(op)
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        self.counts.uploads += 1;
        self.counts.h2d += data.byte_len();
        Device::upload(&mut self.gpu, data)
    }

    fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError> {
        self.counts.downloads += 1;
        self.counts.d2h += data.len();
        self.gpu.download(buffer, data)
    }

    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        self.counts.kernels += 1;
        self.gpu.compute(op, inputs)
    }
}
