use super::{BLOCK, Device, driver_error, error};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use tensor_engine_core::{BufferView, ErrorCode, TensorError};
use tensor_engine_runtime::{DeviceOp, dense::Kernel};

/// Storage for one graph input or intermediate, bound to its CUDA stream.
pub struct GraphBuffer(CudaSlice<f32>);

fn select(op: &DeviceOp<'_>) -> Option<Kernel> {
    let kernel = Kernel::select(op)?;
    // matmul_f32 uses a two-dimensional grid. CUDA grid Y is limited to 65535.
    if matches!(kernel, Kernel::MatMul { rows, .. } if rows.div_ceil(BLOCK) > 65535) {
        return None;
    }
    Some(kernel)
}

impl Device {
    fn finish_graph_step(&self) -> Result<(), TensorError> {
        self.stream
            .synchronize()
            .map_err(|e| driver_error("complete graph step", &e))
    }
}

impl tensor_engine_runtime::Device for Device {
    type Buffer = GraphBuffer;

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        select(op).map(|_| 0)
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
        let buffer = self.upload_values(data.as_slice::<f32>()?)?;
        self.finish_graph_step()?;
        Ok(GraphBuffer(buffer))
    }

    fn download(&mut self, buffer: &GraphBuffer, data: &mut [u8]) -> Result<(), TensorError> {
        if !Arc::ptr_eq(buffer.0.stream(), &self.stream) || buffer.0.len() * 4 != data.len() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid CUDA graph download",
            ));
        }
        // SAFETY: all bytes of the f32 allocation are initialized and the
        // borrowed byte view covers exactly the same allocation.
        let bytes = unsafe { buffer.0.transmute::<u8>(data.len()) }
            .ok_or_else(|| error(ErrorCode::InvalidBuffer, "invalid CUDA buffer length"))?;
        self.stream
            .memcpy_dtoh(&bytes, data)
            .map_err(|e| driver_error("download graph value", &e))?;
        self.finish_graph_step()
    }

    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        if inputs
            .iter()
            .any(|b| !Arc::ptr_eq(b.0.stream(), &self.stream))
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "graph buffer belongs to a different stream",
            ));
        }
        let kernel = Kernel::bind(op, inputs.iter().map(|b| b.0.len() * 4))?;
        if let Kernel::Scalar(value) = kernel {
            return tensor_engine_runtime::Device::upload(self, BufferView::from_slice(&[value]));
        }
        let count = (op.output.byte_size(op.rows)? / 4) as u32;
        let mut out = self
            .stream
            .alloc_zeros::<f32>(count as usize)
            .map_err(|e| driver_error("allocate graph output", &e))?;
        match kernel {
            Kernel::MatMul {
                rows,
                n,
                m,
                lhs_period,
            } => {
                let cfg = LaunchConfig {
                    grid_dim: (m.div_ceil(BLOCK), rows.div_ceil(BLOCK), 1),
                    block_dim: (BLOCK, BLOCK, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self.stream.launch_builder(&self.kernel_f32);
                launch
                    .arg(&inputs[0].0)
                    .arg(&inputs[1].0)
                    .arg(&mut out)
                    .arg(&rows)
                    .arg(&n)
                    .arg(&m)
                    .arg(&lhs_period);
                // SAFETY: bind checked the matrix shapes and allocation sizes.
                // The arguments match matmul_f32 and the result is disjoint.
                unsafe { launch.launch(cfg) }
            }
            Kernel::Elementwise {
                op,
                width,
                lhs,
                rhs,
            } => {
                let code = op as u32;
                let cfg = LaunchConfig {
                    grid_dim: (count.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let b = inputs.get(1).copied().unwrap_or(inputs[0]);
                let mut launch = self.stream.launch_builder(&self.elementwise);
                launch
                    .arg(&inputs[0].0)
                    .arg(&b.0)
                    .arg(&mut out)
                    .arg(&count)
                    .arg(&code)
                    .arg(&width)
                    .arg(&lhs.width)
                    .arg(&lhs.stride)
                    .arg(&rhs.width)
                    .arg(&rhs.stride);
                // SAFETY: bind checked the sizes and nonzero widths. Each
                // in-range thread writes one element of a fresh allocation.
                unsafe { launch.launch(cfg) }
            }
            Kernel::Scalar(_) => unreachable!(),
        }
        .map_err(|e| driver_error("launch graph operation", &e))?;
        self.finish_graph_step()?;
        Ok(GraphBuffer(out))
    }
}
