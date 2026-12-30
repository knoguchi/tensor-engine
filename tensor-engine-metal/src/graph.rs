use super::{Device, SharedBuffer, error, product::Product};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLResource};
use tensor_engine_core::{BufferView, ErrorCode, TensorError};
use tensor_engine_runtime::{DeviceOp, dense::Kernel};

/// A Metal allocation owned by the runtime for one graph value.
pub struct GraphBuffer(SharedBuffer);

impl tensor_engine_runtime::Device for Device {
    type Buffer = GraphBuffer;

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        (Kernel::select(op).is_some() || Product::select(op).is_some()).then_some(0)
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
        self.buffer_with(data.as_slice::<f32>()?).map(GraphBuffer)
    }

    fn download(&mut self, buffer: &GraphBuffer, data: &mut [u8]) -> Result<(), TensorError> {
        if buffer.0.length() != data.len() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal graph download",
            ));
        }
        // SAFETY: uploads and dispatches finish before returning a buffer.
        // Its shared, initialized storage is readable for this exact length.
        let bytes = unsafe {
            std::slice::from_raw_parts(buffer.0.contents().as_ptr().cast::<u8>(), data.len())
        };
        data.copy_from_slice(bytes);
        Ok(())
    }

    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        if inputs.iter().any(|b| b.0.device() != self.device) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "buffer belongs to another Metal device",
            ));
        }
        let product = Product::select(op);
        let kernel = if product.is_some() {
            check_lengths(op, inputs)?;
            None
        } else {
            Some(Kernel::bind(op, inputs.iter().map(|b| b.0.length()))?)
        };
        if let Some(Kernel::Scalar(value)) = kernel {
            return self.buffer_with(&[value]).map(GraphBuffer);
        }
        let bytes = op.output.byte_size(op.rows)?;
        let out = self.empty_buffer(bytes)?;
        let command = self
            .queue
            .commandBuffer()
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no command buffer"))?;
        if let Some(product) = &product {
            self.product(&command, product, [&inputs[0].0, &inputs[1].0, &out])?;
        }
        if let Some(Kernel::Elementwise {
            op,
            width,
            lhs,
            rhs,
        }) = kernel
        {
            let encoder = command
                .computeCommandEncoder()
                .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no command encoder"))?;
            let params = [
                op as u32, width, lhs.width, lhs.stride, rhs.width, rhs.stride,
            ];
            let b = inputs.get(1).copied().unwrap_or(inputs[0]);
            self.step(
                &encoder,
                &self.elementwise,
                &[&inputs[0].0, &b.0, &out],
                &params,
                [bytes / 4, 1, 1],
            );
            encoder.endEncoding();
        }
        Self::complete(&command)?;
        Ok(GraphBuffer(out))
    }
}

/// Every operand must be inside of its buffer.
fn check_lengths(op: &DeviceOp<'_>, inputs: &[&GraphBuffer]) -> Result<(), TensorError> {
    if inputs.len() != op.operands.len() {
        return Err(error(
            ErrorCode::InputMismatch,
            "wrong device operand count",
        ));
    }
    for (buffer, operand) in inputs.iter().zip(op.operands) {
        let rows = if operand.is_constant { 1 } else { op.rows };
        if buffer.0.length() < operand.offset + operand.descriptor.byte_size(rows)? {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "device operand is too short",
            ));
        }
    }
    Ok(())
}
