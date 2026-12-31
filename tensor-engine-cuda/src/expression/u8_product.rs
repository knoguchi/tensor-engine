//! Dense Float32 products that read the left operand as bytes.
use super::*;
use tensor_engine_core::DType;
pub(super) fn launch(
    device: &mut Device,
    op: &DeviceOp<'_>,
    inputs: &[&GraphBuffer],
) -> Result<GraphBuffer, TensorError> {
    let invalid = || {
        error(
            ErrorCode::InvalidBuffer,
            "invalid CUDA UInt8 product operands",
        )
    };
    let ([x, w], [a, b]) = (inputs, op.operands) else {
        return Err(invalid());
    };
    let [k, n] = *b.descriptor.shape.as_slice() else {
        return Err(invalid());
    };
    if a.descriptor.plain() != Some(DType::UInt8)
        || b.descriptor.plain() != Some(DType::Float32)
        || op.output.plain() != Some(DType::Float32)
        || op.rows == 0
        || !(1..=i32::MAX as usize).contains(&k)
        || !(1..=i32::MAX as usize).contains(&n)
    {
        return Err(invalid());
    }
    let elements = op.output.byte_size(op.rows)? / 4;
    let m = elements / n;
    if !elements.is_multiple_of(n) || !(1..=65535 * 64).contains(&m) || !m.is_multiple_of(op.rows) {
        return Err(invalid());
    }
    let period = if a.is_constant { m / op.rows } else { m };
    if period == 0
        || !b.is_constant
        || a.offset != 0
        || b.offset != 0
        || x.byte_len() < period * k
        || w.byte_len() < k * n * 4
    {
        return Err(invalid());
    }
    let mut out = device.graph_output(op)?;
    let (m, k, n, period) = (m as u32, k as u32, n as u32, period as u32);
    let (kernel, grid_dim, block_dim) = if m <= 8 {
        (
            &device.expression.gemv_u8,
            (n.div_ceil(32), m, 1),
            (32, 8, 1),
        )
    } else {
        (
            &device.expression.gemm_u8,
            (n.div_ceil(64), m.div_ceil(64), 1),
            (16, 16, 1),
        )
    };
    let mut call = device.kernel_stream().launch_builder(kernel);
    call.arg(x.values())
        .arg(w.values())
        .arg(out.values_mut())
        .arg(&m)
        .arg(&k)
        .arg(&n)
        .arg(&period);
    // SAFETY: selection bounds dimensions, the byte checks cover the dense
    // operands, and the kernels mask tail tiles and write exactly m*n floats.
    unsafe {
        call.launch(LaunchConfig {
            grid_dim,
            block_dim,
            shared_mem_bytes: 0,
        })
    }
    .map_err(|e| driver_error("launch UInt8 product", &e))?;
    Ok(out)
}
