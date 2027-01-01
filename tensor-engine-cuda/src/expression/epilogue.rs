//! Launch a projection selected by the shared graph planner.
use super::*;
pub(super) fn launch(
    activation: u32,
    device: &mut Device,
    op: &DeviceOp<'_>,
    inputs: &[&GraphBuffer],
) -> Result<GraphBuffer, TensorError> {
    let mut out = device.graph_output(op)?;
    let k = op.operands[1].descriptor.shape[0] as u32;
    let n = op.operands[1].descriptor.shape[1] as u32;
    let m = (op.output.byte_size(op.rows)? / 4 / n as usize) as u32;
    let period = if op.operands[0].is_constant {
        m / op.rows as u32
    } else {
        m
    };
    if period == 0
        || inputs[0].values().len() < period as usize * k as usize
        || inputs[1].values().len() < k as usize * n as usize
        || inputs[2].values().len() < n as usize
    {
        return Err(error(
            ErrorCode::InvalidBuffer,
            "short CUDA projection input",
        ));
    }
    let (kernel, grid, block) = if m <= 8 {
        (
            &device.expression.gemv_bias,
            (n.div_ceil(32), m, 1),
            (32, 8, 1),
        )
    } else {
        (
            &device.expression.gemm_bias,
            (n.div_ceil(64), m.div_ceil(64), 1),
            (16, 16, 1),
        )
    };
    let mut call = device.kernel_stream().launch_builder(kernel);
    call.arg(inputs[0].values())
        .arg(inputs[1].values())
        .arg(inputs[2].values())
        .arg(out.values_mut())
        .arg(&m)
        .arg(&k)
        .arg(&n)
        .arg(&period)
        .arg(&activation);
    // SAFETY: selection checks dense F32 shapes, the plan checks input
    // ownership, and both kernels bound tail accesses and write M*N values.
    unsafe {
        call.launch(LaunchConfig {
            grid_dim: grid,
            block_dim: block,
            shared_mem_bytes: 0,
        })
    }
    .map_err(|e| driver_error("launch fused projection", &e))?;
    Ok(out)
}
