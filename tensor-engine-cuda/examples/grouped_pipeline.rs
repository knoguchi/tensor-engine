//! Compare a host round trip with a resident grouped GEMM → reduce_sum pipeline.

#[cfg(target_os = "linux")]
#[path = "common/grouped.rs"]
mod fixture;

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("This benchmark requires Linux and CUDA.");
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::time::Instant;
    use tensor_engine_core::{BufferView, DType, TensorDescriptor};
    use tensor_engine_cuda::Device;
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{Device as Runtime, DeviceOp, Operand};

    let mut device = Device::new()?;
    let graph: Graph = "(graph (per_row x Float32) (output (reduce_sum x 0)))".parse()?;
    let id = graph.outputs()[0];
    let (_, _, n, selections) = fixture::SHAPE;
    let blocks = fixture::blocks();
    let weights = fixture::weights(&blocks);
    let bank = device.upload_grouped_q81(&weights)?;
    println!("rows,iteration,mode,elapsed_ns");
    for rows in fixture::ROWS {
        let (x, ids) = fixture::inputs(rows);
        let input = TensorDescriptor::new(DType::Float32, [selections, n]);
        let resolved = graph.resolve(std::slice::from_ref(&input))?;
        let op = DeviceOp {
            id,
            node: graph.node(id),
            operands: &[Operand {
                descriptor: &input,
                offset: 0,
                is_constant: false,
            }],
            output: resolved.descriptor(id).unwrap(),
            rows,
        };
        let mut reference = None;
        for iteration in 0..=5 {
            for i in 0..2 {
                let resident = (iteration + i) % 2 == 1;
                let mode = if resident { "device" } else { "host" };
                let start = Instant::now();
                let products = if resident {
                    device.grouped_matmul_q81_device(&x, &bank, &ids)?
                } else {
                    let host = device.grouped_matmul_q81(&x, &bank, &ids)?;
                    Runtime::upload(&mut device, BufferView::from_slice(&host))?
                };
                let sum = device.enqueue(&op, &[&products])?;
                let output = device.graph_stream().clone_dtoh(sum.values()).unwrap();
                device.finish()?;
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(output.len(), rows * n);
                if let Some(expected) = &reference {
                    assert!(&output == expected, "mismatch at {rows} rows");
                } else {
                    reference = Some(output);
                }
                if iteration > 0 {
                    println!("{rows},{iteration},{mode},{elapsed}");
                }
            }
        }
    }
    Ok(())
}
