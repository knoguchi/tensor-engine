//! Compare selected Q8_0 graph products with the grouped Q8_1 API.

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
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_cuda::Device;
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::DeviceSession;

    let mut device = Device::new()?;
    let graph: Graph = "(graph (per_row x Float32) (shared w Q8_0) (per_row ids UInt32)
        (output (matmul x (gather w ids 0))))"
        .parse()?;
    let (groups, k, n, selections) = fixture::SHAPE;
    let blocks = fixture::blocks();
    let weights = fixture::weights(&blocks);
    let bank = device.upload_grouped_q81(&weights)?;
    println!("rows,selections,groups,k,n,iteration,mode,elapsed_ns");
    for rows in fixture::ROWS {
        let (x, ids) = fixture::inputs(rows);
        let inputs = [
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [rows, 1, 1, k]),
                data: BufferView::from_slice(&x),
                rows: 1,
                is_constant: false,
            },
            weights.clone(),
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::UInt32, [rows, selections]),
                data: BufferView::from_slice(&ids),
                rows: 1,
                is_constant: false,
            },
        ];
        let types = inputs.each_ref().map(|v| v.descriptor.clone());
        let resolved = graph.resolve(&types)?;
        let mut reference = Vec::new();
        let modes = ["selected", "grouped", "resident"];
        for iteration in 0..=5 {
            for j in 0..3 {
                let mode = modes[(iteration + j) % 3];
                let start = Instant::now();
                let result = match mode {
                    "selected" => {
                        let mut out = vec![0f32; rows * selections * n];
                        let output = TensorBatchOutput {
                            descriptor: TensorDescriptor::new(
                                DType::Float32,
                                [rows, selections, 1, n],
                            ),
                            data: MutableBufferView::from_slice(&mut out),
                            rows: 1,
                        };
                        let mut session = DeviceSession::new(&mut device);
                        session.set_profiling(iteration == 0);
                        session.execute(&resolved, &inputs, &[], &mut [output], usize::MAX)?;
                        if iteration == 0 {
                            assert_eq!(session.profile().len(), 1);
                            assert!(
                                session.profile()[0].on_device,
                                "expected selected CUDA product"
                            );
                        }
                        out
                    }
                    "grouped" => {
                        let temp = device.upload_grouped_q81(&weights)?;
                        device.grouped_matmul_q81(&x, &temp, &ids)?
                    }
                    _ => device.grouped_matmul_q81(&x, &bank, &ids)?,
                };
                let elapsed = start.elapsed().as_nanos();
                if reference.is_empty() {
                    reference = result;
                } else {
                    assert_eq!(result.len(), reference.len());
                    assert_eq!(
                        result.iter().zip(&reference).position(|(x, y)| x != y),
                        None,
                        "first mismatch in {mode} at {rows} rows"
                    );
                }
                if iteration > 0 {
                    println!("{rows},{selections},{groups},{k},{n},{iteration},{mode},{elapsed}");
                }
            }
        }
    }
    Ok(())
}
