//! Compare serial tiles with a concurrent CPU consumer under device pressure.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_runtime::DeviceSession;
    let mut gpu = tensor_engine_cuda::Device::new()?;
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (shared w Float32) (per_row z Float32)
    (let* ((a (matmul x w)) (b (mul a a)) (c (add b b)) (d (add c c)))
    (output (add a z) (add d z))))"
            .parse()?;
    let (rows, n) = (16385, 512);
    let types = [vec![n], vec![n, n], vec![n]].map(|s| TensorDescriptor::new(DType::Float32, s));
    let g = graph.resolve(&types)?;
    let data = [rows * n, n * n, rows * n].map(|size| {
        (0..size)
            .map(|i| ((i * 13 % 31) as f32 - 15.) / 128.)
            .collect::<Vec<_>>()
    });
    let inputs = std::array::from_fn::<_, 3, _>(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows,
        is_constant: i == 1,
        data: BufferView::from_slice(&data[i]),
    });
    let mut values = [vec![0f32; rows * n], vec![0f32; rows * n]];
    let mut reference = values.clone();
    let keys = [None, Some([1; 16]), None];
    println!(
        "budget,mode,trial,ns,tiles,consumer_tiles,tile_rows,h2d,d2h,evictions,spill,reload,peak,concurrent_ns"
    );
    for mib in [2, 4, 8, 16, 32, 64, 128] {
        let budget = mib << 20;
        for trial in 0..13 {
            for overlap in [trial % 2 != 0, trial % 2 == 0] {
                let mut session = DeviceSession::new(&mut gpu);
                session.set_branch_overlap(true);
                session.set_host_inputs([2]);
                session.set_tile_overlap(overlap);
                let results = if overlap { &mut values } else { &mut reference };
                for output in results.iter_mut() {
                    output.fill(f32::NAN);
                }
                let mut outputs = results
                    .iter_mut()
                    .map(|v| TensorBatchOutput {
                        descriptor: types[0].clone(),
                        rows,
                        data: MutableBufferView::from_slice(v),
                    })
                    .collect::<Vec<_>>();
                let start = Instant::now();
                let s = session.execute_streaming(&g, &inputs, &keys, &mut outputs, budget)?;
                let ns = start.elapsed().as_nanos();
                assert!(s.peak_bytes <= budget);
                if trial >= 2 {
                    println!(
                        "{budget},{},{},{ns},{},{},{},{},{},{},{},{},{},{}",
                        if overlap { "overlap" } else { "serial" },
                        trial - 2,
                        s.tiles,
                        s.consumer_tiles,
                        s.tile_rows,
                        s.uploaded_bytes,
                        s.downloaded_bytes,
                        s.evictions,
                        s.spill_bytes,
                        s.reload_bytes,
                        s.peak_bytes,
                        s.concurrent_time.as_nanos()
                    );
                }
            }
            assert_eq!(values, reference);
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
