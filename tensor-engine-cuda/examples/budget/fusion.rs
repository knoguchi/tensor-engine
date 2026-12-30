//! Compare the same graph with and without CUDA Expressions. --fusion-trace
//! emits exactly one cold call per case for independent Nsight kernel counts.
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::{Cones, Device, Expressions};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{DeviceCache, DeviceSession, execute};

pub fn run(trace: bool) -> Result<(), TensorError> {
    let mut device = Device::new()?;
    println!("graph,shape,rows,fused,trial,elapsed_ns,peak_bytes,output_bytes,max_error");
    for shape in [vec![3, 17], vec![1024], vec![8, 128]] {
        let width = *shape.last().unwrap();
        let name = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("x");
        for (kind, body) in [
            ("map", "(reciprocal (sqrt (mul z z)))".to_owned()),
            ("sum", format!("(reduce_sum (mul z z) {})", shape.len() - 1)),
        ] {
            let graph:Graph=format!("(graph (per_row x Float32) (shared b Float32) (let* ((z (add x b))) (output {body})))").parse()?;
            let cones = Cones::new(&graph);
            let types = [
                TensorDescriptor::new(DType::Float32, shape.clone()),
                TensorDescriptor::new(DType::Float32, [width]),
            ];
            let resolved = graph.resolve(&types)?;
            let output = resolved.output_descriptors()[0].clone();
            for rows in [1, 8, 64, 512, 4096] {
                let x = (0..rows * shape.iter().product::<usize>())
                    .map(|i| 0.5 + (i % 251) as f32 / 256.)
                    .collect::<Vec<_>>();
                let bias = (0..width)
                    .map(|i| (i % 23) as f32 / 64.)
                    .collect::<Vec<_>>();
                let inputs = [
                    TensorBatch {
                        descriptor: types[0].clone(),
                        rows,
                        is_constant: false,
                        data: BufferView::from_slice(&x),
                    },
                    TensorBatch {
                        descriptor: types[1].clone(),
                        rows,
                        is_constant: true,
                        data: BufferView::from_slice(&bias),
                    },
                ];
                let bytes = output.byte_size(rows)?;
                let mut reference = vec![0f32; bytes / 4];
                let mut actual = reference.clone();
                execute(
                    &resolved,
                    &inputs,
                    &mut [TensorBatchOutput {
                        descriptor: output.clone(),
                        rows,
                        data: MutableBufferView::from_slice(&mut reference),
                    }],
                )?;
                let mut caches = [DeviceCache::default(), DeviceCache::default()];
                let mut order = [0, 1];
                for trial in 0u32..if trace { 1 } else { 24 } {
                    order.reverse();
                    for fused in order {
                        actual.fill(f32::NAN);
                        let mut out = [TensorBatchOutput {
                            descriptor: output.clone(),
                            rows,
                            data: MutableBufferView::from_slice(&mut actual),
                        }];
                        let mut session = DeviceSession::with_cache(
                            &mut device,
                            std::mem::take(&mut caches[fused]),
                        );
                        if fused == 1 {
                            session.set_fusion(Expressions::new(&cones));
                        }
                        let start = Instant::now();
                        session.execute(
                            &resolved,
                            &inputs,
                            &[None, Some([1; 16])],
                            &mut out,
                            128 << 20,
                        )?;
                        let elapsed = start.elapsed().as_nanos();
                        let peak = session.resources().peak_bytes;
                        caches[fused] = session.into_cache();
                        let mut error = 0f32;
                        for (&a, &b) in actual.iter().zip(&reference) {
                            let delta = (a - b).abs();
                            assert!(
                                delta <= 1e-5 * b.abs().max(1.),
                                "{kind} {name} {rows} {fused}: {a} vs {b}"
                            );
                            error = error.max(delta);
                        }
                        if trace || trial >= 3 {
                            println!(
                                "{kind},{name},{rows},{fused},{},{elapsed},{peak},{bytes},{error}",
                                trial.saturating_sub(2u32)
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
