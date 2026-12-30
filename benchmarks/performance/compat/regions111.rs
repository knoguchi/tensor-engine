//! Copy to tensor-engine-cuda/examples/regions111.rs at b00d1ee.
//! Same fork/join fixture as budget/regions.rs with #111 default fusion.
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::{Cones, Device, Expressions};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{DeviceSession, execute};

fn main() -> Result<(), TensorError> {
    let trace = std::env::args().nth(1).as_deref() == Some("--trace");
    let mut device = Device::new()?;
    println!("graph,k,n,right_n,rows,policy,trial,left,right,elapsed_ns,peak_bytes,max_error");
    for join in [false, true] {
        for (k, n) in [(64, 64), (128, 512), (512, 128), (127, 255), (512, 512)] {
            let m = if join { n } else { 64 };
            let (kind, body) = if join {
                ("join", "(add (softmax a) (softmax b))")
            } else {
                ("fork", "a b")
            };
            let graph: Graph = format!(
                "(graph (per_row x Float32) (shared shift Float32)
              (shared w Float32) (shared bias Float32) (shared v Float32) (shared offset Float32)
              (let* ((z (add x shift))
                     (p (add (matmul z w) bias))
                     (a (reciprocal (add (exp (mul p -1.0)) 1.0)))
                     (q (add (matmul z v) offset))
                     (b (mul q q))) (output {body})))"
            )
            .parse()?;
            let types = [vec![k], vec![k], vec![k, n], vec![n], vec![k, m], vec![m]]
                .map(|s| TensorDescriptor::new(DType::Float32, s));
            let resolved = graph.resolve(&types)?;
            let cones = Cones::new(&graph);
            for rows in [1, 8, 64, 512, 4096] {
                let label = format!("{kind},{k},{n},{m},{rows}");
                let data = [rows * k, k, k * n, n, k * m, m].map(|size| {
                    (0..size)
                        .map(|i| ((i * 31 % 251) as f32 - 125.) / 1024.)
                        .collect::<Vec<_>>()
                });
                let inputs = std::array::from_fn::<_, 6, _>(|i| TensorBatch {
                    descriptor: types[i].clone(),
                    rows,
                    is_constant: i != 0,
                    data: BufferView::from_slice(&data[i]),
                });
                let mut session = DeviceSession::new(&mut device);
                session.set_fusion(Expressions::new(&cones));

                let keys: [_; 6] = std::array::from_fn(|i| (i > 0).then_some([i as u8; 16]));
                let descriptors = resolved.output_descriptors();
                let mut reference = descriptors
                    .iter()
                    .map(|d| vec![0f32; d.byte_size(rows).unwrap() / 4])
                    .collect::<Vec<_>>();
                {
                    let mut outputs: Vec<_> = reference
                        .iter_mut()
                        .zip(descriptors.iter())
                        .map(|(v, d)| TensorBatchOutput {
                            descriptor: d.clone(),
                            rows,
                            data: MutableBufferView::from_slice(v),
                        })
                        .collect();
                    execute(&resolved, &inputs, &mut outputs)?;
                }
                let mut actual = reference.clone();
                for t in 0..if trace { 2 } else { 25 } {
                    for v in &mut actual {
                        v.fill(f32::NAN);
                    }
                    let mut outputs: Vec<_> = actual
                        .iter_mut()
                        .zip(descriptors.iter())
                        .map(|(v, d)| TensorBatchOutput {
                            descriptor: d.clone(),
                            rows,
                            data: MutableBufferView::from_slice(v),
                        })
                        .collect();
                    let start = Instant::now();
                    session.execute(&resolved, &inputs, &keys, &mut outputs, 128 << 20)?;
                    let ns = start.elapsed().as_nanos();
                    let peak = session.resources().peak_bytes;
                    let error = check(&actual, &reference);
                    if trace || t >= 4 {
                        let trial = if trace { t } else { t - 3 };
                        println!("{label},1,{trial},default,default,{ns},{peak},{error}");
                    }
                }
            }
        }
    }
    Ok(())
}

fn check(actual: &[Vec<f32>], reference: &[Vec<f32>]) -> f32 {
    let mut error = 0f32;
    for (&a, &b) in actual.iter().flatten().zip(reference.iter().flatten()) {
        let delta = (a - b).abs();
        assert!(delta <= 1e-5 * b.abs().max(1.), "{a} vs {b}");
        error = error.max(delta);
    }
    error
}
