//! Compare the same graph with and without CUDA Expressions. --fusion-trace
//! emits exactly one cold call per case for independent Nsight kernel counts.
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::{Cones, Device, EpilogueMode, Expressions};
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
                measure(
                    &mut device,
                    trace,
                    kind,
                    &name,
                    &resolved,
                    &cones,
                    &inputs,
                    [None, Some(EpilogueMode::Separate)],
                )?;
            }
        }
    }
    Ok(())
}

pub fn epilogue(trace: bool) -> Result<(), TensorError> {
    let mut device = Device::new()?;
    println!("graph,shape,rows,fused,trial,elapsed_ns,peak_bytes,output_bytes,max_error");
    for (k, n) in [(64, 64), (128, 512), (512, 128), (512, 512), (127, 255)] {
        let name = format!("{k}x{n}");
        let types = [
            TensorDescriptor::new(DType::Float32, [k]),
            TensorDescriptor::new(DType::Float32, [k, n]),
            TensorDescriptor::new(DType::Float32, [n]),
        ];
        let mut seed = 13u32;
        let mut data = |len: usize| {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 16) as f32 - 32768.) / 262144.
                })
                .collect::<Vec<_>>()
        };
        let w = data(k * n);
        let b = data(n);
        for (kind, body) in [("sigmoid", "s"), ("silu", "(mul z s)")] {
            let graph: Graph = format!(
                "(graph (per_row x Float32) (shared w Float32) (shared b Float32)
                 (let* ((z (add (matmul x w) b)) (s (reciprocal (add (exp (mul z -1.0)) 1.0))))
                 (output {body})))"
            )
            .parse()?;
            let cones = Cones::new(&graph);
            let resolved = graph.resolve(&types)?;
            for rows in [1, 8, 64, 512, 4096] {
                let x = data(rows * k);
                let inputs = std::array::from_fn::<_, 3, _>(|i| TensorBatch {
                    descriptor: types[i].clone(),
                    rows,
                    is_constant: i != 0,
                    data: BufferView::from_slice([&x, &w, &b][i].as_slice()),
                });
                measure(
                    &mut device,
                    trace,
                    kind,
                    &name,
                    &resolved,
                    &cones,
                    &inputs,
                    [
                        Some(EpilogueMode::Separate),
                        Some(EpilogueMode::Fused),
                        Some(EpilogueMode::Auto),
                    ],
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn measure<const N: usize>(
    device: &mut Device,
    trace: bool,
    kind: &str,
    name: &str,
    resolved: &tensor_engine_ir::ResolvedGraph<'_>,
    cones: &Cones,
    inputs: &[TensorBatch<'_>],
    modes: [Option<EpilogueMode>; N],
) -> Result<(), TensorError> {
    let output = resolved.output_descriptors()[0].clone();
    let rows = inputs[0].rows;
    let keys = inputs
        .iter()
        .enumerate()
        .map(|(i, v)| v.is_constant.then_some([i as u8; 16]))
        .collect::<Vec<_>>();
    let bytes = output.byte_size(rows)?;
    let mut reference = vec![0f32; bytes / 4];
    let mut actual = reference.clone();
    execute(
        resolved,
        inputs,
        &mut [TensorBatchOutput {
            descriptor: output.clone(),
            rows,
            data: MutableBufferView::from_slice(&mut reference),
        }],
    )?;
    let mut caches = std::array::from_fn::<_, N, _>(|_| DeviceCache::default());
    let mut order = std::array::from_fn::<_, N, _>(|i| i);
    for trial in 0u32..if trace { 1 } else { 24 } {
        order.rotate_left(1);
        for fused in order {
            actual.fill(f32::NAN);
            let mut out = [TensorBatchOutput {
                descriptor: output.clone(),
                rows,
                data: MutableBufferView::from_slice(&mut actual),
            }];
            let mut session =
                DeviceSession::with_cache(&mut *device, std::mem::take(&mut caches[fused]));
            if let Some(mode) = modes[fused] {
                session.set_fusion(Expressions::new(cones).with_epilogues(mode));
            }
            let start = Instant::now();
            session.execute(resolved, inputs, &keys, &mut out, 128 << 20)?;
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
    Ok(())
}
