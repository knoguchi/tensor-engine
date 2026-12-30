//! Isolate weight alignment from the placement decision for the one-row sigmoid.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::{sync::Arc, time::Instant};
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_cuda::{Cones, Device, Expressions};
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{CostModel, DeviceSession, FusionChoice, FusionCosts, execute};
    let g:Graph="(graph (per_row x Float32) (shared w Float32) (shared b Float32) (let* ((z (add (matmul x w) b)) (s (reciprocal (add (exp (mul z -1.0)) 1.0)))) (output s)))".parse()?;
    let vector = TensorDescriptor::new(DType::Float32, [512]);
    let types = [
        vector.clone(),
        TensorDescriptor::new(DType::Float32, [512, 512]),
        vector.clone(),
    ];
    let graph = g.resolve(&types)?;
    let cones = Cones::new(&g);
    let mut seed = 13u32;
    let mut data = |n| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as f32 - 32768.) / 262144.
            })
            .collect::<Vec<_>>()
    };
    let w = data(512 * 512);
    let b = data(512);
    let x = data(512);
    let mut arena = vec![0f32; w.len() + 32];
    let base = (64 - arena.as_ptr().addr() % 64) % 64 / 4;
    let mut model = CostModel::default();
    model.fusion(
        &graph,
        1,
        FusionCosts {
            cpu_ns: 1,
            separate_ns: 100,
            fused_ns: 100,
            separate_peak: 1054720,
            fused_peak: 1054720,
        },
    );
    model.upload(2048, 1);
    model.download(2048, 1);
    let mut device = Device::new()?;
    let mut session = DeviceSession::new(&mut device);
    session.set_fusion(Expressions::new(&cones));
    let keys = [None, Some([1; 16]), Some([2; 16])];
    let mut result = vec![0f32; 512];
    let mut reference = None;
    println!("round,offset_bytes,method,trial,elapsed_ns");
    let mut log = String::new();
    for round in 0..12 {
        for step in 0..4 {
            let offset = ((round + step) % 4) * 4;
            let weight = &mut arena[base + offset..base + offset + w.len()];
            weight.copy_from_slice(&w);
            let inputs = std::array::from_fn::<_, 3, _>(|i| TensorBatch {
                descriptor: types[i].clone(),
                rows: 1,
                is_constant: i != 0,
                data: BufferView::from_slice([x.as_slice(), weight, b.as_slice()][i]),
            });
            for trial in 0..36 {
                for method in [trial % 2, 1 - trial % 2] {
                    let mut out = [TensorBatchOutput {
                        descriptor: vector.clone(),
                        rows: 1,
                        data: MutableBufferView::from_slice(&mut result),
                    }];
                    let start = Instant::now();
                    if method == 0 {
                        execute(&graph, &inputs, &mut out)?;
                    } else {
                        session.execute(&graph, &inputs, &keys, &mut out, 128 << 20)?;
                    }
                    let ns = start.elapsed().as_nanos();
                    if method == 1 && round == 0 && step == 0 && trial == 0 {
                        session.set_cost_model(Some(Arc::new(std::mem::take(&mut model))));
                        continue;
                    }
                    if method == 1 {
                        assert_eq!(session.fusion_choice(), Some(FusionChoice::Cpu));
                    }
                    assert_eq!(&result, reference.get_or_insert_with(|| result.clone()));
                    if trial >= 5 {
                        use std::fmt::Write;
                        writeln!(log, "{round},{},{method},{},{ns}", offset * 4, trial - 5)
                            .unwrap();
                    }
                }
            }
        }
    }
    print!("{log}");
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
