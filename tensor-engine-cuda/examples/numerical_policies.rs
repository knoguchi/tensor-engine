//! Compare executed plans against the same unpartitioned CPU graph.
#[cfg(target_os = "linux")]
#[allow(
    unexpected_cfgs,
    reason = "cargo rustc sets te_numerics_baseline for the #276 control"
)]
mod benchmark {
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
        TensorError,
    };
    use tensor_engine_cuda::{Cones, Device, Expressions};
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{DeviceSession, ExecutionPolicy, Partition};
    #[cfg(not(te_numerics_baseline))]
    use tensor_engine_runtime::{NumericalPolicy, Tolerance};

    pub fn run() -> Result<(), TensorError> {
        println!(
            "rows,k,n,plan,policy,trial,ns,abs_error,rel_error,peak_bytes,cpu_steps,gpu_steps,fused,tiled,streamed,fingerprint"
        );
        let graph: Graph = "(graph (per_row x Float32) (shared w Float32)
            (let* ((p (matmul x w))) (output (add (mul p 0.25) 0.125) (reduce_sum p 0))))"
            .parse()?;
        let cones = Cones::new(&graph);
        let mut gpu = Device::new()?;
        for (rows, k, n, tight) in [(129, 256, 384, 98_304), (1024, 512, 512, 393_216)] {
            let types = [vec![k], vec![k, n]].map(|s| TensorDescriptor::new(DType::Float32, s));
            let resolved = graph.resolve(&types)?;
            let values = [rows * k, k * n].map(|size| {
                let mut state = 1u32;
                (0..size)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((state >> 18) as f32 - 8192.) / 13107.
                    })
                    .collect::<Vec<_>>()
            });
            let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
                descriptor: types[i].clone(),
                rows,
                is_constant: i == 1,
                data: BufferView::from_slice(&values[i]),
            });
            let mut reference = [vec![0f32; rows * n], vec![0f32; rows]];
            let mut result = reference.clone();
            let descriptors = resolved.output_descriptors();
            tensor_engine_runtime::execute(
                &resolved,
                &inputs,
                &mut views(&mut reference, descriptors, rows),
            )?;
            let ample = 64 << 20;
            let plans = [
                ("cpu", 0, Partition::Whole, false),
                ("gpu", ample, Partition::Whole, false),
                ("fusion", ample, Partition::Whole, true),
                ("mixed", ample, Partition::Whole, false),
                ("tile", tight, Partition::Tiles, true),
                ("stream", tight, Partition::Stream, true),
            ];
            let mut policies: &[_] = &[
                "fast",
                #[cfg(not(te_numerics_baseline))]
                "bounded",
                #[cfg(not(te_numerics_baseline))]
                "deterministic",
            ];
            if std::env::args().any(|arg| arg == "--fast-only") {
                policies = &policies[..1];
            }
            for (plan, budget, partition, fusion) in plans {
                let mut session = DeviceSession::new(&mut gpu);
                session.set_fusion(Expressions::new(&cones));
                session.set_execution_policy(ExecutionPolicy {
                    partition,
                    fusion,
                    replay: false,
                });
                if plan == "mixed" {
                    session.set_host_inputs([1]);
                }
                for trial in 0..9 {
                    for index in 0..policies.len() {
                        let name = policies[(index + trial) % policies.len()];
                        #[cfg(not(te_numerics_baseline))]
                        let numerical = match name {
                            "bounded" => NumericalPolicy::Bounded(Tolerance::new(0.0001, 0.00001)?),
                            "deterministic" => NumericalPolicy::Deterministic,
                            _ => NumericalPolicy::Fast,
                        };
                        let mut submitted = false;
                        let submit = |out: &mut [TensorBatchOutput<'_>]| {
                            submitted = true;
                            session.execute(&resolved, &inputs, &[], out, budget)
                        };
                        let mut out = views(&mut result, descriptors, rows);
                        let start = Instant::now();
                        #[cfg(te_numerics_baseline)]
                        {
                            let mut submit = submit;
                            submit(&mut out)?;
                        }
                        #[cfg(not(te_numerics_baseline))]
                        numerical.execute(&resolved, &inputs, &mut out, submit)?;
                        let ns = start.elapsed().as_nanos();
                        let mut abs = 0f64;
                        let mut rel = 0f64;
                        let mut fingerprint = DefaultHasher::new();
                        for (&actual, &reference) in
                            result.iter().flatten().zip(reference.iter().flatten())
                        {
                            assert!(actual.is_finite());
                            actual.to_bits().hash(&mut fingerprint);
                            let delta = (f64::from(actual) - f64::from(reference)).abs();
                            abs = abs.max(delta);
                            if delta != 0. {
                                rel = rel.max(delta / f64::from(reference.abs()));
                            }
                            if name == "deterministic" {
                                assert_eq!(actual.to_bits(), reference.to_bits());
                            }
                        }
                        let stats = if submitted {
                            session.resources()
                        } else {
                            Default::default()
                        };
                        if submitted {
                            match plan {
                                "gpu" => assert!(stats.gpu_steps > 0 && stats.cpu_steps == 0),
                                "mixed" => assert!(stats.gpu_steps > 0 && stats.cpu_steps > 0),
                                "fusion" => assert!(stats.fused_steps > 0),
                                "tile" => assert!(stats.tile_steps > 0),
                                "stream" => assert!(stats.stream_steps > 0),
                                _ => assert_eq!(stats.gpu_steps, 0),
                            }
                        }
                        if trial >= 2 {
                            println!(
                                "{rows},{k},{n},{plan},{name},{trial},{ns},{abs:.9e},{rel:.9e},{},{},{},{},{},{},{:016x}",
                                stats.peak_bytes,
                                stats.cpu_steps,
                                stats.gpu_steps,
                                stats.fused_steps,
                                stats.tile_steps,
                                stats.stream_steps,
                                fingerprint.finish()
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn views<'a>(
        storage: &'a mut [Vec<f32>; 2],
        descriptors: &[TensorDescriptor],
        rows: usize,
    ) -> [TensorBatchOutput<'a>; 2] {
        let [first, second] = storage;
        let mut descriptors = descriptors.iter();
        [first, second].map(|buffer| TensorBatchOutput {
            descriptor: descriptors.next().unwrap().clone(),
            rows,
            data: MutableBufferView::from_slice(buffer),
        })
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    benchmark::run()
}

#[cfg(not(target_os = "linux"))]
fn main() {}
