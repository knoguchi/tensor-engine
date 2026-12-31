//! Compare isolated and deduplicated caches on identical round-robin traces.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_cuda::Device;
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{EvictionPolicy, ModelCache, SharedModelCache};
    let mut device = Device::new()?;
    let graph:Graph="(graph (per_row x Float32) (shared w Float32) (shared v Float32) (output (matmul (matmul x w) v)))".parse()?;
    let (n, rows) = (1024usize, 32usize);
    let types = [vec![n], vec![n, n], vec![n, n]].map(|s| TensorDescriptor::new(DType::Float32, s));
    let g = graph.resolve(&types)?;
    let values = |len: usize, seed: usize| {
        (0..len)
            .map(|i| (((i * 37 + seed * 41) % 251) as f32 - 125.) / 4096.)
            .collect::<Vec<_>>()
    };
    let x = values(rows * n, 0);
    let weights: Vec<_> = (1..=9).map(|i| values(n * n, i)).collect();
    let mut out = vec![0f32; rows * n];
    let mut reference = vec![Vec::new(); 8];
    let work = 8 * (n * n + rows * n);
    println!("models,budget,trial,mode,ns,h2d,d2h,peak,retained,hits");
    for models in [1, 2, 4, 8] {
        for count in [2, 3, 5, 9, 16] {
            let budget = count * 4 * n * n + 8 * rows * n;
            for trial in 0..12 {
                for shared in [trial % 2 == 0, trial % 2 != 0] {
                    let mut legacy = ModelCache::new(budget, EvictionPolicy::WeightCost);
                    let (mut pool, mut gpu) = if shared {
                        (Some(SharedModelCache::new(device, budget)), None)
                    } else {
                        (None, Some(device))
                    };
                    let (mut ns, mut up, mut down, mut peak, mut hits) = (0, 0, 0, 0, 0);
                    for i in 0..16 {
                        let id = i % models;
                        let inputs = [&x, &weights[0], &weights[id + 1]]
                            .into_iter()
                            .enumerate()
                            .map(|(j, v)| TensorBatch {
                                descriptor: types[j].clone(),
                                rows,
                                is_constant: j != 0,
                                data: BufferView::from_slice(v),
                            })
                            .collect::<Vec<_>>();
                        let keys = [None, Some([1; 16]), Some([id as u8 + 2; 16])];
                        let mut outputs = [TensorBatchOutput {
                            descriptor: types[0].clone(),
                            data: MutableBufferView::from_slice(&mut out),
                            rows,
                        }];
                        let start = Instant::now();
                        let stats = if let Some(d) = gpu.as_mut() {
                            legacy.with_session(d, id as u64, work, |s, available| {
                                s.execute(&g, &inputs, &keys, &mut outputs, available)?;
                                let mut r = s.resources();
                                r.peak_bytes += budget - available;
                                Ok(r)
                            })?
                        } else {
                            pool.as_mut().unwrap().execute(
                                id as u64,
                                work,
                                &g,
                                &inputs,
                                &keys,
                                &mut outputs,
                            )?
                        };
                        ns += start.elapsed().as_nanos();
                        up += stats.uploaded_bytes;
                        down += stats.downloaded_bytes;
                        peak = peak.max(stats.peak_bytes);
                        hits += stats.matched_weight_bytes;
                        assert!(peak <= budget);
                        assert_eq!(stats.downloaded_bytes, rows * n * 4);
                        if reference[id].is_empty() {
                            reference[id] = out.clone();
                        }
                        assert_eq!(out, reference[id]);
                    }
                    let retained = pool
                        .as_ref()
                        .map_or_else(|| legacy.bytes(), SharedModelCache::bytes);
                    let mode = if shared { "shared" } else { "isolated" };
                    if trial >= 2 {
                        println!(
                            "{models},{budget},{trial},{mode},{ns},{up},{down},{peak},{retained},{hits}"
                        );
                    }
                    drop(legacy);
                    device = gpu.unwrap_or_else(|| pool.unwrap().into_device());
                }
            }
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
