//! Compare grouped GEMM chains with and without intermediate host copies.

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("This benchmark requires Linux and CUDA.");
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use cudarc::driver::DeviceSlice;
    use std::time::Instant;
    use tensor_engine_core::{BufferView, DType, Encoding, Q8Block, TensorBatch, TensorDescriptor};
    use tensor_engine_cuda::Device;
    use tensor_engine_runtime::Device as Runtime;

    let mode = std::env::args().nth(1);
    let graph = matches!(mode.as_deref(), Some("--graph" | "--check-graph"));
    let verify = matches!(mode.as_deref(), Some("--check-sum" | "--check-graph"));
    let reuse = verify || mode.as_deref() == Some("--sum");
    let sum = reuse || mode.as_deref() == Some("--transient-sum");
    let mut device = Device::new()?;
    if graph && !verify {
        eprintln!("rows,stages,setup_ns,first_ns");
    }
    let (groups, k, n, selections) = (32, 512, 1024, 8);
    // Independent signed codes and small scales keep the eight-stage
    // fixture in range for the binary16 activation scales.
    let mut seed = 61u32;
    let mut bank = |k, n| {
        let blocks: Vec<_> = (0..groups * k * n / 32)
            .map(|_| Q8Block {
                scale: 0x2000u16.to_le_bytes(), // 1/128
                values: std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 16) % 17) as i8 - 8
                }),
            })
            .collect();
        device.upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [groups, k, n]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
    };
    let up = bank(k, n)?;
    let down = bank(n, k)?;
    let inputs = |rows: usize| {
        let x: Vec<_> = (0..rows * k).map(|i| (i % 17) as f32 - 8.).collect();
        let ids: Vec<_> = (0..rows * selections)
            .map(|i| {
                let row = (i / selections) as u32;
                ((row.wrapping_mul(2654435761) >> 27) + (i % selections) as u32 * 7) % groups as u32
            })
            .collect();
        (x, ids)
    };
    let check = |full: &[f32], actual: &[f32]| {
        assert_eq!(full.len(), actual.len() * selections);
        let mut max_error = 0f32;
        for (r, block) in full.chunks_exact(selections * k).enumerate() {
            for j in 0..k {
                let expected = block[j..].iter().step_by(k).fold(0f32, |s, v| s + v);
                assert!(expected.is_finite());
                let magnitude = block[j..].iter().step_by(k).map(|x| x.abs()).sum::<f32>();
                let error = (actual[r * k + j] - expected).abs();
                max_error = max_error.max(error);
                assert!(
                    error <= selections as f32 * f32::EPSILON * magnitude,
                    "row {r}, column {j}"
                );
            }
        }
        max_error
    };
    if matches!(mode.as_deref(), Some("--pipeline" | "--check-pipeline")) {
        use tensor_engine_cuda::{GroupedBatch, GroupedPipeline};
        let budget = std::env::args().nth(2).unwrap().parse::<usize>().unwrap();
        let verify = mode.as_deref() == Some("--check-pipeline");
        let counts = [128, 512, 1024, 2048, 4096];
        let visits: &[usize] = if std::env::args().nth(3).as_deref() == Some("--skew") {
            &[128, 512, 1024, 512, 2048, 512, 4096, 512]
        } else {
            &counts
        };
        let lengths = counts.map(|r| [r * selections]);
        let shapes: Vec<_> = counts
            .iter()
            .zip(&lengths)
            .map(|(&r, id)| (r * k, id.as_slice()))
            .collect();
        println!("stages,iteration,elapsed_ns,cache_bytes,pinned_bytes");
        for depth in [2, 4, 8] {
            let plan: Vec<_> = [(&up, 0), (&down, 0)]
                .into_iter()
                .cycle()
                .take(depth)
                .collect();
            let data: Vec<_> = (0..6)
                .map(|iteration| {
                    visits
                        .iter()
                        .enumerate()
                        .map(|(i, &rows)| {
                            let (mut x, mut ids) = inputs(rows);
                            let tag = iteration * visits.len() + i;
                            x.rotate_left(tag % 17);
                            x[0] = tag as f32 / 8.;
                            for id in &mut ids {
                                *id = (*id + tag as u32) % groups as u32;
                            }
                            (x, ids)
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut references = Vec::new();
            if verify {
                for (x, ids) in data.iter().flatten() {
                    let x = Runtime::upload(&mut device, BufferView::from_slice(x))?;
                    let ids = Runtime::upload(&mut device, BufferView::from_slice(ids))?;
                    let stages: Vec<_> = plan.iter().map(|&(bank, _)| (bank, &ids)).collect();
                    let full = device.enqueue_grouped_q81_chain(&x, &stages)?;
                    device.finish()?;
                    references.push(device.graph_stream().clone_dtoh(full.values()).unwrap());
                }
            }
            let mut pipeline = GroupedPipeline::new(&mut device, &plan, &shapes, budget)?;
            assert!(pipeline.bytes() <= budget);
            for (iteration, values) in data.iter().enumerate() {
                let slots: Vec<_> = values.iter().map(|(_, ids)| [ids.as_slice()]).collect();
                let batches: Vec<_> = values
                    .iter()
                    .zip(&slots)
                    .map(|((x, _), ids)| GroupedBatch { x, ids })
                    .collect();
                let start = Instant::now();
                let results = pipeline.run(&batches)?;
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(results.len(), visits.len());
                for (i, out) in results.iter().enumerate() {
                    assert_eq!(out.len(), visits[i] * k);
                    assert!(out.iter().all(|v| v.is_finite()));
                    if verify {
                        let error = check(&references[iteration * visits.len() + i], out);
                        eprintln!("checked {},{depth},{iteration},{i},{error}", visits[i]);
                    }
                }
                println!(
                    "{depth},{iteration},{elapsed},{},{}",
                    pipeline.bytes(),
                    pipeline.pinned_bytes()
                );
            }
        }
        return Ok(());
    }
    let shared = matches!(
        mode.as_deref(),
        Some("--shared-cache" | "--check-shared" | "--shared-refresh")
    );
    let check_cache = matches!(mode.as_deref(), Some("--check-cache" | "--check-shared"));
    // Upload identical host inputs on every visit in both capacity controls.
    let refresh = match mode.as_deref() {
        Some("--refresh-one") => Some(1),
        Some("--refresh-five") => Some(5),
        _ => None,
    };
    let reuse_warmup = check_cache || mode.as_deref() == Some("--reuse-cache");
    if shared || reuse_warmup || refresh.is_some() || mode.as_deref() == Some("--cache") {
        let budget = std::env::args()
            .nth(2)
            .map(|s| s.parse::<usize>().expect("cache budget in bytes"));
        if !check_cache {
            println!("rows,stages,iteration,prepare_ns,elapsed_ns,cache_bytes");
            let column = if shared {
                "planned_bytes"
            } else {
                "scratch_bytes"
            };
            eprintln!("stages,reserve_ns,{column}");
        }
        for depth in [2, 4, 8] {
            let plan: Vec<_> = [(&up, 0), (&down, 0)]
                .into_iter()
                .cycle()
                .take(depth)
                .collect();
            let mut references = std::collections::HashMap::new();
            if check_cache {
                for rows in [128, 512, 1024, 2048, 4096] {
                    let (x, ids) = inputs(rows);
                    let x = Runtime::upload(&mut device, BufferView::from_slice(&x))?;
                    let ids = Runtime::upload(&mut device, BufferView::from_slice(&ids))?;
                    let stages: Vec<_> = plan.iter().map(|&(bank, _)| (bank, &ids)).collect();
                    let full = device.enqueue_grouped_q81_chain(&x, &stages)?;
                    device.finish()?;
                    references.insert(
                        rows,
                        device.graph_stream().clone_dtoh(full.values()).unwrap(),
                    );
                }
            }
            let counts = [128, 512, 1024, 2048, 4096];
            let lengths = counts.map(|rows| [rows * selections]);
            let shapes: Vec<_> = counts
                .iter()
                .zip(&lengths)
                .map(|(rows, ids)| (rows * k, ids.as_slice()))
                .collect();
            let refresh_shared = mode.as_deref() == Some("--shared-refresh");
            let resident = shared.then(|| inputs(4096));
            let start = Instant::now();
            enum Cache<'a> {
                Private(tensor_engine_cuda::GroupedGraphCache<'a>),
                Shared(tensor_engine_cuda::SharedGroupedGraphCache<'a>),
            }
            let capacity = refresh.unwrap_or(5);
            let (mut cache, bytes) = if let Some((x, ids)) = &resident {
                let mut cache = tensor_engine_cuda::SharedGroupedGraphCache::new(
                    &mut device,
                    &plan,
                    &shapes,
                    budget.expect("shared cache budget"),
                )?;
                if !refresh_shared {
                    cache.upload(x, &[ids])?;
                }
                let bytes = cache.bytes();
                (Cache::Shared(cache), bytes)
            } else {
                let cache = if let Some(bytes) = budget {
                    tensor_engine_cuda::GroupedGraphCache::with_budget(
                        &mut device,
                        &plan,
                        capacity,
                        &shapes,
                        bytes,
                    )?
                } else {
                    tensor_engine_cuda::GroupedGraphCache::with_shapes(
                        &mut device,
                        &plan,
                        capacity,
                        &shapes,
                    )?
                };
                let bytes = cache.bytes();
                (Cache::Private(cache), bytes)
            };
            let mut reserve_ns = start.elapsed().as_nanos();
            eprintln!("{depth},{reserve_ns},{bytes}");
            // The same cold cycle seeds both workloads. Then revisit
            // the 512-row shape four times per cycle in the skewed run.
            let skew = std::env::args().nth(3).as_deref() == Some("--skew");
            for iteration in 0..=if check_cache { 1 } else { 5 } {
                let visits: &[usize] = if skew && iteration > 0 {
                    &[128, 512, 1024, 512, 2048, 512, 4096, 512]
                } else {
                    &counts
                };
                for &rows in visits {
                    let (prepare, elapsed, output, held) = match &mut cache {
                        Cache::Shared(cache) => {
                            let (x, ids) = resident.as_ref().unwrap();
                            let start = Instant::now();
                            if refresh_shared {
                                cache.upload(&x[..rows * k], &[&ids[..rows * selections]])?;
                            }
                            let (hit, result) = cache.run(rows * k, &[rows * selections])?;
                            assert_eq!(hit, iteration != 0);
                            let output = result.stream().clone_dtoh(&result).unwrap();
                            cache.finish()?;
                            let elapsed = start.elapsed().as_nanos();
                            (
                                std::mem::take(&mut reserve_ns),
                                elapsed,
                                output,
                                cache.bytes(),
                            )
                        }
                        Cache::Private(cache) => {
                            let mut prepare = 0;
                            if iteration == 0 || refresh.is_some() {
                                let (x, ids) = inputs(rows);
                                let start = Instant::now();
                                let hit = cache.prepare(&x, &[&ids])?;
                                if budget.is_none() {
                                    assert_eq!(hit, iteration != 0 && refresh == Some(5));
                                }
                                prepare =
                                    start.elapsed().as_nanos() + std::mem::take(&mut reserve_ns);
                            }
                            let mut start = Instant::now();
                            let mut graph = match cache.get(rows * k, &[rows * selections]) {
                                Some(graph) => graph,
                                None => {
                                    let lookup = start.elapsed().as_nanos();
                                    assert!(budget.is_some() && prepare == 0);
                                    let (x, ids) = inputs(rows);
                                    start = Instant::now();
                                    assert!(!cache.prepare(&x, &[&ids])?);
                                    prepare = lookup + start.elapsed().as_nanos();
                                    start = Instant::now();
                                    cache
                                        .get(rows * k, &[rows * selections])
                                        .expect("prepared shape")
                                }
                            };
                            let result = if reuse_warmup {
                                graph.launch_or_reuse()?
                            } else {
                                graph.launch()?
                            }
                            .values();
                            let output = result.stream().clone_dtoh(result).unwrap();
                            graph.finish()?;
                            let elapsed = start.elapsed().as_nanos();
                            drop(graph);
                            (prepare, elapsed, output, cache.bytes())
                        }
                    };
                    assert!(budget.is_none_or(|limit| held <= limit));
                    assert_eq!(output.len(), rows * k);
                    assert!(
                        output.iter().all(|v| v.is_finite()) && output.iter().any(|&v| v != 0.)
                    );
                    if check_cache {
                        let max_error = check(&references[&rows], &output);
                        println!(
                            "checked {rows} rows, {depth} stages, iteration={iteration}, max_abs_error={max_error}"
                        );
                        continue;
                    }
                    println!("{rows},{depth},{iteration},{prepare},{elapsed},{held}");
                }
            }
        }
        return Ok(());
    }
    if !verify {
        println!("rows,stages,iteration,mode,elapsed_ns");
    }
    for rows in [128, 512, 1024, 2048, 4096] {
        let (x, ids) = inputs(rows);
        let mut x = Runtime::upload(&mut device, BufferView::from_slice(&x))?;
        let mut ids = Runtime::upload(&mut device, BufferView::from_slice(&ids))?;
        let mut workspace = tensor_engine_cuda::GroupedWorkspace::default();
        for depth in [2, 4, 8] {
            let plan: Vec<_> = [(&up, 0), (&down, 0)]
                .into_iter()
                .cycle()
                .take(depth)
                .collect();
            let stages: Vec<_> = plan.iter().map(|&(bank, _)| (bank, &ids)).collect();
            let full = if verify {
                Some(device.enqueue_grouped_q81_chain(&x, &stages)?)
            } else {
                None
            };
            let mut captured = None;
            if graph {
                let start = Instant::now();
                let mut pipeline = device.capture_grouped_q81_chain_sum(
                    &mut x,
                    std::slice::from_mut(&mut ids),
                    &plan,
                    &mut workspace,
                )?;
                let setup = start.elapsed().as_nanos();
                for iteration in 0..=if verify { 0 } else { 5 } {
                    let start = Instant::now();
                    let result = pipeline.launch()?;
                    let output = result
                        .values()
                        .stream()
                        .clone_dtoh(result.values())
                        .unwrap();
                    pipeline.finish()?;
                    let elapsed = start.elapsed().as_nanos();
                    assert_eq!(output.len(), rows * k);
                    assert!(
                        output.iter().all(|v| v.is_finite()) && output.iter().any(|&v| v != 0.)
                    );
                    if verify {
                        captured = Some(output);
                    } else if iteration == 0 {
                        eprintln!("{rows},{depth},{setup},{elapsed}");
                    } else {
                        println!("{rows},{depth},{iteration},sum,{elapsed}");
                    }
                }
                if !verify {
                    continue;
                }
            }
            let stages: Vec<_> = plan.iter().map(|&(bank, _)| (bank, &ids)).collect();
            if let Some(full) = full {
                let actual = if let Some(actual) = captured {
                    actual
                } else {
                    let actual = device.enqueue_grouped_q81_chain_sum_borrowed(
                        &x,
                        &stages,
                        &mut workspace,
                    )?;
                    device.finish()?;
                    device.graph_stream().clone_dtoh(actual.values()).unwrap()
                };
                let full = device.graph_stream().clone_dtoh(full.values()).unwrap();
                assert_eq!(actual.len(), rows * k);
                let max_error = check(&full, &actual);
                println!(
                    "checked {rows} rows, {depth} stages, max_abs_error={max_error}, workspace_bytes={}",
                    workspace.bytes()
                );
                continue;
            }
            let mut reference = None;
            for iteration in 0..=5 {
                for i in 0..if sum { 1 } else { 2 } {
                    let resident = (i + iteration) % 2 == 1;
                    let mode = if sum {
                        "sum"
                    } else if resident {
                        "device"
                    } else {
                        "host"
                    };
                    let start = Instant::now();
                    let owned;
                    let last = if reuse {
                        device.enqueue_grouped_q81_chain_sum_borrowed(
                            &x,
                            &stages,
                            &mut workspace,
                        )?
                    } else {
                        owned = if sum {
                            device.enqueue_grouped_q81_chain_sum(&x, &stages)?
                        } else if resident {
                            device.enqueue_grouped_q81_chain(&x, &stages)?
                        } else {
                            let mut result = device.enqueue_grouped_q81(&x, &up, &ids)?;
                            for &(weights, indices) in &stages[1..] {
                                let host =
                                    device.graph_stream().clone_dtoh(result.values()).unwrap();
                                device.finish()?;
                                let input =
                                    Runtime::upload(&mut device, BufferView::from_slice(&host))?;
                                result = device.enqueue_grouped_q81(&input, weights, indices)?;
                            }
                            result
                        };
                        &owned
                    };
                    let output = device.graph_stream().clone_dtoh(last.values()).unwrap();
                    device.finish()?;
                    let elapsed = start.elapsed().as_nanos();
                    assert_eq!(
                        output.len(),
                        if sum { rows * k } else { rows * selections * k }
                    );
                    if let Some(expected) = &reference {
                        if sum {
                            // Atomic accumulation order varies. --check-sum
                            // checks every value against the full F32 rows.
                            assert!(output.iter().all(|v| v.is_finite()));
                        } else {
                            assert!(
                                &output == expected,
                                "mismatch at {rows} rows, depth {depth}"
                            );
                        }
                    } else {
                        assert!(
                            output.iter().all(|x| x.is_finite()) && output.iter().any(|&x| x != 0.)
                        );
                        reference = Some(output);
                    }
                    if iteration > 0 {
                        println!("{rows},{depth},{iteration},{mode},{elapsed}");
                    }
                }
            }
        }
    }
    Ok(())
}
