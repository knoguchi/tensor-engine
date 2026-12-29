//! Compare grouped GEMM chains with and without intermediate host copies.

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("This benchmark requires Linux and CUDA.");
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::time::Instant;
    use tensor_engine_core::{BufferView, DType, Q8Block, TensorBatch, TensorDescriptor};
    use tensor_engine_cuda::Device;
    use tensor_engine_runtime::Device as Runtime;

    let mode = std::env::args().nth(1);
    let verify = mode.as_deref() == Some("--check-sum");
    let reuse = verify || mode.as_deref() == Some("--sum");
    let sum = reuse || mode.as_deref() == Some("--transient-sum");
    let mut device = Device::new()?;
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
            descriptor: TensorDescriptor::new(DType::Q8_0, [groups, k, n]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
    };
    let up = bank(k, n)?;
    let down = bank(n, k)?;
    if !verify {
        println!("rows,stages,iteration,mode,elapsed_ns");
    }
    for rows in [128, 512, 1024, 2048, 4096] {
        let x: Vec<_> = (0..rows * k).map(|i| (i % 17) as f32 - 8.).collect();
        let ids: Vec<_> = (0..rows * selections)
            .map(|i| {
                let row = (i / selections) as u32;
                ((row.wrapping_mul(2654435761) >> 27) + (i % selections) as u32 * 7) % groups as u32
            })
            .collect();
        let x = Runtime::upload(&mut device, BufferView::from_slice(&x))?;
        let ids = Runtime::upload(&mut device, BufferView::from_slice(&ids))?;
        let mut workspace = tensor_engine_cuda::GroupedWorkspace::default();
        for depth in [2, 4, 8] {
            let stages: Vec<_> = [(&up, &ids), (&down, &ids)]
                .into_iter()
                .cycle()
                .take(depth)
                .collect();
            // Run correctness checks separately so the timed and traced sum
            // paths never download the expanded output.
            if verify {
                let full = device.enqueue_grouped_q81_chain(&x, &stages)?;
                let actual =
                    device.enqueue_grouped_q81_chain_sum_borrowed(&x, &stages, &mut workspace)?;
                device.finish()?;
                let full = device.graph_stream().clone_dtoh(full.values()).unwrap();
                let actual = device.graph_stream().clone_dtoh(actual.values()).unwrap();
                assert_eq!(actual.len(), rows * k);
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
