//! The runtime with the cached CUDA device, against the CPU. Needs a CUDA GPU.

#![cfg(any(target_os = "linux", te_rocm))]

use tensor_engine_core::{
    BufferView, DType, MatmulAccelerator, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor,
};
use tensor_engine_cuda::CachedDevice;
use tensor_engine_ir::{Cardinality, GraphBuilder, ShapeConstraint, TensorType};
use tensor_engine_runtime::{execute, execute_with};

fn unknown() -> TensorType {
    TensorType::new(DType::Float32, ShapeConstraint::Unknown)
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn cached_device_matches_the_cpu_and_reuses_weights() {
    let (rows, n, m) = (37usize, 65, 19);
    let mut builder = GraphBuilder::new();
    let lhs = builder.input(unknown(), Cardinality::PerRow);
    let weights = builder.input(unknown(), Cardinality::PerRow);
    let output = builder.matmul(lhs, weights).unwrap();
    let graph = builder.finish([output]).unwrap();

    let features: Vec<f32> = (0..rows * n)
        .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
        .collect();
    let values: Vec<f32> = (0..n * m)
        .map(|i| ((i * 53) % 97) as f32 / 48.0 - 1.0)
        .collect();
    let inputs = [
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [n]),
            data: BufferView::from_slice(&features),
            rows,
            is_constant: false,
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [n, m]),
            data: BufferView::from_slice(&values),
            rows,
            is_constant: true,
        },
    ];
    let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let out_descriptor = resolved.output_descriptors()[0].clone();

    let mut cpu = vec![0.0f32; rows * m];
    execute(
        &resolved,
        &inputs,
        &mut [TensorBatchOutput {
            descriptor: out_descriptor.clone(),
            data: MutableBufferView::from_slice(&mut cpu),
            rows,
        }],
    )
    .unwrap();

    let cache_key = [42u8; 16];
    let mut device = CachedDevice::new().unwrap();
    for _ in 0..3 {
        let mut gpu = vec![0.0f32; rows * m];
        execute_with(
            &resolved,
            &inputs,
            &[None, Some(cache_key)],
            &mut [TensorBatchOutput {
                descriptor: out_descriptor.clone(),
                data: MutableBufferView::from_slice(&mut gpu),
                rows,
            }],
            Some(&mut device),
        )
        .unwrap();
        for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            let bound = 1e-4 * (1.0 + c.abs());
            assert!((g - c).abs() <= bound, "element {i}: gpu {g} cpu {c}");
        }
    }
}

/// With a limit for one matrix, alternating two weights evicts and reuploads
/// them, the results stay the CPU's, and the cache never exceeds the limit.
#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn cache_stays_within_its_limit() {
    use tensor_engine_cuda::CachedDevice;

    let (rows, n, m) = (8usize, 512, 512);
    let mut builder = GraphBuilder::new();
    let lhs = builder.input(unknown(), Cardinality::PerRow);
    let weights = builder.input(unknown(), Cardinality::PerRow);
    let output = builder.matmul(lhs, weights).unwrap();
    let graph = builder.finish([output]).unwrap();

    let features: Vec<f32> = (0..rows * n)
        .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
        .collect();
    let first: Vec<f32> = (0..n * m)
        .map(|i| ((i * 53) % 97) as f32 / 48.0 - 1.0)
        .collect();
    let second: Vec<f32> = (0..n * m)
        .map(|i| ((i * 29) % 89) as f32 / 44.0 - 1.0)
        .collect();
    let matrix_bytes = n * m * 4;
    let mut device = CachedDevice::with_limit(0, matrix_bytes + matrix_bytes / 2).unwrap();

    for (round, weights_values) in [&first, &second, &first, &second].into_iter().enumerate() {
        let inputs = [
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [n]),
                data: BufferView::from_slice(&features),
                rows,
                is_constant: false,
            },
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [n, m]),
                data: BufferView::from_slice(weights_values),
                rows,
                is_constant: true,
            },
        ];
        let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
        let resolved = graph.resolve(&types).unwrap();
        let descriptor = resolved.output_descriptors()[0].clone();

        let mut cpu = vec![0.0f32; rows * m];
        execute(
            &resolved,
            &inputs,
            &mut [TensorBatchOutput {
                descriptor: descriptor.clone(),
                data: MutableBufferView::from_slice(&mut cpu),
                rows,
            }],
        )
        .unwrap();

        let cache_key = if round % 2 == 0 { [1u8; 16] } else { [2u8; 16] };
        let mut gpu = vec![0.0f32; rows * m];
        execute_with(
            &resolved,
            &inputs,
            &[None, Some(cache_key)],
            &mut [TensorBatchOutput {
                descriptor,
                data: MutableBufferView::from_slice(&mut gpu),
                rows,
            }],
            Some(&mut device),
        )
        .unwrap();
        for (g, c) in gpu.iter().zip(&cpu) {
            assert!((g - c).abs() <= 1e-4 * (1.0 + c.abs()), "gpu {g} cpu {c}");
        }
        assert!(device.cached_bytes() <= matrix_bytes + matrix_bytes / 2);
        assert_eq!(device.cached_bytes(), matrix_bytes);
    }
}

/// Products on a stream that the caller owns match the CPU, and the caller can still use the stream afterwards.
#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn external_stream_matches_the_cpu() {
    use cudarc::driver::CudaContext;

    let (rows, n, m) = (37usize, 65, 19);
    let mut builder = GraphBuilder::new();
    let lhs = builder.input(unknown(), Cardinality::PerRow);
    let weights = builder.input(unknown(), Cardinality::PerRow);
    let output = builder.matmul(lhs, weights).unwrap();
    let graph = builder.finish([output]).unwrap();

    let features: Vec<f32> = (0..rows * n)
        .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
        .collect();
    let values: Vec<f32> = (0..n * m)
        .map(|i| ((i * 53) % 97) as f32 / 48.0 - 1.0)
        .collect();
    let inputs = [
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [n]),
            data: BufferView::from_slice(&features),
            rows,
            is_constant: false,
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [n, m]),
            data: BufferView::from_slice(&values),
            rows,
            is_constant: true,
        },
    ];
    let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let out_descriptor = resolved.output_descriptors()[0].clone();

    let mut cpu = vec![0.0f32; rows * m];
    execute(
        &resolved,
        &inputs,
        &mut [TensorBatchOutput {
            descriptor: out_descriptor.clone(),
            data: MutableBufferView::from_slice(&mut cpu),
            rows,
        }],
    )
    .unwrap();

    // The caller's stream: the device runs its products on it, in its order.
    let context = CudaContext::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    // SAFETY: the stream belongs to the primary context of device 0 and outlives the device below.
    let mut device = unsafe { CachedDevice::with_external_stream(0, stream.cu_stream()) }.unwrap();

    let mut gpu = vec![0.0f32; rows * m];
    execute_with(
        &resolved,
        &inputs,
        &[None, Some([7u8; 16])],
        &mut [TensorBatchOutput {
            descriptor: out_descriptor.clone(),
            data: MutableBufferView::from_slice(&mut gpu),
            rows,
        }],
        Some(&mut device),
    )
    .unwrap();
    for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
        let bound = 1e-4 * (1.0 + c.abs());
        assert!((g - c).abs() <= bound, "element {i}: gpu {g} cpu {c}");
    }
    // The stream is still the caller's: it can be synchronized and used after the products.
    stream.synchronize().unwrap();
}

/// A forgotten constant is uploaded again on the next product, and the results do not change.
#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -p tensor-engine-cuda -- --ignored"]
fn forgotten_constant_is_uploaded_again() {
    let (rows, n, m) = (5usize, 8, 3);
    let features: Vec<f32> = (0..rows * n).map(|i| (i % 7) as f32 - 3.0).collect();
    let values: Vec<f32> = (0..n * m).map(|i| (i % 5) as f32 - 2.0).collect();
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [n]),
        data: BufferView::from_slice(&features),
        rows,
        is_constant: false,
    };
    let rhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [n, m]),
        data: BufferView::from_slice(&values),
        rows: 1,
        is_constant: true,
    };
    let identity = [7u8; 16];
    let mut device = CachedDevice::new().unwrap();

    let run = |device: &mut CachedDevice| {
        let mut out = vec![0.0f32; rows * m];
        let mut output = TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [m]),
            data: MutableBufferView::from_slice(&mut out),
            rows,
        };
        assert!(device.matmul(&identity, &lhs, &rhs, &mut output).unwrap());
        out
    };
    let first = run(&mut device);
    let second = run(&mut device);
    device.forget(&identity);
    let third = run(&mut device);
    assert_eq!(first, second);
    assert_eq!(first, third);
}

/// A thread that has not used CUDA yet can free the copy of a constant. The
/// memory is freed, and no later product gets an error for it.
#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -p tensor-engine-cuda -- --ignored"]
fn another_thread_can_forget_a_constant() {
    let mut device = CachedDevice::new().unwrap();
    let (x, w) = ([1.0f32, 2.0], [1.0f32, 0.0, 0.0, 1.0]);
    let batch = |shape: &[usize], data| TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape.to_vec()),
        data: BufferView::from_slice(data),
        rows: 1,
        is_constant: true,
    };
    for i in 0..3 {
        let identity = [i; 16];
        let mut y = [0.0f32; 2];
        let output = &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [2]),
            data: MutableBufferView::from_slice(&mut y),
            rows: 1,
        };
        let (lhs, rhs) = (batch(&[2], &x), batch(&[2, 2], &w));
        assert!(device.matmul(&identity, &lhs, &rhs, output).unwrap());
        assert_eq!(y, x);
        std::thread::scope(|scope| scope.spawn(|| device.forget(&identity)).join()).unwrap();
        assert_eq!(device.cached_bytes(), 0);
    }
}

#[test]
#[ignore = "requires CUDA and cuBLAS"]
fn dense_graph_dispatch_respects_shape_and_budget() {
    use tensor_engine_runtime::DeviceSession;
    let mut graph = GraphBuilder::new();
    let x = graph.input(unknown(), Cardinality::PerRow);
    let w = graph.input(unknown(), Cardinality::Shared);
    let y = graph.matmul(x, w).unwrap();
    let graph = graph.finish([y]).unwrap();
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    assert!(gpu.has_cublas());
    let mut session = DeviceSession::new(&mut gpu);
    session.set_profiling(true);
    // Non-square products with incomplete column tiles and an odd reduction.
    let (k, n) = (257, 67);
    let weights: Vec<f32> = (0..k * n).map(|i| (i % 11) as f32 - 5.).collect();
    for (rows, constant, kernel) in [
        (1, false, "GEMV"),
        (
            13,
            false,
            if cfg!(te_rocm) {
                "rocblas_sgemm"
            } else {
                "cuBLAS_SGEMM"
            },
        ),
        (13, true, "MatMul"),
    ] {
        let stored = if constant { 1 } else { rows };
        let features: Vec<f32> = (0..k * stored).map(|i| (i % 7) as f32 - 3.).collect();
        let types = [
            TensorDescriptor::new(DType::Float32, [k]),
            TensorDescriptor::new(DType::Float32, [k, n]),
        ];
        let inputs = [
            TensorBatch {
                descriptor: types[0].clone(),
                rows,
                is_constant: constant,
                data: BufferView::from_slice(&features),
            },
            TensorBatch {
                descriptor: types[1].clone(),
                rows,
                is_constant: true,
                data: BufferView::from_slice(&weights),
            },
        ];
        let resolved = graph.resolve(&types).unwrap();
        let expected: Vec<f32> = (0..rows * n)
            .map(|i| {
                let offset = (i / n % stored) * k;
                (0..k)
                    .map(|j| features[offset + j] * weights[j * n + i % n])
                    .sum()
            })
            .collect();
        let bytes = 4 * (features.len() + weights.len() + expected.len());
        for (budget, name) in [(bytes, Some(kernel)), (bytes - 1, None)] {
            let mut result = vec![f32::NAN; expected.len()];
            let mut outputs = [TensorBatchOutput {
                descriptor: resolved.output_descriptors()[0].clone(),
                rows,
                data: MutableBufferView::from_slice(&mut result),
            }];
            session
                .execute(&resolved, &inputs, &[], &mut outputs, budget)
                .unwrap();
            assert_eq!(result, expected);
            assert_eq!(session.profile()[0].kernel, name);
            assert_eq!(session.profile()[0].on_device, name.is_some());
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn prefetch_respects_host_capacity_and_reuses_slots_after_fanout() {
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (per_row y Float32) (per_row h Float32)
        (let* ((a (add x x)) (b (add y y)) (p (add a h)) (q (add b h)) (z (add a b)))
        (output (add p q) z)))"
            .parse()
            .unwrap();
    let desc = TensorDescriptor::new(DType::Float32, [17]);
    let resolved = graph
        .resolve(&[desc.clone(), desc.clone(), desc.clone()])
        .unwrap();
    let mut device = tensor_engine_cuda::Device::new().unwrap();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut device);
    session.set_host_inputs([2]);
    session.set_branch_overlap(true);
    for (trial, count) in [2, 1, 0, 2].into_iter().enumerate() {
        let t = trial as f32;
        let data = [[t; 17], [3.; 17], [4.; 17]];
        let inputs = data.each_ref().map(|a| TensorBatch {
            descriptor: desc.clone(),
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(a),
        });
        let mut result = [[f32::NAN; 17]; 2];
        let mut outputs = result.each_mut().map(|a| TensorBatchOutput {
            descriptor: desc.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(a),
        });
        session.set_prefetch_limit(count * 68);
        session
            .execute(&resolved, &inputs, &[], &mut outputs, 4096)
            .unwrap();
        assert_eq!(result, [[2. * t + 14.; 17], [2. * t + 6.; 17]]);
        assert_eq!(session.resources().prefetched_bytes, count * 68);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn softmax_weighted_sum_streams_through_odd_weight_strips() {
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (shared w Float32) (output (matmul (softmax x) w)))"
            .parse()
            .unwrap();
    let k = 4099;
    let n = 7;
    let x = (0..2 * k)
        .map(|i| ((i * 17) % 19) as f32 - 10.)
        .collect::<Vec<_>>();
    let w = (0..n * k)
        .map(|i| (i % 31) as f32 / 32.)
        .collect::<Vec<_>>();
    let args = [
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [k]),
            rows: 2,
            data: BufferView::from_slice(&x),
            is_constant: false,
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [k, n]),
            rows: 2,
            data: BufferView::from_slice(&w),
            is_constant: true,
        },
    ];
    let graph = graph
        .resolve(&args.each_ref().map(|a| a.descriptor.clone()))
        .unwrap();
    let mut device = tensor_engine_cuda::Device::new().unwrap();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut device);
    let mut out = vec![f32::NAN; 2 * n];
    let stats = session
        .execute_streaming(
            &graph,
            &args,
            &[None, Some([3; 16])],
            &mut [TensorBatchOutput {
                descriptor: graph.output_descriptors()[0].clone(),
                rows: 2,
                data: MutableBufferView::from_slice(&mut out),
            }],
            8192,
        )
        .unwrap();
    assert_eq!(stats.summary_passes, 6);
    assert!(stats.peak_bytes <= 8192 && stats.uploaded_bytes >= 2 * w.len() * 4);
    for (input, result) in x.chunks_exact(k).zip(out.chunks_exact(n)) {
        let z = input.iter().map(|&v| (v as f64).exp()).sum::<f64>();
        for (j, &y) in result.iter().enumerate() {
            let expected = input
                .iter()
                .enumerate()
                .map(|(i, &v)| (v as f64).exp() * w[i * n + j] as f64)
                .sum::<f64>()
                / z;
            assert!((y as f64 - expected).abs() < 1e-5);
        }
    }
}

#[test]
#[ignore = "needs CUDA and cuBLAS"]
fn contraction_keeps_partial_results_on_device() {
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    assert!(gpu.has_cublas());
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
    session.set_k_tiling(true);
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))"
            .parse()
            .unwrap();
    let (m, k, n) = (3, 37, 19);
    let types = [vec![k], vec![k, n]].map(|s| TensorDescriptor::new(DType::Float32, s));
    let g = graph.resolve(&types).unwrap();
    let values =
        [m * k, k * n].map(|len| (0..len).map(|v| (v % 13) as f32 - 6.).collect::<Vec<_>>());
    let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows: m,
        is_constant: i == 1,
        data: BufferView::from_slice(&values[i]),
    });
    let mut model = tensor_engine_runtime::CostModel::default();
    model.k_panel_compute(1, 100, 2);
    model.k_panel_staging(1024, 1, 1, 1);
    model.k_panel_upload(1024, 100);
    model.k_panel_allocation(1024, 10000);
    session.set_cost_model(Some(std::sync::Arc::new(model)));
    for (budget, preference, pipeline) in [
        (1024, None, false),
        (1024, Some(true), true),
        (1024, None, true),
        (1024, Some(false), false),
        (96, Some(true), true),
    ] {
        if let Some(enabled) = preference {
            session.set_k_pipeline(enabled);
        } else {
            session.set_k_pipeline_auto();
        }

        let mut result = vec![0f32; m * n];
        let s = session
            .execute_streaming(
                &g,
                &inputs,
                &[],
                &mut [TensorBatchOutput {
                    descriptor: g.output_descriptors()[0].clone(),
                    rows: m,
                    data: MutableBufferView::from_slice(&mut result),
                }],
                budget,
            )
            .unwrap();
        assert!(s.peak_bytes <= budget);
        assert_eq!(s.downloaded_bytes, m * n * 4);
        if budget == 1024 {
            assert_eq!(session.resources().k_pipelines, usize::from(pipeline));
            assert_eq!(
                s.peak_bytes,
                4 * (m * n + (m + n) * if pipeline { 8 } else { 9 })
            );
            assert_eq!(s.tiles, 1);
            assert_eq!(s.uploaded_bytes, 4 * (m * k + k * n));
        }
        for (i, v) in result.iter().enumerate() {
            assert_eq!(
                *v,
                (0..k)
                    .map(|p| values[0][i / n * k + p] * values[1][p * n + i % n])
                    .sum::<f32>()
            );
        }
    }

    // Exercise all three ragged axes and reuse the same pinned slots.
    use tensor_engine_runtime::Device;
    let mut result = vec![0u8; 4 * m * n];
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    for depth in [7, 4, 9] {
        let (up, peak) = gpu
            .pipeline_contraction(
                [m, k, n],
                [2, depth, 7],
                &values[0],
                &values[1],
                &mut result,
            )
            .unwrap()
            .unwrap();
        assert_eq!(up, 4 * k * (m * 3 + n * 2));
        assert_eq!(peak, 4 * (14 + 2 * (depth / 2) * 9));
        for (i, b) in result.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(
                f32::from_ne_bytes(*b),
                (0..k)
                    .map(|p| values[0][i / n * k + p] * values[1][p * n + i % n])
                    .sum::<f32>()
            );
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU with cuBLAS"]
fn double_panels_accumulate_on_device() {
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    assert!(gpu.has_cublas());
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float64) (shared w Float64) (output (matmul x w)))"
            .parse()
            .unwrap();
    let low = 2f64.powi(-40);
    for (rows, m, k, n, budget, split_k) in [
        (1, 1, 3, 1, 24, true),
        (3, 2, 131, 5, 768, true),
        (3, 2, 131, 5, 3000, false),
    ] {
        let types = [vec![m, k], vec![k, n]].map(|s| TensorDescriptor::new(DType::Float64, s));
        let g = graph.resolve(&types).unwrap();
        let values = if k == 3 {
            [vec![1.; 3], vec![1., low, -1.]]
        } else {
            [
                (0..rows * m * k).map(|i| (i % 7) as f64 + low).collect(),
                (0..k * n).map(|i| (i % 9) as f64 - 4.).collect(),
            ]
        };
        let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
            descriptor: types[i].clone(),
            rows,
            is_constant: i == 1,
            data: BufferView::from_slice(&values[i]),
        });
        let mut expected = vec![0.; rows * m * n];
        execute(
            &g,
            &inputs,
            &mut [TensorBatchOutput {
                descriptor: g.output_descriptors()[0].clone(),
                rows,
                data: MutableBufferView::from_slice(&mut expected),
            }],
        )
        .unwrap();
        if k != 3 {
            assert!(expected.iter().any(|&v| v != f64::from(v as f32)));
        }
        let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
        session.set_matmul_tiling(true);
        session.set_k_tiling(split_k);
        session.set_k_pipeline(true);
        let mut result = vec![f64::NAN; rows * m * n];
        let mut outputs = [TensorBatchOutput {
            descriptor: g.output_descriptors()[0].clone(),
            rows,
            data: MutableBufferView::from_slice(&mut result),
        }];
        if split_k {
            let s = session
                .execute_streaming(&g, &inputs, &[], &mut outputs, budget)
                .unwrap();
            assert!(s.peak_bytes <= budget);
            assert!(s.uploaded_bytes >= 8 * (rows * m * k + k * n));
            assert_eq!(s.downloaded_bytes, 8 * rows * m * n);
            if k == 3 {
                assert_eq!(s.peak_bytes, 24);
                assert_eq!(s.uploaded_bytes, 48);
                assert_eq!(expected, [low]);
            }
        } else {
            session
                .execute(&g, &inputs, &[], &mut outputs, budget)
                .unwrap();
            let s = session.resources();
            assert!(s.peak_bytes <= budget);
            assert_eq!(s.downloaded_bytes, 8 * rows * m * n);
        }
        assert_eq!(session.resources().k_pipelines, 0);
        assert_eq!(result, expected);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn host_input_events_order_changing_inputs_across_budgets() {
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
    session.set_branch_overlap(true);
    let graph: tensor_engine_ir::Graph = "(graph (per_row x Float32) (per_row y Float32)
        (per_row z Float32) (let* ((a (add x x)) (b (add y z))) (output (add a b))))"
        .parse()
        .unwrap();
    for n in [17, 786437, 31] {
        let types = std::array::from_fn::<_, 3, _>(|_| TensorDescriptor::new(DType::Float32, [n]));
        let g = graph.resolve(&types).unwrap();
        let mut result = vec![0f32; n];
        for step in 1..=4 {
            let data = [
                vec![step as f32; n],
                vec![step as f32 + 5.; n],
                (0..n).map(|i| (i % 31) as f32).collect(),
            ];
            let inputs = std::array::from_fn::<_, 3, _>(|i| TensorBatch {
                descriptor: types[i].clone(),
                rows: 1,
                is_constant: false,
                data: BufferView::from_slice(&data[i]),
            });
            let limit = if step % 2 == 1 { 8 * n } else { 4 * n };
            session.set_input_prefetch_limit(limit);
            session
                .execute(
                    &g,
                    &inputs,
                    &[],
                    &mut [TensorBatchOutput {
                        descriptor: types[0].clone(),
                        rows: 1,
                        data: MutableBufferView::from_slice(&mut result),
                    }],
                    16 * n,
                )
                .unwrap();
            let stats = session.resources();
            assert_eq!(stats.prefetched_input_bytes, limit);
            assert_eq!(stats.uploaded_bytes, 12 * n);
            assert_eq!(stats.downloaded_bytes, 4 * n);
            assert_eq!(stats.peak_bytes, 16 * n);
            assert!(
                result
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == (step * 3 + 5 + i % 31) as f32)
            );
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn shared_weights_cancel_after_submission_and_release_last_owner() {
    use std::{cell::Cell, rc::Rc};
    use tensor_engine_core::{ErrorCode, TensorError};
    use tensor_engine_cuda::GraphBuffer;
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{Device, DeviceOp, ModelRequest, SharedModelCache};

    // Count actual live backend handles independently of pool accounting.
    struct Tracked(GraphBuffer, Rc<()>);
    struct Probe<'a> {
        gpu: tensor_engine_cuda::Device,
        handles: Rc<()>,
        submissions: usize,
        drains: Rc<Cell<usize>>,
        request: &'a ModelRequest,
    }
    impl Device for Probe<'_> {
        type Buffer = Tracked;
        fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
            self.gpu.workspace(op)
        }
        fn upload(&mut self, data: BufferView<'_>) -> Result<Tracked, TensorError> {
            Ok(Tracked(
                Device::upload(&mut self.gpu, data)?,
                self.handles.clone(),
            ))
        }
        fn download(&mut self, b: &Tracked, data: &mut [u8]) -> Result<(), TensorError> {
            assert!(Rc::ptr_eq(&b.1, &self.handles));
            Device::download(&mut self.gpu, &b.0, data)
        }
        fn compute(
            &mut self,
            op: &DeviceOp<'_>,
            inputs: &[&Tracked],
        ) -> Result<Tracked, TensorError> {
            let buffers = inputs.iter().map(|b| &b.0).collect::<Vec<_>>();
            let output = self.gpu.enqueue(op, &buffers)?;
            self.submissions += 1;
            if self.submissions == 4 {
                assert!(self.request.cancel());
            }
            Ok(Tracked(output, self.handles.clone()))
        }
        fn finish(&mut self) -> Result<(), TensorError> {
            self.drains.set(self.drains.get() + 1);
            self.gpu.finish()
        }
    }
    let handles = Rc::new(());
    let drains = Rc::new(Cell::new(0));
    let cancel = ModelRequest::default();
    let device = Probe {
        gpu: tensor_engine_cuda::Device::new().unwrap(),
        handles: handles.clone(),
        drains: drains.clone(),
        submissions: 0,
        request: &cancel,
    };
    let mut pool = SharedModelCache::new(device, 4096);
    let graph:Graph="(graph (per_row x Float32) (shared w Float32) (shared v Float32) (output (add (add x w) v)))".parse().unwrap();
    let types = [0; 3].map(|_| TensorDescriptor::new(DType::Float32, [64]));
    let g = graph.resolve(&types).unwrap();
    let mut call = |id: u8, request: &ModelRequest| {
        let values = [[1f32; 64], [2.; 64], [id as f32; 64]];
        let inputs = std::array::from_fn::<_, 3, _>(|i| TensorBatch {
            descriptor: types[i].clone(),
            rows: 1,
            is_constant: i != 0,
            data: BufferView::from_slice(&values[i]),
        });
        let mut out = [0f32; 64];
        let stats = pool.execute_cancellable(
            id.into(),
            1024,
            &g,
            &inputs,
            &[None, Some([0; 16]), Some([id; 16])],
            &mut [TensorBatchOutput {
                descriptor: types[0].clone(),
                data: MutableBufferView::from_slice(&mut out),
                rows: 1,
            }],
            request,
        )?;
        assert_eq!(out, [3. + id as f32; 64]);
        Ok::<_, TensorError>(stats)
    };
    let first = ModelRequest::default();
    assert_eq!(call(1, &first).unwrap().uploaded_bytes, 768);
    assert!(!first.cancel());
    assert_eq!(call(2, &cancel).unwrap_err().code(), ErrorCode::Cancelled);
    assert_eq!(drains.get(), 2);
    assert_eq!(Rc::strong_count(&handles), 4); // observer, probe and two weights
    assert_eq!(
        call(1, &ModelRequest::default())
            .unwrap()
            .matched_weight_bytes,
        512
    );
    assert_eq!(
        call(3, &ModelRequest::default()).unwrap().uploaded_bytes,
        512
    );
    assert_eq!(pool.bytes(), 768);
    pool.release(1);
    assert_eq!(pool.bytes(), 512);
    assert_eq!(Rc::strong_count(&handles), 4);
    pool.release(3);
    assert_eq!(pool.bytes(), 0);
    assert_eq!(Rc::strong_count(&handles), 2);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn row_graph_failed_replacement_preserves_the_previous_executable() {
    use cudarc::driver::CudaContext;
    use tensor_engine_core::{ErrorCode, TensorError};
    use tensor_engine_cuda::RowGraphs;
    let ctx = CudaContext::new(0).unwrap();
    // SAFETY: a single private stream orders all copies and graph launches.
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream().unwrap();
    let mut source = stream.clone_htod(&[7u32]).unwrap();
    let mut dst = stream.alloc_zeros::<u32>(1).unwrap();
    stream.synchronize().unwrap();
    let mut graphs = RowGraphs::default();
    graphs
        .capture(1, &stream, || {
            stream.memcpy_dtod(&source, &mut dst).unwrap();
            Ok(())
        })
        .unwrap();
    assert!(
        graphs
            .capture(1, &stream, || {
                stream.memset_zeros(&mut dst).unwrap();
                Err(TensorError::new(ErrorCode::Internal, "submission failed"))
            })
            .is_err()
    );
    assert_eq!(graphs.count(), 1);
    for value in [7, 93] {
        stream.memcpy_htod(&[value], &mut source).unwrap();
        // SAFETY: input and output allocations live through the readback.
        unsafe { graphs.launch(1).unwrap() };
        assert_eq!(stream.clone_dtoh(&dst).unwrap(), [value]);
    }
}
