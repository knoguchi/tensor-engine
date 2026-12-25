//! The runtime with the cached CUDA device, against the CPU. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MatmulAccelerator, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor,
};
use tensor_engine_cuda::CachedDevice;
use tensor_engine_ir::{Cardinality, GraphBuilder, ShapeConstraint, TensorType};
use tensor_engine_runtime::{execute, execute_with};

fn unknown() -> TensorType {
    TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Unknown,
    }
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
