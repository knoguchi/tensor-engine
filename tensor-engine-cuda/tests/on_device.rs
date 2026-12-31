#![cfg(any(target_os = "linux", te_rocm))]
//! Products between buffers in device memory, compared with the CPU.

use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
use tensor_engine_core::{
    BufferView, DType, Encoding, ErrorCode, MatmulAccelerator, MutableBufferView, Q8Block,
    TensorBatch, TensorBatchOutput, TensorDescriptor, infer_matmul,
};
use tensor_engine_cuda::{CachedDevice, DeviceProduct, Scalar};

fn compare<T: Scalar + Default + Into<f64> + From<i8>>(
    device: &mut CachedDevice,
    dtype: DType,
    lhs_shape: &[usize],
    rows: usize,
    m: usize,
    key: u8,
) {
    let n = *lhs_shape.last().unwrap();
    let lhs = TensorDescriptor::new(dtype, lhs_shape.to_vec());
    let rhs = TensorDescriptor::new(dtype, [n, m]);
    let out = infer_matmul(&lhs, &rhs).unwrap();
    let size = lhs_shape.iter().product::<usize>();
    // Small integers, so that the sums are exact on both sides.
    let x: Vec<T> = (0..rows * size)
        .map(|i| T::from((i * 37 % 15) as i8 - 7))
        .collect();
    let w: Vec<T> = (0..n * m)
        .map(|i| T::from((i * 53 % 13) as i8 - 6))
        .collect();
    let out_len = rows * out.shape.iter().product::<usize>();
    let matrix = TensorBatch {
        descriptor: rhs,
        data: BufferView::from_slice(&w),
        rows,
        is_constant: true,
    };

    let mut cpu = vec![T::default(); out_len];
    tensor_engine_cpu::matmul(
        &TensorBatch {
            descriptor: lhs.clone(),
            data: BufferView::from_slice(&x),
            rows,
            is_constant: false,
        },
        &matrix,
        &mut TensorBatchOutput {
            descriptor: out.clone(),
            data: MutableBufferView::from_slice(&mut cpu),
            rows,
        },
    )
    .unwrap();

    // Not the stream of the device.
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let x_device = stream.clone_htod(&x).unwrap();
    let mut y_device = stream.alloc_zeros::<T>(out_len).unwrap();
    {
        let (x_data, _x) = x_device.device_ptr(&stream);
        let (y_data, _y) = y_device.device_ptr_mut(&stream);
        let product = DeviceProduct {
            lhs: &lhs,
            lhs_data: x_data,
            lhs_bytes: size_of_val(&x[..]),
            output: &out,
            output_data: y_data,
            output_bytes: out_len * size_of::<T>(),
            rows,
        };
        // SAFETY: the buffers outlive the stream's work, which `clone_dtoh` waits for.
        unsafe { device.matmul_on_device(&[key; 16], &product, &matrix, stream.cu_stream()) }
            .unwrap();
    }
    let gpu = stream.clone_dtoh(&y_device).unwrap();
    let different = gpu
        .iter()
        .zip(&cpu)
        .position(|(&g, &c)| Into::<f64>::into(g) != Into::<f64>::into(c));
    assert_eq!(
        different, None,
        "{dtype:?} {lhs_shape:?} x {m}, {rows} rows"
    );
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -p tensor-engine-cuda -- --ignored"]
fn device_products_match_the_cpu() {
    let mut device = CachedDevice::new().unwrap();
    for (key, (shape, rows, m)) in [
        (&[3usize][..], 1usize, 2usize),
        (&[65], 37, 19),
        (&[4, 33], 21, 7),
        (&[128], 5000, 16),
        // More rows than one launch of the kernels takes.
        (&[2], 1_100_000, 1),
    ]
    .into_iter()
    .enumerate()
    {
        compare::<f32>(&mut device, DType::Float32, shape, rows, m, key as u8);
        compare::<f64>(&mut device, DType::Float64, shape, rows, m, 100 + key as u8);
        // Again, with the matrix that the device has.
        compare::<f32>(&mut device, DType::Float32, shape, rows, m, key as u8);
    }
    let before = device.cached_bytes();
    device.forget(&[1; 16]);
    assert_eq!(device.cached_bytes(), before - 65 * 19 * 4);
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -p tensor-engine-cuda -- --ignored"]
fn wrong_sizes_are_errors() {
    let mut device = CachedDevice::new().unwrap();
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let memory = stream.alloc_zeros::<f32>(8).unwrap();
    let (data, _guard) = memory.device_ptr(&stream);
    let lhs = TensorDescriptor::new(DType::Float32, [2]);
    let w = [1.0f32; 4];
    let matrix = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2, 2]),
        data: BufferView::from_slice(&w),
        rows: 2,
        is_constant: true,
    };
    let product = DeviceProduct {
        lhs: &lhs,
        lhs_data: data,
        lhs_bytes: 12,
        output: &lhs,
        output_data: data + 16,
        output_bytes: 16,
        rows: 2,
    };
    // SAFETY: the call fails before it uses the memory.
    let result =
        unsafe { device.matmul_on_device(&[1; 16], &product, &matrix, stream.cu_stream()) };
    assert_eq!(result.unwrap_err().code(), ErrorCode::InvalidBuffer);
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -p tensor-engine-cuda -- --ignored"]
fn other_weights_are_rejected_before_the_upload() {
    let mut device = CachedDevice::new().unwrap();
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let memory = stream.alloc_zeros::<f32>(34).unwrap();
    let (data, _guard) = memory.device_ptr(&stream);
    let lhs = TensorDescriptor::new(DType::Float32, [32]);
    let output = TensorDescriptor::new(DType::Float32, [2]);
    let blocks = [Q8Block {
        scale: [0, 0x3c],
        values: [1; 32],
    }; 2];
    let bytes = [1i8; 64];
    for (descriptor, weights) in [
        (
            TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [32, 2]),
            BufferView::from_slice(&blocks),
        ),
        (
            TensorDescriptor::new(DType::Int8, [32, 2]),
            BufferView::from_slice(&bytes),
        ),
    ] {
        let matrix = TensorBatch {
            descriptor,
            data: weights,
            rows: 1,
            is_constant: true,
        };
        let product = DeviceProduct {
            lhs: &lhs,
            lhs_data: data,
            lhs_bytes: 128,
            output: &output,
            output_data: data + 128,
            output_bytes: 8,
            rows: 1,
        };
        // SAFETY: the call fails before it uses the memory.
        let result =
            unsafe { device.matmul_on_device(&[1; 16], &product, &matrix, stream.cu_stream()) };
        assert_eq!(result.unwrap_err().code(), ErrorCode::UnsupportedDType);
        assert_eq!(device.cached_bytes(), 0);
    }
}
