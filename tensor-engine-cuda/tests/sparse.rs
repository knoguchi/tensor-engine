//! Resident CSR times dense Float32 with a CPU reference.
#![cfg(target_os = "linux")]
use tensor_engine_core::{
    BufferView, ErrorCode, MutableBufferView,
    sparse::{Coo, Csr, Duplicates},
};
use tensor_engine_cuda::{Device, GraphBuffer};
use tensor_engine_runtime::Device as Backend;

fn read(device: &mut Device, result: &GraphBuffer, count: usize) -> Vec<f32> {
    let mut data = vec![f32::NAN; count];
    device
        .download_output(result, &mut MutableBufferView::from_slice(&mut data))
        .unwrap();
    data
}

#[test]
#[ignore = "requires CUDA"]
fn unsorted_coo_and_duplicate_entries_match_cpu() {
    let a = Coo::new(
        4,
        5,
        &[3, 0, 0, 3, 2, 0],
        &[2, 4, 0, 2, 4, 1],
        &[-1., 0.2, 0.3, 1.5, 0.7, -2.3],
    )
    .unwrap()
    .to_csr(Duplicates::Sum)
    .unwrap();
    let mut gpu = Device::new().unwrap();
    let sparse = gpu.upload_csr(&a).unwrap();
    assert_eq!(sparse.storage_bytes(), a.storage_bytes());
    for width in [1, 17, 257] {
        let data: Vec<f32> = (0..a.cols() * width)
            .map(|i| ((i * 37 % 103) as f32 - 51.) / 29.)
            .collect();
        let expected = tensor_engine_cpu::sparse::matmul(&a, &data, width).unwrap();
        let rhs = Backend::upload(&mut gpu, BufferView::from_slice(&data)).unwrap();
        let output = gpu.sparse_matmul(&sparse, &rhs, width).unwrap();
        assert_eq!(read(&mut gpu, &output, expected.len()), expected);
        assert_eq!(read(&mut gpu, &rhs, data.len()), data);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn empty_rows_skip_nonfinite_inputs_and_results_chain() {
    let mut gpu = Device::new().unwrap();
    let zero = Csr::new(3, 2, &[0, 0, 0, 0], &[], &[], Duplicates::Reject).unwrap();
    let sparse = gpu.upload_csr(&zero).unwrap();
    assert_eq!(sparse.storage_bytes(), 16);
    let rhs =
        Backend::upload(&mut gpu, BufferView::from_slice(&[f32::NAN, f32::INFINITY])).unwrap();
    let out = gpu.sparse_matmul(&sparse, &rhs, 1).unwrap();
    assert_eq!(read(&mut gpu, &out, 3), [0.; 3]);

    let swap = gpu
        .upload_csr(&Csr::new(2, 2, &[0, 1, 2], &[1, 0], &[1., 1.], Duplicates::Reject).unwrap())
        .unwrap();
    let rhs = Backend::upload(&mut gpu, BufferView::from_slice(&[3f32, 4., 5., 6.])).unwrap();
    let mid = gpu.sparse_matmul(&swap, &rhs, 2).unwrap();
    let out = gpu.sparse_matmul(&swap, &mid, 2).unwrap();
    drop((mid, swap, rhs));
    assert_eq!(read(&mut gpu, &out, 4), [3., 4., 5., 6.]);
}

#[test]
#[ignore = "requires CUDA"]
fn reject_malformed_rhs_and_cross_queue_use() {
    let mut gpu = Device::new().unwrap();
    let a = gpu
        .upload_csr(&Csr::new(1, 2, &[0, 1], &[1], &[2.], Duplicates::Reject).unwrap())
        .unwrap();
    let rhs = Backend::upload(&mut gpu, BufferView::from_slice(&[4f32, 5.])).unwrap();
    let short = Backend::upload(&mut gpu, BufferView::from_slice(&[0u8; 7])).unwrap();
    let mut other = Device::new().unwrap();
    let foreign = Backend::upload(&mut other, BufferView::from_slice(&[4f32, 5.])).unwrap();
    for (input, width, code) in [
        (&rhs, 0, ErrorCode::ShapeMismatch),
        (&rhs, 2, ErrorCode::ShapeMismatch),
        (&rhs, usize::MAX, ErrorCode::SizeOverflow),
        (&short, 1, ErrorCode::InvalidBuffer),
        (&foreign, 1, ErrorCode::InvalidBuffer),
    ] {
        assert_eq!(
            gpu.sparse_matmul(&a, input, width).err().unwrap().code(),
            code
        );
    }
    assert_eq!(
        other.sparse_matmul(&a, &foreign, 1).err().unwrap().code(),
        ErrorCode::InvalidBuffer
    );
}

#[test]
#[ignore = "requires CUDA"]
fn partial_warps_and_long_rows() {
    let mut gpu = Device::new().unwrap();
    let cols: Vec<u32> = (0..67).rev().collect();
    let a = Csr::new(
        5,
        67,
        &[0, 0, 67, 67, 67, 67],
        &cols,
        &[0.5; 67],
        Duplicates::Reject,
    )
    .unwrap();
    let sparse = gpu.upload_csr(&a).unwrap();
    for n in [1, 31, 32, 33, 65] {
        let x: Vec<_> = (0..67 * n).map(|i| (i % 113) as f32).collect();
        let rhs = Backend::upload(&mut gpu, BufferView::from_slice(&x)).unwrap();
        let y = gpu.sparse_matmul(&sparse, &rhs, n).unwrap();
        assert_eq!(
            read(&mut gpu, &y, 5 * n),
            tensor_engine_cpu::sparse::matmul(&a, &x, n).unwrap()
        );
    }
}
