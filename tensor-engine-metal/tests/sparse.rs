//! Resident CSR times dense Float32 with a CPU reference.
#![cfg(target_os = "macos")]
use tensor_engine_core::{
    BufferView, ErrorCode, MutableBufferView,
    sparse::{Coo, Csr, Duplicates},
};
use tensor_engine_metal::{Device, GraphBuffer};
use tensor_engine_runtime::Device as Backend;

fn read(device: &mut Device, result: &GraphBuffer, count: usize) -> Vec<f32> {
    let mut data = vec![f32::NAN; count];
    device
        .download_output(result, &mut MutableBufferView::from_slice(&mut data))
        .unwrap();
    data
}

#[test]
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
    gpu.trace_graph_memory();
    let sparse = gpu.upload_csr(&a).unwrap();
    assert_eq!(
        gpu.graph_memory(),
        (a.storage_bytes() as u64, 0, a.storage_bytes())
    );
    assert_eq!(sparse.storage_bytes(), a.storage_bytes());
    for width in [1, 17, 257] {
        let data: Vec<f32> = (0..a.cols() * width)
            .map(|i| ((i * 37 % 103) as f32 - 51.) / 29.)
            .collect();
        let expected = tensor_engine_cpu::sparse::matmul(&a, &data, width).unwrap();
        let rhs = Backend::upload(&mut gpu, BufferView::from_slice(&data)).unwrap();
        let before = gpu.dispatch_count();
        let (up, down, _) = gpu.graph_memory();
        let output = gpu.sparse_matmul(&sparse, &rhs, width).unwrap();
        assert_eq!(gpu.dispatch_count(), before + 1);
        assert_eq!(
            gpu.graph_memory(),
            (
                up,
                down,
                a.storage_bytes() + 4 * (data.len() + expected.len())
            )
        );
        assert_eq!(read(&mut gpu, &output, expected.len()), expected);
        assert_eq!(read(&mut gpu, &rhs, data.len()), data);
    }
}

#[test]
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
fn reject_malformed_rhs_and_cross_queue_use() {
    let mut gpu = Device::new().unwrap();
    let a = gpu
        .upload_csr(&Csr::new(1, 2, &[0, 1], &[1], &[2.], Duplicates::Reject).unwrap())
        .unwrap();
    let rhs = Backend::upload(&mut gpu, BufferView::from_slice(&[4f32, 5.])).unwrap();
    let short = Backend::upload(&mut gpu, BufferView::from_slice(&[0u8; 7])).unwrap();
    let mut other = Device::new().unwrap();
    let foreign = Backend::upload(&mut other, BufferView::from_slice(&[4f32, 5.])).unwrap();
    let before = gpu.dispatch_count();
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
    assert_eq!(gpu.dispatch_count(), before);
}
