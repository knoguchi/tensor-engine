//! Metal storage views and the sparse windows used to compact resident indices.
#![cfg(target_os = "macos")]
use std::sync::Arc;
use tensor_engine_core::{BufferView, ErrorCode, MutableBufferView};
use tensor_engine_metal::Device;
use tensor_engine_runtime::{Device as Backend, ResidentSlice};

#[test]
#[allow(clippy::arc_with_non_send_sync)]
fn compact_sparse_view_after_invalid_input() {
    let mut gpu = Device::new().unwrap();
    gpu.trace_graph_memory();
    let ids = [
        u32::MAX,
        u32::MAX - 1,
        8192,
        31,
        8191,
        31,
        16384,
        8192,
        u32::MAX,
    ];
    let buffer = Arc::new(Backend::upload(&mut gpu, BufferView::from_slice(&ids)).unwrap());
    let Some(ResidentSlice::View(view)) = gpu.resident_slice(&buffer, 4..32).unwrap() else {
        panic!("expected an aligned view");
    };
    let limit = u32::MAX as usize;
    let mut other = Device::new().unwrap();
    for (device, count) in [(&mut other, 7), (&mut gpu, 8)] {
        assert_eq!(
            device
                .compact_indices(&view, count, limit)
                .err()
                .unwrap()
                .code(),
            ErrorCode::InvalidBuffer,
        );
    }
    assert_eq!(
        gpu.compact_indices(&buffer, ids.len(), limit)
            .err()
            .unwrap()
            .code(),
        ErrorCode::IndexOutOfRange,
    );
    drop(buffer);
    let (_, before, _) = gpu.graph_memory();
    let (unique, ranks) = gpu.compact_indices(&view, 7, limit).unwrap();
    assert_eq!(unique, [31, 8191, 8192, 16384, u32::MAX - 1]);
    assert_eq!(gpu.graph_memory().1 - before, 24);
    let mut values = [u32::MAX; 7];
    gpu.download_output(&ranks, &mut MutableBufferView::from_slice(&mut values))
        .unwrap();
    assert_eq!(values, [4, 2, 0, 1, 0, 3, 2]);
}
