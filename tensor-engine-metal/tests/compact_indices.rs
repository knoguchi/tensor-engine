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

#[test]
fn pack_and_scatter_preserve_rows_and_only_download_count() {
    let mut gpu = Device::new().unwrap();
    gpu.trace_graph_memory();
    let ranks: Vec<u32> = (0..517).map(|i| i % 7).collect();
    let values: Vec<u32> = (0..517 * 3).map(|i| 0x7fc00000 + i).collect();
    let ids = Backend::upload(&mut gpu, BufferView::from_slice(&ranks)).unwrap();
    let input = Backend::upload(&mut gpu, BufferView::from_slice(&values)).unwrap();
    let mut out = gpu.weight_bank(values.len() * 4).unwrap();
    let expected = ranks.iter().filter(|&&id| (2..5).contains(&id)).count();
    let before = gpu.graph_memory();
    let (n, packed, local, positions) = gpu.pack_rows(&input, &ids, ranks.len(), 2..5).unwrap();
    assert_eq!(n, expected);
    assert_eq!(gpu.selection_bytes(&packed), Some(n * 12));
    assert_eq!(gpu.selection_bytes(&positions), Some(n * 4));
    gpu.scatter_rows(&mut out, &positions, &packed, n).unwrap();
    let after = gpu.graph_memory();
    assert_eq!((after.0 - before.0, after.1 - before.1), (0, 4));

    let mut actual = vec![0u32; values.len()];
    gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut actual))
        .unwrap();
    for (i, &id) in ranks.iter().enumerate() {
        let range = 3 * i..3 * i + 3;
        if (2..5).contains(&id) {
            assert_eq!(actual[range.clone()], values[range]);
        } else {
            assert_eq!(actual[range], [0; 3]);
        }
    }
    let mut bad: Vec<_> = (0..n as u32).collect();
    bad[n - 1] = ranks.len() as u32;
    let invalid = Backend::upload(&mut gpu, BufferView::from_slice(&bad)).unwrap();
    let mut result = gpu.weight_bank(ranks.len() * 4).unwrap();
    assert_eq!(
        gpu.scatter_rows(&mut result, &invalid, &local, n)
            .unwrap_err()
            .code(),
        ErrorCode::IndexOutOfRange
    );
    gpu.scatter_rows(&mut result, &positions, &local, n)
        .unwrap();
    let mut actual = vec![0u32; ranks.len()];
    gpu.download_output(&result, &mut MutableBufferView::from_slice(&mut actual))
        .unwrap();
    for (i, &id) in ranks.iter().enumerate() {
        if (2..5).contains(&id) {
            assert_eq!(actual[i], id - 2);
        }
    }
}
