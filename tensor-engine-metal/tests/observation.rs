//! An observed prefix must be independent of later commits and their errors.
#![cfg(target_os = "macos")]
#![allow(
    clippy::arc_with_non_send_sync,
    reason = "Resident chains pin buffers with Arc on the submitting thread"
)]
use std::sync::Arc;
use tensor_engine_core::{BufferView, DType, ErrorCode, TensorDescriptor};
use tensor_engine_ir::Graph;
use tensor_engine_metal::{Device, GraphBuffer};
use tensor_engine_runtime::{
    Device as Backend, DeviceOp, ObservationDevice, Operand, ResidentSlice,
};

fn gather(gpu: &mut Device, idx: u32) -> Arc<GraphBuffer> {
    let graph: Graph = "(graph (per_row x Float32) (per_row i UInt32) (output (gather x i 0)))"
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [3]),
        TensorDescriptor::new(DType::UInt32, [2]),
    ];
    let g = graph.resolve(&types).unwrap();
    let operands = types.each_ref().map(|descriptor| Operand {
        descriptor,
        offset: 0,
        is_constant: false,
        is_converted: false,
    });
    let id = graph.outputs()[0];
    let op = DeviceOp {
        id,
        node: g.node(id),
        operands: &operands,
        output: &TensorDescriptor::new(DType::Float32, [2]),
        rows: 1,
    };
    let x = Backend::upload(gpu, BufferView::from_slice(&[1f32, 2., 3.])).unwrap();
    let i = Backend::upload(gpu, BufferView::from_slice(&[0, idx])).unwrap();
    Arc::new(gpu.enqueue(&op, &[&x, &i]).unwrap())
}

#[test]
fn only_the_prefix_is_checked_even_across_automatic_commits() {
    let mut gpu = Device::new().unwrap();
    gpu.trace_graph_memory();
    for count in [1, 8, 17] {
        let src = gather(&mut gpu, 2);
        let Some(ResidentSlice::View(view)) = gpu.resident_slice(&src, 4..8).unwrap() else {
            panic!("expected a view")
        };
        let ticket = gpu.stage_observation(&Arc::new(view)).unwrap();
        drop(src);
        for _ in 0..count {
            gather(&mut gpu, 42);
        }
        assert_eq!(gpu.read_observation(ticket).unwrap(), 3f32.to_ne_bytes());
        assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
        gpu.finish().unwrap();
    }
    assert_eq!(gpu.graph_memory().1, 12);
}

#[test]
fn drain_preserves_prefix_result_and_dropped_tickets_cannot_hide_errors() {
    let mut gpu = Device::new().unwrap();
    gpu.trace_graph_memory();
    for drain in [false, true] {
        let src = gather(&mut gpu, 42);
        let ticket = gpu.stage_observation(&src).unwrap();
        assert!(gpu.stage_observation(&src).is_err());
        gather(&mut gpu, 1);
        if drain {
            assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
            gather(&mut gpu, 1);
        }
        assert_eq!(
            gpu.read_observation(ticket).unwrap_err().code(),
            ErrorCode::IndexOutOfRange
        );
        gpu.finish().unwrap();
    }
    let src = gather(&mut gpu, 42);
    drop(gpu.stage_observation(&src).unwrap());
    assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
    assert_eq!(gpu.graph_memory().1, 0);
    let mut other = Device::new().unwrap();
    assert!(other.stage_observation(&src).is_err());
    let ok = gather(&mut gpu, 1);
    let ticket = gpu.stage_observation(&ok).unwrap();
    gather(&mut gpu, 42);
    assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
    assert_eq!(
        gpu.read_observation(ticket).unwrap(),
        [1f32.to_ne_bytes(), 2f32.to_ne_bytes()].concat()
    );
}

#[test]
fn pressure_wait_can_leave_an_encoder_open() {
    let mut gpu = Device::new().unwrap();
    let src = gather(&mut gpu, 1);
    let ticket = gpu.stage_observation(&src).unwrap();
    gather(&mut gpu, 1);
    assert!(gpu.commit_prefix());
    gather(&mut gpu, 42);
    gpu.wait_prefix().unwrap();
    assert_eq!(
        gpu.read_observation(ticket).unwrap(),
        [1f32.to_ne_bytes(), 2f32.to_ne_bytes()].concat()
    );
    assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
    gpu.finish().unwrap();
}
