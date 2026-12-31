//! Matrix products of graphs on the GPU against the CPU.
#![cfg(target_os = "macos")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, execute};

/// Computes `body` of x and y on both devices.
fn check(device: &mut Device, body: &str, rows: usize, shapes: [&[usize]; 2], shared: [bool; 2]) {
    let kind = |shared| if shared { "shared" } else { "per_row" };
    let [x, y] = shared.map(kind);
    let graph = format!("(graph ({x} x Float32) ({y} y Float32) (output {body}))");
    let graph: Graph = graph.parse().unwrap();
    let data: [Vec<f32>; 2] = std::array::from_fn(|i| {
        let len = shapes[i].iter().product::<usize>() * if shared[i] { 1 } else { rows };
        (0..len)
            .map(|j| ((j * 7919 + 13 + i) % 1009) as f32 / 300. - 1.5)
            .collect()
    });
    let inputs: [_; 2] = std::array::from_fn(|i| TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shapes[i]),
        data: BufferView::from_slice(&data[i]),
        rows,
        is_constant: shared[i],
    });
    let resolved = graph
        .resolve(&[inputs[0].descriptor.clone(), inputs[1].descriptor.clone()])
        .unwrap();
    let descriptor = &resolved.output_descriptors()[0];
    let len = descriptor.byte_size(rows).unwrap() / 4;
    let (mut expected, mut actual) = (vec![0f32; len], vec![0f32; len]);
    let output = |data| {
        [TensorBatchOutput {
            descriptor: descriptor.clone(),
            data: MutableBufferView::from_slice(data),
            rows,
        }]
    };
    execute(&resolved, &inputs, &mut output(&mut expected)).unwrap();
    let cache = tensor_engine_metal::Expressions::new(&resolved, rows);
    let mut session = DeviceSession::new(device);
    if body.contains("transpose") {
        session.set_fusion(&cache);
    }
    session.set_profiling(true);
    session
        .execute(&resolved, &inputs, &[], &mut output(&mut actual), 1 << 30)
        .unwrap();
    if body.contains("transpose") {
        assert_eq!(session.profile().len(), 1);
        assert_eq!(session.profile()[0].fused, Some("TransposeMatMul"));
    }
    let name = format!("{body} of {shapes:?}, {rows} rows, shared {shared:?}");
    let is_on_device = session.profile().iter().all(|op| op.on_device);
    assert!(is_on_device, "{name}");
    let largest = expected.iter().fold(1f32, |a, &b| a.max(b.abs()));
    for (i, (x, y)) in expected.iter().zip(&actual).enumerate() {
        assert!((x - y).abs() <= 1e-5 * largest, "{name} at {i}: {x} {y}");
    }
}

#[test]
fn products_of_any_shape_match_the_cpu() {
    let mut device = Device::new().unwrap();
    let shapes: [[&[usize]; 2]; 19] = [
        [&[1, 1], &[1, 1]],
        [&[3, 5], &[5, 7]],
        [&[65, 33], &[33, 70]],
        [&[1, 300], &[300, 257]],
        [&[257, 300], &[300, 1]],
        [&[8, 1, 128], &[8, 128, 128]],
        [&[8, 128, 1], &[8, 1, 128]],
        [&[3, 37, 129], &[3, 129, 1]],
        [&[3, 37, 128], &[128, 1]],
        [&[2, 1, 33, 65], &[1, 3, 65, 1]],
        // One matrix on a side, and a batch.
        [&[3, 40, 65], &[65, 70]],
        [&[40, 65], &[3, 65, 70]],
        [&[3, 40, 65], &[3, 65, 70]],
        [&[300, 4, 5], &[300, 5, 3]],
        // Large matrices with one on a side, which take several calls.
        [&[3, 160, 170], &[170, 180]],
        [&[160, 170], &[3, 170, 180]],
        // Neither side has all of the matrices.
        [&[2, 1, 3, 256, 128], &[1, 2, 3, 128, 192]],
        [&[2, 1, 40, 65], &[1, 3, 65, 70]],
        [&[4, 2, 3, 16], &[4, 1, 16, 9]],
    ];
    for rows in [1, 3] {
        for shapes in shapes {
            for shared in [[false, false], [false, true], [true, false]] {
                check(&mut device, "(matmul x y)", rows, shapes, shared);
            }
        }
        let sliced = "(matmul (slice x 0 1 2) (slice y 0 2 2))";
        let shapes: [&[usize]; 2] = [&[4, 40, 65], &[5, 65, 70]];
        check(
            &mut device,
            sliced,
            rows,
            [&[4, 40, 65], &[5, 65, 1]],
            [false; 2],
        );
        check(&mut device, sliced, rows, shapes, [false; 2]);
    }
}

#[test]
fn fused_matrix_axes_preserve_batch_broadcasting() {
    let gpu = &mut Device::new().unwrap();
    // A fused left transpose makes each dot product read a strided column.
    check(
        gpu,
        "(matmul (transpose x 1 0) y)",
        3,
        [&[65, 23], &[65, 1]],
        [false, true],
    );
    check(
        gpu,
        "(matmul x (transpose y 1 0))",
        5,
        [&[37], &[43, 37]],
        [false, true],
    );
    for shared in [[true, false], [false, true], [false, false]] {
        check(
            gpu,
            "(matmul (transpose x 0 1 3 2) (transpose y 0 1 3 2))",
            3,
            [&[2, 1, 33, 23], &[1, 3, 17, 33]],
            shared,
        );
    }
}
