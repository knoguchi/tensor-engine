use super::Device;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device as _, execute_on};

#[test]
#[ignore = "requires HIP and an AMD GPU or simulator"]
fn direct_and_graph() -> Result<(), TensorError> {
    let mut device = Device::new()?;
    let w = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float64, [3, 2]),
        rows: 3,
        is_constant: true,
        data: BufferView::from_slice(&[1f64, 2., 3., 4., 5., 6.]),
    };
    let weights = device.upload(&w)?;
    let x = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float64, [2, 3]),
        rows: 3,
        is_constant: true,
        data: BufferView::from_slice(&[1f64, 0., 1., 0., 2., 1.]),
    };
    for _ in 0..2 {
        let mut y = [0f64; 12];
        device.matmul(
            &x,
            &weights,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float64, [2, 2]),
                rows: 3,
                data: MutableBufferView::from_slice(&mut y),
            },
        )?;
        assert_eq!(y.as_slice(), [6., 8., 11., 14.].repeat(3));
    }

    let graph: Graph = "(graph (per_row x Float32) (shared w Float32 (3 2))
        (output (matmul x w)))"
        .parse()?;
    let types = [
        TensorDescriptor::new(DType::Float32, [3]),
        TensorDescriptor::new(DType::Float32, [3, 2]),
    ];
    let resolved = graph.resolve(&types)?;
    let inputs = [
        TensorBatch {
            descriptor: types[0].clone(),
            rows: 2,
            is_constant: false,
            data: BufferView::from_slice(&[1f32, 0., 1., 0., 2., 1.]),
        },
        TensorBatch {
            descriptor: types[1].clone(),
            rows: 2,
            is_constant: true,
            data: BufferView::from_slice(&[1f32, 2., 3., 4., 5., 6.]),
        },
    ];
    let mut y = [0f32; 4];
    execute_on(
        &resolved,
        &inputs,
        &mut [TensorBatchOutput {
            descriptor: resolved.output_descriptors()[0].clone(),
            rows: 2,
            data: MutableBufferView::from_slice(&mut y),
        }],
        &mut device,
        4096,
    )?;
    assert_eq!(
        device.last_kernel(),
        Some(if device.has_rocblas() {
            "rocblas_sgemm"
        } else {
            "MatMul"
        })
    );
    assert_eq!(y, [6., 8., 11., 14.]);
    Ok(())
}

#[test]
#[ignore = "requires HIP and an AMD GPU or simulator"]
fn signed_tiles_and_packed_tails() -> Result<(), TensorError> {
    use tensor_engine_core::{Encoding, Q8Block};

    let device = Device::new()?;
    // Exercise the last partial 16-row tile, negative codes, and a K group
    // with a different scale. Integer weight products use row-major storage.
    let rows = 17;
    let data: Vec<_> = (0..rows * 64)
        .map(|i| if i % 64 < 32 { -127f32 } else { 63.5 })
        .collect();
    let x = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [64]),
        data: BufferView::from_slice(&data),
        rows,
        is_constant: false,
    };
    let codes: Vec<_> = (0..64 * 32).map(|i| (i % 7) as i8 - 3).collect();
    let w = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Int8, [64, 32]),
        data: BufferView::from_slice(&codes),
        rows,
        is_constant: true,
    };
    let mut out = vec![0f32; rows * 32];
    device.matmul(
        &x,
        &device.upload(&w)?,
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [32]),
            rows,
            data: MutableBufferView::from_slice(&mut out),
        },
    )?;
    for (i, &actual) in out.iter().enumerate() {
        let expected: f32 = (0..64)
            .map(|j| data[j] * f32::from(codes[j * 32 + i % 32]))
            .sum();
        assert_eq!(actual, expected);
    }

    let blocks: Vec<_> = (0..2 * 33)
        .map(|i| Q8Block {
            scale: 0x3800u16.to_le_bytes(),
            values: [(i % 9) as i8 - 4; 32],
        })
        .collect();
    let w = TensorBatch {
        descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [64, 33]),
        data: BufferView::from_slice(&blocks),
        rows,
        is_constant: true,
    };
    out.resize(rows * 33, 0.);
    for weights in [device.upload(&w)?, device.upload_q81(&w)?] {
        device.matmul(
            &x,
            &weights,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [33]),
                rows,
                data: MutableBufferView::from_slice(&mut out),
            },
        )?;
        for (i, &actual) in out.iter().enumerate() {
            let base = (i % 33) * 2;
            let expected = 16.
                * (-127. * f32::from(blocks[base].values[0])
                    + 63.5 * f32::from(blocks[base + 1].values[0]));
            assert_eq!(actual, expected);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires HIP and an AMD GPU or simulator"]
fn grouped_replay_updates_routes() -> Result<(), TensorError> {
    use tensor_engine_core::{Encoding, Q8Block};
    use tensor_engine_runtime::Device as Runtime;
    let mut device = Device::new()?;
    let blocks: Vec<_> = (0..256)
        .map(|i| Q8Block {
            scale: 0x3c00u16.to_le_bytes(),
            values: [if i < 128 { 1 } else { -2 }; 32],
        })
        .collect();
    let bank = device.upload_grouped_q81(&TensorBatch {
        descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
        data: BufferView::from_slice(&blocks),
        rows: 1,
        is_constant: true,
    })?;
    let mut x = Runtime::upload(&mut device, BufferView::from_slice(&[127f32; 64]))?;
    let mut ids = [Runtime::upload(
        &mut device,
        BufferView::from_slice(&[0u32, 1]),
    )?];
    let mut scratch = super::GroupedWorkspace::default();
    let mut graph =
        device.capture_grouped_q81_chain_sum(&mut x, &mut ids, &[(&bank, 0)], &mut scratch)?;
    for (routes, scale) in [([1, 0], -1.), ([0, 0], 2.), ([1, 1], -4.)] {
        graph.set_ids(0, &routes)?;
        let output = graph.launch()?.values();
        let result = output.stream().clone_dtoh(output)?;
        graph.finish()?;
        assert_eq!(result, [scale * 64. * 127.; 64]);
    }
    Ok(())
}
