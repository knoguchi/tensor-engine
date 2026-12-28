//! Routing of products to a `MatmulAccelerator`. The fake device computes on
//! the CPU, so these tests check which products are given to a device.

use tensor_engine_core::{
    BufferView, MatmulAccelerator, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_cpu::matmul;
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, ShapeConstraint, TensorType};
use tensor_engine_runtime::execute_with;

/// Computes on the CPU, and records each product it is given.
#[derive(Default)]
struct Recorder {
    cache_keys: Vec<[u8; 16]>,
    decline: bool,
}

impl MatmulAccelerator for Recorder {
    fn forget(&mut self, _: &[u8; 16]) {}

    fn matmul(
        &mut self,
        cache_key: &[u8; 16],
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<bool, TensorError> {
        self.cache_keys.push(*cache_key);
        if self.decline {
            return Ok(false);
        }
        matmul(lhs, rhs, output)?;
        Ok(true)
    }
}

fn unknown() -> TensorType {
    TensorType {
        dtype: tensor_engine_core::DType::Float32,
        shape: ShapeConstraint::Unknown,
    }
}

/// `input 0` times `input 1`, with the right operand optionally sliced.
fn product_graph(slice_rhs: bool) -> Graph {
    let mut builder = GraphBuilder::new();
    let lhs = builder.input(unknown(), Cardinality::PerRow);
    let weights = builder.input(unknown(), Cardinality::PerRow);
    let rhs = if slice_rhs {
        builder.slice(weights, 0, 0, 3).unwrap()
    } else {
        weights
    };
    let output = builder.matmul(lhs, rhs).unwrap();
    builder.finish([output]).unwrap()
}

fn float_batch<'a>(
    shape: &[usize],
    data: &'a [f32],
    rows: usize,
    is_constant: bool,
) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(tensor_engine_core::DType::Float32, shape),
        data: BufferView::from_slice(data),
        rows,
        is_constant,
    }
}

/// Runs the graph and returns its output.
fn run(
    graph: &Graph,
    inputs: &[TensorBatch<'_>],
    cache_keys: &[Option<[u8; 16]>],
    accelerator: Option<&mut dyn MatmulAccelerator>,
    rows: usize,
) -> Result<Vec<f32>, TensorError> {
    let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
    let resolved = graph.resolve(&types)?;
    let descriptor = resolved.output_descriptors()[0].clone();
    let len = descriptor.byte_size(rows)? / size_of::<f32>();
    let mut out = vec![f32::NAN; len];
    execute_with(
        &resolved,
        inputs,
        cache_keys,
        &mut [TensorBatchOutput {
            descriptor,
            data: MutableBufferView::from_slice(&mut out),
            rows,
        }],
        accelerator,
    )?;
    Ok(out)
}

const UUID: [u8; 16] = [9; 16];

#[test]
fn whole_constant_with_cache_key_goes_to_the_device() {
    let graph = product_graph(false);
    let features: Vec<f32> = (0..2 * 3).map(|i| i as f32 * 0.5).collect();
    let weights: Vec<f32> = (0..3 * 2).map(|i| 1.0 - i as f32 * 0.25).collect();
    let inputs = [
        float_batch(&[3], &features, 2, false),
        float_batch(&[3, 2], &weights, 2, true),
    ];
    let expected = run(&graph, &inputs, &[], None, 2).unwrap();

    let mut device = Recorder::default();
    let got = run(&graph, &inputs, &[None, Some(UUID)], Some(&mut device), 2).unwrap();
    assert_eq!(device.cache_keys, vec![UUID]);
    assert_eq!(got, expected);
}

#[test]
fn constant_without_cache_key_stays_on_the_cpu() {
    let graph = product_graph(false);
    let features = [1.0f32, 2.0, 3.0];
    let weights = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
    let inputs = [
        float_batch(&[3], &features, 1, false),
        float_batch(&[3, 2], &weights, 1, true),
    ];
    let mut device = Recorder::default();
    let got = run(&graph, &inputs, &[], Some(&mut device), 1).unwrap();
    assert!(device.cache_keys.is_empty());
    assert_eq!(got, vec![4.0, 5.0]);
}

#[test]
fn sliced_constant_never_uses_the_cache_key_of_the_whole_input() {
    let graph = product_graph(true);
    let features = [1.0f32, 2.0, 3.0];
    // Six rows of two values; the product uses only the first three.
    let weights = [
        1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0,
    ];
    let inputs = [
        float_batch(&[3], &features, 1, false),
        float_batch(&[6, 2], &weights, 1, true),
    ];
    let mut device = Recorder::default();
    let got = run(&graph, &inputs, &[None, Some(UUID)], Some(&mut device), 1).unwrap();
    assert!(device.cache_keys.is_empty());
    assert_eq!(got, vec![4.0, 5.0]);
}

#[test]
fn declined_product_falls_back_to_the_cpu() {
    let graph = product_graph(false);
    let features = [1.0f32, 2.0, 3.0];
    let weights = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
    let inputs = [
        float_batch(&[3], &features, 1, false),
        float_batch(&[3, 2], &weights, 1, true),
    ];
    let mut device = Recorder {
        decline: true,
        ..Recorder::default()
    };
    let got = run(&graph, &inputs, &[None, Some(UUID)], Some(&mut device), 1).unwrap();
    assert_eq!(device.cache_keys, vec![UUID]);
    assert_eq!(got, vec![4.0, 5.0]);
}
