//! Batch execution tests. Static validation is covered by `tensor-engine-ir`.

use std::fmt::Debug;
use std::mem::MaybeUninit;

use tensor_engine_core::{
    BufferView, Element, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_cpu::matmul;
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, ShapeConstraint, TensorType, ValueId};
use tensor_engine_runtime::{PackedInputs, execute, execute_packed};

use Cardinality::{PerRow, Shared};

trait TestFloat: Element + PartialEq + Debug + Send + Sync {
    fn new(value: f64) -> Self;
}
impl TestFloat for f32 {
    fn new(value: f64) -> Self {
        value as f32
    }
}
impl TestFloat for f64 {
    fn new(value: f64) -> Self {
        value
    }
}

fn unknown<T: Element>() -> TensorType {
    TensorType {
        dtype: T::DTYPE,
        shape: ShapeConstraint::Unknown,
    }
}

fn fixed<T: Element>(shape: &[usize]) -> TensorType {
    TensorType {
        dtype: T::DTYPE,
        shape: ShapeConstraint::Fixed(shape.to_vec()),
    }
}

/// A graph with unknown shapes and the given inputs.
fn graph<T: Element>(
    inputs: &[Cardinality],
    build: impl FnOnce(&mut GraphBuilder, &[ValueId]) -> ValueId,
) -> Graph {
    let mut builder = GraphBuilder::new();
    let ids: Vec<_> = inputs
        .iter()
        .map(|&cardinality| builder.input(unknown::<T>(), cardinality))
        .collect();
    let output = build(&mut builder, &ids);
    builder.finish([output]).unwrap()
}

fn batch<'a, T: Element>(
    shape: &[usize],
    data: &'a [T],
    rows: usize,
    is_constant: bool,
) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(T::DTYPE, shape),
        data: BufferView::from_slice(data),
        rows,
        is_constant,
    }
}

/// Resolves and executes into uninitialized memory.
fn run<T: Element>(
    graph: &Graph,
    inputs: &[TensorBatch<'_>],
    rows: usize,
) -> Result<Vec<T>, TensorError> {
    let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
    let resolved = graph.resolve(&types)?;
    let descriptor = resolved.output_descriptors()[0].clone();
    let len = descriptor.byte_size(rows)? / size_of::<T>();
    let mut out: Box<[MaybeUninit<T>]> = Box::new_uninit_slice(len);
    execute(
        &resolved,
        inputs,
        &mut [TensorBatchOutput {
            descriptor,
            data: MutableBufferView::from_uninit_slice(&mut out),
            rows,
        }],
    )?;
    // SAFETY: `execute` initializes the whole output on success. Miri checks
    // this claim when the values are read.
    Ok(unsafe { out.assume_init() }.into_vec())
}

fn values<T: TestFloat>(values: &[f64]) -> Vec<T> {
    values.iter().map(|&v| T::new(v)).collect()
}

/// Instantiates a generic test for both dtypes.
macro_rules! for_each_dtype {
    ($($name:ident),* $(,)?) => {
        $(mod $name {
            #[test]
            fn f32() {
                super::generic::$name::<f32>();
            }
            #[test]
            fn f64() {
                super::generic::$name::<f64>();
            }
        })*
    };
}

for_each_dtype!(
    same_bits_as_direct_matmul,
    unknown_shapes_resolve_per_batch,
    chain_from_the_left,
    shared_intermediate_in_a_per_row_operator,
    shared_output_fills_every_row,
    per_row_input_may_be_constant,
    zero_rows,
    unused_operator_is_ignored,
    failed_checks_leave_the_output_unwritten,
    one_graph_in_many_threads,
);

mod generic {
    use super::*;

    pub fn same_bits_as_direct_matmul<T: TestFloat>() {
        let (rows, n, m) = (5, 7, 3);
        // Values without an exact binary representation, so sums round.
        let features: Vec<T> = (0..rows * n).map(|i| T::new(i as f64 / 7.0)).collect();
        let weights: Vec<T> = (0..n * m).map(|i| T::new(1.0 / (i + 3) as f64)).collect();
        let inputs = [
            batch(&[n], &features, rows, false),
            batch(&[n, m], &weights, rows, true),
        ];

        let mut builder = GraphBuilder::new();
        let f = builder.input(fixed::<T>(&[n]), PerRow);
        let w = builder.input(fixed::<T>(&[n, m]), Shared);
        let output = builder.matmul(f, w).unwrap();
        let graph = builder.finish([output]).unwrap();
        assert_eq!(*graph.value_type(output), fixed::<T>(&[m]));

        let mut expected = values::<T>(&vec![0.0; rows * m]);
        matmul(
            &inputs[0],
            &inputs[1],
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(T::DTYPE, [m]),
                data: MutableBufferView::from_slice(&mut expected),
                rows,
            },
        )
        .unwrap();
        // All values are positive and finite, so equality means equal bits.
        assert_eq!(run::<T>(&graph, &inputs, rows).unwrap(), expected);
    }

    pub fn unknown_shapes_resolve_per_batch<T: TestFloat>() {
        let graph = graph::<T>(&[PerRow, Shared], |b, v| b.matmul(v[0], v[1]).unwrap());

        let a = values::<T>(&[1.0, 2.0, 3.0, 4.0]);
        let w = values::<T>(&[1.0, 2.0, 3.0, 4.0]);
        let inputs = [batch(&[2], &a, 2, false), batch(&[2, 2], &w, 2, true)];
        let expected = values::<T>(&[7.0, 10.0, 15.0, 22.0]);
        assert_eq!(run::<T>(&graph, &inputs, 2).unwrap(), expected);

        let w = values::<T>(&[1.0, 10.0]);
        let inputs = [batch(&[2, 2], &a, 1, false), batch(&[2, 1], &w, 1, true)];
        let expected = values::<T>(&[21.0, 43.0]);
        assert_eq!(run::<T>(&graph, &inputs, 1).unwrap(), expected);
    }

    // a = [1, 2], [3, 4], [5, 6] per row; b = [[1, 2, 0], [0, 1, 3]];
    // c = [[1, 0], [2, 1], [0, 4]].
    // b × c = [[5, 2], [2, 13]], and a × b × c is as listed.
    const A: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    const B: [f64; 6] = [1.0, 2.0, 0.0, 0.0, 1.0, 3.0];
    const C: [f64; 6] = [1.0, 0.0, 2.0, 1.0, 0.0, 4.0];
    const ABC: [f64; 6] = [9.0, 28.0, 23.0, 58.0, 37.0, 88.0];

    fn check_chain<T: TestFloat>(graph: &Graph) {
        let (a, b, c) = (values::<T>(&A), values::<T>(&B), values::<T>(&C));
        let inputs = [
            batch(&[2], &a, 3, false),
            batch(&[2, 3], &b, 3, true),
            batch(&[3, 2], &c, 3, true),
        ];
        assert_eq!(run::<T>(graph, &inputs, 3).unwrap(), values::<T>(&ABC));
    }

    pub fn chain_from_the_left<T: TestFloat>() {
        check_chain::<T>(&graph::<T>(&[PerRow, Shared, Shared], |b, v| {
            let ab = b.matmul(v[0], v[1]).unwrap();
            b.matmul(ab, v[2]).unwrap()
        }));
    }

    pub fn shared_intermediate_in_a_per_row_operator<T: TestFloat>() {
        let graph = graph::<T>(&[PerRow, Shared, Shared], |b, v| {
            let bc = b.matmul(v[1], v[2]).unwrap();
            b.matmul(v[0], bc).unwrap()
        });
        assert_eq!(graph.cardinality(graph.outputs()[0]), PerRow);
        check_chain::<T>(&graph);
    }

    pub fn shared_output_fills_every_row<T: TestFloat>() {
        // ((b × c) × (b × c)) also has a shared intermediate.
        let graph = graph::<T>(&[Shared, Shared], |b, v| {
            let bc = b.matmul(v[0], v[1]).unwrap();
            b.matmul(bc, bc).unwrap()
        });
        assert_eq!(graph.cardinality(graph.outputs()[0]), Shared);
        let (b, c) = (values::<T>(&B), values::<T>(&C));
        let inputs = [batch(&[2, 3], &b, 3, true), batch(&[3, 2], &c, 3, true)];
        let row = [29.0, 36.0, 36.0, 173.0];
        assert_eq!(
            run::<T>(&graph, &inputs, 3).unwrap(),
            values::<T>(&row.repeat(3))
        );
    }

    pub fn per_row_input_may_be_constant<T: TestFloat>() {
        let graph = graph::<T>(&[PerRow, PerRow, PerRow], |b, v| {
            let bc = b.matmul(v[1], v[2]).unwrap();
            b.matmul(v[0], bc).unwrap()
        });
        // `b × c` is per row in the graph, although both are constant here.
        check_chain::<T>(&graph);
    }

    pub fn zero_rows<T: TestFloat>() {
        let graph = graph::<T>(&[PerRow, Shared, Shared], |b, v| {
            let bc = b.matmul(v[1], v[2]).unwrap();
            b.matmul(v[0], bc).unwrap()
        });
        let (b, c) = (values::<T>(&B), values::<T>(&C));
        let inputs = [
            batch::<T>(&[2], &[], 0, false),
            batch(&[2, 3], &b, 0, true),
            batch(&[3, 2], &c, 0, true),
        ];
        assert_eq!(run::<T>(&graph, &inputs, 0).unwrap(), []);
    }

    pub fn unused_operator_is_ignored<T: TestFloat>() {
        // The third input only feeds an unused operator, and its actual shape
        // does not fit there.
        let graph = graph::<T>(&[PerRow, Shared, Shared], |b, v| {
            b.matmul(v[0], v[2]).unwrap();
            let output = b.matmul(v[0], v[1]).unwrap();
            b.matmul(output, v[2]).unwrap();
            output
        });
        let a = values::<T>(&[1.0, 2.0]);
        let w = values::<T>(&[3.0, 4.0]);
        let unused = values::<T>(&[f64::NAN; 35]);
        let inputs = [
            batch(&[2], &a, 1, false),
            batch(&[2, 1], &w, 1, true),
            batch(&[5, 7], &unused, 1, true),
        ];
        assert_eq!(run::<T>(&graph, &inputs, 1).unwrap(), values::<T>(&[11.0]));
    }

    pub fn failed_checks_leave_the_output_unwritten<T: TestFloat>() {
        // a × (b × c), so that an intermediate runs before the output.
        let graph = graph::<T>(&[PerRow, Shared, Shared], |b, v| {
            let bc = b.matmul(v[1], v[2]).unwrap();
            b.matmul(v[0], bc).unwrap()
        });
        let (a, b, c) = (values::<T>(&A), values::<T>(&B), values::<T>(&C));
        let valid = [
            batch(&[2], &a, 3, false),
            batch(&[2, 3], &b, 3, true),
            batch(&[3, 2], &c, 3, true),
        ];
        let types: Vec<_> = valid.iter().map(|b| b.descriptor.clone()).collect();
        let resolved = graph.resolve(&types).unwrap();

        let expect = |code, inputs: &[TensorBatch<'_>], shape: &[usize], rows, len| {
            let mut out = values::<T>(&vec![7.0; len]);
            let error = execute(
                &resolved,
                inputs,
                &mut [TensorBatchOutput {
                    descriptor: TensorDescriptor::new(T::DTYPE, shape),
                    data: MutableBufferView::from_slice(&mut out),
                    rows,
                }],
            )
            .unwrap_err();
            assert_eq!(error.code(), code, "{error}");
            assert_eq!(out, values::<T>(&vec![7.0; len]));
        };
        let with = |index: usize, batch| {
            let mut inputs = valid.clone();
            inputs[index] = batch;
            inputs
        };

        use ErrorCode::*;
        expect(InputMismatch, &valid[..2], &[2], 3, 6);
        // Same size as resolved, but another shape.
        let reshaped = with(1, batch(&[3, 2], &b, 3, true));
        expect(InputMismatch, &reshaped, &[2], 3, 6);
        let per_row: Vec<T> = b.repeat(3);
        let not_constant = with(1, batch(&[2, 3], &per_row, 3, false));
        expect(InputMismatch, &not_constant, &[2], 3, 6);

        expect(RowCountMismatch, &valid, &[2], 2, 4);
        let fewer_rows = with(2, batch(&[3, 2], &c, 2, true));
        expect(RowCountMismatch, &fewer_rows, &[2], 3, 6);

        // Found by `matmul`: in the intermediate, then in the output.
        let short = with(1, batch(&[2, 3], &b[..5], 3, true));
        expect(InvalidBuffer, &short, &[2], 3, 6);
        expect(OutputMismatch, &valid, &[1, 2], 3, 6);
        expect(InvalidBuffer, &valid, &[2], 3, 5);
    }

    pub fn one_graph_in_many_threads<T: TestFloat>() {
        let graph = graph::<T>(&[PerRow, Shared, Shared], |b, v| {
            let bc = b.matmul(v[1], v[2]).unwrap();
            b.matmul(v[0], bc).unwrap()
        });
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| check_chain::<T>(&graph));
            }
        });
    }
}

#[test]
fn intermediate_size_overflow_leaves_all_outputs_untouched() {
    // A reduction can turn an empty input into a nonempty intermediate.
    let graph: Graph = "(graph (per_row x Float32)
        (output (scalar Float32 42) (reduce_sum (reduce_sum x 0) 1)))"
        .parse()
        .unwrap();
    let x = batch::<f32>(&[0, usize::MAX], &[], 1, false);
    let resolved = graph.resolve(std::slice::from_ref(&x.descriptor)).unwrap();
    let mut data = [[-1.0f32]; 2];
    let mut outputs: Vec<_> = resolved
        .output_descriptors()
        .iter()
        .zip(&mut data)
        .map(|(descriptor, row)| TensorBatchOutput {
            descriptor: descriptor.clone(),
            data: MutableBufferView::from_slice(row),
            rows: 1,
        })
        .collect();
    let error = execute(&resolved, &[x], &mut outputs).unwrap_err();
    assert_eq!(error.code(), ErrorCode::SizeOverflow);
    assert_eq!(data, [[-1.0]; 2]);
}

/// Kept copies belong to one input each, are used only for whole shared
/// matrices, and never for a per-row input that happens to be constant.
#[test]
fn packed_inputs_do_not_change_results() {
    let graph = graph::<f32>(&[PerRow, Shared, Shared, PerRow], |g, ids| {
        let [x, v, w, p] = ids[..] else {
            unreachable!()
        };
        let y = g.matmul(x, v).unwrap();
        let y = g.matmul(y, w).unwrap();
        let turned = g.transpose(w, [1, 0]).unwrap();
        let y = g.matmul(y, turned).unwrap();
        g.matmul(y, p).unwrap()
    });
    let n = 17;
    let data =
        |len: usize, step: f32| -> Vec<f32> { (0..len).map(|i| (i as f32 * step).sin()).collect() };
    let (v, w) = (data(n * n, 0.3), data(n * n, 0.5));
    let packed = PackedInputs::new(&graph);
    // The per-row matrix changes between the calls.
    for (rows, step) in [(3, 0.7), (40, 0.7), (40, 0.9), (12, 1.1)] {
        let (x, p) = (data(rows * n, step), data(n * n, step));
        let inputs = [
            batch(&[n], &x, rows, false),
            batch(&[n, n], &v, rows, true),
            batch(&[n, n], &w, rows, true),
            batch(&[n, n], &p, rows, true),
        ];
        let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
        let resolved = graph.resolve(&types).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut out = vec![f32::NAN; rows * n];
                    let outputs = &mut [TensorBatchOutput {
                        descriptor: resolved.output_descriptors()[0].clone(),
                        data: MutableBufferView::from_slice(&mut out),
                        rows,
                    }];
                    execute_packed(&resolved, &inputs, &[], outputs, None, &packed).unwrap();
                    assert_eq!(out, run::<f32>(&graph, &inputs, rows).unwrap());
                });
            }
        });
    }
}
