//! Executes resolved Tensor IR graphs on batches of rows.
//!
//! The rules implemented here are defined in `docs/TENSOR_IR_SPEC.md`,
//! section 6.

mod scratch;

use scratch::Scratch;
use tensor_backend_cpu::matmul;
use tensor_core::{ErrorCode, TensorBatch, TensorBatchOutput, TensorError};
use tensor_ir::{Cardinality, Node, ResolvedGraph, ValueId};

/// Computes the graph output for every row.
///
/// `inputs` follow the declaration order of the graph inputs. If this
/// fails, the output must be discarded.
pub fn execute(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    check_inputs(graph, inputs, output.rows)?;

    let ir = graph.graph();
    let rows = output.rows;
    // Results of intermediate operators, by value position.
    let mut results: Vec<Option<Scratch>> = Vec::new();
    results.resize_with(ir.nodes().count(), || None);

    for (id, node) in ir.nodes() {
        let &Node::MatMul { lhs, rhs } = node else {
            continue;
        };
        if !ir.is_required(id) {
            continue;
        }
        if id == ir.output() {
            let lhs = operand(graph, inputs, &results, lhs, rows)?;
            let rhs = operand(graph, inputs, &results, rhs, rows)?;
            // Nothing after the output is required.
            return matmul(&lhs, &rhs, output);
        }

        // A shared intermediate is computed once. Its operands are shared
        // too, so they are valid as one-row batches.
        let rows = match ir.cardinality(id) {
            Cardinality::PerRow => rows,
            Cardinality::Shared => 1,
        };
        let descriptor = graph
            .descriptor(id)
            .ok_or_else(|| internal(id, "has no type"))?;
        let lhs = operand(graph, inputs, &results, lhs, rows)?;
        let rhs = operand(graph, inputs, &results, rhs, rows)?;
        let result = Scratch::compute(descriptor.byte_size(rows)?, |data| {
            matmul(
                &lhs,
                &rhs,
                &mut TensorBatchOutput {
                    descriptor: descriptor.clone(),
                    data,
                    rows,
                },
            )
        })?;
        results[id.index()] = Some(result);
    }
    Err(internal(ir.output(), "was not computed"))
}

fn check_inputs(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    rows: usize,
) -> Result<(), TensorError> {
    let ir = graph.graph();
    let mismatch = |message| Err(TensorError::new(ErrorCode::InputMismatch, message));

    if inputs.len() != ir.inputs().len() {
        return mismatch(format!(
            "graph has {} inputs, got {}",
            ir.inputs().len(),
            inputs.len()
        ));
    }
    for (index, (&id, batch)) in ir.inputs().iter().zip(inputs).enumerate() {
        if graph.descriptor(id) != Some(&batch.descriptor) {
            return mismatch(format!(
                "input {index} is {:?}, resolved as {:?}",
                batch.descriptor,
                graph.descriptor(id)
            ));
        }
        if ir.cardinality(id) == Cardinality::Shared && !batch.is_constant {
            return mismatch(format!("input {index} is shared but not constant"));
        }
    }
    for (index, batch) in inputs.iter().enumerate() {
        if batch.rows != rows {
            return Err(TensorError::new(
                ErrorCode::RowCountMismatch,
                format!("input {index} has {} rows, output has {rows}", batch.rows),
            ));
        }
    }
    Ok(())
}

/// Returns a value that has already been bound or computed, as a batch of
/// `rows` rows.
fn operand<'a>(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'a>],
    results: &'a [Option<Scratch>],
    id: ValueId,
    rows: usize,
) -> Result<TensorBatch<'a>, TensorError> {
    let ir = graph.graph();
    if let Node::Input { index } = *ir.node(id) {
        return Ok(TensorBatch {
            rows,
            ..inputs[index].clone()
        });
    }
    match (graph.descriptor(id), &results[id.index()]) {
        (Some(descriptor), Some(result)) => Ok(TensorBatch {
            descriptor: descriptor.clone(),
            data: result.view(),
            rows,
            is_constant: ir.cardinality(id) == Cardinality::Shared,
        }),
        _ => Err(internal(id, "was used before it was computed")),
    }
}

fn internal(id: ValueId, problem: &str) -> TensorError {
    TensorError::new(
        ErrorCode::Internal,
        format!("value {} {problem}", id.index()),
    )
}
