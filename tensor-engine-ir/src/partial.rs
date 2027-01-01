//! Shapes of the outputs when some dimensions of the inputs are not known yet.

use tensor_engine_core::{ErrorCode, TensorError};

use crate::infer::infer_shape;
use crate::{
    Dim, Extent, Graph, Limit, Loop, MAX_RANK, Node, Program, ShapeConstraint, Source, Start,
    ValueId,
};

/// The dimensions of a tensor of a known rank. `None` differs between rows, or
/// depends on the data.
pub type PartialShape = Vec<Option<usize>>;

impl Program {
    /// Determines the ranks of the outputs, and the dimensions that are the same
    /// for all inputs that fit into `inputs`, one shape for each input of the
    /// graph without the states of a loop.
    ///
    /// Fails if no such input can be computed, or if the rank of a state changes
    /// from step to step.
    pub fn output_shapes(&self, inputs: &[PartialShape]) -> Result<Vec<PartialShape>, TensorError> {
        Self::output_shapes_of(&self.graph, self.repeat.as_ref(), inputs)
    }

    /// Like [`Program::output_shapes`], for the parts of a program.
    pub fn output_shapes_of(
        graph: &Graph,
        repeat: Option<&Loop>,
        inputs: &[PartialShape],
    ) -> Result<Vec<PartialShape>, TensorError> {
        let Some(repeat) = repeat else {
            return output_shapes(graph, inputs);
        };

        let per_row: Vec<usize> = (graph.inputs().iter().enumerate())
            .filter(|&(_, &id)| graph.cardinality(id) == crate::Cardinality::PerRow)
            .map(|(position, _)| position)
            .collect();
        let expected = graph.inputs().len() - repeat.states.len();
        if inputs.len() != expected {
            return Err(input_count(expected, inputs.len()));
        }
        if let Limit::Input(index) = repeat.limit
            && known_size(&inputs[per_row[index]]).is_some_and(|size| size != 1)
        {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                format!(
                    "the limit has shape {:?}, not one element",
                    inputs[per_row[index]]
                ),
            ));
        }

        // The states are the last inputs.
        let mut values = inputs.to_vec();
        values.extend(repeat.states.iter().map(|start| match start {
            Start::Input(index) => inputs[per_row[*index]].clone(),
            Start::Zeros(zeros) => zeros.shape.iter().copied().map(Some).collect(),
        }));
        // Every round but the last one forgets a dimension.
        loop {
            let outputs = output_shapes(graph, &values)?;
            let mut changed = false;
            for (state, &source) in repeat.next.iter().enumerate() {
                let next = match source {
                    Source::Input(index) => values[per_row[index]].clone(),
                    Source::Output(index) => outputs[index].clone(),
                };
                let current = &mut values[expected + state];
                if next.len() != current.len() {
                    return Err(TensorError::new(
                        ErrorCode::UnsupportedRank,
                        format!(
                            "the rank of state {state} changes from {} to {}",
                            current.len(),
                            next.len()
                        ),
                    ));
                }
                for (dim, next) in current.iter_mut().zip(next) {
                    if dim.is_some() && *dim != next {
                        *dim = None;
                        changed = true;
                    }
                }
            }
            if changed {
                continue;
            }
            return (repeat.collect.iter())
                .map(|&index| {
                    let mut shape = outputs[index].clone();
                    *shape.first_mut().ok_or_else(|| {
                        TensorError::new(ErrorCode::ShapeMismatch, "a collected value has rank 0")
                    })? = None;
                    Ok(shape)
                })
                .collect();
        }
    }
}

fn input_count(expected: usize, actual: usize) -> TensorError {
    TensorError::new(
        ErrorCode::InputMismatch,
        format!("graph has {expected} inputs, got {actual}"),
    )
}

fn output_shapes(graph: &Graph, inputs: &[PartialShape]) -> Result<Vec<PartialShape>, TensorError> {
    if inputs.len() != graph.inputs().len() {
        return Err(input_count(graph.inputs().len(), inputs.len()));
    }
    let mut shapes: Vec<Option<PartialShape>> = Vec::new();
    for (id, node) in graph.nodes() {
        let shape = match node {
            Node::Input { index } => {
                let declared = &graph.value_type(id).shape;
                Some(input_shape(*index, declared, &inputs[*index])?)
            }
            _ if graph.is_required(id) => Some(infer(node, &shapes)?),
            _ => None,
        };
        shapes.push(shape);
    }
    let outputs = graph.outputs().iter();
    outputs.map(|&id| required(&shapes, id).cloned()).collect()
}

fn input_shape(
    index: usize,
    declared: &ShapeConstraint,
    actual: &PartialShape,
) -> Result<PartialShape, TensorError> {
    if actual.len() > MAX_RANK {
        return Err(TensorError::new(
            ErrorCode::UnsupportedRank,
            format!("input {index} has rank {}, above {MAX_RANK}", actual.len()),
        ));
    }
    let ShapeConstraint::Fixed(declared) = declared else {
        return Ok(actual.clone());
    };
    let fits = declared.len() == actual.len()
        && (declared.iter().zip(actual)).all(|(&d, a)| a.is_none_or(|a| a == d));
    if !fits {
        return Err(TensorError::new(
            ErrorCode::InputMismatch,
            format!("input {index} has shape {actual:?}, declared as {declared:?}"),
        ));
    }
    Ok(declared.iter().copied().map(Some).collect())
}

fn required(shapes: &[Option<PartialShape>], id: ValueId) -> Result<&PartialShape, TensorError> {
    shapes[id.index()].as_ref().ok_or_else(|| {
        TensorError::new(
            ErrorCode::Internal,
            format!("value {} was not resolved", id.index()),
        )
    })
}

/// The number of elements, if it is known.
fn known_size(shape: &[Option<usize>]) -> Option<usize> {
    if shape.contains(&Some(0)) {
        return Some(0);
    }
    shape
        .iter()
        .try_fold(1usize, |all, &dim| all.checked_mul(dim?))
}

fn infer(node: &Node, shapes: &[Option<PartialShape>]) -> Result<PartialShape, TensorError> {
    let operands = (node.operands())
        .map(|id| required(shapes, id))
        .collect::<Result<Vec<_>, _>>()?;

    let known: Option<Vec<Vec<usize>>> = (operands.iter())
        .map(|shape| shape.iter().copied().collect())
        .collect();
    let has_fixed_extents = !matches!(node, Node::Slice { start, len, .. }
        if !matches!((start, len), (Extent::Fixed(_), Extent::Fixed(_))));
    if let Some(known) = known.filter(|_| has_fixed_extents) {
        let known: Vec<&[usize]> = known.iter().map(Vec::as_slice).collect();
        return Ok(infer_shape(node, &known)?.into_iter().map(Some).collect());
    }

    let size = |id: ValueId, axis: usize| *shapes.get(id.index())?.as_ref()?.get(axis)?;
    let shape = infer_unknown(node, &operands, &size).ok_or_else(|| {
        TensorError::new(
            ErrorCode::ShapeMismatch,
            format!("{node:?} of shapes {operands:?}"),
        )
    })?;
    if shape.len() > MAX_RANK {
        return Err(TensorError::new(
            ErrorCode::UnsupportedRank,
            format!("result of rank {} is above {MAX_RANK}", shape.len()),
        ));
    }
    Ok(shape)
}

/// `None` if the operands do not fit, whatever the unknown dimensions are.
fn infer_unknown(
    node: &Node,
    operands: &[&PartialShape],
    size: &impl Fn(ValueId, usize) -> Option<usize>,
) -> Option<PartialShape> {
    let first = || operands[0].clone();
    match node {
        Node::Input { .. } | Node::Scalar { .. } => Some(Vec::new()),
        Node::MatMul { .. } => matmul(operands[0], operands[1]),
        Node::Conv2d { params, .. } => conv2d(params, operands[0], operands[1]),
        Node::Unary { .. } | Node::Dequantize { .. } | Node::Convert { .. } => Some(first()),
        Node::Contains { .. } => Some(operands[1].clone()),
        Node::Binary { .. } => broadcast(operands[0], operands[1]),
        Node::SumPartial { .. } => {
            let mut shape = first();
            *shape.first_mut()? = Some(2);
            Some(shape)
        }
        Node::ReduceSum { axis, .. } | Node::Reduce { axis, .. } => {
            let mut shape = first();
            *shape.get_mut(*axis)? = Some(1);
            Some(shape)
        }
        Node::Softmax { .. } | Node::Cumulative { .. } => (!operands[0].is_empty()).then(first),
        Node::Concat { axis, .. } => {
            let (lhs, rhs) = (operands[0], operands[1]);
            if lhs.len() != rhs.len() || *axis >= lhs.len() {
                return None;
            }
            (lhs.iter().zip(rhs).enumerate())
                .map(|(other, (&l, &r))| match (l, r) {
                    _ if other != *axis => same(l, r),
                    (Some(l), Some(r)) => l.checked_add(r).map(Some),
                    _ => Some(None),
                })
                .collect()
        }
        Node::Slice {
            axis, start, len, ..
        } => {
            let mut shape = first();
            let dim = shape.get_mut(*axis)?;
            let (start, len) = (start.evaluate(size), len.evaluate(size));
            if let (Some(start), Some(len), Some(dim)) = (start, len, *dim)
                && start.checked_add(len).is_none_or(|end| end > dim)
            {
                return None;
            }
            *dim = len;
            Some(shape)
        }
        Node::Reshape { dims, .. } => reshape(operands[0], dims),
        Node::Transpose { permutation, .. } => {
            let mut sorted = permutation.clone();
            sorted.sort_unstable();
            (sorted.into_iter().eq(0..operands[0].len()))
                .then(|| permutation.iter().map(|&axis| operands[0][axis]).collect())
        }
        Node::Scatter { axis, .. } => scatter(*axis, operands[0], operands[1], operands[2]),
        Node::Gather { axis, .. } => (*axis < operands[0].len())
            .then(|| [&operands[0][..*axis], operands[1], &operands[0][axis + 1..]].concat()),
        Node::TopKValues { k, .. } | Node::TopKIndices { k, .. } => {
            let mut shape = first();
            let last = shape.last_mut()?;
            if last.is_some_and(|last| *k > last) {
                return None;
            }
            *last = Some(*k);
            Some(shape)
        }
    }
}

/// Updates agree with the input on all axes except the indexed one.
pub(crate) fn scatter(
    axis: usize,
    x: &[Option<usize>],
    indices: &[Option<usize>],
    updates: &[Option<usize>],
) -> Option<PartialShape> {
    let &[count] = indices else { return None };
    if x.len() != updates.len()
        || x.contains(&Some(0))
        || updates.contains(&Some(0))
        || count == Some(0)
    {
        return None;
    }
    same(count, *updates.get(axis)?)?;
    x.iter()
        .zip(updates)
        .enumerate()
        .map(|(i, (&src, &update))| {
            if i == axis {
                Some(src)
            } else {
                same(src, update)
            }
        })
        .collect()
}

/// A dimension that is the same in both operands.
fn same(lhs: Option<usize>, rhs: Option<usize>) -> Option<Option<usize>> {
    match (lhs, rhs) {
        (Some(l), Some(r)) => (l == r).then_some(lhs),
        _ => Some(lhs.or(rhs)),
    }
}

fn matmul(lhs: &PartialShape, rhs: &PartialShape) -> Option<PartialShape> {
    let (rows, sum) = match lhs.as_slice() {
        [sum] if rhs.len() == 2 => (None, *sum),
        [.., rows, sum] if rhs.len() >= 2 => (Some(*rows), *sum),
        _ => return None,
    };
    let (l, r) = (lhs.len().saturating_sub(2), rhs.len() - 2);
    same(sum, rhs[r])?;
    let mut shape = broadcast(&lhs[..l], &rhs[..r])?;
    shape.extend(rows);
    shape.push(rhs[r + 1]);
    Some(shape)
}

fn broadcast(lhs: &[Option<usize>], rhs: &[Option<usize>]) -> Option<PartialShape> {
    let rank = lhs.len().max(rhs.len());
    let dim = |shape: &[Option<usize>], axis: usize| match (axis + shape.len()).checked_sub(rank) {
        Some(axis) => shape[axis],
        None => Some(1),
    };
    (0..rank)
        .map(|axis| match (dim(lhs, axis), dim(rhs, axis)) {
            (Some(1), other) | (other, Some(1)) => Some(other),
            (Some(l), Some(r)) => (l == r).then_some(Some(l)),
            // The unknown one is the same or 1.
            (l, r) => Some(l.or(r)),
        })
        .collect()
}

fn reshape(shape: &[Option<usize>], dims: &[Dim]) -> Option<PartialShape> {
    if dims.iter().filter(|dim| matches!(dim, Dim::Infer)).count() > 1 {
        return None;
    }
    // The inferred dimension stays unknown: a dimension of the operand is.
    dims.iter()
        .map(|dim| match *dim {
            Dim::Fixed(size) => Some(Some(size)),
            Dim::Same(axis) => shape.get(axis).copied(),
            Dim::Infer => Some(None),
        })
        .collect()
}

/// Propagate each spatial dimension independently using the same checked
/// extent calculation as resolution. The group count was checked at build time.
pub(crate) fn conv2d(
    params: &crate::Conv2d,
    x: &[Option<usize>],
    w: &[Option<usize>],
) -> Option<PartialShape> {
    let [batch @ .., channels, h, width] = x else {
        return None;
    };
    let &[out, group_in, kh, kw] = w else {
        return None;
    };
    if batch.len() > 1
        || x.contains(&Some(0))
        || w.contains(&Some(0))
        || channels.is_some_and(|c| !c.is_multiple_of(params.groups))
        || out.is_some_and(|c| !c.is_multiple_of(params.groups))
    {
        return None;
    }
    if let Some(per_group) = group_in {
        let expected = per_group.checked_mul(params.groups)?;
        if channels.is_some_and(|c| c != expected) {
            return None;
        }
    }
    let spatial = |axis, input, kernel| match (input, kernel) {
        (Some(i), Some(k)) => params.spatial_extent(axis, i, k).ok().map(Some),
        _ => Some(None),
    };
    let mut shape = batch.to_vec();
    shape.extend([out, spatial(0, *h, kh)?, spatial(1, *width, kw)?]);
    Some(shape)
}
