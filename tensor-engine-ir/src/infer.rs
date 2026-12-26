//! Result types of the operators.

use tensor_engine_core::{
    DType, ErrorCode, TensorDescriptor, TensorError, infer_matmul, infer_matmul_dtype,
};

use crate::{Dim, MAX_RANK, Node, ShapeConstraint, TensorType};

/// Checks everything that is known about the operands of `node`, and returns
/// the result type. The shape is unknown if any operand shape is.
pub(crate) fn infer_type(node: &Node, operands: &[&TensorType]) -> Result<TensorType, TensorError> {
    let dtypes: Vec<_> = operands.iter().map(|ty| ty.dtype).collect();
    let dtype = infer_dtype(node, &dtypes)?;

    let fixed: Option<Vec<_>> = operands
        .iter()
        .map(|ty| match &ty.shape {
            ShapeConstraint::Fixed(shape) => Some(shape.as_slice()),
            ShapeConstraint::Unknown => None,
        })
        .collect();
    let shape = match fixed {
        Some(shapes) => {
            check_selection(node, dtype, &shapes)?;
            ShapeConstraint::Fixed(infer_shape(node, &shapes)?)
        }
        None => {
            if let Node::MatMul { .. } = node {
                check_known_rank("left", operands[0], 1)?;
                check_known_rank("right", operands[1], 2)?;
            }
            ShapeConstraint::Unknown
        }
    };
    Ok(TensorType { dtype, shape })
}

/// Returns the result type for actual operands.
pub(crate) fn infer_descriptor(
    node: &Node,
    operands: &[&TensorDescriptor],
) -> Result<TensorDescriptor, TensorError> {
    let dtypes: Vec<_> = operands.iter().map(|ty| ty.dtype).collect();
    let shapes: Vec<_> = operands.iter().map(|ty| ty.shape.as_slice()).collect();
    let dtype = infer_dtype(node, &dtypes)?;
    check_selection(node, dtype, &shapes)?;
    Ok(TensorDescriptor::new(dtype, infer_shape(node, &shapes)?))
}

/// `gather` from `Q8_0` must keep the columns, which consist of blocks: it
/// selects whole matrices, or columns with a list of indices.
fn check_selection(node: &Node, dtype: DType, operands: &[&[usize]]) -> Result<(), TensorError> {
    match *node {
        Node::Gather { axis, .. } if dtype == DType::Q8_0 => {
            match (operands[0].len().checked_sub(axis), operands[1].len()) {
                (Some(3..), _) | (Some(1), 1) => Ok(()),
                _ => Err(TensorError::new(
                    ErrorCode::ShapeMismatch,
                    format!("{node:?} of {dtype:?} with shapes {operands:?}"),
                )),
            }
        }
        _ => Ok(()),
    }
}

fn infer_dtype(node: &Node, operands: &[DType]) -> Result<DType, TensorError> {
    let float = |dtype: DType| {
        if dtype.is_float() {
            Ok(dtype)
        } else {
            Err(TensorError::new(
                ErrorCode::UnsupportedDType,
                format!("{node:?} of {dtype:?}"),
            ))
        }
    };
    let plain = |dtype: DType| match dtype {
        DType::UInt32 | DType::Int8 => Ok(dtype),
        _ => float(dtype),
    };
    match node {
        Node::Scalar { dtype, .. } => float(*dtype),
        Node::MatMul { .. } => infer_matmul_dtype(operands[0], operands[1]),
        Node::Binary { .. } | Node::Concat { .. } => {
            if operands[0] != operands[1] {
                return Err(TensorError::new(
                    ErrorCode::DTypeMismatch,
                    format!("{node:?} of {:?} and {:?}", operands[0], operands[1]),
                ));
            }
            match node {
                Node::Concat { .. } => plain(operands[0]),
                _ => float(operands[0]),
            }
        }
        Node::Unary { .. }
        | Node::ReduceSum { .. }
        | Node::Softmax { .. }
        | Node::TopKValues { .. } => float(operands[0]),
        Node::TopKIndices { .. } => float(operands[0]).map(|_| DType::UInt32),
        Node::SoftmaxWeightedSum { .. } | Node::Attention { .. } => {
            if operands.is_empty() || operands.iter().any(|dtype| *dtype != operands[0]) {
                return Err(TensorError::new(
                    ErrorCode::DTypeMismatch,
                    format!("{node:?} of {operands:?}"),
                ));
            }
            float(operands[0])
        }
        Node::Rope { .. } => {
            if operands[1] != DType::Float32 || operands[2] != DType::Float32 {
                return Err(TensorError::new(
                    ErrorCode::DTypeMismatch,
                    format!("{node:?} of {operands:?}"),
                ));
            }
            float(operands[0])
        }
        Node::RmsNorm { .. } | Node::SiluMul { .. } => {
            if operands.len() != 2 || operands[0] != operands[1] {
                return Err(TensorError::new(
                    ErrorCode::DTypeMismatch,
                    format!("{node:?} of {operands:?}"),
                ));
            }
            float(operands[0])
        }
        Node::Slice { .. } | Node::Reshape { .. } | Node::Transpose { .. } => plain(operands[0]),
        Node::Dequantize { .. } => match operands[0] {
            DType::Int8 | DType::Q8_0 => Ok(DType::Float32),
            other => Err(TensorError::new(
                ErrorCode::UnsupportedDType,
                format!("{node:?} of {other:?}"),
            )),
        },
        Node::Gather { .. } => {
            if operands[1] != DType::UInt32 {
                return Err(TensorError::new(
                    ErrorCode::DTypeMismatch,
                    format!("indices are {:?}, expected UInt32", operands[1]),
                ));
            }
            Ok(operands[0])
        }
        Node::Input { .. } => Err(TensorError::new(
            ErrorCode::Internal,
            "an input has a declared type",
        )),
    }
}

fn infer_shape(node: &Node, operands: &[&[usize]]) -> Result<Vec<usize>, TensorError> {
    let shape = infer_any_shape(node, operands)?;
    // Without a limit, a few operators could make a shape of any length.
    if shape.len() > MAX_RANK {
        return Err(TensorError::new(
            ErrorCode::UnsupportedRank,
            format!("result of rank {} is above {MAX_RANK}", shape.len()),
        ));
    }
    Ok(shape)
}

fn infer_any_shape(node: &Node, operands: &[&[usize]]) -> Result<Vec<usize>, TensorError> {
    let mismatch = || {
        TensorError::new(
            ErrorCode::ShapeMismatch,
            format!("{node:?} of shapes {operands:?}"),
        )
    };
    match node {
        Node::Input { .. } | Node::Scalar { .. } => Ok(Vec::new()),
        Node::MatMul { .. } => infer_matmul_shape(operands[0], operands[1]),
        Node::Unary { .. } | Node::Dequantize { .. } => Ok(operands[0].to_vec()),
        Node::Binary { .. } => broadcast(operands[0], operands[1]).ok_or_else(mismatch),
        Node::ReduceSum { axis, .. } => {
            let mut shape = operands[0].to_vec();
            *shape.get_mut(*axis).ok_or_else(mismatch)? = 1;
            Ok(shape)
        }
        Node::Softmax { .. } => match operands[0] {
            [] => Err(mismatch()),
            shape => Ok(shape.to_vec()),
        },
        Node::RmsNorm { .. } => {
            let (x, w) = (operands[0], operands[1]);
            match (x.last(), w) {
                (Some(last), [w]) if last == w => Ok(x.to_vec()),
                _ => Err(mismatch()),
            }
        }
        Node::Rope { .. } => {
            let x = operands[0];
            let angles = [x.len().checked_sub(2).map(|i| x[i]), x.last().copied()];
            match (angles, operands[1], operands[2]) {
                ([Some(tokens), Some(head)], [t, h, 1], [t2, h2, 1])
                    if head > 0
                        && head % 2 == 0
                        && *t == tokens
                        && *h == head / 2
                        && t2 == t
                        && h2 == h =>
                {
                    Ok(x.to_vec())
                }
                _ => Err(mismatch()),
            }
        }
        Node::SiluMul { .. } => {
            if operands[0] == operands[1] && !operands[0].is_empty() {
                Ok(operands[0].to_vec())
            } else {
                Err(mismatch())
            }
        }
        Node::Attention { .. } => {
            let query = operands[0];
            if query.len() != 4 || operands.len() < 4 || operands.len() % 2 != 0 {
                return Err(mismatch());
            }
            let (kv_heads, groups, tokens, head) = (query[0], query[1], query[2], query[3]);
            let mut positions = 0usize;
            for pair in operands[2..].chunks_exact(2) {
                match (pair[0], pair[1]) {
                    (&[k0, len, k2], &[v0, vlen, v2])
                        if k0 == kv_heads
                            && v0 == kv_heads
                            && k2 == head
                            && v2 == head
                            && vlen == len =>
                    {
                        positions += len;
                    }
                    _ => return Err(mismatch()),
                }
            }
            match operands[1] {
                [t, p] if *t == tokens && *p == positions && groups > 0 => Ok(query.to_vec()),
                _ => Err(mismatch()),
            }
        }
        Node::SoftmaxWeightedSum { .. } => {
            if operands.is_empty() {
                return Err(mismatch());
            }
            let mut width = None;
            for pair in operands.chunks_exact(2) {
                let n = match pair[0] {
                    [n] => *n,
                    _ => return Err(mismatch()),
                };
                let c = match pair[1] {
                    [rows, c] if *rows == n => *c,
                    _ => return Err(mismatch()),
                };
                if *width.get_or_insert(c) != c {
                    return Err(mismatch());
                }
            }
            Ok(vec![width.ok_or_else(mismatch)?])
        }
        Node::Concat { axis, .. } => {
            let (lhs, rhs) = (operands[0], operands[1]);
            let same = lhs.len() == rhs.len()
                && (0..lhs.len()).all(|other| other == *axis || lhs[other] == rhs[other]);
            if !same || *axis >= lhs.len() {
                return Err(mismatch());
            }
            let mut shape = lhs.to_vec();
            shape[*axis] = lhs[*axis].checked_add(rhs[*axis]).ok_or_else(mismatch)?;
            Ok(shape)
        }
        Node::Slice {
            axis, start, len, ..
        } => {
            let mut shape = operands[0].to_vec();
            let dim = shape.get_mut(*axis).ok_or_else(mismatch)?;
            if start.checked_add(*len).is_none_or(|end| end > *dim) {
                return Err(mismatch());
            }
            *dim = *len;
            Ok(shape)
        }
        Node::Reshape { dims, .. } => reshape(operands[0], dims).ok_or_else(mismatch),
        Node::Transpose { permutation, .. } => {
            let mut sorted = permutation.clone();
            sorted.sort_unstable();
            if !sorted.into_iter().eq(0..operands[0].len()) {
                return Err(mismatch());
            }
            Ok(permutation.iter().map(|&axis| operands[0][axis]).collect())
        }
        Node::Gather { axis, .. } => {
            if *axis >= operands[0].len() {
                return Err(mismatch());
            }
            Ok([&operands[0][..*axis], operands[1], &operands[0][axis + 1..]].concat())
        }
        Node::TopKValues { k, .. } | Node::TopKIndices { k, .. } => {
            let mut shape = operands[0].to_vec();
            let last = shape.last_mut().ok_or_else(mismatch)?;
            if *k > *last || u32::try_from(*last).is_err() {
                return Err(mismatch());
            }
            *last = *k;
            Ok(shape)
        }
    }
}

/// `[n] × [n, m]`, or `[.., k, n] × [.., n, m]` with broadcast leading
/// dimensions.
fn infer_matmul_shape(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>, TensorError> {
    let (Some(l), Some(r)) = (lhs.len().checked_sub(2), rhs.len().checked_sub(2)) else {
        return matrix_product(lhs, rhs);
    };
    let batch = broadcast(&lhs[..l], &rhs[..r]).ok_or_else(|| {
        TensorError::new(
            ErrorCode::ShapeMismatch,
            format!("matmul of shapes {lhs:?} and {rhs:?}"),
        )
    })?;
    Ok([batch, matrix_product(&lhs[l..], &rhs[r..])?].concat())
}

fn matrix_product(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>, TensorError> {
    // The dtype has been checked and does not affect the shape.
    let descriptor = |shape| TensorDescriptor::new(DType::Float32, shape);
    Ok(infer_matmul(&descriptor(lhs), &descriptor(rhs))?.shape)
}

fn broadcast(lhs: &[usize], rhs: &[usize]) -> Option<Vec<usize>> {
    let rank = lhs.len().max(rhs.len());
    let dim = |shape: &[usize], axis: usize| match (axis + shape.len()).checked_sub(rank) {
        Some(axis) => shape[axis],
        None => 1,
    };
    (0..rank)
        .map(|axis| match (dim(lhs, axis), dim(rhs, axis)) {
            (l, r) if l == r => Some(l),
            (1, r) => Some(r),
            (l, 1) => Some(l),
            _ => None,
        })
        .collect()
}

fn reshape(shape: &[usize], dims: &[Dim]) -> Option<Vec<usize>> {
    let product = |shape: &[usize]| shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b));
    let elements = product(shape)?;

    let mut result = Vec::with_capacity(dims.len());
    let mut inferred = None;
    for dim in dims {
        result.push(match *dim {
            Dim::Fixed(size) => size,
            Dim::Same(axis) => *shape.get(axis)?,
            Dim::Infer => {
                if inferred.replace(result.len()).is_some() {
                    return None;
                }
                1
            }
        });
    }
    if let Some(position) = inferred {
        // Ambiguous if another dimension is 0.
        result[position] = elements.checked_div(product(&result)?)?;
    }
    (product(&result)? == elements).then_some(result)
}

fn check_known_rank(side: &str, ty: &TensorType, minimum: usize) -> Result<(), TensorError> {
    match &ty.shape {
        ShapeConstraint::Fixed(shape) if shape.len() < minimum => Err(TensorError::new(
            ErrorCode::UnsupportedRank,
            format!("matmul with a {side} operand of rank {}", shape.len()),
        )),
        _ => Ok(()),
    }
}
