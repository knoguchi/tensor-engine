//! Result types of the operators.

use tensor_engine_core::{
    DType, Encoding, ErrorCode, TensorDescriptor, TensorError, infer_matmul, infer_matmul_dtype,
};

use crate::{Dim, Extent, MAX_RANK, Node, ShapeConstraint, TensorType};

/// Checks everything that is known about the operands of `node`, and returns
/// the result type. The shape is unknown if any operand shape is.
pub(crate) fn infer_type(node: &Node, operands: &[&TensorType]) -> Result<TensorType, TensorError> {
    let types: Vec<_> = (operands.iter())
        .map(|ty| (ty.dtype, ty.encoding))
        .collect();
    let (dtype, encoding) = infer_element(node, &types)?;

    let fixed: Option<Vec<_>> = operands
        .iter()
        .map(|ty| match &ty.shape {
            ShapeConstraint::Fixed(shape) => Some(shape.as_slice()),
            ShapeConstraint::Unknown => None,
        })
        .collect();
    // Other extents are known only with the shapes of the inputs.
    let is_dynamic = matches!(node, Node::Slice { start, len, .. }
        if !matches!((start, len), (Extent::Fixed(_), Extent::Fixed(_))));
    let shape = match fixed.filter(|_| !is_dynamic) {
        Some(shapes) => {
            check_selection(node, encoding, &shapes)?;
            ShapeConstraint::Fixed(infer_shape(node, &shapes)?)
        }
        None => {
            if let Node::MatMul { .. } = node {
                check_known_rank("left", operands[0], 1)?;
                check_known_rank("right", operands[1], 2)?;
            }
            if let Node::Scatter { axis, .. } = node {
                let rank = [0, 2]
                    .into_iter()
                    .find_map(|i| match &operands[i].shape {
                        ShapeConstraint::Fixed(s) => Some(s.len()),
                        ShapeConstraint::Unknown => None,
                    })
                    .unwrap_or(MAX_RANK);
                let known = |i: usize| match &operands[i].shape {
                    ShapeConstraint::Fixed(s) => s.iter().copied().map(Some).collect::<Vec<_>>(),
                    ShapeConstraint::Unknown => vec![None; if i == 1 { 1 } else { rank }],
                };
                crate::partial::scatter(*axis, &known(0), &known(1), &known(2)).ok_or_else(
                    || TensorError::new(ErrorCode::ShapeMismatch, "invalid scatter shapes"),
                )?;
            }
            if let Node::Conv2d { params, .. } = node {
                // Even with one dynamic input, reject impossible ranks and groups.
                let known = |ty: &TensorType, rank| match &ty.shape {
                    ShapeConstraint::Fixed(s) => s.iter().copied().map(Some).collect::<Vec<_>>(),
                    ShapeConstraint::Unknown => vec![None; rank],
                };
                crate::partial::conv2d(params, &known(operands[0], 3), &known(operands[1], 4))
                    .ok_or_else(|| {
                        TensorError::new(
                            ErrorCode::ShapeMismatch,
                            "invalid conv2d input or filter shape",
                        )
                    })?;
            }
            ShapeConstraint::Unknown
        }
    };
    Ok(TensorType {
        dtype,
        encoding,
        shape,
    })
}

/// Returns the result type for actual operands.
pub(crate) fn infer_descriptor(
    node: &Node,
    operands: &[&TensorDescriptor],
) -> Result<TensorDescriptor, TensorError> {
    let types: Vec<_> = (operands.iter())
        .map(|ty| (ty.dtype, ty.encoding))
        .collect();
    let shapes: Vec<_> = operands.iter().map(|ty| ty.shape.as_slice()).collect();
    let (dtype, encoding) = infer_element(node, &types)?;
    check_selection(node, encoding, &shapes)?;
    let shape = infer_shape(node, &shapes)?;
    Ok(TensorDescriptor::encoded(dtype, encoding, shape))
}

/// `gather` from `Q8_0` must keep the columns, which consist of blocks: it
/// selects whole matrices, or columns with a list of indices.
fn check_selection(
    node: &Node,
    encoding: Encoding,
    operands: &[&[usize]],
) -> Result<(), TensorError> {
    match *node {
        Node::Gather { axis, .. } if encoding == Encoding::Q8_0 => {
            match (operands[0].len().checked_sub(axis), operands[1].len()) {
                (Some(3..), _) | (Some(1), 1) => Ok(()),
                _ => Err(TensorError::new(
                    ErrorCode::ShapeMismatch,
                    format!("{node:?} of {encoding:?} with shapes {operands:?}"),
                )),
            }
        }
        _ => Ok(()),
    }
}

/// The type of the elements of the result, and how they are stored. Only three
/// operators read encoded tensors. The others get the elements themselves.
fn infer_element(
    node: &Node,
    operands: &[(DType, Encoding)],
) -> Result<(DType, Encoding), TensorError> {
    match node {
        Node::MatMul { .. } => {
            let dtype = infer_matmul_dtype(operands[0], operands[1])?;
            return Ok((dtype, Encoding::Plain));
        }
        Node::Gather { .. } if operands[1].1 == Encoding::Plain && !operands[0].1.is_half() => {
            infer_dtype(node, &[operands[0].0, operands[1].0])?;
            return Ok(operands[0]);
        }
        Node::Dequantize { .. } if operands[0].1 == Encoding::Q8_0 || operands[0].1.is_half() => {
            return Ok((operands[0].0, Encoding::Plain));
        }
        _ => {}
    }
    if let Some((_, encoding)) = operands.iter().find(|ty| ty.1 != Encoding::Plain) {
        return Err(TensorError::new(
            ErrorCode::UnsupportedDType,
            format!("{node:?} of {encoding:?}"),
        ));
    }
    let dtypes: Vec<_> = operands.iter().map(|ty| ty.0).collect();
    Ok((infer_dtype(node, &dtypes)?, Encoding::Plain))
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
    match node {
        Node::Scalar { dtype, .. } => float(*dtype),
        Node::Conv2d { params, .. } => {
            params.validate()?;
            if operands != [DType::Float32; 2] {
                return Err(TensorError::new(
                    ErrorCode::UnsupportedDType,
                    "conv2d requires two Float32 operands",
                ));
            }
            Ok(DType::Float32)
        }
        Node::Binary { .. } | Node::Concat { .. } => {
            if operands[0] != operands[1] {
                return Err(TensorError::new(
                    ErrorCode::DTypeMismatch,
                    format!("{node:?} of {:?} and {:?}", operands[0], operands[1]),
                ));
            }
            match node {
                Node::Concat { .. }
                | Node::Binary {
                    op: crate::BinaryOp::Add | crate::BinaryOp::Mul,
                    ..
                } => Ok(operands[0]),
                _ => float(operands[0]),
            }
        }
        Node::SumPartial { .. } => Ok(DType::UInt64),
        Node::ReduceSum { .. } => Ok(operands[0]),
        Node::Unary { .. }
        | Node::Reduce { .. }
        | Node::Cumulative { .. }
        | Node::Softmax { .. }
        | Node::TopKValues { .. } => float(operands[0]),
        Node::TopKIndices { .. } => float(operands[0]).map(|_| DType::UInt32),
        Node::Convert { dtype, .. } => Ok(*dtype),
        Node::Slice { .. } | Node::Reshape { .. } | Node::Transpose { .. } => Ok(operands[0]),
        Node::Dequantize { .. } => match operands[0] {
            DType::Int8 => Ok(DType::Float32),
            other => Err(TensorError::new(
                ErrorCode::UnsupportedDType,
                format!("{node:?} of {other:?}"),
            )),
        },
        Node::Contains { .. } => {
            if operands != [DType::UInt32; 2] {
                return Err(TensorError::new(
                    ErrorCode::DTypeMismatch,
                    format!("{node:?} of {operands:?}, expected UInt32"),
                ));
            }
            Ok(DType::UInt32)
        }
        Node::Scatter { .. } => {
            if operands != [DType::Float32, DType::UInt32, DType::Float32] {
                return Err(TensorError::new(
                    ErrorCode::DTypeMismatch,
                    "scatter requires Float32 data, UInt32 indices and Float32 updates",
                ));
            }
            Ok(DType::Float32)
        }
        Node::Gather { .. } => {
            if operands[1] != DType::UInt32 {
                return Err(TensorError::new(
                    ErrorCode::DTypeMismatch,
                    format!("indices are {:?}, expected UInt32", operands[1]),
                ));
            }
            Ok(operands[0])
        }
        Node::Input { .. } | Node::MatMul { .. } => Err(TensorError::new(
            ErrorCode::Internal,
            "the type is not inferred from the operands alone",
        )),
    }
}

pub(crate) fn infer_shape(node: &Node, operands: &[&[usize]]) -> Result<Vec<usize>, TensorError> {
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
        Node::Conv2d { params, .. } => params.output_shape(operands[0], operands[1]),
        Node::Unary { .. } | Node::Dequantize { .. } | Node::Convert { .. } => {
            Ok(operands[0].to_vec())
        }
        Node::Contains { .. } => Ok(operands[1].to_vec()),
        Node::Binary { .. } => broadcast(operands[0], operands[1]).ok_or_else(mismatch),
        Node::SumPartial { .. } => {
            let mut shape = operands[0].to_vec();
            *shape.first_mut().ok_or_else(mismatch)? = 2;
            Ok(shape)
        }
        Node::ReduceSum { axis, .. } | Node::Reduce { axis, .. } => {
            let mut shape = operands[0].to_vec();
            *shape.get_mut(*axis).ok_or_else(mismatch)? = 1;
            Ok(shape)
        }
        Node::Softmax { .. } | Node::Cumulative { .. } => match operands[0] {
            [] => Err(mismatch()),
            shape => Ok(shape.to_vec()),
        },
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
            axis,
            start: Extent::Fixed(start),
            len: Extent::Fixed(len),
            ..
        } => {
            let mut shape = operands[0].to_vec();
            let dim = shape.get_mut(*axis).ok_or_else(mismatch)?;
            if start.checked_add(*len).is_none_or(|end| end > *dim) {
                return Err(mismatch());
            }
            *dim = *len;
            Ok(shape)
        }
        Node::Slice { .. } => Err(mismatch()),
        Node::Reshape { dims, .. } => reshape(operands[0], dims).ok_or_else(mismatch),
        Node::Transpose { permutation, .. } => {
            let mut sorted = permutation.clone();
            sorted.sort_unstable();
            if !sorted.into_iter().eq(0..operands[0].len()) {
                return Err(mismatch());
            }
            Ok(permutation.iter().map(|&axis| operands[0][axis]).collect())
        }
        Node::Scatter { axis, .. } => {
            let mut expected = operands[0].to_vec();
            let &[count] = operands[1] else {
                return Err(mismatch());
            };
            if expected.contains(&0) || count == 0 {
                return Err(mismatch());
            }
            *expected.get_mut(*axis).ok_or_else(mismatch)? = count;
            if expected != operands[2] {
                return Err(mismatch());
            }
            Ok(operands[0].to_vec())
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
