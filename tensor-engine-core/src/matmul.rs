use crate::{
    DType, Encoding, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};

/// Per-row dimensions of a multiplication `[k, n] × [n, m]`. A rank-1 left
/// operand has `k == 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatmulDims {
    pub k: usize,
    pub n: usize,
    pub m: usize,
}

/// Returns the result dtype of `matmul`: that of the left operand, which is
/// not encoded. The right one has the same, or is 8-bit for `Float32`.
pub fn infer_matmul_dtype(
    lhs: (DType, Encoding),
    rhs: (DType, Encoding),
) -> Result<DType, TensorError> {
    let unsupported = |encoding: Encoding, side: &str| {
        TensorError::new(
            ErrorCode::UnsupportedDType,
            format!("matmul with {encoding:?} on the {side}"),
        )
    };
    let ((lhs, Encoding::Plain), (rhs, encoding)) = (lhs, rhs) else {
        return Err(unsupported(lhs.1, "left"));
    };
    match (lhs, rhs) {
        (DType::Float32, DType::Float32) => Ok(DType::Float32),
        _ if encoding != Encoding::Plain => Err(unsupported(encoding, "right")),
        (DType::Float32, DType::Int8) => Ok(DType::Float32),
        _ if lhs != rhs => Err(TensorError::new(
            ErrorCode::DTypeMismatch,
            format!("matmul of {lhs:?} and {rhs:?}"),
        )),
        (DType::Float64, _) => Ok(DType::Float64),
        _ => Err(TensorError::new(
            ErrorCode::UnsupportedDType,
            format!("matmul of {lhs:?}"),
        )),
    }
}

/// Returns the per-row result type of `matmul`.
///
/// Needs no data, so a planner can use it for static checks.
pub fn infer_matmul(
    lhs: &TensorDescriptor,
    rhs: &TensorDescriptor,
) -> Result<TensorDescriptor, TensorError> {
    let dtype = infer_matmul_dtype((lhs.dtype, lhs.encoding), (rhs.dtype, rhs.encoding))?;
    let dims = dims(lhs, rhs)?;
    rhs.check_encoding()?;
    let shape = match lhs.rank() {
        1 => vec![dims.m],
        _ => vec![dims.k, dims.m],
    };
    Ok(TensorDescriptor::new(dtype, shape))
}

/// Performs every check that `matmul` requires before writing output, in
/// error-code order. Shared by all backends.
pub fn validate_matmul(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &TensorBatchOutput<'_>,
) -> Result<MatmulDims, TensorError> {
    let result = infer_matmul(&lhs.descriptor, &rhs.descriptor)?;
    if output.descriptor != result {
        return Err(TensorError::new(
            ErrorCode::OutputMismatch,
            format!("output is {:?}, expected {result:?}", output.descriptor),
        ));
    }
    if lhs.rows != rhs.rows || lhs.rows != output.rows {
        return Err(TensorError::new(
            ErrorCode::RowCountMismatch,
            format!(
                "row counts are {} (lhs), {} (rhs), {} (output)",
                lhs.rows, rhs.rows, output.rows
            ),
        ));
    }

    let stored = |batch: &TensorBatch<'_>| if batch.is_constant { 1 } else { batch.rows };
    let lhs_size = lhs.descriptor.byte_size(stored(lhs))?;
    let rhs_size = rhs.descriptor.byte_size(stored(rhs))?;
    let output_size = result.byte_size(output.rows)?;

    lhs.data.check("lhs", lhs_size, lhs.descriptor.align())?;
    rhs.data.check("rhs", rhs_size, rhs.descriptor.align())?;
    output.data.check("output", output_size, result.align())?;

    dims(&lhs.descriptor, &rhs.descriptor)
}

fn dims(lhs: &TensorDescriptor, rhs: &TensorDescriptor) -> Result<MatmulDims, TensorError> {
    let (k, n, rhs_n, m) = match (lhs.shape.as_slice(), rhs.shape.as_slice()) {
        (&[n], &[rhs_n, m]) => (1, n, rhs_n, m),
        (&[k, n], &[rhs_n, m]) => (k, n, rhs_n, m),
        _ => {
            return Err(TensorError::new(
                ErrorCode::UnsupportedRank,
                format!("matmul of rank {} and rank {}", lhs.rank(), rhs.rank()),
            ));
        }
    };
    if n != rhs_n {
        return Err(TensorError::new(
            ErrorCode::ShapeMismatch,
            format!("matmul of shapes {:?} and {:?}", lhs.shape, rhs.shape),
        ));
    }
    Ok(MatmulDims { k, n, m })
}
