use tensor_core::{DType, ErrorCode, TensorDescriptor, TensorError, infer_matmul};

/// What is known about a shape before any data is available.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ShapeConstraint {
    /// Neither the rank nor any dimension is known.
    Unknown,
    Fixed(Vec<usize>),
}

/// Type of a graph value for a single row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorType {
    pub dtype: DType,
    pub shape: ShapeConstraint,
}

impl TensorType {
    /// Whether an actual tensor type satisfies this declared type.
    pub fn accepts(&self, actual: &TensorDescriptor) -> bool {
        self.dtype == actual.dtype
            && match &self.shape {
                ShapeConstraint::Unknown => true,
                ShapeConstraint::Fixed(shape) => *shape == actual.shape,
            }
    }
}

/// Whether a value differs between rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cardinality {
    PerRow,
    /// All rows have the same value.
    Shared,
}

/// Static checks and result type of `matmul`, as far as shapes are known.
pub(crate) fn infer_matmul_type(
    lhs: &TensorType,
    rhs: &TensorType,
) -> Result<TensorType, TensorError> {
    use ShapeConstraint::{Fixed, Unknown};

    if lhs.dtype != rhs.dtype {
        return Err(TensorError::new(
            ErrorCode::DTypeMismatch,
            format!("matmul of {:?} and {:?}", lhs.dtype, rhs.dtype),
        ));
    }
    let shape = match (&lhs.shape, &rhs.shape) {
        (Fixed(l), Fixed(r)) => {
            let result = infer_matmul(
                &TensorDescriptor::new(lhs.dtype, l.as_slice()),
                &TensorDescriptor::new(rhs.dtype, r.as_slice()),
            )?;
            Fixed(result.shape)
        }
        (Fixed(l), Unknown) if !matches!(l.len(), 1 | 2) => {
            return Err(unsupported_rank("left", l.len()));
        }
        (Unknown, Fixed(r)) if r.len() != 2 => {
            return Err(unsupported_rank("right", r.len()));
        }
        _ => Unknown,
    };
    Ok(TensorType {
        dtype: lhs.dtype,
        shape,
    })
}

fn unsupported_rank(side: &str, rank: usize) -> TensorError {
    TensorError::new(
        ErrorCode::UnsupportedRank,
        format!("matmul with a {side} operand of rank {rank}"),
    )
}
