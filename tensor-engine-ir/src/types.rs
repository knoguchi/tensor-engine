use tensor_engine_core::{DType, Encoding, TensorDescriptor};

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
    pub encoding: Encoding,
    pub shape: ShapeConstraint,
}

impl TensorType {
    /// A type with [`Encoding::Plain`].
    pub fn new(dtype: DType, shape: ShapeConstraint) -> Self {
        Self {
            dtype,
            encoding: Encoding::Plain,
            shape,
        }
    }

    /// Whether an actual tensor type satisfies this declared type.
    pub fn accepts(&self, actual: &TensorDescriptor) -> bool {
        (self.dtype, self.encoding) == (actual.dtype, actual.encoding)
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
