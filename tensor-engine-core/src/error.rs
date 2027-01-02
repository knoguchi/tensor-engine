use std::fmt;

/// Stable error codes shared with the C ABI. Never renumber these.
/// Code 0 is reserved for success in the C ABI.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorCode {
    UnsupportedDType = 1,
    DTypeMismatch = 2,
    UnsupportedRank = 3,
    ShapeMismatch = 4,
    OutputMismatch = 5,
    RowCountMismatch = 6,
    SizeOverflow = 7,
    InvalidBuffer = 8,
    ResourceExhausted = 9,
    Internal = 10,
    InvalidGraph = 11,
    InputMismatch = 12,
    IndexOutOfRange = 13,
    Cancelled = 14,
    NumericalMismatch = 15,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorError {
    code: ErrorCode,
    message: String,
}

impl TensorError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn code(&self) -> ErrorCode {
        self.code
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}

impl std::error::Error for TensorError {}
