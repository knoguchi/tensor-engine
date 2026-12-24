//! Database-independent tensor types and contracts.
//!
//! The rules implemented here are defined in
//! `docs/tensor_core_semantics_specification_v0.1.md`.

mod batch;
mod buffer;
mod descriptor;
mod dtype;
mod error;
mod matmul;

pub use batch::{TensorBatch, TensorBatchOutput};
pub use buffer::{BufferView, MutableBufferView};
pub use descriptor::TensorDescriptor;
pub use dtype::{DType, Element, Q8Block};
pub use error::{ErrorCode, TensorError};
pub use matmul::{MatmulDims, infer_matmul, infer_matmul_dtype, validate_matmul};

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
