#![doc = include_str!("../docs/tensor-semantics.md")]

mod accelerator;
mod batch;
mod buffer;
pub mod codec;
mod conv;
mod descriptor;
mod dtype;
mod encoding;
mod error;
mod half;
mod matmul;
pub mod memory;
pub mod native_half;
pub mod sparse;

pub use accelerator::MatmulAccelerator;
pub use batch::{TensorBatch, TensorBatchOutput};
pub use buffer::{BufferView, MutableBufferView};
pub use conv::Conv2d;
pub use descriptor::TensorDescriptor;
pub use dtype::{DType, Element, Q8Block};
pub use encoding::Encoding;
pub use error::{ErrorCode, TensorError};
pub use half::{BFloat16, Float16};
pub use matmul::{MatmulDims, infer_matmul, infer_matmul_dtype, validate_matmul};

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

/// Shared CUDA and Metal implementation of the integer graph operators.
#[doc(hidden)]
pub const WIDE_KERNEL: &str = include_str!("wide.h");
