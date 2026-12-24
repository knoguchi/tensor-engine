//! Backend-independent tensor computation graphs.
//!
//! The rules implemented here are defined in `docs/TENSOR_IR_SPEC.md`.

mod graph;
mod infer;
mod node;
mod resolve;
mod text;
mod types;

/// Limit for operator results and for tensors bound to inputs.
pub const MAX_RANK: usize = 8;

pub use graph::{Graph, GraphBuilder, ValueId};
pub use node::{BinaryOp, Dim, Node, UnaryOp};
pub use resolve::ResolvedGraph;
pub use types::{Cardinality, ShapeConstraint, TensorType};

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
