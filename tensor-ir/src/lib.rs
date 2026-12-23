//! Backend-independent tensor computation graphs.
//!
//! The rules implemented here are defined in `docs/TENSOR_IR_SPEC.md`.

mod graph;
mod infer;
mod node;
mod resolve;
mod types;

pub use graph::{Graph, GraphBuilder, ValueId};
pub use node::{BinaryOp, Dim, Node, UnaryOp};
pub use resolve::ResolvedGraph;
pub use types::{Cardinality, ShapeConstraint, TensorType};
