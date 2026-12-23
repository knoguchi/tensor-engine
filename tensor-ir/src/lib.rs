//! Backend-independent tensor computation graphs.
//!
//! The rules implemented here are defined in `docs/TENSOR_IR_SPEC.md`.

mod graph;
mod resolve;
mod types;

pub use graph::{Graph, GraphBuilder, Node, ValueId};
pub use resolve::ResolvedGraph;
pub use types::{Cardinality, ShapeConstraint, TensorType};
