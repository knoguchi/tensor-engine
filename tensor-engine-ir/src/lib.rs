#![doc = include_str!("../docs/graph-language.md")]

mod batch;
mod graph;
mod infer;
mod loop_batch;
mod node;
mod partial;
mod program;
mod resolve;
mod stages;
mod text;
pub use text::name as operator_name;
mod tiles;
mod types;

/// Limit for operator results and for tensors bound to inputs.
pub const MAX_RANK: usize = 8;

pub use batch::BatchStages;
pub use graph::{Graph, GraphBuilder, ValueId};
pub use node::{BinaryOp, CumulativeOp, Dim, Extent, Node, ReduceOp, UnaryOp};
pub use partial::PartialShape;
pub use program::{Limit, Loop, Program, Source, Start};
pub use resolve::{Resolution, ResolvedGraph};
pub use tensor_engine_core::Conv2d;
pub use tiles::TileMerge;
pub use types::{Cardinality, ShapeConstraint, TensorType};

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

mod axis;
pub use axis::AxisTiles;
