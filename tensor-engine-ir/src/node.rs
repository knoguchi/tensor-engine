use tensor_engine_core::DType;

use crate::ValueId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnaryOp {
    Exp,
    Sqrt,
    Reciprocal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryOp {
    Add,
    Mul,
}

/// One dimension of a reshaped tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    Fixed(usize),
    /// The same as this axis of the operand.
    Same(usize),
    /// Whatever keeps the number of elements. At most one per shape.
    Infer,
}

/// An operator and its operands. Operators act on the tensor of one row.
///
/// Axes count from 0, the slowest-varying one.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Node {
    /// The input bound at position `index` when the graph is executed.
    Input {
        index: usize,
    },
    /// A tensor of rank 0, `value` rounded to `dtype`.
    Scalar {
        dtype: DType,
        value: f64,
    },
    MatMul {
        lhs: ValueId,
        rhs: ValueId,
    },
    Unary {
        op: UnaryOp,
        input: ValueId,
    },
    /// Dimensions are aligned at the end; those of size 1 are repeated.
    Binary {
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// Keeps `axis` with size 1.
    ReduceSum {
        input: ValueId,
        axis: usize,
    },
    /// Along the last axis.
    Softmax {
        input: ValueId,
    },
    Concat {
        lhs: ValueId,
        rhs: ValueId,
        axis: usize,
    },
    Slice {
        input: ValueId,
        axis: usize,
        start: usize,
        len: usize,
    },
    Reshape {
        input: ValueId,
        dims: Vec<Dim>,
    },
    /// Axis `i` of the result is axis `permutation[i]` of the operand.
    Transpose {
        input: ValueId,
        permutation: Vec<usize>,
    },
    /// Replaces `axis` by the axes of `indices`, a `UInt32` tensor. A `Q8_0`
    /// tensor keeps its blocks, so rows of its matrices cannot be selected.
    Gather {
        input: ValueId,
        indices: ValueId,
        axis: usize,
    },
    /// The elements of an `Int8` or `Q8_0` tensor as `Float32`.
    Dequantize {
        input: ValueId,
    },
    /// The `k` largest elements along the last axis, largest first.
    TopKValues {
        input: ValueId,
        k: usize,
    },
    /// The positions of `TopKValues`. Of equal elements, the first wins.
    TopKIndices {
        input: ValueId,
        k: usize,
    },
}

impl Node {
    pub fn operands(&self) -> impl Iterator<Item = ValueId> {
        let (first, second) = match *self {
            Node::Input { .. } | Node::Scalar { .. } => (None, None),
            Node::MatMul { lhs, rhs }
            | Node::Binary { lhs, rhs, .. }
            | Node::Concat { lhs, rhs, .. } => (Some(lhs), Some(rhs)),
            Node::Gather { input, indices, .. } => (Some(input), Some(indices)),
            Node::Unary { input, .. }
            | Node::ReduceSum { input, .. }
            | Node::Softmax { input }
            | Node::Slice { input, .. }
            | Node::Reshape { input, .. }
            | Node::Transpose { input, .. }
            | Node::Dequantize { input }
            | Node::TopKValues { input, .. }
            | Node::TopKIndices { input, .. } => (Some(input), None),
        };
        first.into_iter().chain(second)
    }
}
