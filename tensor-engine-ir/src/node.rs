use tensor_engine_core::DType;

use crate::{Conv2d, ValueId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnaryOp {
    Exp,
    Sqrt,
    Reciprocal,
    Abs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryOp {
    /// Floating-point difference.
    Sub,
    Add,
    Mul,
    /// The larger operand. If one is NaN, the other one.
    Max,
    /// The smaller operand. If one is NaN, the other one.
    Min,
    /// 1 if the operand on the left is less, and 0 otherwise.
    Less,
    /// 1 if the operands are equal, and 0 otherwise.
    Equal,
    /// The operand on the left where the one on the right is not 0, and -0
    /// elsewhere, which adds nothing to any number.
    Keep,
}

/// How [`Node::Reduce`] combines the elements. NaN counts only for `Prod`,
/// or if there is nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReduceOp {
    Max,
    Min,
    Prod,
}

/// What [`Node::Cumulative`] keeps of the elements so far. NaN is as in
/// [`ReduceOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CumulativeOp {
    Sum,
    Max,
    Min,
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

/// A position or length that can depend on the shapes of graph inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Extent {
    Fixed(usize),
    /// The size of an axis of a graph input.
    Size {
        input: ValueId,
        axis: usize,
    },
    Add(Box<Extent>, Box<Extent>),
    Sub(Box<Extent>, Box<Extent>),
}

impl Extent {
    /// `None` if an axis is unknown, or the result is negative or too large.
    pub(crate) fn evaluate(
        &self,
        size: &impl Fn(ValueId, usize) -> Option<usize>,
    ) -> Option<usize> {
        match self {
            Extent::Fixed(value) => Some(*value),
            Extent::Size { input, axis } => size(*input, *axis),
            Extent::Add(a, b) => a.evaluate(size)?.checked_add(b.evaluate(size)?),
            Extent::Sub(a, b) => a.evaluate(size)?.checked_sub(b.evaluate(size)?),
        }
    }

    pub(crate) fn inputs(&self, visit: &mut impl FnMut(ValueId)) {
        match self {
            Extent::Fixed(_) => (),
            Extent::Size { input, .. } => visit(*input),
            Extent::Add(a, b) | Extent::Sub(a, b) => {
                a.inputs(visit);
                b.inputs(visit);
            }
        }
    }
}

impl From<usize> for Extent {
    fn from(value: usize) -> Self {
        Extent::Fixed(value)
    }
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
    /// Spatial cross-correlation of CHW or NCHW data with OIHW filters.
    Conv2d {
        input: ValueId,
        filter: ValueId,
        params: Conv2d,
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
    /// Internal leading-axis reduction. Two UInt64 planes carry a wide
    /// partial per lane. Only the streaming planner creates this node.
    #[doc(hidden)]
    SumPartial {
        input: ValueId,
    },
    /// Keeps `axis` with size 1.
    ReduceSum {
        input: ValueId,
        axis: usize,
    },
    /// Keeps `axis` with size 1.
    Reduce {
        op: ReduceOp,
        input: ValueId,
        axis: usize,
    },
    /// For each element, the result for it and those before it along the last
    /// axis.
    Cumulative {
        op: CumulativeOp,
        input: ValueId,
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
    /// The extents of a node of a resolved graph are fixed.
    Slice {
        input: ValueId,
        axis: usize,
        start: Extent,
        len: Extent,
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
    /// Replace or add Float32 slices along one axis in UInt32 index order.
    /// Skip out-of-range destinations. For replacement the last write wins.
    Scatter {
        input: ValueId,
        indices: ValueId,
        updates: ValueId,
        axis: usize,
        add: bool,
    },
    /// The elements of an `Int8` or `Q8_0` tensor as `Float32`.
    Dequantize {
        input: ValueId,
    },
    /// The elements as numbers of another type, any but `Q8_0`. An integer type
    /// takes the closest number that it has to the one without the fraction,
    /// and 0 for NaN. A floating type rounds to the nearest number.
    Convert {
        input: ValueId,
        dtype: DType,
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
    /// For each element of `input`, 1 if it is an element of `set`, and 0
    /// otherwise. All are `UInt32`.
    Contains {
        set: ValueId,
        input: ValueId,
    },
}

impl Node {
    pub fn operands(&self) -> impl Iterator<Item = ValueId> {
        let (first, second, third) = match *self {
            Node::Input { .. } | Node::Scalar { .. } => (None, None, None),
            Node::MatMul { lhs, rhs }
            | Node::Binary { lhs, rhs, .. }
            | Node::Concat { lhs, rhs, .. } => (Some(lhs), Some(rhs), None),
            Node::Contains { set, input } => (Some(set), Some(input), None),
            Node::Conv2d { input, filter, .. } => (Some(input), Some(filter), None),
            Node::Scatter {
                input,
                indices,
                updates,
                ..
            } => (Some(input), Some(indices), Some(updates)),
            Node::Gather { input, indices, .. } => (Some(input), Some(indices), None),
            Node::Unary { input, .. }
            | Node::SumPartial { input }
            | Node::ReduceSum { input, .. }
            | Node::Reduce { input, .. }
            | Node::Cumulative { input, .. }
            | Node::Softmax { input }
            | Node::Slice { input, .. }
            | Node::Reshape { input, .. }
            | Node::Transpose { input, .. }
            | Node::Dequantize { input }
            | Node::Convert { input, .. }
            | Node::TopKValues { input, .. }
            | Node::TopKIndices { input, .. } => (Some(input), None, None),
        };
        first.into_iter().chain(second).chain(third)
    }
}
