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
    /// RMS normalization along the last axis, times `weight` of shape `[last]`:
    /// `input / sqrt(mean(input * input) + epsilon) * weight`.
    RmsNorm {
        input: ValueId,
        weight: ValueId,
        epsilon: f64,
    },
    /// `silu(gate) * up`, elementwise: `gate / (1 + exp(-gate)) * up`.
    SiluMul {
        gate: ValueId,
        up: ValueId,
    },
    /// Attention of `query`, `[kv_heads, groups, tokens, head]`, to the keys and values
    /// of blocks, each `[kv_heads, len, head]`, taken in order over the positions. The
    /// scores are the dot products of the query with the keys plus `mask`, of shape
    /// `[tokens, positions]`; the output is their softmax-weighted sum of the values,
    /// of the shape of `query`. The query is not scaled.
    Attention {
        query: ValueId,
        mask: ValueId,
        blocks: Vec<(ValueId, ValueId)>,
    },
    /// Rotary embedding of adjacent pairs along the last axis. The input is
    /// `[..., tokens, head]`, and `cos` and `sin` are `[tokens, head / 2, 1]`,
    /// shared by all rows. Pair `i` of token `t` becomes
    /// `(a * cos - b * sin, b * cos + a * sin)` for `(a, b)` the pair.
    Rope {
        input: ValueId,
        cos: ValueId,
        sin: ValueId,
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
    /// Softmax-weighted sums over blocks of rows, as one row of shape `[c]`.
    /// Block `i` is the pair `(scores, values)`: scores of shape `[n]` and
    /// values of shape `[n, c]`. Each block is reduced on its own, and the
    /// results are combined with log-sum-exp, so the order of the blocks does
    /// not matter.
    SoftmaxWeightedSum {
        blocks: Vec<(ValueId, ValueId)>,
    },
}

impl Node {
    pub fn operands(&self) -> impl Iterator<Item = ValueId> {
        let operands: Vec<ValueId> = match self {
            Node::Input { .. } | Node::Scalar { .. } => Vec::new(),
            Node::MatMul { lhs, rhs }
            | Node::Binary { lhs, rhs, .. }
            | Node::Concat { lhs, rhs, .. } => vec![*lhs, *rhs],
            Node::Gather { input, indices, .. } => vec![*input, *indices],
            Node::Unary { input, .. }
            | Node::ReduceSum { input, .. }
            | Node::Softmax { input }
            | Node::Slice { input, .. }
            | Node::Reshape { input, .. }
            | Node::Transpose { input, .. }
            | Node::Dequantize { input }
            | Node::TopKValues { input, .. }
            | Node::TopKIndices { input, .. } => vec![*input],
            Node::RmsNorm { input, weight, .. } => vec![*input, *weight],
            Node::SiluMul { gate, up } => vec![*gate, *up],
            Node::Rope { input, cos, sin } => vec![*input, *cos, *sin],
            Node::Attention {
                query,
                mask,
                blocks,
            } => {
                let mut operands = vec![*query, *mask];
                operands.extend(blocks.iter().flat_map(|&(keys, values)| [keys, values]));
                operands
            }
            Node::SoftmaxWeightedSum { blocks } => blocks
                .iter()
                .flat_map(|&(scores, values)| [scores, values])
                .collect(),
        };
        operands.into_iter()
    }
}
