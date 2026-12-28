//! Model operations expressed in terms of the portable F32 graph language.

use tensor_engine_core::{DType, ErrorCode, TensorError};
use tensor_engine_ir::{
    BinaryOp::{Add, Mul},
    Dim, GraphBuilder, MAX_RANK,
    UnaryOp::{Exp, Reciprocal, Sqrt},
    ValueId,
};

/// A high-level F32 operation. All operands belong to the destination builder.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    /// Normalize [tokens, width] across the last axis, then multiply by weight.
    RmsNorm {
        x: ValueId,
        weight: ValueId,
        width: usize,
        epsilon: f64,
    },
    /// Elementwise SiLU(gate) times up.
    SiluMul { gate: ValueId, up: ValueId },
    /// Rotate adjacent pairs of the last axis. The three angle tables have
    /// shape [tokens, head / 2, 1] and can be shared by all layers.
    Rope {
        x: ValueId,
        rank: usize,
        cos: ValueId,
        sin: ValueId,
        minus_sin: ValueId,
    },
    /// Queries [kv_heads, groups, tokens, head], keys and values
    /// [kv_heads, positions, head], additive mask [tokens, positions].
    Attention {
        query: ValueId,
        keys: ValueId,
        values: ValueId,
        mask: ValueId,
        scale: f64,
    },
}

pub(crate) fn scale(g: &mut GraphBuilder, x: ValueId, factor: f64) -> Result<ValueId, TensorError> {
    let factor = g.scalar(DType::Float32, factor)?;
    g.binary(Mul, x, factor)
}

impl Op {
    /// Append the reference expansion and return its output in the same graph.
    pub fn lower(self, g: &mut GraphBuilder) -> Result<ValueId, TensorError> {
        match self {
            Self::RmsNorm {
                x,
                weight,
                width,
                epsilon,
            } => {
                if width == 0 || !epsilon.is_finite() || epsilon < 0.0 {
                    return Err(TensorError::new(
                        ErrorCode::InvalidGraph,
                        "invalid RMS normalization parameters",
                    ));
                }
                let square = g.binary(Mul, x, x)?;
                let sum = g.reduce_sum(square, 1)?;
                let mean = scale(g, sum, 1.0 / width as f64)?;
                let epsilon = g.scalar(DType::Float32, epsilon)?;
                let mean = g.binary(Add, mean, epsilon)?;
                let root = g.unary(Sqrt, mean)?;
                let factor = g.unary(Reciprocal, root)?;
                let normal = g.binary(Mul, x, factor)?;
                g.binary(Mul, normal, weight)
            }
            Self::SiluMul { gate, up } => {
                let negative = scale(g, gate, -1.0)?;
                let exp = g.unary(Exp, negative)?;
                let one = g.scalar(DType::Float32, 1.0)?;
                let sum = g.binary(Add, exp, one)?;
                let sigmoid = g.unary(Reciprocal, sum)?;
                let silu = g.binary(Mul, gate, sigmoid)?;
                g.binary(Mul, silu, up)
            }
            Self::Rope {
                x,
                rank,
                cos,
                sin,
                minus_sin,
            } => {
                if !(2..MAX_RANK).contains(&rank) {
                    return Err(TensorError::new(
                        ErrorCode::UnsupportedRank,
                        "RoPE needs token and head axes and room for a pair axis",
                    ));
                }
                let mut pairs: Vec<_> = (0..rank - 1).map(Dim::Same).collect();
                pairs.extend([Dim::Infer, Dim::Fixed(2)]);
                let pairs = g.reshape(x, pairs)?;
                let first = g.slice(pairs, rank, 0, 1)?;
                let second = g.slice(pairs, rank, 1, 1)?;
                let a = g.binary(Mul, first, cos)?;
                let b = g.binary(Mul, second, minus_sin)?;
                let new_first = g.binary(Add, a, b)?;
                let a = g.binary(Mul, second, cos)?;
                let b = g.binary(Mul, first, sin)?;
                let new_second = g.binary(Add, a, b)?;
                let rotated = g.concat(new_first, new_second, rank)?;
                let mut shape: Vec<_> = (0..rank - 1).map(Dim::Same).collect();
                shape.push(Dim::Infer);
                g.reshape(rotated, shape)
            }
            Self::Attention {
                query,
                keys,
                values,
                mask,
                scale: factor,
            } => {
                let keys = g.transpose(keys, [0, 2, 1])?;
                attention(g, query, keys, values, mask, factor)
            }
        }
    }
}

pub(crate) fn attention(
    g: &mut GraphBuilder,
    query: ValueId,
    keys: ValueId,
    values: ValueId,
    mask: ValueId,
    factor: f64,
) -> Result<ValueId, TensorError> {
    let one_group = [Dim::Same(0), Dim::Fixed(1), Dim::Same(1), Dim::Same(2)];
    let keys = g.reshape(keys, one_group)?;
    let values = g.reshape(values, one_group)?;
    let scores = g.matmul(query, keys)?;
    let scores = scale(g, scores, factor)?;
    let scores = g.binary(Add, scores, mask)?;
    let shares = g.softmax(scores)?;
    g.matmul(shares, values)
}
