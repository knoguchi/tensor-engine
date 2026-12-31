//! Software binary64 uses the same strided geometry as wide integers.
//! Only the listed operations may use this shader. Copies still use the
//! ordinary bit-preserving kernels.
use tensor_engine_core::DType;
use tensor_engine_ir::{BinaryOp, Node};
use tensor_engine_runtime::{
    DeviceOp,
    strided::{Call, Wide},
};

pub(super) fn scalar(op: &DeviceOp<'_>) -> Option<f64> {
    match *op.node {
        Node::Scalar {
            dtype: DType::Float64,
            value,
        } if op.rows == 1
            && op.operands.is_empty()
            && op.output.shape.is_empty()
            && op.output.plain() == Some(DType::Float64) =>
        {
            Some(value)
        }
        _ => None,
    }
}

pub(super) fn select(op: &DeviceOp<'_>) -> Option<Wide> {
    if op.output.dtype != DType::Float64 {
        return None;
    }
    // Subtraction has exactly the same broadcast and offset rules as addition.
    let layout;
    let (node, sub) = match *op.node {
        Node::Binary {
            op: BinaryOp::Sub,
            lhs,
            rhs,
        } => {
            layout = Node::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
            };
            (&layout, true)
        }
        Node::Binary {
            op: BinaryOp::Add | BinaryOp::Mul,
            ..
        }
        | Node::ReduceSum { .. }
        | Node::Reduce { .. }
        | Node::MatMul { .. } => (op.node, false),
        _ => return None,
    };
    let call = Call::select_with_float64(&DeviceOp { node, ..*op })?;
    let mut params = Wide::direct(DType::Float64, 1, 1, 1);
    match call {
        Call::Map(space, None) => {
            params.space = space;
            if sub {
                params.space.op = 4;
            }
        }
        Call::MatMul {
            batch,
            rows,
            k,
            m,
            bytes: false,
        } => {
            params = Wide::direct(DType::Float64, rows, k, m);
            params.space = batch;
            params.space.op = 3;
        }
        Call::ReduceSum { len, inner } => {
            params = Wide::direct(DType::Float64, 1, len, inner);
            params.space.op = 2;
        }
        Call::Reduce { len, inner, op } => {
            params = Wide::direct(DType::Float64, 1, len, inner);
            params.space.op = 5 + op;
        }
        _ => return None,
    }
    Some(params)
}
