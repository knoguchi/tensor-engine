use crate::DeviceOp;

/// Dimensions of a Float32 product with device-selected right matrices.
/// One index per output row, optionally broadcasting a token over its choices.
#[derive(Clone, Copy, Debug)]
pub struct GroupedRows {
    pub pairs: u32,
    pub matrices: u32,
    pub choices: u32,
    pub k: u32,
    pub n: u32,
    pub broadcast: u32,
}

impl GroupedRows {
    // A single logical batch contains a vector per token or per choice.
    pub fn select(op: &DeviceOp<'_>) -> Option<Self> {
        use tensor_engine_core::DType::{Float32, UInt32};
        let [x, bank, ids] = op.operands else {
            return None;
        };
        if !matches!(op.node, tensor_engine_ir::Node::MatMul { .. })
            || op.rows != 1
            || !bank.is_constant
            || op.operands.iter().any(|v| v.offset != 0)
            || [x, bank, ids].map(|v| v.descriptor.plain()) != [Float32, Float32, UInt32].map(Some)
            || op.output.plain() != Some(Float32)
        {
            return None;
        }
        let &[tokens, choices] = ids.descriptor.shape.as_slice() else {
            return None;
        };
        let &[matrices, k, n] = bank.descriptor.shape.as_slice() else {
            return None;
        };
        let broadcast = x.descriptor.shape == [tokens, 1, 1, k];
        if (!broadcast && x.descriptor.shape != [tokens, choices, 1, k])
            || op.output.shape != [tokens, choices, 1, n]
            || [tokens, choices, matrices, k, n].contains(&0)
        {
            return None;
        }
        for v in op.operands {
            v.descriptor.byte_size(1).ok()?;
        }
        op.output.byte_size(1).ok()?;
        let pairs = u16::try_from(tokens.checked_mul(choices)?).ok()?;
        Some(Self {
            pairs: pairs.into(),
            matrices: matrices.try_into().ok()?,
            choices: choices.try_into().ok()?,
            k: k.try_into().ok()?,
            n: n.try_into().ok()?,
            broadcast: broadcast.into(),
        })
    }
}
