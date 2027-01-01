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
    /// Prefer grouping when the average window has more pairs than matrices.
    /// Metal compacts each matrix separately. CUDA elects a leader for up
    /// to four matching pairs at a time.
    pub fn prefer_grouped(self) -> bool {
        self.pairs > self.choices
            && u64::from(self.matrices) * u64::from(self.pairs.div_ceil(32)) < u64::from(self.pairs)
    }

    /// A single logical batch contains a vector per input row or per choice.
    pub fn select(op: &DeviceOp<'_>) -> Option<Self> {
        use tensor_engine_core::DType::{Float32, UInt32};
        let [x, bank, ids] = op.operands else {
            return None;
        };
        if !matches!(op.node, tensor_engine_ir::Node::MatMul { .. })
            || op.rows != 1
            || !bank.is_constant
            || op.operands.iter().any(|v| v.offset != 0 || v.is_converted)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Operand;
    use tensor_engine_core::{DType, TensorDescriptor};
    use tensor_engine_ir::{Cardinality, GraphBuilder, ShapeConstraint, TensorType};

    #[test]
    fn windows_must_offer_matrix_reuse() {
        let use_groups = |pairs, choices, matrices| {
            GroupedRows {
                pairs,
                choices,
                matrices,
                k: 3,
                n: 7,
                broadcast: 0,
            }
            .prefer_grouped()
        };
        assert!(!use_groups(4, 4, 2));
        assert!(!use_groups(32, 1, 32));
        assert!(use_groups(32, 1, 31));
        assert!(!use_groups(33, 1, 17));
        assert!(use_groups(33, 1, 16));
        assert!(!use_groups(65535, 1, u32::MAX));
    }

    #[test]
    fn selection_is_limited_to_dense_compatible_inputs() {
        let mut b = GraphBuilder::new();
        let mut input =
            |dtype, card| b.input(TensorType::new(dtype, ShapeConstraint::Unknown), card);
        let x = input(DType::Float32, Cardinality::PerRow);
        let bank = input(DType::Float32, Cardinality::Shared);
        let ids = input(DType::UInt32, Cardinality::PerRow);
        let id = b.grouped_matmul(x, bank, ids).unwrap();
        let g = b.finish([id]).unwrap();
        let check = |t, c, broadcast, offset, constant, rows| {
            let desc = [
                TensorDescriptor::new(DType::Float32, [t, if broadcast { 1 } else { c }, 1, 13]),
                TensorDescriptor::new(DType::Float32, [8, 13, 35]),
                TensorDescriptor::new(DType::UInt32, [t, c]),
            ];
            let args: [_; 3] = std::array::from_fn(|i| Operand {
                descriptor: &desc[i],
                offset: if i == 0 { offset } else { 0 },
                is_constant: i == 1 && constant,
                is_converted: false,
            });
            GroupedRows::select(&DeviceOp {
                id,
                node: g.node(id),
                operands: &args,
                output: &TensorDescriptor::new(DType::Float32, [t, c, 1, 35]),
                rows,
            })
        };
        assert_eq!(check(21845, 3, true, 0, true, 1).unwrap().pairs, 65535);
        assert_eq!(check(17, 2, false, 0, true, 1).unwrap().broadcast, 0);
        assert!(check(32768, 2, true, 0, true, 1).is_none());
        assert!(check(0, 2, true, 0, true, 1).is_none());
        assert!(check(5, 2, true, 4, true, 1).is_none());
        assert!(check(5, 2, true, 0, false, 1).is_none());
        assert!(check(5, 2, true, 0, true, 2).is_none());
    }
}
