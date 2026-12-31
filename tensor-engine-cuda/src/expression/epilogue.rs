//! Recognize portable IR for a dense projection with a shared column bias.
use super::*;
use tensor_engine_ir::Cardinality;

/// Selection policy for dense products with a fused input conversion or epilogue.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum EpilogueMode {
    /// Fuse up to eight output rows. Also fuse bias and activation for K up to 64.
    #[default]
    Auto,
    /// Preserve expression fusion but leave MatMul separate.
    Separate,
    /// Prefer the zero-workspace fused product on every supported shape.
    Fused,
}

impl EpilogueMode {
    /// Default policy for an otherwise eligible projection with m output rows.
    pub fn auto_fuses(m: usize, k: usize) -> bool {
        m <= 8 || k <= 64
    }
}

#[derive(Clone, Copy)]
pub(super) struct Projection {
    inputs: [ValueId; 3],
    activation: u32,
}

fn binary(g: &Graph, id: ValueId, kind: BinaryOp) -> Option<(ValueId, ValueId)> {
    match *g.node(id) {
        Node::Binary { op, lhs, rhs } if op == kind => Some((lhs, rhs)),
        _ => None,
    }
}

fn scalar_operand(g: &Graph, id: ValueId, kind: BinaryOp, expected: f64) -> Option<ValueId> {
    let (a, b) = binary(g, id, kind)?;
    [(a, b), (b, a)].into_iter().find_map(|(x, c)| {
        matches!(*g.node(c), Node::Scalar{dtype:DType::Float32,value} if value==expected)
            .then_some(x)
    })
}

fn sigmoid(g: &Graph, id: ValueId) -> Option<ValueId> {
    let Node::Unary {
        op: UnaryOp::Reciprocal,
        input,
    } = *g.node(id)
    else {
        return None;
    };
    let exp = scalar_operand(g, input, BinaryOp::Add, 1.)?;
    let Node::Unary {
        op: UnaryOp::Exp,
        input,
    } = *g.node(exp)
    else {
        return None;
    };
    scalar_operand(g, input, BinaryOp::Mul, -1.)
}

impl Projection {
    pub(super) fn detect(
        g: &Graph,
        id: ValueId,
        absorbed: &[ValueId],
        readers: &[Vec<ValueId>],
    ) -> Option<Self> {
        let (z, activation) = if let Some((a, b)) = binary(g, id, BinaryOp::Mul) {
            if a == b {
                (a, 2)
            } else if sigmoid(g, a) == Some(b) {
                (b, 1)
            } else if sigmoid(g, b) == Some(a) {
                (a, 1)
            } else {
                return None;
            }
        } else {
            (sigmoid(g, id)?, 0)
        };
        // Exposed intermediates and external readers must retain their producer.
        if !absorbed.contains(&z) {
            return None;
        }
        let (a, b) = binary(g, z, BinaryOp::Add)?;
        let (product, bias) = if matches!(g.node(a), Node::MatMul { .. }) {
            (a, b)
        } else {
            (b, a)
        };
        let Node::MatMul { lhs, rhs } = *g.node(product) else {
            return None;
        };
        if readers[product.index()] != [z]
            || g.outputs().contains(&product)
            || g.cardinality(rhs) != Cardinality::Shared
            || g.cardinality(bias) != Cardinality::Shared
            || lhs == rhs
            || lhs == bias
            || rhs == bias
        {
            return None;
        }
        Some(Self {
            inputs: [lhs, rhs, bias],
            activation,
        })
    }

    pub(super) fn select(
        self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        mode: EpilogueMode,
    ) -> Option<Replacement> {
        let [x, w, b] = self.inputs;
        let [k, n] = *graph.descriptor(w)?.shape.as_slice() else {
            return None;
        };
        let width = match graph.descriptor(x)?.shape.as_slice() {
            [_] => 1,
            [m, _] => *m,
            _ => return None,
        };
        let m = width.checked_mul(if graph.graph().cardinality(id) == Cardinality::Shared {
            1
        } else {
            rows
        })?;
        // A small output grid and long dot products leave too few tiles
        // to compete with the regular cuBLAS path. See the black sweep.
        if mode == EpilogueMode::Separate
            || (mode == EpilogueMode::Auto && !EpilogueMode::auto_fuses(m, k))
            || k == 0
            || n == 0
            || m == 0
            || m > 65535 * 64
            || k > i32::MAX as usize
            || n > i32::MAX as usize
            || graph.descriptor(b)?.shape != [n]
            || [x, w, b, id].iter().any(|&v| {
                graph
                    .descriptor(v)
                    .is_none_or(|t| t.plain() != Some(DType::Float32))
            })
        {
            return None;
        }
        Some(Replacement {
            name: "MatMulBiasActivation",
            inputs: self.inputs.to_vec(),
        })
    }

    pub(super) fn launch(
        self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let mut out = device.graph_output(op)?;
        let k = op.operands[1].descriptor.shape[0] as u32;
        let n = op.operands[1].descriptor.shape[1] as u32;
        let m = (op.output.byte_size(op.rows)? / 4 / n as usize) as u32;
        let period = if op.operands[0].is_constant {
            m / op.rows as u32
        } else {
            m
        };
        if period == 0
            || inputs[0].values().len() < period as usize * k as usize
            || inputs[1].values().len() < k as usize * n as usize
            || inputs[2].values().len() < n as usize
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "short CUDA projection input",
            ));
        }
        let (kernel, grid, block) = if m <= 8 {
            (
                &device.expression.gemv_bias,
                (n.div_ceil(32), m, 1),
                (32, 8, 1),
            )
        } else {
            (
                &device.expression.gemm_bias,
                (n.div_ceil(64), m.div_ceil(64), 1),
                (16, 16, 1),
            )
        };
        let mut call = device.kernel_stream().launch_builder(kernel);
        call.arg(inputs[0].values())
            .arg(inputs[1].values())
            .arg(inputs[2].values())
            .arg(out.values_mut())
            .arg(&m)
            .arg(&k)
            .arg(&n)
            .arg(&period)
            .arg(&self.activation);
        // SAFETY: selection checks dense F32 shapes, the plan checks input
        // ownership, and both kernels bound tail accesses and write M*N values.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: grid,
                block_dim: block,
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("launch fused projection", &e))?;
        Ok(out)
    }
}
