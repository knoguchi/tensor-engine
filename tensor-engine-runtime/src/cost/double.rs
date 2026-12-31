//! Shape-dependent binary64 costs, separate from the Float32 calibration.
use super::*;
use tensor_engine_ir::ReduceOp;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Float64Op {
    Add,
    Sub,
    Mul,
    MatMul,
    Sum,
    Min,
    Max,
    Prod,
}

#[derive(Default)]
pub(super) struct DoubleCosts {
    samples: BTreeMap<Float64Op, BTreeMap<[usize; 3], (u64, u64)>>,
    pub(super) fence: u64,
}

impl CostModel {
    /// Median CPU and resident device nanoseconds, excluding copies.
    /// Use `[output elements,1,1]` for maps, `[M,K,N]` for a product,
    /// and `[outer,length,inner]` for reductions. Include logical rows.
    pub fn float64_operation(
        &mut self,
        kind: Float64Op,
        shape: [usize; 3],
        cpu_ns: u64,
        resident_ns: u64,
    ) {
        if !shape.contains(&0) {
            self.double
                .samples
                .entry(kind)
                .or_default()
                .insert(shape, (cpu_ns, resident_ns));
        }
    }
    /// Extra wait for a host graph using at least one binary64 GPU step.
    /// Resident measurements should already include amortized submission.
    pub fn float64_fence(&mut self, ns: u64) {
        self.double.fence = ns;
    }
}

impl DoubleCosts {
    pub(super) fn lookup(&self, op: &DeviceOp<'_>) -> Option<(u64, u64)> {
        if op.output.plain() != Some(DType::Float64)
            || op.operands.iter().any(|v| {
                v.descriptor.plain() != Some(DType::Float64) || v.offset != 0 || v.is_converted
            })
        {
            return None;
        }
        let count = op.output.byte_size(op.rows).ok()? / 8;
        if count == 0 {
            return None;
        }
        let (kind, shape) = match (op.node, op.operands) {
            // Literal storage is created directly on either side. Transfers
            // to consumers still follow the ordinary ownership rules.
            (Node::Scalar { .. }, []) if !self.samples.is_empty() => return Some((0, 0)),
            (Node::Binary { op, .. }, [_, _]) => {
                let kind = match op {
                    BinaryOp::Add => Float64Op::Add,
                    BinaryOp::Sub => Float64Op::Sub,
                    BinaryOp::Mul => Float64Op::Mul,
                    _ => return None,
                };
                (kind, [count, 1, 1])
            }
            (Node::MatMul { .. }, [a, b]) => {
                let k = *a.descriptor.shape.last()?;
                let n = *b.descriptor.shape.last()?;
                (Float64Op::MatMul, [count.checked_div(n)?, k, n])
            }
            (node @ (Node::ReduceSum { axis, .. } | Node::Reduce { axis, .. }), [a]) => {
                let kind = match node {
                    Node::ReduceSum { .. } => Float64Op::Sum,
                    Node::Reduce {
                        op: ReduceOp::Max, ..
                    } => Float64Op::Max,
                    Node::Reduce {
                        op: ReduceOp::Min, ..
                    } => Float64Op::Min,
                    Node::Reduce {
                        op: ReduceOp::Prod, ..
                    } => Float64Op::Prod,
                    _ => return None,
                };
                let dims = &a.descriptor.shape;
                let inner = dims.get(axis + 1..)?.iter().product();
                (kind, [count.checked_div(inner)?, *dims.get(*axis)?, inner])
            }
            _ => return None,
        };
        let samples = self.samples.get(&kind)?;
        if let Some(&cost) = samples.get(&shape) {
            return Some(cost);
        }
        // Interpolate element counts. For matrix and reduction geometry,
        // use the closest aspect in log space and scale by relative work.
        // Never mix contiguous and strided reduction samples.
        if matches!(kind, Float64Op::Add | Float64Op::Sub | Float64Op::Mul) {
            let upper = samples.range(shape..).next();
            let lower = samples.range(..shape).next_back();
            if let (Some((&[l, ..], a)), Some((&[h, ..], b))) = (lower, upper) {
                let t = (count - l) as f64 / (h - l) as f64;
                let lerp = |x: u64, y: u64| (x as f64 * (1. - t) + y as f64 * t).round() as u64;
                return Some((lerp(a.0, b.0), lerp(a.1, b.1)));
            }
        }
        let reduction = matches!(
            kind,
            Float64Op::Sum | Float64Op::Max | Float64Op::Min | Float64Op::Prod
        );
        let distance = |s: &[usize; 3]| {
            s.iter()
                .zip(shape)
                .map(|(&x, y)| (x as f64 / y as f64).log2().powi(2))
                .sum::<f64>()
        };
        let (near, &(cpu, gpu)) = samples
            .iter()
            .filter(|(s, _)| !reduction || (s[2] == 1) == (shape[2] == 1))
            .min_by(|(a, _), (b, _)| distance(a).total_cmp(&distance(b)))?;
        let factor = near
            .iter()
            .zip(shape)
            .map(|(&x, y)| y as f64 / x as f64)
            .product::<f64>();
        let scale = |ns: u64| (ns as f64 * factor).round() as u64;
        Some((scale(cpu), scale(gpu)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::TensorDescriptor;
    use tensor_engine_ir::Graph;
    fn costs(model: &CostModel, expr: &str, shape: [usize; 2], rows: usize) -> Option<(u64, u64)> {
        let graph: Graph = format!("(graph (per_row x Float64) (output {expr}))")
            .parse()
            .unwrap();
        let desc = TensorDescriptor::new(DType::Float64, shape);
        let g = graph.resolve(std::slice::from_ref(&desc)).unwrap();
        let id = graph.outputs()[0];
        let operands = g
            .node(id)
            .operands()
            .map(|_| Operand {
                descriptor: &desc,
                offset: 0,
                is_constant: false,
                is_converted: false,
            })
            .collect::<Vec<_>>();
        model.lookup(&DeviceOp {
            id,
            node: g.node(id),
            operands: &operands,
            output: g.descriptor(id).unwrap(),
            rows,
        })
    }
    #[test]
    fn distinguishes_precision_rows_and_reduction_stride() {
        let mut model = CostModel::default();
        model.operation(Operation::Add, (1, 4, 4), 12, 20);
        assert_eq!(costs(&model, "(add x x)", [1, 4], 1), None);
        model.float64_operation(Float64Op::Add, [8, 1, 1], 10, 20);
        model.float64_operation(Float64Op::Add, [24, 1, 1], 20, 40);
        assert_eq!(costs(&model, "(add x x)", [2, 4], 2), Some((15, 30)));
        model.float64_operation(Float64Op::Sum, [4, 4, 1], 8, 12);
        assert_eq!(costs(&model, "(reduce_sum x 0)", [4, 4], 1), None);
        model.float64_operation(Float64Op::Sum, [1, 4, 4], 30, 50);
        assert_eq!(costs(&model, "(reduce_sum x 0)", [4, 4], 1), Some((30, 50)));
        assert_eq!(costs(&model, "(reduce_sum x 1)", [4, 4], 1), Some((8, 12)));
        assert_eq!(costs(&model, "(sqrt x)", [4, 4], 1), None);
    }
}
