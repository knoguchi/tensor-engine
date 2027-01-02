//! Lower chains of views to the same map ABI used by ordinary GPU operators.
use super::{AXES, Call, Space, binary_code, start, steps, unary_code, with_rows};
use crate::{DeviceOp, Replacement};
use tensor_engine_core::{DType, TensorDescriptor};
use tensor_engine_ir::{Extent, Node, ReduceOp, ResolvedGraph, ValueId};

struct Layout {
    base: TensorDescriptor,
    first: usize,
    strides: Vec<usize>,
}

/// The shape and intra-row strides are fixed at selection. Batch tails and
/// shared operands are bound per dispatch, without retaining device pointers.
pub struct ViewMap {
    code: u32,
    inputs: Vec<Layout>,
    output: TensorDescriptor,
    rows: usize,
}

fn descriptor<'a>(
    g: &'a ResolvedGraph<'_>,
    id: ValueId,
    rows: usize,
) -> Option<&'a TensorDescriptor> {
    let d = g.descriptor(id)?;
    (d.plain() == Some(DType::Float32)
        && (1..=u32::MAX as usize).contains(&d.byte_size(rows).ok()?))
    .then_some(d)
}

fn layout(
    g: &ResolvedGraph<'_>,
    mut id: ValueId,
    rank: usize,
    rows: usize,
) -> Option<(ValueId, Layout)> {
    let shape = &descriptor(g, id, rows)?.shape;
    let mut path = Vec::new();
    while let node @ (Node::Transpose { input, .. }
    | Node::Slice {
        input,
        start: Extent::Fixed(_),
        ..
    }) = g.node(id)
    {
        path.push(node);
        id = *input;
    }
    let base = descriptor(g, id, rows)?;
    let mut strides = steps(&base.shape, base.rank());
    let mut first = 0usize;
    for node in path.into_iter().rev() {
        match node {
            Node::Transpose { permutation, .. } => {
                strides = permutation.iter().map(|&axis| strides[axis]).collect();
            }
            Node::Slice {
                axis,
                start: Extent::Fixed(begin),
                ..
            } => {
                first = first.checked_add(begin.checked_mul(strides[*axis])?)?;
            }
            _ => unreachable!(),
        }
    }
    // A slice of length one broadcasts even when its physical axis did not.
    let mut aligned = vec![0; rank.checked_sub(shape.len())?];
    aligned.extend(
        shape
            .iter()
            .zip(strides)
            .map(|(&n, s)| if n == 1 { 0 } else { s }),
    );
    Some((
        id,
        Layout {
            base: base.clone(),
            first,
            strides: aligned,
        },
    ))
}

impl ViewMap {
    pub fn select(g: &ResolvedGraph<'_>, id: ValueId, rows: usize) -> Option<(Replacement, Self)> {
        let code = match *g.node(id) {
            Node::Unary { op, .. } => unary_code(op)?,
            Node::Binary { op, .. } => binary_code(op)?,
            _ => return None,
        };
        let output = descriptor(g, id, rows)?;
        let rank = output.rank();
        if rank + usize::from(rows > 1) > AXES {
            return None;
        }
        // Most maps read dense inputs. Avoid constructing layouts there.
        if !g.node(id).operands().any(|v| {
            matches!(
                g.node(v),
                Node::Transpose { .. }
                    | Node::Slice {
                        start: Extent::Fixed(_),
                        ..
                    }
            )
        }) {
            return None;
        }
        let mut spec = Replacement {
            name: "StridedView",
            inputs: Vec::new(),
        };
        let mut inputs = Vec::new();

        for value in g.node(id).operands() {
            let (owner, view) = layout(g, value, rank, rows)?;
            spec.inputs.push(owner);
            inputs.push(view);
        }
        Some((
            spec,
            Self {
                code: code.into(),
                inputs,
                output: output.clone(),
                rows,
            },
        ))
    }

    pub fn call(&self, op: &DeviceOp<'_>) -> Option<Call> {
        Some(Call::Map(self.bind(op)?, None))
    }

    fn bind(&self, op: &DeviceOp<'_>) -> Option<super::Strided> {
        if !(1..=self.rows).contains(&op.rows)
            || op.output != &self.output
            || op.operands.len() != self.inputs.len()
        {
            return None;
        }
        let dims = with_rows(op.rows, &self.output.shape);
        let mut space = Space {
            steps: [
                vec![0; dims.len()],
                vec![0; dims.len()],
                steps(&dims, dims.len()),
            ],
            dims,
            starts: [0; 3],
        };
        for (i, (operand, view)) in op.operands.iter().zip(&self.inputs).enumerate() {
            if operand.descriptor != &view.base || operand.is_converted {
                return None;
            }
            space.starts[i] = start(operand)?.checked_add(view.first)?;
            space.steps[i][0] = super::row_step(operand);
            space.steps[i][1..].copy_from_slice(&view.strides);
        }
        space.build(self.code)
    }
}

/// A reduction reads a line for each dense output element. The reduced
/// dimension is retained with extent one in the IR, so the same offset
/// calculation as ViewMap addresses the first element of each line.
pub struct ViewReduction {
    map: ViewMap,
    len: u32,
    stride: u32,
}

fn reduction(node: &Node) -> Option<(ValueId, usize, u32)> {
    match *node {
        Node::ReduceSum { input, axis } => Some((input, axis, 0)),
        Node::Reduce { input, axis, op } => Some((
            input,
            axis,
            match op {
                ReduceOp::Max => 1,
                ReduceOp::Min => 2,
                ReduceOp::Prod => 3,
                _ => return None,
            },
        )),
        _ => None,
    }
}

impl ViewReduction {
    /// Compose fixed slices and permutations back to the actual owner.
    pub fn select(g: &ResolvedGraph<'_>, id: ValueId, rows: usize) -> Option<(Replacement, Self)> {
        let (input, axis, code) = reduction(g.node(id))?;
        // A returned view already needs dense storage. Consume that copy
        // so its owner can die before the reduction.
        if g.graph().outputs().contains(&input) {
            return None;
        }
        if !matches!(
            g.node(input),
            Node::Transpose { .. }
                | Node::Slice {
                    start: Extent::Fixed(_),
                    ..
                }
        ) {
            return None;
        }
        let output = descriptor(g, id, rows)?;
        let rank = output.rank();
        if rank + usize::from(rows > 1) > AXES {
            return None;
        }
        let (base, layout) = layout(g, input, rank, rows)?;
        let mut plan = Self::new(
            layout,
            &descriptor(g, input, rows)?.shape,
            output,
            axis,
            code,
        )?;
        plan.map.rows = rows;
        Some((
            Replacement {
                name: "StridedReduction",
                inputs: vec![base],
            },
            plan,
        ))
    }

    fn new(
        layout: Layout,
        shape: &[usize],
        output: &TensorDescriptor,
        axis: usize,
        code: u32,
    ) -> Option<Self> {
        let len = (*shape.get(axis)?).try_into().ok()?;
        if len == 0
            || output.rank() != shape.len()
            || shape
                .iter()
                .enumerate()
                .any(|(i, &n)| output.shape[i] != if i == axis { 1 } else { n })
        {
            return None;
        }
        let stride = (*layout.strides.get(axis)?).try_into().ok()?;
        Some(Self {
            map: ViewMap {
                code,
                inputs: vec![layout],
                output: output.clone(),
                rows: 1,
            },
            len,
            stride,
        })
    }
    /// Return a map to line starts, the number of terms and their stride
    /// in elements. Operation codes 0 to 3 denote sum, max, min and product.
    pub fn call(&self, op: &DeviceOp<'_>) -> Option<(super::Strided, u32, u32)> {
        Some((self.map.bind(op)?, self.len, self.stride))
    }
    /// Bind an ordinary dense operand using the same line ABI.
    pub fn dense(op: &DeviceOp<'_>) -> Option<(super::Strided, u32, u32)> {
        let [arg] = op.operands else {
            return None;
        };
        let (_, axis, code) = reduction(op.node)?;
        let d = arg.descriptor;
        if d.plain() != Some(DType::Float32)
            || op.output.plain() != Some(DType::Float32)
            || d.rank() + usize::from(op.rows > 1) > AXES
            || d.byte_size(op.rows).ok()? > u32::MAX as usize
        {
            return None;
        }
        let layout = Layout {
            base: d.clone(),
            first: 0,
            strides: steps(&d.shape, d.rank()),
        };
        let mut plan = Self::new(layout, &d.shape, op.output, axis, code)?;
        plan.map.rows = op.rows;
        plan.call(op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Operand;
    use tensor_engine_ir::Graph;

    #[test]
    fn nested_offsets_and_broadcast_survive_a_tail_batch() {
        let graph: Graph = "(graph (per_row x Float32) (shared y Float32)
            (output (add (slice (transpose (slice x 2 1 4) 2 0 1) 2 1 2)
                         (slice y 1 3 1))))"
            .parse()
            .unwrap();
        let types = [vec![3, 5, 7], vec![3, 5]].map(|s| TensorDescriptor::new(DType::Float32, s));
        let g = graph.resolve(&types).unwrap();
        let id = graph.outputs()[0];
        let (spec, plan) = ViewMap::select(&g, id, 8).unwrap();
        assert_eq!(spec.inputs, graph.inputs());
        let args = [0, 1].map(|i| Operand {
            descriptor: &types[i],
            offset: i * 4,
            is_constant: i == 1,
            is_converted: false,
        });
        let op = DeviceOp {
            id,
            node: g.node(id),
            operands: &args,
            output: g.descriptor(id).unwrap(),
            rows: 2,
        };
        let Some(Call::Map(space, None)) = plan.call(&op) else {
            panic!("missing map")
        };
        assert_eq!(space.count, 48);
        assert_eq!((space.a_start, space.b_start), (8, 4));
        assert_eq!(&space.dims[..4], &[2, 4, 3, 2]);
        assert_eq!(&space.a[..4], &[105, 1, 35, 7]);
        assert_eq!(&space.b[..4], &[0, 0, 5, 0]);
        assert!(plan.call(&DeviceOp { rows: 9, ..op }).is_none());
    }

    #[test]
    fn reduce_nested_view_with_a_tail_and_operand_offset() {
        let graph: Graph = "(graph (per_row x Float32)
            (output (reduce_sum (slice (transpose (slice x 1 2 5) 1 0) 1 1 3) 1)))"
            .parse()
            .unwrap();
        let types = [TensorDescriptor::new(DType::Float32, [5, 9])];
        let g = graph.resolve(&types).unwrap();
        let id = graph.outputs()[0];
        let (spec, plan) = ViewReduction::select(&g, id, 4).unwrap();
        assert_eq!(spec.inputs, graph.inputs());
        let op = DeviceOp {
            id,
            node: g.node(id),
            rows: 2,
            output: g.descriptor(id).unwrap(),
            operands: &[Operand {
                descriptor: &types[0],
                offset: 8,
                is_constant: false,
                is_converted: false,
            }],
        };
        let (space, len, stride) = plan.call(&op).unwrap();
        assert_eq!((space.a_start, space.count, len, stride), (13, 10, 3, 9));
        assert_eq!(&space.a[..2], &[45, 1]);
        assert!(plan.call(&DeviceOp { rows: 5, ..op }).is_none());
    }

    #[test]
    fn consume_an_already_dense_or_returned_value_in_place() {
        let graph: Graph = "(graph (per_row x Float32)
            (let* ((v (transpose x 1 0))) (output (reduce_max v 0) (reduce_sum x 1) v)))"
            .parse()
            .unwrap();
        let types = [TensorDescriptor::new(DType::Float32, [5, 9])];
        let g = graph.resolve(&types).unwrap();
        for &id in graph.outputs() {
            assert!(ViewReduction::select(&g, id, 1).is_none());
        }
    }

    #[test]
    fn leave_dense_and_unsupported_consumers_alone() {
        for body in ["(abs x)", "(reduce_sum (transpose x 1 0) 0)"] {
            let graph: Graph = format!("(graph (per_row x Float32) (output {body}))")
                .parse()
                .unwrap();
            let types = [TensorDescriptor::new(DType::Float32, vec![3, 4])];
            let g = graph.resolve(&types).unwrap();
            assert!(ViewMap::select(&g, graph.outputs()[0], 1).is_none());
        }
    }
}
