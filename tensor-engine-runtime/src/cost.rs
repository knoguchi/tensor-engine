//! Placement of recorded operations by minimum s-t cut.
use crate::{Device, DeviceOp, Operand, Plan};
use std::collections::{BTreeMap, VecDeque};
use tensor_engine_core::{DType, TensorBatch};
use tensor_engine_ir::{BinaryOp, Cardinality, Node, ResolvedGraph, UnaryOp, ValueId};

/// Calibrated contiguous Float32 operations. All dimensions are per row.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Operation {
    Add,
    Mul,
    Exp,
    Sum,
    Softmax,
    MatMul,
}

/// Machine-specific median wall costs in nanoseconds. Keep one table per
/// device pair and memory type. Unmeasured graphs use ordinary placement.
#[derive(Default)]
pub struct CostModel {
    ops: BTreeMap<(Operation, usize, usize, usize), (u64, u64)>,
    uploads: BTreeMap<usize, u64>,
    downloads: BTreeMap<usize, u64>,
}

impl CostModel {
    /// Record CPU and resident device time, excluding host transfers.
    /// Shape is (row count, input width, output width).
    pub fn operation(
        &mut self,
        kind: Operation,
        shape: (usize, usize, usize),
        cpu_ns: u64,
        resident_ns: u64,
    ) {
        self.ops
            .insert((kind, shape.0, shape.1, shape.2), (cpu_ns, resident_ns));
    }
    /// Blocking host-to-device copy, including any transfer fence.
    pub fn upload(&mut self, bytes: usize, ns: u64) {
        self.uploads.insert(bytes, ns);
    }
    /// Blocking device-to-host copy, including any transfer fence.
    pub fn download(&mut self, bytes: usize, ns: u64) {
        self.downloads.insert(bytes, ns);
    }

    fn lookup(&self, op: &DeviceOp<'_>) -> Option<(u64, u64)> {
        let [n] = *op.output.shape.as_slice() else {
            return None;
        };
        let [k] = *op.operands.first()?.descriptor.shape.as_slice() else {
            return None;
        };
        if op.output.dtype != DType::Float32
            || op
                .operands
                .iter()
                .any(|v| v.offset != 0 || v.descriptor.dtype != DType::Float32)
            || op.operands[0].is_constant
        {
            return None;
        }
        let kind = match (op.node, op.operands) {
            (Node::MatMul { .. }, [_, w]) if w.is_constant && w.descriptor.shape == [k, n] => {
                Operation::MatMul
            }
            (Node::Binary { op, .. }, [_, b]) if !b.is_constant && b.descriptor.shape == [k] => {
                match op {
                    BinaryOp::Add => Operation::Add,
                    BinaryOp::Mul => Operation::Mul,
                    _ => return None,
                }
            }
            (
                Node::Unary {
                    op: UnaryOp::Exp, ..
                },
                [_],
            ) => Operation::Exp,
            (Node::ReduceSum { axis: 0, .. }, [_]) => Operation::Sum,
            (Node::Softmax { .. }, [_]) => Operation::Softmax,
            _ => return None,
        };
        self.ops.get(&(kind, op.rows, k, n)).copied()
    }

    pub(super) fn place<D: Device>(
        &self,
        graph: &ResolvedGraph<'_>,
        plan: &Plan<'_>,
        inputs: &[TensorBatch<'_>],
        device: &D,
        budget: usize,
        location: impl Fn(ValueId) -> (bool, bool),
    ) -> Option<Vec<bool>> {
        if budget == 0 || plan.fused.iter().any(Option::is_some) {
            return None;
        }
        let ir = graph.graph();
        let n = plan.storage.len();
        let mut cut = Cut::new(3 * n + 2);
        let mut readers = vec![Vec::new(); n];
        for (id, node) in ir
            .nodes()
            .filter(|(id, _)| ir.is_required(*id) && !plan.skip[id.index()])
        {
            let i = id.index();
            let rows = inputs.first()?.rows;
            if ir.cardinality(id) == Cardinality::Shared {
                return None;
            }
            let mut operands = Vec::new();
            for v in node.operands() {
                let owner = plan.storage[v.index()];
                if plan.selection(v).is_some() || plan.start[v.index()].is_some() {
                    return None;
                }
                let constant = match *ir.node(owner) {
                    Node::Input { index } => inputs[index].is_constant,
                    _ => ir.cardinality(owner) == Cardinality::Shared,
                };
                operands.push(Operand {
                    descriptor: graph.descriptor(v)?,
                    offset: 0,
                    is_constant: constant,
                });
            }
            let op = DeviceOp {
                id,
                node: graph.node(id),
                operands: &operands,
                output: graph.descriptor(id)?,
                rows,
            };
            let (cpu, gpu) = self.lookup(&op)?;
            let reads = plan.reads(id, node);
            let fits = device
                .workspace(&op)
                .and_then(|w| {
                    reads.iter().try_fold(
                        budget.checked_sub(w)?.checked_sub(plan.byte_len[i])?,
                        |left, v| left.checked_sub(plan.byte_len[v.index()]),
                    )
                })
                .is_some();
            cut.edge(HOST, i + 2, if fits { gpu.into() } else { INF });
            cut.edge(i + 2, GPU, cpu.into());
            for owner in reads {
                readers[owner.index()].push(i + 2);
            }
        }
        for &out in ir.outputs() {
            readers[plan.storage[out.index()].index()].push(HOST);
        }
        for (id, node) in ir.nodes() {
            let i = id.index();
            if readers[i].is_empty() {
                continue;
            }
            let producer = if matches!(node, Node::Input { .. }) {
                match location(id) {
                    (true, true) => continue,
                    (true, false) => HOST,
                    (false, true) => GPU,
                    _ => return None,
                }
            } else {
                i + 2
            };
            // One auxiliary vertex per direction charges each *owner*
            // once even when the value fans out through multiple views.
            let up = n + 2 + i;
            let down = 2 * n + 2 + i;
            let bytes = plan.byte_len[i];
            if producer != GPU && readers[i].iter().any(|&r| r != HOST) {
                cut.edge(producer, up, (*self.uploads.get(&bytes)?).into());
                for &r in &readers[i] {
                    cut.edge(up, r, INF);
                }
            }
            if producer != HOST {
                cut.edge(down, producer, (*self.downloads.get(&bytes)?).into());
                for &r in &readers[i] {
                    cut.edge(r, down, INF);
                }
            }
        }
        let host = cut.solve();
        Some(host[2..2 + n].iter().map(|&v| !v).collect())
    }
}

const HOST: usize = 0;
const GPU: usize = 1;
// Every finite path includes a u64 cost. Larger capacities represent constraints.
const INF: u128 = u128::MAX / 2;

struct Edge {
    to: usize,
    reverse: usize,
    left: u128,
}
struct Cut(Vec<Vec<Edge>>);
impl Cut {
    fn new(n: usize) -> Self {
        Self((0..n).map(|_| Vec::new()).collect())
    }
    fn edge(&mut self, a: usize, b: usize, cost: u128) {
        let (i, j) = (self.0[a].len(), self.0[b].len());
        self.0[a].push(Edge {
            to: b,
            reverse: j,
            left: cost,
        });
        self.0[b].push(Edge {
            to: a,
            reverse: i,
            left: 0,
        });
    }
    // Edmonds-Karp. After the last augmentation the vertices reachable
    // from HOST form the CPU side of the minimum cut.
    fn solve(mut self) -> Vec<bool> {
        let mut parent = vec![None; self.0.len()];
        let mut queue = VecDeque::new();
        loop {
            parent.fill(None);
            parent[HOST] = Some((HOST, 0));
            queue.clear();
            queue.push_back(HOST);
            while let Some(a) = queue.pop_front() {
                if a == GPU {
                    break;
                }
                for (j, e) in self.0[a].iter().enumerate() {
                    if e.left > 0 && parent[e.to].is_none() {
                        parent[e.to] = Some((a, j));
                        queue.push_back(e.to);
                    }
                }
            }
            if parent[GPU].is_none() {
                return parent.iter().map(Option::is_some).collect();
            }
            let mut flow = INF;
            let mut b = GPU;
            while b != HOST {
                let (a, j) = parent[b].unwrap();
                flow = flow.min(self.0[a][j].left);
                b = a;
            }
            b = GPU;
            while b != HOST {
                let (a, j) = parent[b].unwrap();
                let rev = self.0[a][j].reverse;
                self.0[a][j].left -= flow;
                self.0[b][rev].left += flow;
                b = a;
            }
        }
    }
}
