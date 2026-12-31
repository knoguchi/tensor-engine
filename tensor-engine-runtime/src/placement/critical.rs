//! Compute bottom levels on the materialized DAG, then evaluate complete
//! orders with the placement replay. All times are in nanoseconds.
use super::{Node, Placement, Plan, ValueId};
use std::{cmp::Reverse, collections::BinaryHeap};

#[derive(Default)]
pub(super) struct Timeline {
    pub host: u128,
    device: u128,
}

impl Timeline {
    pub fn elapsed(&self) -> u128 {
        self.host.max(self.device)
    }

    // A demand transfer fences queued device work. It can also follow a
    // CPU producer, so wait for both clocks before charging it once.
    pub fn copy(&mut self, ns: u64) {
        self.host = self.elapsed() + u128::from(ns);
    }

    pub fn device(&mut self, ns: u64) {
        self.device = self.elapsed() + u128::from(ns);
    }
}

pub(crate) struct Prices {
    pub ops: Vec<(u64, u64)>,
    pub up: Vec<u64>,
    pub down: Vec<u64>,
    pub prefetch: usize,
}

impl Prices {
    pub(crate) fn new(
        plan: &Plan<'_>,
        costs: &crate::CostModel,
        prefetch: usize,
        lookup: impl Fn(ValueId, &Node) -> Option<(u64, u64)>,
    ) -> Option<Self> {
        if plan.fused.iter().any(Option::is_some) {
            return None;
        }
        let ir = plan.graph.graph();
        let mut ops = vec![(0, 0); plan.storage.len()];
        let mut up = Vec::with_capacity(ops.len());
        let mut down = Vec::with_capacity(ops.len());
        for (id, node) in ir.nodes() {
            let i = id.index();
            if ir.is_required(id) && !plan.skip[i] {
                ops[i] = lookup(id, node)?;
            }
            let (h, d) = costs.branch_transfers(plan.byte_len[i])?;
            up.push(h);
            down.push(d);
        }
        Some(Self {
            ops,
            up,
            down,
            prefetch,
        })
    }

    pub(super) fn orders<B>(
        &self,
        placement: &Placement<'_, B>,
        plan: &Plan<'_>,
        ids: &[ValueId],
        dependencies: &[Vec<ValueId>],
        workspace: &[Option<usize>],
        pending: &[usize],
    ) -> [Vec<ValueId>; 4] {
        let ir = plan.graph.graph();
        let gpu = |i: usize| workspace[i].is_some();
        let mut rank = vec![0u128; ids.len()];
        let mut upload = vec![false; ids.len()];
        let mut crossing = vec![false; ids.len()];
        for (i, &id) in ids.iter().enumerate().rev() {
            if plan.skip[i] || !ir.is_required(id) {
                continue;
            }
            let mut tail = if gpu(i) && plan.last_use[i] == usize::MAX {
                u128::from(self.down[i])
            } else {
                0
            };
            for &j in &placement.readers[i] {
                let edge = match (gpu(i), gpu(j)) {
                    (true, false) => self.down[i],
                    (false, true) => self.up[i],
                    _ => 0,
                };
                tail = tail.max(rank[j] + u128::from(edge));
            }
            let mut work = u128::from(if gpu(i) { self.ops[i].1 } else { self.ops[i].0 });
            for &v in &dependencies[i] {
                let j = v.index();
                crossing[i] |= !gpu(i) && gpu(j);
                if gpu(i) && !gpu(j) && placement.get(v).is_none() {
                    upload[i] = true;
                    // A host operator already carries its outgoing edge.
                    if matches!(ir.node(v), Node::Input { .. }) {
                        work += u128::from(self.up[j]);
                    }
                }
            }
            rank[i] = work + tail;
        }
        // Each demand upload fences the compute queue. When host work
        // is ready, also try draining shorter GPU branches first so the
        // longest chain can overlap the host after the final fence.
        let build = |policy: Policy| {
            let key = |i: usize| {
                let score = if matches!(policy, Policy::Drain) && gpu(i) && upload[i] {
                    u128::MAX - rank[i]
                } else {
                    rank[i]
                };
                (score, Reverse(i))
            };
            let mut pending = pending.to_vec();
            let mut ready: [BinaryHeap<(u128, Reverse<usize>)>; 3] = Default::default();
            let class = |i: usize| {
                if gpu(i) {
                    0
                } else if crossing[i] {
                    2
                } else {
                    1
                }
            };
            for (i, &id) in ids.iter().enumerate() {
                if ir.is_required(id) && !plan.skip[i] && pending[i] == 0 {
                    ready[class(i)].push(key(i));
                }
            }
            let mut order = Vec::new();
            let mut queued = false;
            loop {
                let queue = match policy {
                    Policy::Longest => ready
                        .iter()
                        .enumerate()
                        .filter_map(|(q, r)| r.peek().map(|key| (key, q)))
                        .max()
                        .map(|(_, q)| q),
                    Policy::Fill
                        if queued
                            && !ready[1].is_empty()
                            && ready[0].peek().is_some_and(|(_, Reverse(i))| upload[*i]) =>
                    {
                        Some(1)
                    }
                    _ => ready.iter().position(|r| !r.is_empty()),
                };
                let Some(q) = queue else { break };
                let (_, Reverse(i)) = ready[q].pop().unwrap();
                queued = gpu(i);
                order.push(ids[i]);
                for &j in &placement.readers[i] {
                    pending[j] -= 1;
                    if pending[j] == 0 {
                        ready[class(j)].push(key(j));
                    }
                }
            }
            order
        };
        [
            build(Policy::Drain),
            build(Policy::Longest),
            build(Policy::Device),
            build(Policy::Fill),
        ]
    }
}

enum Policy {
    Drain,
    Longest,
    Device,
    Fill,
}
