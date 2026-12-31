//! Compare fusion layouts using a device cut as a lower bound. Replay
//! placements against the same storage owners and victims as execution.
use super::*;
use crate::device::{JointWeight, operands_of, operation};
use tensor_engine_core::TensorError;

/// Measurements for one resolved graph, backend and logical row count.
/// Record compute alone in ns. Transfer prices come from the session CostModel.
pub struct JointCosts {
    signature: Signature,
    rows: usize,
    times: BTreeMap<usize, Times>,
}

struct Times {
    cpu: u64,
    device: Option<u64>,
    fused: Option<(&'static str, u64)>,
}

impl JointCosts {
    pub fn new(graph: &ResolvedGraph<'_>, rows: usize) -> Self {
        Self {
            signature: Signature::new(graph),
            rows,
            times: BTreeMap::new(),
        }
    }

    /// None for device restricts the ordinary operation to CPU. The fused
    /// measurement names the backend replacement at this root.
    pub fn record(
        &mut self,
        id: ValueId,
        cpu: u64,
        device: Option<u64>,
        fused: Option<(&'static str, u64)>,
    ) {
        self.times.insert(id.index(), Times { cpu, device, fused });
    }
}

#[derive(Clone, Copy, Debug)]
pub enum JointSearch {
    /// At most 64 layouts and 64 alternative placements per layout.
    Bounded,
    /// Validation oracle. Declines graphs with more than 16 binary choices.
    Exhaustive,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct JointStats {
    pub estimated_ns: u128,
    pub layouts: usize,
    pub simulations: usize,
    pub fused: usize,
    pub gpu: usize,
    pub cpu: usize,
    /// False when a search limit left potentially better choices untested.
    pub complete: bool,
}

// Start with both extremes and vary one decision at a time when the
// Cartesian product is too large. Never shift by an unbounded index.
fn variants(n: usize, exhaustive: bool) -> (usize, bool) {
    if exhaustive || n <= 6 {
        (1 << n, true)
    } else {
        (64, false)
    }
}

fn enabled(i: usize, variant: usize, all: bool) -> bool {
    if all {
        variant & (1 << i) != 0
    } else {
        match variant {
            0 => false,
            1 => true,
            v => (i == (v - 2) / 2) ^ (v % 2 == 1),
        }
    }
}

impl JointCosts {
    pub(crate) fn matches(&self, graph: &ResolvedGraph<'_>, rows: usize) -> bool {
        self.rows == rows && self.signature.matches(graph)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search<'g, D: Device>(
        &self,
        base: Plan<'g>,
        inputs: &[TensorBatch<'_>],
        device: &D,
        fusion: &dyn crate::Fusion<D>,
        model: &CostModel,
        budget: usize,
        mode: JointSearch,
        weights: &[JointWeight],
    ) -> Result<Option<Plan<'g>>, TensorError> {
        let graph = base.graph;
        let ir = graph.graph();
        let rows = self.rows;
        let exhaustive = matches!(mode, JointSearch::Exhaustive);
        let mut roots = Vec::new();
        let mut operations = 0;
        for (id, node) in ir
            .nodes()
            .filter(|(id, _)| ir.is_required(*id) && !base.skip[id.index()])
        {
            if node
                .operands()
                .any(|v| base.selection(v).is_some() || base.converted(v).is_some())
            {
                return Ok(None);
            }
            operations += 1;
            let Some(t) = self.times.get(&id.index()) else {
                return Ok(None);
            };
            if let Some((name, _)) = t.fused {
                let Some(spec) = fusion
                    .select_region(graph, id, rows, true)
                    .filter(|s| s.name == name)
                else {
                    return Ok(None);
                };
                roots.push((id, spec));
            }
        }
        if roots.is_empty() || (exhaustive && roots.len() + operations > 16) {
            return Ok(None);
        }
        let (layouts, all) = variants(roots.len(), exhaustive);
        let mut stats = JointStats {
            complete: all,
            ..Default::default()
        };
        let mut best = None;
        let mut best_ns = u128::MAX;
        for layout in 0..layouts {
            let mut plan = Plan::new(graph, rows, inputs, device.converts_matrices())?;
            let selected: BTreeMap<_, _> = roots
                .iter()
                .enumerate()
                .filter(|(i, _)| enabled(*i, layout, all))
                .map(|(_, (id, s))| (id.index(), s))
                .collect();
            plan.fuse(budget, |id| selected.get(&id.index()).map(|s| (*s).clone()));
            // A pruned, absorbed or over-budget root duplicates another layout.
            if selected.keys().any(|&i| plan.fused[i].is_none()) {
                continue;
            }
            stats.layouts += 1;
            let mut state = Placement::<()>::new(ir, &plan, budget);
            for (&id, &status) in ir.inputs().iter().zip(weights) {
                if status == JointWeight::Resident {
                    state.insert_kept(id, ());
                }
            }
            // A newly uploaded keyed weight can outlive its final reader
            // and compete with later results, just like an initial hit.
            let retained = |id| match ir.node(id) {
                Node::Input { index } => matches!(
                    weights.get(*index),
                    Some(JointWeight::Resident | JointWeight::Missing)
                ),
                _ => false,
            };
            let n = plan.storage.len();
            let mut readers = vec![Vec::new(); n];
            let mut cut = Cut::new(3 * n + 2);
            let mut steps = Vec::new();
            let mut free = Vec::new();
            let mut forced = vec![false; n];
            for (id, node) in ir
                .nodes()
                .filter(|(id, _)| ir.is_required(*id) && !plan.skip[id.index()])
            {
                let i = id.index();
                let t = &self.times[&i];
                let reads = plan.reads(id, node);
                let fused = plan.fused[i].is_some();
                let (gpu, workspace) = if fused {
                    (t.fused.map(|(_, ns)| ns), Some(0))
                } else {
                    let operands = operands_of(graph, &plan, inputs, node.operands(), None);
                    (
                        t.device,
                        device.workspace(&operation(graph, id, &operands, rows)?),
                    )
                };
                let fits = gpu.is_some()
                    && workspace
                        .and_then(|w| state.room(&reads, plan.byte_len[i], w))
                        .is_some();
                if fused {
                    forced[i] = true
                } else if fits {
                    free.push(i)
                }
                if !exhaustive {
                    for v in &reads {
                        readers[v.index()].push(i + 2);
                    }
                    cut.edge(
                        HOST,
                        i + 2,
                        if fits { u128::from(gpu.unwrap()) } else { INF },
                    );
                    cut.edge(i + 2, GPU, if fused { INF } else { t.cpu.into() });
                }
                steps.push(Step {
                    id,
                    cpu: t.cpu,
                    gpu: gpu.unwrap_or_default(),
                    workspace: workspace.unwrap_or_default(),
                    reads,
                });
            }
            let best_before = best_ns;
            let mut winner = None;
            let mut score = |choices: &[bool]| {
                stats.simulations += 1;
                let ns = model.estimate(ir, &plan, &state, &steps, choices, &retained)?;
                if ns < best_ns {
                    best_ns = ns;
                    winner = Some(choices.to_vec());
                }
                Some(best_ns)
            };
            if exhaustive {
                for mask in 0..(1 << free.len()) {
                    for (bit, &i) in free.iter().enumerate() {
                        forced[i] = enabled(bit, mask, true);
                    }
                    if score(&forced).is_none() {
                        return Ok(None);
                    }
                }
            } else {
                if model
                    .transfer_edges(&plan, &state, &mut readers, &mut cut)
                    .is_none()
                {
                    return Ok(None);
                }
                let Some(complete) = split_cuts(cut, &free, &mut forced, best_before, &mut score)
                else {
                    return Ok(None);
                };
                stats.complete &= complete;
            }
            if let Some(choices) = winner {
                stats.fused = selected.len();
                stats.gpu = steps.iter().filter(|s| choices[s.id.index()]).count();
                stats.cpu = steps.len() - stats.gpu;
                best = Some((plan, choices));
            }
        }
        Ok(best.map(|(mut plan, choices)| {
            stats.estimated_ns = best_ns;
            plan.joint = Some((choices, stats));
            plan
        }))
    }
}

/// A cut counts each direction once per owner. Spills and reloads only
/// add cost. If replay exceeds the bound, partition all other assignments
/// by the first free decision where they differ from the cut. A child
/// fixes the common prefix and reverses that decision. Its suffix is free
/// to move as a group. Stop once every bound is dominated or work runs out.
fn split_cuts(
    cut: Cut,
    free: &[usize],
    choices: &mut [bool],
    mut best: u128,
    mut score: impl FnMut(&[bool]) -> Option<u128>,
) -> Option<bool> {
    const LIMIT: usize = 64;
    let mut queue = VecDeque::from([(Vec::new(), 0)]);
    let mut complete = true;
    let mut remaining = LIMIT;
    while let Some((prefix, parent_bound)) = queue.pop_front() {
        if parent_bound >= best {
            continue;
        }
        remaining -= 1;
        let mut branch = cut.clone();
        for (&id, &gpu) in free.iter().zip(&prefix) {
            if gpu {
                branch.edge(id + 2, GPU, INF)
            } else {
                branch.edge(HOST, id + 2, INF)
            }
        }
        let (host, bound) = branch.solve();
        if bound >= best {
            continue;
        }
        for &i in free {
            choices[i] = !host[i + 2]
        }
        best = score(choices)?;
        if bound >= best {
            continue;
        }
        let mut child = prefix;
        for &i in &free[child.len()..] {
            if queue.len() == remaining {
                complete = false;
                break;
            }
            child.push(!choices[i]);
            queue.push_back((child.clone(), bound));
            *child.last_mut().unwrap() = choices[i];
        }
    }
    Some(complete)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_can_require_moving_two_nodes_together() {
        // The cut puts all operations on GPU. Replaying with a penalty
        // for keeping either producer there makes both CPU moves necessary.
        let mut cut = Cut::new(5);
        for i in 2..5 {
            cut.edge(HOST, i, 1);
            cut.edge(i, GPU, 3);
        }
        let mut best = u128::MAX;
        let complete = split_cuts(cut, &[0, 1, 2], &mut [false; 3], best, |gpu| {
            let compute: u128 = gpu.iter().map(|&x| if x { 1 } else { 3 }).sum();
            let penalty = if gpu[0] || gpu[1] { 8 } else { 0 };
            best = best.min(compute + penalty);
            Some(best)
        })
        .unwrap();
        assert!(complete);
        assert_eq!(best, 7);
    }

    #[test]
    fn bounded_search_reports_truncation() {
        let mut cut = Cut::new(10);
        for i in 2..10 {
            cut.edge(HOST, i, 1);
            cut.edge(i, GPU, 1);
        }
        let mut visits = 0;
        let complete = split_cuts(
            cut,
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &mut [false; 8],
            u128::MAX,
            |_| {
                visits += 1;
                Some(9)
            },
        )
        .unwrap();
        assert!(!complete);
        assert_eq!(visits, 64);
    }
}
