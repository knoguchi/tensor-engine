//! Minimize the latest predicted worker completion for a fixed worker order.
use super::*;
use crate::resources::PoolId;
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU64,
};

#[derive(Debug)]
pub struct Placement {
    pub plan: Plan,
    pub finish_ns: u128,
}

#[derive(Clone, Default)]
struct Prefix {
    finish: u128,
    // Retain lightweight backtracking data, not all fragment routes.
    assignments: Vec<(ResourceId, Range<u64>)>,
}

impl Partition {
    /// Search contiguous splits on a caller-supplied grid. A worker can be
    /// skipped. The last fragment includes any tail. Each measured capability
    /// must describe that fragment's actual extent. Charge each directed hop
    /// once per operand and result. Unknown costs are ineligible.
    ///
    /// Assumes workers run concurrently, with serial transfers per worker.
    /// The objective excludes merging and cross-worker link contention.
    /// Choose a coarser grain for large domains. Time is quadratic in grid
    /// points per worker for independent pools. Shared pools require additional
    /// states for distinct amounts of capacity already consumed.
    pub fn place<K: Eq>(
        &self,
        graph: &ResourceGraph<K>,
        task: Task,
        workers: &[ResourceId],
        grain: NonZeroU64,
        capability: impl Fn(&Part) -> K,
    ) -> Result<Placement, TensorError> {
        let (output, start, len) = self.domain(task)?;
        let limit = start + len;
        let mut seen = BTreeSet::new();
        let mut remaining = BTreeMap::new();
        for &id in workers {
            if !seen.insert(id) {
                return Err(invalid("duplicate placement candidate"));
            }
            if let Some(r) = graph.resource(id) {
                *remaining.entry(r.pool).or_insert(0usize) += 1;
            }
        }
        // A prefix can dominate another only when future workers have the
        // same memory headroom and the same unassigned range.
        let mut states =
            BTreeMap::from([((start, BTreeMap::<PoolId, u64>::new()), Prefix::default())]);
        for &worker in workers {
            let Some(r) = graph.resource(worker) else {
                continue;
            };
            let left = remaining.get_mut(&r.pool).unwrap();
            *left -= 1;
            let keep = *left != 0;
            let mut next = BTreeMap::new();
            for ((pos, mut usage), prefix) in states {
                let used = usage.remove(&r.pool).unwrap_or(0);
                let free = graph.pool(r.pool).unwrap().remaining() - used;
                let mut save = |end, bytes, proposal: Prefix| {
                    let mut charges = usage.clone();
                    if keep && used + bytes > 0 {
                        charges.insert(r.pool, used + bytes);
                    }
                    let entry = next
                        .entry((end, charges))
                        .or_insert_with(|| proposal.clone());
                    if (proposal.finish, proposal.assignments.len())
                        < (entry.finish, entry.assignments.len())
                    {
                        *entry = proposal;
                    }
                };
                save(pos, 0, prefix.clone());
                if !r.available || r.backend == Backend::Storage {
                    continue;
                }
                let mut end = pos;
                while end < limit {
                    end = end.saturating_add(grain.get()).min(limit);
                    let Ok(part) = self.fragment(graph, task, &output, worker, pos..end) else {
                        continue;
                    };
                    let Ok(bytes) = part.bytes() else { continue };
                    if bytes > free {
                        break;
                    }
                    let key = capability(&part);
                    let Some(cost) = r
                        .capabilities
                        .iter()
                        .find(|c| c.key == key)
                        .and_then(|c| c.measured_ns)
                    else {
                        continue;
                    };
                    let mut finish = u128::from(cost.get()) + u128::from(r.queue_ns);
                    let mut known = true;
                    for e in part.inputs.iter().chain([&part.result]) {
                        for link in &e.route {
                            if let Some(ns) = link.transfer_ns(e.bytes) {
                                finish = finish.checked_add(ns).ok_or_else(overflow)?;
                            } else {
                                known = false;
                            }
                        }
                    }
                    if !known {
                        continue;
                    }
                    let mut proposal = prefix.clone();
                    proposal.assignments.push((worker, pos..end));
                    proposal.finish = proposal.finish.max(finish);
                    save(end, bytes, proposal);
                }
            }
            states = next;
        }
        let best = states.remove(&(limit, BTreeMap::new())).ok_or_else(|| {
            TensorError::new(
                ErrorCode::ResourceExhausted,
                "no measured placement fits available routes and pools",
            )
        })?;
        let parts = best
            .assignments
            .into_iter()
            .map(|(worker, range)| self.fragment(graph, task, &output, worker, range))
            .collect::<Result<_, _>>()?;
        Ok(Placement {
            plan: Plan {
                generation: graph.generation(),
                parts,
                output,
            },
            finish_ns: best.finish,
        })
    }
}
