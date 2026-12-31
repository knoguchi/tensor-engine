//! One-step host input lookahead in the selected branch order.
use super::*;
use crate::placement::Schedule;

pub(crate) struct Next {
    pub reads: Vec<ValueId>,
    pub(crate) output: usize,
    pub(crate) workspace: usize,
}

pub(super) fn lookahead<B>(
    plan: &Plan<'_>,
    schedule: Option<&Schedule>,
    classify: impl Fn(ValueId, &Node, &[ValueId]) -> Result<Option<usize>, TensorError>,
    placement: &Placement<'_, B>,
) -> Result<Vec<Option<Next>>, TensorError> {
    let ir = plan.graph.graph();
    let mut ahead = (0..plan.storage.len()).map(|_| None).collect::<Vec<_>>();
    let mut previous: Option<ValueId> = None;
    let graph_order;
    let order = if let Some(schedule) = schedule {
        &schedule.order
    } else {
        graph_order = ir
            .nodes()
            .filter(|(id, _)| ir.is_required(*id) && !plan.skip[id.index()])
            .map(|(id, _)| id)
            .collect();
        &graph_order
    };
    for &id in order {
        let Some(before) = previous.replace(id) else {
            continue;
        };
        let node = ir.node(id);
        let reads = plan.reads(id, node);
        if !reads
            .iter()
            .any(|&v| matches!(ir.node(v), Node::Input { .. }))
        {
            continue;
        }
        let workspace = match schedule {
            Some(s) => s.workspace[id.index()],
            None => classify(id, node, &reads)?,
        };
        let Some(workspace) = workspace else { continue };
        let output = plan.byte_len[id.index()];
        // A host fallback cannot consume an early device copy.
        if placement.room(&reads, output, workspace).is_some() {
            ahead[before.index()] = Some(Next {
                reads,
                output,
                workspace,
            });
        }
    }
    Ok(ahead)
}

impl<B> Placement<'_, B> {
    /// Move only inevitable clean evictions forward. A live operand of the
    /// current call stays protected even if its last use is about to end.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn make_input_room(
        &mut self,
        next: &Next,
        missing: usize,
        id: ValueId,
        reads: &[ValueId],
        position: usize,
        retained: impl Fn(ValueId) -> bool,
        host: impl Fn(ValueId) -> bool,
        plan: &Plan<'_>,
    ) -> usize {
        let mut after = self.snapshot();
        after.insert(id, ());
        for &v in reads {
            if after.consumed(v, position) && plan.last_use[v.index()] != usize::MAX && !retained(v)
            {
                after.remove(v);
            }
        }
        let mut free = 0;
        let mut clean = Vec::new();
        for v in after
            .victims(&next.reads, next.output, next.workspace, &host)
            .unwrap_or_default()
        {
            if v == id || reads.contains(&v) || !host(v) {
                break;
            }
            clean.push(v);
            free += plan.byte_len[v.index()];
            if free >= missing {
                for v in clean {
                    self.evict(v, 0);
                }
                return free;
            }
        }
        0
    }
}
