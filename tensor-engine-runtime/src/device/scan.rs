//! Recognize the two outputs of an ordered rank-one update. Only the final
//! state may escape, so its production can move to the projection root.
use super::{Plan, Replacement};
use tensor_engine_core::DType;
use tensor_engine_ir::{
    BinaryOp::{Add, Mul},
    Extent::Fixed,
    Node, ResolvedGraph, ValueId as Id,
};

struct Step {
    previous: Id,
    state: Id,
    vectors: [Id; 5],
}

fn step(g: &ResolvedGraph<'_>, y: Id) -> Option<Step> {
    let product = |v| match *g.node(v) {
        Node::MatMul { lhs, rhs } => Some((lhs, rhs)),
        _ => None,
    };
    let binary = |v, kind| match *g.node(v) {
        Node::Binary { op, lhs, rhs } if op == kind => Some((lhs, rhs)),
        _ => None,
    };
    let (query, state) = product(y)?;
    let (s, update) = binary(state, Add)?;
    let (previous, decay) = binary(s, Mul)?;
    let (key, correction) = product(update)?;
    let (gain, diff) = binary(correction, Mul)?;
    let (target, neg) = binary(diff, Add)?;
    let (pred, factor) = binary(neg, Mul)?;
    if !matches!(
        g.node(factor),
        Node::Scalar {
            dtype: DType::Float32,
            value: -1.0
        }
    ) {
        return None;
    }
    let (kt, scaled) = product(pred)?;
    let Node::Transpose { input, permutation } = g.node(kt) else {
        return None;
    };
    if *input != key || permutation != &[0, 2, 1] || scaled != s {
        return None;
    }
    Some(Step {
        previous,
        state,
        vectors: [key, target, query, decay, gain],
    })
}

fn sequence(plan: &Plan<'_>, root: Id, last: Id, uses: &[usize]) -> Option<([usize; 4], Vec<Id>)> {
    let g = plan.graph;
    let [b, r, c] = *g.descriptor(last)?.shape.as_slice() else {
        return None;
    };
    if r > 128 || [b, r, c].contains(&0) {
        return None;
    }
    // Walk the concatenation in logical order independent of its balancing.
    let mut stack = vec![root];
    let mut steps = Vec::new();
    while let Some(id) = stack.pop() {
        if id != root && uses[id.index()] != 1 {
            return None;
        }
        if let Node::Concat { lhs, rhs, axis: 0 } = *g.node(id) {
            stack.extend([rhs, lhs]);
        } else {
            steps.push(step(g, id)?);
        }
    }
    let t = steps.len();
    if steps.last()?.state != last {
        return None;
    }
    let initial = steps[0].previous;
    let exact = |id, shape: &[usize]| {
        g.descriptor(id)
            .is_some_and(|d| d.plain() == Some(DType::Float32) && d.shape == shape)
    };
    if !exact(initial, &[b, r, c]) {
        return None;
    }
    let mut sources = vec![initial];
    let mut previous = initial;
    for (i, s) in steps.iter().enumerate() {
        // Intermediate states feed exactly one projection and one decay.
        if s.previous != previous || uses[s.state.index()] != 2 {
            return None;
        }
        previous = s.state;
        for (j, (v, dims)) in s
            .vectors
            .into_iter()
            .zip([[b, r, 1], [b, 1, c], [b, 1, r], [b, 1, 1], [b, 1, 1]])
            .enumerate()
        {
            if !exact(v, &dims) {
                return None;
            }
            let source = if t == 1 {
                v
            } else {
                let Node::Reshape { input: row, .. } = *g.node(v) else {
                    return None;
                };
                let Node::Slice {
                    input,
                    axis: 0,
                    start: Fixed(start),
                    len: Fixed(1),
                } = *g.node(row)
                else {
                    return None;
                };
                if start != i || g.descriptor(input)?.shape.first() != Some(&t) {
                    return None;
                }
                input
            };
            if i == 0 {
                sources.push(source)
            } else if sources[j + 1] != source {
                return None;
            }
        }
    }
    // Only ordinary dense storage or contiguous aliases. The shader uses uint indices.
    for &v in sources.iter().chain(&[root, last]) {
        let owner = plan.storage[v.index()];
        if plan.byte_len[v.index()] / 4 > u32::MAX as usize
            || (plan.skip[owner.index()] && !matches!(g.node(owner), Node::Input { .. }))
        {
            return None;
        }
    }
    Some(([t, b, r, c], sources))
}

pub(super) fn lower(plan: &mut Plan<'_>) {
    let ir = plan.graph.graph();
    if !ir.outputs().iter().any(|&v| {
        matches!(ir.node(v), Node::Binary { op: Add, .. })
            && plan.graph.descriptor(v).is_some_and(|d| d.shape.len() == 3)
    }) {
        return;
    }
    let mut uses = vec![0; plan.storage.len()];
    let mut parent = vec![None; uses.len()];
    for (id, node) in ir.nodes().filter(|(id, _)| ir.is_required(*id)) {
        for v in node.operands() {
            uses[v.index()] += 1;
            parent[v.index()] = Some(id);
        }
    }
    for v in ir.outputs() {
        uses[v.index()] += 1;
    }
    for &last in ir.outputs() {
        if uses[last.index()] != 2 {
            continue;
        }
        let Some(mut root) = parent[last.index()] else {
            continue;
        };
        if !matches!(ir.node(root), Node::MatMul { rhs, .. } if *rhs == last) {
            continue;
        }
        while uses[root.index()] == 1
            && let Some(p) = parent[root.index()]
            && matches!(ir.node(p), Node::Concat { axis: 0, .. })
        {
            root = p;
        }
        if let Some((shape, inputs)) = sequence(plan, root, last, &uses) {
            plan.scans.push((root, last, shape));
            plan.skip[last.index()] = true;
            plan.fused.resize(uses.len(), None);
            plan.fused[root.index()] = Some(Replacement {
                name: "rank_one_scan",
                inputs,
            });
        }
    }
    if !plan.scans.is_empty() {
        // Recompute readers including the six source views. Preserve any
        // intermediate that an independent branch still needs.
        plan.fuse(usize::MAX, |_| None);
    }
}
