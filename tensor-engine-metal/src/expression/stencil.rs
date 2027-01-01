//! Fold flat, single-use neighbor reads into an existing map expression.
use super::{DType, Kernel, MetalKernel, Node, Replacement, ResolvedGraph, ValueId};

pub(super) struct Lookup {
    pub leaf: usize,
    pub indices: usize,
}

pub(super) fn candidates(graph: &ResolvedGraph<'_>) -> Vec<bool> {
    let g = graph.graph();
    let mut uses = vec![0u8; g.nodes().count()];
    for (_, node) in g.nodes() {
        for id in node.operands() {
            uses[id.index()] = uses[id.index()].saturating_add(1);
        }
    }
    for id in g.outputs() {
        uses[id.index()] = 2;
    }
    g.nodes()
        .map(|(id, node)| uses[id.index()] == 1 && matches!(node, Node::Gather { axis: 0, .. }))
        .collect()
}

pub(super) fn fold(
    g: &ResolvedGraph<'_>,
    candidates: &[bool],
    spec: &mut Replacement,
    kernel: &mut MetalKernel,
) -> Vec<Lookup> {
    let MetalKernel::Generated(Kernel::Expression(program)) = kernel else {
        return vec![];
    };
    let [part] = program.parts.as_mut_slice() else {
        return vec![];
    };
    let e = &part.expression;
    if program.sums || e.axes != 1 {
        return vec![];
    }
    let shape = [e.count as usize];
    let mut lookups = vec![];
    let old = &spec.inputs;
    if !old.iter().any(|id| candidates[id.index()]) {
        return vec![];
    }
    let mut inputs = Vec::new();
    let mut bind = |id: ValueId| {
        inputs.iter().position(|v| *v == id).unwrap_or_else(|| {
            inputs.push(id);
            inputs.len() - 1
        })
    };
    for (leaf, slot) in part.inputs[..e.leaves as usize].iter_mut().enumerate() {
        let id = old[*slot];
        let access = &e.leaf[leaf];
        // Check every index exactly as the standalone gather would. Sliced
        // reads could otherwise hide a bad index in the unobserved region.
        if candidates[id.index()]
            && access.start == 0
            && access.steps[0] == 1
            && let Node::Gather { input, indices, .. } = *g.node(id)
            && g.descriptor(input)
                .is_some_and(|ty| ty.plain() == Some(DType::Float32) && ty.shape == shape)
            && g.descriptor(indices)
                .is_some_and(|ty| ty.plain() == Some(DType::UInt32) && ty.shape == shape)
        {
            *slot = bind(input);
            lookups.push(Lookup {
                leaf,
                indices: bind(indices),
            });
        } else {
            *slot = bind(id);
        }
    }
    spec.inputs = inputs;
    if !lookups.is_empty() {
        spec.name = "GatherExpression";
    }
    lookups
}
