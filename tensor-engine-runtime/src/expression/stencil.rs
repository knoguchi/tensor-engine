//! Fold flat, single-use neighbor reads into an existing map expression.
use super::{DType, Kernel, Node, Replacement, ResolvedGraph, ValueId};

/// An indirect Float32 load. The backend must bounds-check the UInt32
/// index against the length of ONE logical row before reading the source.
/// The source and the index map can have different row strides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lookup {
    /// Leaf number. Its part input now identifies the original source tensor.
    pub leaf: usize,
    /// Index of the neighbor map in the replacement's input list.
    pub indices: usize,
}

/// Identify single-use axis-zero gathers that are not graph outputs.
/// Cache this table for the same immutable graph as the expression cones.
pub fn candidates(graph: &ResolvedGraph<'_>) -> Vec<bool> {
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

/// Rewrite the row-local map to read through neighbor indices.
///
/// Pass the candidate table for this graph, and a replacement and kernel
/// returned together by [super::Cones::select]. An empty result leaves both
/// unchanged. Otherwise the backend must bind each extra index map and
/// propagate invalid indices through its normal gather error mechanism.
pub fn fold(
    g: &ResolvedGraph<'_>,
    candidates: &[bool],
    spec: &mut Replacement,
    kernel: &mut Kernel,
) -> Vec<Lookup> {
    let Kernel::Expression(program) = kernel else {
        return vec![];
    };
    let [part] = program.parts.as_mut_slice() else {
        return vec![];
    };
    let e = &part.expression;
    if program.sums || e.axes != 1 || e.count == 0 || e.dims[0] != e.count {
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
    let mut slots = part.inputs;
    for (leaf, slot) in slots[..e.leaves as usize].iter_mut().enumerate() {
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
    if !lookups.is_empty() {
        part.inputs = slots;
        spec.inputs = inputs;
        spec.name = "GatherExpression";
    }
    lookups
}
