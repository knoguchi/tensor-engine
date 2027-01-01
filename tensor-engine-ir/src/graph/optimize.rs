//! Shape-specialized, backend-independent common subexpression elimination.
use super::*;
use crate::{ResolvedGraph, stages::rewrite};
use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::hash::{Hash, Hasher};

// Node's normal floating-point equality equates +/-0 and is not reflexive
// for NaNs. Only scalar literals carry floats. Compare their exact bits.
struct Key(Node);

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Node::Scalar { dtype: a, value: x }, Node::Scalar { dtype: b, value: y }) => {
                a == b && x.to_bits() == y.to_bits()
            }
            (a, b) => a == b,
        }
    }
}
impl Eq for Key {}

impl Hash for Key {
    fn hash<H: Hasher>(&self, h: &mut H) {
        crate::operator_name(&self.0).hash(h);
        for operand in self.0.operands() {
            operand.hash(h);
        }
        // Distinguish large families of slices and constants with identical
        // operand IDs. Equality checks all parameters, even on collisions.
        match &self.0 {
            Node::Scalar { dtype, value } => (dtype, value.to_bits()).hash(h),
            Node::Slice {
                axis,
                start: Extent::Fixed(start),
                len: Extent::Fixed(len),
                ..
            } => (axis, start, len).hash(h),
            Node::Transpose { permutation, .. } => permutation.hash(h),
            Node::TopKValues { k, .. } | Node::TopKIndices { k, .. } => k.hash(h),
            _ => {}
        }
    }
}

impl ResolvedGraph<'_> {
    /// Build an equivalent graph specialized to these input descriptors.
    /// Resolve the result with the same inputs and reuse it for subsequent calls.
    /// Input slots and output order are stable, but value IDs are local to the
    /// new graph. No arithmetic reassociation or operand reordering is performed.
    pub fn optimized(&self) -> Result<Graph, TensorError> {
        let graph = self.graph();
        let mut b = GraphBuilder::new();
        let mut ids = vec![None; graph.values.len()];
        let outputs: HashSet<_> = graph.outputs().iter().copied().collect();
        let mut common = HashMap::new();
        for &id in graph.inputs() {
            let mut ty = graph.value_type(id).clone();
            ty.shape = ShapeConstraint::Fixed(self.descriptor(id).unwrap().shape.clone());
            ids[id.index()] = Some(b.input(ty, graph.cardinality(id)));
        }
        for (id, _) in graph.nodes() {
            if !graph.is_required(id) || ids[id.index()].is_some() {
                continue;
            }
            // Use resolved slice extents so remapping does not leave shape
            // references to old input IDs.
            let mut node =
                rewrite(self.node(id).clone(), &ids).expect("live operands precede their users");
            let alias = match &mut node {
                Node::Slice { input, .. } | Node::Reshape { input, .. }
                    if b.get(*input)?.ty.shape
                        == ShapeConstraint::Fixed(self.descriptor(id).unwrap().shape.clone()) =>
                {
                    Some(*input)
                }
                Node::Transpose { input, permutation } => {
                    if let Node::Transpose {
                        input: base,
                        permutation: first,
                    } = &b.get(*input)?.node
                    {
                        for axis in permutation.iter_mut() {
                            *axis = first[*axis];
                        }
                        *input = *base;
                    }
                    permutation
                        .iter()
                        .copied()
                        .eq(0..permutation.len())
                        .then_some(*input)
                }
                _ => None,
            };
            // Graph outputs must be operator results. Retain a materializing
            // operator when the identity would expose an input directly.
            let result = if let Some(value) = alias
                && !(outputs.contains(&id) && b.is_input(value))
            {
                value
            } else {
                match common.entry(Key(node)) {
                    Entry::Occupied(e) => *e.get(),
                    Entry::Vacant(e) => {
                        let value = b.operator(e.key().0.clone())?;
                        e.insert(value);
                        value
                    }
                }
            };
            ids[id.index()] = Some(result);
        }
        // finish recomputes liveness, including transposes bypassed by a
        // composition but still consumed by another branch or output.
        b.finish(
            graph
                .outputs()
                .iter()
                .map(|id| ids[id.index()].unwrap())
                .collect::<Vec<_>>(),
        )
    }
}
