use std::collections::HashMap;

use tensor_engine_core::{ErrorCode, TensorDescriptor, TensorError};

use crate::infer::infer_descriptor;
use crate::{Extent, Graph, MAX_RANK, Node, ValueId};

/// A graph together with the actual types for one set of input shapes.
#[derive(Debug)]
pub struct ResolvedGraph<'g> {
    graph: &'g Graph,
    resolution: Resolution,
}

/// Shape-dependent tables for a single immutable graph. No tensor values
/// or buffers are retained. Move these tables back into a compatible call.
#[derive(Debug)]
pub struct Resolution {
    identity: u64,
    /// By value position. `None` for operators no output uses.
    descriptors: Vec<Option<TensorDescriptor>>,
    outputs: Vec<TensorDescriptor>,
    /// The slices whose extents depend on the inputs, with fixed extents.
    slices: HashMap<usize, Node>,
}

impl Graph {
    /// Determines actual types from the types of the input tensors.
    pub fn resolve(&self, inputs: &[TensorDescriptor]) -> Result<ResolvedGraph<'_>, TensorError> {
        if inputs.len() != self.inputs().len() {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                format!(
                    "graph has {} inputs, got {}",
                    self.inputs().len(),
                    inputs.len()
                ),
            ));
        }
        // Unused inputs are checked too: inputs are bound by position.
        for (index, (&id, actual)) in self.inputs().iter().zip(inputs).enumerate() {
            if actual.rank() > MAX_RANK {
                return Err(TensorError::new(
                    ErrorCode::UnsupportedRank,
                    format!("input {index} has rank {}, above {MAX_RANK}", actual.rank()),
                ));
            }
            let declared = self.value_type(id);
            if !declared.accepts(actual) {
                return Err(TensorError::new(
                    ErrorCode::InputMismatch,
                    format!("input {index} is {actual:?}, declared as {declared:?}"),
                ));
            }
            actual.check_encoding()?;
        }

        let mut descriptors: Vec<Option<TensorDescriptor>> = Vec::new();
        let mut slices = HashMap::new();
        for (id, mut node) in self.nodes() {
            if self.is_required(id)
                && let Some(slice) = fix_extents(node, &descriptors)?
            {
                node = slices.entry(id.index()).or_insert(slice);
            }
            let descriptor = match *node {
                Node::Input { index } => Some(inputs[index].clone()),
                _ if self.is_required(id) => {
                    let operands = node
                        .operands()
                        .map(|operand| required(&descriptors, operand))
                        .collect::<Result<Vec<_>, _>>()?;
                    Some(infer_descriptor(node, &operands)?)
                }
                _ => None,
            };
            descriptors.push(descriptor);
        }
        let outputs = self
            .outputs()
            .iter()
            .map(|&output| required(&descriptors, output).cloned())
            .collect::<Result<_, _>>()?;
        Ok(ResolvedGraph {
            graph: self,
            resolution: Resolution {
                identity: self.identity(),
                descriptors,
                outputs,
                slices,
            },
        })
    }
}

/// Returns a slice with fixed extents, unless the node has nothing to fix.
fn fix_extents(
    node: &Node,
    descriptors: &[Option<TensorDescriptor>],
) -> Result<Option<Node>, TensorError> {
    let Node::Slice {
        input,
        axis,
        start,
        len,
    } = node
    else {
        return Ok(None);
    };
    if let (Extent::Fixed(_), Extent::Fixed(_)) = (start, len) {
        return Ok(None);
    }
    let size = |id: ValueId, axis: usize| {
        let input = descriptors.get(id.index())?.as_ref()?;
        input.shape.get(axis).copied()
    };
    let fix = |extent: &Extent| {
        extent.evaluate(&size).map(Extent::Fixed).ok_or_else(|| {
            TensorError::new(
                ErrorCode::ShapeMismatch,
                format!("{extent:?} has no value for the shapes of the inputs"),
            )
        })
    };
    Ok(Some(Node::Slice {
        input: *input,
        axis: *axis,
        start: fix(start)?,
        len: fix(len)?,
    }))
}

/// Operands of a required operator are required, so this fails only if the
/// graph itself is defective.
fn required(
    descriptors: &[Option<TensorDescriptor>],
    id: ValueId,
) -> Result<&TensorDescriptor, TensorError> {
    descriptors[id.index()].as_ref().ok_or_else(|| {
        TensorError::new(
            ErrorCode::Internal,
            format!("value {} was not resolved", id.index()),
        )
    })
}

impl Resolution {
    /// Reattach to the same graph with exactly matching input metadata.
    /// Dynamic index values and their validity are checked at execution.
    pub fn bind<'g>(
        self,
        graph: &'g Graph,
        inputs: &[TensorDescriptor],
    ) -> Option<ResolvedGraph<'g>> {
        if self.identity != graph.identity()
            || inputs.len() != graph.inputs().len()
            || graph
                .inputs()
                .iter()
                .zip(inputs)
                .any(|(id, d)| self.descriptors[id.index()].as_ref() != Some(d))
        {
            return None;
        }
        Some(ResolvedGraph {
            graph,
            resolution: self,
        })
    }
}

impl<'g> ResolvedGraph<'g> {
    /// Detach the inferred metadata for a subsequent submission.
    pub fn into_resolution(self) -> Resolution {
        self.resolution
    }

    pub fn graph(&self) -> &'g Graph {
        self.graph
    }

    /// Like [`Graph::node`]. The extents of a slice are fixed.
    pub fn node(&self, id: ValueId) -> &Node {
        match self.resolution.slices.get(&id.index()) {
            Some(node) => node,
            None => self.graph.node(id),
        }
    }

    /// Types of the outputs for one row. The caller allocates `rows` of each.
    pub fn output_descriptors(&self) -> &[TensorDescriptor] {
        &self.resolution.outputs
    }

    /// Actual type of a value, or `None` for an unused operator.
    ///
    /// Panics if `id` is out of range.
    pub fn descriptor(&self, id: ValueId) -> Option<&TensorDescriptor> {
        self.resolution.descriptors[id.index()].as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::DType;

    #[test]
    fn detached_resolution_requires_graph_and_complete_input_signature() {
        let text = "(graph (per_row x Float32) (per_row ids UInt32) (output (gather x ids 0)))";
        let g: Graph = text.parse().unwrap();
        let other: Graph = text.parse().unwrap();
        let args = [
            TensorDescriptor::new(DType::Float32, [5, 3]),
            TensorDescriptor::new(DType::UInt32, [2]),
        ];
        let tables = || g.resolve(&args).unwrap().into_resolution();
        assert!(tables().bind(&other, &args).is_none());
        assert!(tables().bind(&g, &args[..1]).is_none());
        for changed in [
            TensorDescriptor::new(DType::UInt32, [3]),
            TensorDescriptor::new(DType::Float32, [2]),
        ] {
            assert!(tables().bind(&g, &[args[0].clone(), changed]).is_none());
        }
        let current = tables().bind(&g, &args).unwrap();
        assert_eq!(current.output_descriptors()[0].shape, [2, 3]);
    }
}
