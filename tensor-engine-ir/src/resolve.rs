use std::collections::HashMap;

use tensor_engine_core::{ErrorCode, TensorDescriptor, TensorError};

use crate::infer::infer_descriptor;
use crate::{Extent, Graph, MAX_RANK, Node, ValueId};

/// A graph together with the actual types for one set of input shapes.
#[derive(Debug)]
pub struct ResolvedGraph<'g> {
    graph: &'g Graph,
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
            descriptors,
            outputs,
            slices,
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

impl<'g> ResolvedGraph<'g> {
    pub fn graph(&self) -> &'g Graph {
        self.graph
    }

    /// Like [`Graph::node`]. The extents of a slice are fixed.
    pub fn node(&self, id: ValueId) -> &Node {
        match self.slices.get(&id.index()) {
            Some(node) => node,
            None => self.graph.node(id),
        }
    }

    /// Types of the outputs for one row. The caller allocates `rows` of each.
    pub fn output_descriptors(&self) -> &[TensorDescriptor] {
        &self.outputs
    }

    /// Actual type of a value, or `None` for an unused operator.
    ///
    /// Panics if `id` is out of range.
    pub fn descriptor(&self, id: ValueId) -> Option<&TensorDescriptor> {
        self.descriptors[id.index()].as_ref()
    }
}
