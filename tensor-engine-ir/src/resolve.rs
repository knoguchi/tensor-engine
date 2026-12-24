use tensor_engine_core::{ErrorCode, TensorDescriptor, TensorError};

use crate::infer::infer_descriptor;
use crate::{Graph, MAX_RANK, Node, ValueId};

/// A graph together with the actual types for one set of input shapes.
#[derive(Debug)]
pub struct ResolvedGraph<'g> {
    graph: &'g Graph,
    /// By value position. `None` for operators no output uses.
    descriptors: Vec<Option<TensorDescriptor>>,
    outputs: Vec<TensorDescriptor>,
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
            actual.check_blocks()?;
        }

        let mut descriptors: Vec<Option<TensorDescriptor>> = Vec::new();
        for (id, node) in self.nodes() {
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
        })
    }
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
