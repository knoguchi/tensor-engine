use tensor_core::{ErrorCode, TensorDescriptor, TensorError, infer_matmul};

use crate::{Graph, Node, ValueId};

/// A graph together with the actual types for one set of input shapes.
#[derive(Debug)]
pub struct ResolvedGraph<'g> {
    graph: &'g Graph,
    /// By value position. `None` for operators the output does not use.
    descriptors: Vec<Option<TensorDescriptor>>,
    output: TensorDescriptor,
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
            let declared = self.value_type(id);
            if !declared.accepts(actual) {
                return Err(TensorError::new(
                    ErrorCode::InputMismatch,
                    format!("input {index} is {actual:?}, declared as {declared:?}"),
                ));
            }
        }

        let mut descriptors: Vec<Option<TensorDescriptor>> = Vec::new();
        for (id, node) in self.nodes() {
            let descriptor = match *node {
                Node::Input { index } => Some(inputs[index].clone()),
                Node::MatMul { lhs, rhs } if self.is_required(id) => Some(infer_matmul(
                    required(&descriptors, lhs)?,
                    required(&descriptors, rhs)?,
                )?),
                Node::MatMul { .. } => None,
            };
            descriptors.push(descriptor);
        }
        let output = required(&descriptors, self.output())?.clone();
        Ok(ResolvedGraph {
            graph: self,
            descriptors,
            output,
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

    /// Type of the output for one row. The caller allocates `rows` of these.
    pub fn output_descriptor(&self) -> &TensorDescriptor {
        &self.output
    }

    /// Actual type of a value, or `None` for an unused operator.
    ///
    /// Panics if `id` is out of range.
    pub fn descriptor(&self, id: ValueId) -> Option<&TensorDescriptor> {
        self.descriptors[id.index()].as_ref()
    }
}
