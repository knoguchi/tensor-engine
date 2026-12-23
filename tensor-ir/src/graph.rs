use tensor_core::{ErrorCode, TensorError};

use crate::types::infer_matmul_type;
use crate::{Cardinality, TensorType};

/// A value in a graph: the position of the node that defines it.
///
/// Only meaningful for the graph whose builder returned it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValueId(usize);

impl ValueId {
    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Node {
    /// The input bound at position `index` when the graph is executed.
    Input {
        index: usize,
    },
    MatMul {
        lhs: ValueId,
        rhs: ValueId,
    },
}

#[derive(Debug)]
struct Value {
    node: Node,
    ty: TensorType,
    cardinality: Cardinality,
}

#[derive(Debug, Default)]
pub struct GraphBuilder {
    values: Vec<Value>,
    inputs: Vec<ValueId>,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares the next input. Tensors are bound in declaration order.
    pub fn input(&mut self, ty: TensorType, cardinality: Cardinality) -> ValueId {
        let node = Node::Input {
            index: self.inputs.len(),
        };
        let id = self.push(node, ty, cardinality);
        self.inputs.push(id);
        id
    }

    pub fn matmul(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, TensorError> {
        let (l, r) = (self.get(lhs)?, self.get(rhs)?);
        let ty = infer_matmul_type(&l.ty, &r.ty)?;
        let cardinality = match (l.cardinality, r.cardinality) {
            (Cardinality::Shared, Cardinality::Shared) => Cardinality::Shared,
            _ => Cardinality::PerRow,
        };
        Ok(self.push(Node::MatMul { lhs, rhs }, ty, cardinality))
    }

    /// Completes the graph. `output` must be an operator result.
    pub fn finish(self, output: ValueId) -> Result<Graph, TensorError> {
        if let Node::Input { index } = self.get(output)?.node {
            return Err(TensorError::new(
                ErrorCode::InvalidGraph,
                format!("graph output is input {index}, not an operator result"),
            ));
        }

        // Operands precede their users, so one reverse pass is enough.
        let mut required = vec![false; self.values.len()];
        required[output.0] = true;
        for index in (0..=output.0).rev() {
            if let (true, Node::MatMul { lhs, rhs }) = (required[index], &self.values[index].node) {
                required[lhs.0] = true;
                required[rhs.0] = true;
            }
        }

        Ok(Graph {
            values: self.values,
            inputs: self.inputs,
            required,
            output,
        })
    }

    fn push(&mut self, node: Node, ty: TensorType, cardinality: Cardinality) -> ValueId {
        self.values.push(Value {
            node,
            ty,
            cardinality,
        });
        ValueId(self.values.len() - 1)
    }

    fn get(&self, id: ValueId) -> Result<&Value, TensorError> {
        self.values.get(id.0).ok_or_else(|| {
            TensorError::new(
                ErrorCode::InvalidGraph,
                format!("value {} is not in this graph", id.0),
            )
        })
    }
}

/// An immutable, statically checked computation. Holds no data, so one
/// graph serves every batch of a query.
///
/// Methods that take a [`ValueId`] panic if it is out of range.
#[derive(Debug)]
pub struct Graph {
    values: Vec<Value>,
    inputs: Vec<ValueId>,
    required: Vec<bool>,
    output: ValueId,
}

impl Graph {
    /// All nodes in execution order, including ones the output does not use.
    pub fn nodes(&self) -> impl Iterator<Item = (ValueId, &Node)> {
        self.values
            .iter()
            .enumerate()
            .map(|(index, value)| (ValueId(index), &value.node))
    }

    /// Input values in binding order.
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }

    pub fn output(&self) -> ValueId {
        self.output
    }

    pub fn node(&self, id: ValueId) -> &Node {
        &self.values[id.0].node
    }

    pub fn value_type(&self, id: ValueId) -> &TensorType {
        &self.values[id.0].ty
    }

    pub fn cardinality(&self, id: ValueId) -> Cardinality {
        self.values[id.0].cardinality
    }

    /// Whether the output depends on this value, or is this value.
    pub fn is_required(&self, id: ValueId) -> bool {
        self.required[id.0]
    }
}
