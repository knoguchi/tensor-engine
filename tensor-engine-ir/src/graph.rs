use tensor_engine_core::{DType, ErrorCode, TensorDescriptor, TensorError};

use crate::infer::infer_type;
use crate::{BinaryOp, Cardinality, Dim, MAX_RANK, Node, ShapeConstraint, TensorType, UnaryOp};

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
    states: Vec<(ValueId, ValueId)>,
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

    /// A constant of rank 0. `dtype` must be a floating-point type.
    pub fn scalar(&mut self, dtype: DType, value: f64) -> Result<ValueId, TensorError> {
        self.operator(Node::Scalar { dtype, value })
    }

    pub fn matmul(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, TensorError> {
        self.operator(Node::MatMul { lhs, rhs })
    }

    pub fn unary(&mut self, op: UnaryOp, input: ValueId) -> Result<ValueId, TensorError> {
        self.operator(Node::Unary { op, input })
    }

    pub fn binary(
        &mut self,
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Binary { op, lhs, rhs })
    }

    pub fn reduce_sum(&mut self, input: ValueId, axis: usize) -> Result<ValueId, TensorError> {
        self.operator(Node::ReduceSum { input, axis })
    }

    pub fn softmax(&mut self, input: ValueId) -> Result<ValueId, TensorError> {
        self.operator(Node::Softmax { input })
    }

    /// RMS normalization along the last axis, see [`Node::RmsNorm`].
    pub fn rms_norm(
        &mut self,
        input: ValueId,
        weight: ValueId,
        epsilon: f64,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::RmsNorm {
            input,
            weight,
            epsilon,
        })
    }

    /// Attention over blocks, see [`Node::Attention`].
    pub fn attention(
        &mut self,
        query: ValueId,
        mask: ValueId,
        blocks: impl Into<Vec<(ValueId, ValueId)>>,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Attention {
            query,
            mask,
            blocks: blocks.into(),
        })
    }

    /// Rotary embedding, see [`Node::Rope`].
    pub fn rope(
        &mut self,
        input: ValueId,
        cos: ValueId,
        sin: ValueId,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Rope { input, cos, sin })
    }

    /// `silu(gate) * up`, see [`Node::SiluMul`].
    pub fn silu_mul(&mut self, gate: ValueId, up: ValueId) -> Result<ValueId, TensorError> {
        self.operator(Node::SiluMul { gate, up })
    }

    pub fn concat(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        axis: usize,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Concat { lhs, rhs, axis })
    }

    pub fn slice(
        &mut self,
        input: ValueId,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Slice {
            input,
            axis,
            start,
            len,
        })
    }

    pub fn reshape(
        &mut self,
        input: ValueId,
        dims: impl Into<Vec<Dim>>,
    ) -> Result<ValueId, TensorError> {
        let dims = dims.into();
        self.operator(Node::Reshape { input, dims })
    }

    pub fn transpose(
        &mut self,
        input: ValueId,
        permutation: impl Into<Vec<usize>>,
    ) -> Result<ValueId, TensorError> {
        let permutation = permutation.into();
        self.operator(Node::Transpose { input, permutation })
    }

    pub fn gather(
        &mut self,
        input: ValueId,
        indices: ValueId,
        axis: usize,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Gather {
            input,
            indices,
            axis,
        })
    }

    pub fn dequantize(&mut self, input: ValueId) -> Result<ValueId, TensorError> {
        self.operator(Node::Dequantize { input })
    }

    pub fn top_k_values(&mut self, input: ValueId, k: usize) -> Result<ValueId, TensorError> {
        self.operator(Node::TopKValues { input, k })
    }

    pub fn top_k_indices(&mut self, input: ValueId, k: usize) -> Result<ValueId, TensorError> {
        self.operator(Node::TopKIndices { input, k })
    }

    /// Softmax-weighted sums over blocks, see [`Node::SoftmaxWeightedSum`].
    pub fn softmax_weighted_sum(
        &mut self,
        blocks: impl Into<Vec<(ValueId, ValueId)>>,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::SoftmaxWeightedSum {
            blocks: blocks.into(),
        })
    }

    /// Declares that, after each run, the state of input `input` becomes the
    /// value `value`. The device keeps that state between runs of one session,
    /// so it is not copied to the host. `input` must be an input, and `value`
    /// an operator result of the same element type and rank.
    pub fn state(&mut self, input: ValueId, value: ValueId) -> Result<(), TensorError> {
        let input_ty = &self.get(input)?.ty;
        let value_ty = &self.get(value)?.ty;
        if !self.inputs.contains(&input) {
            return Err(TensorError::new(
                ErrorCode::InvalidGraph,
                "a state must update an input",
            ));
        }
        if matches!(self.get(value)?.node, Node::Input { .. }) {
            return Err(TensorError::new(
                ErrorCode::InvalidGraph,
                "a state must be an operator result",
            ));
        }
        if input_ty.dtype != value_ty.dtype {
            return Err(TensorError::new(
                ErrorCode::InvalidGraph,
                "a state keeps the element type of its input",
            ));
        }
        self.states.push((input, value));
        Ok(())
    }

    /// Completes the graph. Outputs must be operator results.
    pub fn finish(self, outputs: impl Into<Vec<ValueId>>) -> Result<Graph, TensorError> {
        let outputs = outputs.into();
        if outputs.is_empty() {
            return Err(TensorError::new(
                ErrorCode::InvalidGraph,
                "graph has no output",
            ));
        }
        for &id in &self.inputs {
            let ty = &self.values[id.index()].ty;
            if let ShapeConstraint::Fixed(shape) = &ty.shape {
                if shape.len() > MAX_RANK {
                    return Err(TensorError::new(
                        ErrorCode::UnsupportedRank,
                        format!("input rank {} exceeds {}", shape.len(), MAX_RANK),
                    ));
                }
                if ty.dtype == DType::Q8_0 {
                    TensorDescriptor::new(ty.dtype, shape.clone()).check_blocks()?;
                }
            }
        }
        let mut required = vec![false; self.values.len()];
        for &(_, value) in &self.states {
            required[value.0] = true;
        }
        for &output in &outputs {
            if let Node::Input { index } = self.get(output)?.node {
                return Err(TensorError::new(
                    ErrorCode::InvalidGraph,
                    format!("graph output is input {index}, not an operator result"),
                ));
            }
            required[output.0] = true;
        }

        // Operands precede their users, so one reverse pass is enough.
        for index in (0..self.values.len()).rev() {
            if required[index] {
                for operand in self.values[index].node.operands() {
                    required[operand.0] = true;
                }
            }
        }

        Ok(Graph {
            values: self.values,
            inputs: self.inputs,
            required,
            outputs,
            states: self.states,
        })
    }

    pub(crate) fn operator(&mut self, node: Node) -> Result<ValueId, TensorError> {
        let operands = node
            .operands()
            .map(|id| self.get(id))
            .collect::<Result<Vec<_>, _>>()?;
        let types: Vec<_> = operands.iter().map(|value| &value.ty).collect();
        let ty = infer_type(&node, &types)?;
        let shared = operands
            .iter()
            .all(|value| value.cardinality == Cardinality::Shared);
        let cardinality = if shared {
            Cardinality::Shared
        } else {
            Cardinality::PerRow
        };
        Ok(self.push(node, ty, cardinality))
    }

    fn push(&mut self, node: Node, ty: TensorType, cardinality: Cardinality) -> ValueId {
        self.values.push(Value {
            node,
            ty,
            cardinality,
        });
        ValueId(self.values.len() - 1)
    }

    pub(crate) fn dtype(&self, id: ValueId) -> Result<DType, TensorError> {
        self.get(id).map(|value| value.ty.dtype)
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
    outputs: Vec<ValueId>,
    states: Vec<(ValueId, ValueId)>,
}

impl Graph {
    /// All nodes in execution order, including ones no output uses.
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

    /// The state updates: input, then the value that replaces its state.
    pub fn states(&self) -> &[(ValueId, ValueId)] {
        &self.states
    }

    pub fn outputs(&self) -> &[ValueId] {
        &self.outputs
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

    /// Whether an output depends on this value, or is this value.
    pub fn is_required(&self, id: ValueId) -> bool {
        self.required[id.0]
    }
}
