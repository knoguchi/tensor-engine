mod optimize;
mod submissions;
use tensor_engine_core::{DType, Encoding, ErrorCode, TensorDescriptor, TensorError};

use crate::infer::infer_type;
use crate::{
    BinaryOp, Cardinality, Conv2d, CumulativeOp, Dim, Extent, MAX_RANK, Node, ReduceOp,
    ShapeConstraint, TensorType, UnaryOp,
};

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

#[derive(Clone, Debug)]
struct Value {
    node: Node,
    ty: TensorType,
    cardinality: Cardinality,
}

#[derive(Clone, Debug, Default)]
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

    /// A constant of rank 0. `dtype` must be a floating-point type.
    pub fn scalar(&mut self, dtype: DType, value: f64) -> Result<ValueId, TensorError> {
        self.operator(Node::Scalar { dtype, value })
    }

    /// Multiply rows by matrices selected by UInt32 IDs, preserving route order.
    /// For IDs `[T,C]`, use a shared bank `[E,K,N]` and rows `[T,1,1,K]` or
    /// `[T,C,1,K]`. The result is `[T,C,1,N]`. Uses ordinary gather and matmul
    /// semantics so other backends can also execute the graph.
    pub fn grouped_matmul(
        &mut self,
        rows: ValueId,
        bank: ValueId,
        ids: ValueId,
    ) -> Result<ValueId, TensorError> {
        let weights = self.gather(bank, ids, 0)?;
        self.matmul(rows, weights)
    }

    /// Spatial cross-correlation of plain Float32 CHW or NCHW data with OIHW filters.
    pub fn conv2d(
        &mut self,
        input: ValueId,
        filter: ValueId,
        params: Conv2d,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Conv2d {
            input,
            filter,
            params,
        })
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

    pub fn reduce(
        &mut self,
        op: ReduceOp,
        input: ValueId,
        axis: usize,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Reduce { op, input, axis })
    }

    pub fn cumulative(&mut self, op: CumulativeOp, input: ValueId) -> Result<ValueId, TensorError> {
        self.operator(Node::Cumulative { op, input })
    }

    pub fn softmax(&mut self, input: ValueId) -> Result<ValueId, TensorError> {
        self.operator(Node::Softmax { input })
    }

    pub fn concat(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        axis: usize,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Concat { lhs, rhs, axis })
    }

    /// Concatenate values in order with a balanced tree of ordinary
    /// concatenations. Each input is copied at most ceil(log2(n)) times.
    /// One input passes through unchanged. An empty list has no shape.
    pub fn concat_many(&mut self, inputs: &[ValueId], axis: usize) -> Result<ValueId, TensorError> {
        match inputs {
            [] => Err(TensorError::new(
                ErrorCode::InvalidGraph,
                "empty concatenation",
            )),
            &[value] => Ok(value),
            _ => {
                let (a, b) = inputs.split_at(inputs.len() / 2);
                let left = self.concat_many(a, axis)?;
                let right = self.concat_many(b, axis)?;
                self.concat(left, right, axis)
            }
        }
    }

    pub fn slice(
        &mut self,
        input: ValueId,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<ValueId, TensorError> {
        self.slice_by(input, axis, start.into(), len.into())
    }

    /// A slice whose place depends on the shapes of graph inputs.
    pub fn slice_by(
        &mut self,
        input: ValueId,
        axis: usize,
        start: Extent,
        len: Extent,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Slice {
            input,
            axis,
            start,
            len,
        })
    }

    pub fn contains(&mut self, set: ValueId, input: ValueId) -> Result<ValueId, TensorError> {
        self.operator(Node::Contains { set, input })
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

    /// Replace slices in index order. Skip out-of-range destinations.
    pub fn scatter(
        &mut self,
        input: ValueId,
        indices: ValueId,
        updates: ValueId,
        axis: usize,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Scatter {
            input,
            indices,
            updates,
            axis,
            add: false,
        })
    }

    /// Add slices to the initial values in index order. Skip out-of-range destinations.
    pub fn scatter_add(
        &mut self,
        input: ValueId,
        indices: ValueId,
        updates: ValueId,
        axis: usize,
    ) -> Result<ValueId, TensorError> {
        self.operator(Node::Scatter {
            input,
            indices,
            updates,
            axis,
            add: true,
        })
    }

    pub fn dequantize(&mut self, input: ValueId) -> Result<ValueId, TensorError> {
        self.operator(Node::Dequantize { input })
    }

    pub fn convert(&mut self, input: ValueId, dtype: DType) -> Result<ValueId, TensorError> {
        self.operator(Node::Convert { input, dtype })
    }

    pub fn top_k_values(&mut self, input: ValueId, k: usize) -> Result<ValueId, TensorError> {
        self.operator(Node::TopKValues { input, k })
    }

    pub fn top_k_indices(&mut self, input: ValueId, k: usize) -> Result<ValueId, TensorError> {
        self.operator(Node::TopKIndices { input, k })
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
                TensorDescriptor::encoded(ty.dtype, ty.encoding, shape.clone()).check_encoding()?;
            }
        }
        let mut required = vec![false; self.values.len()];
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

        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_GRAPH: AtomicU64 = AtomicU64::new(1);
        Ok(Graph {
            identity: NEXT_GRAPH.fetch_add(1, Ordering::Relaxed),
            values: self.values,
            inputs: self.inputs,
            required,
            outputs,
        })
    }

    pub(crate) fn operator(&mut self, node: Node) -> Result<ValueId, TensorError> {
        // One form of this conversion, which products recognize.
        let node = match node {
            Node::Convert {
                input,
                dtype: DType::Float32,
            } if self.dtype(input)? == DType::Int8 => Node::Dequantize { input },
            node => node,
        };
        let operands = node
            .operands()
            .map(|id| self.get(id))
            .collect::<Result<Vec<_>, _>>()?;
        if let Node::Slice { start, len, .. } = &node {
            for extent in [start, len] {
                let mut wrong = None;
                extent.inputs(&mut |id| {
                    if !self.is_input(id) {
                        wrong = Some(id);
                    }
                });
                if let Some(id) = wrong {
                    return Err(TensorError::new(
                        ErrorCode::InvalidGraph,
                        format!("size of value {}, which is not a graph input", id.0),
                    ));
                }
            }
        }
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

    /// The type of the elements of a value, and how they are stored.
    pub(crate) fn element(&self, id: ValueId) -> Result<(DType, Encoding), TensorError> {
        self.get(id)
            .map(|value| (value.ty.dtype, value.ty.encoding))
    }

    pub(crate) fn is_input(&self, id: ValueId) -> bool {
        self.inputs.contains(&id)
    }

    /// The inputs that are not shared, in order.
    pub(crate) fn per_row_inputs(&self) -> impl Iterator<Item = ValueId> {
        (self.inputs.iter().copied())
            .filter(|id| self.values[id.0].cardinality == Cardinality::PerRow)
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
    identity: u64,
    values: Vec<Value>,
    inputs: Vec<ValueId>,
    required: Vec<bool>,
    outputs: Vec<ValueId>,
}

impl Graph {
    /// Process-local execution cache key, stable across moves of this immutable graph.
    pub fn identity(&self) -> u64 {
        self.identity
    }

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
