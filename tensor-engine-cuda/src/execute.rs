//! Runs a whole graph on the device. Intermediate values stay in device
//! memory; the host copies the inputs in and the outputs out. The results are
//! those of `tensor_engine_runtime::execute_with`.

use std::collections::HashMap;

use cudarc::driver::CudaSlice;
use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};
use tensor_engine_ir::{BinaryOp, Cardinality, Graph, Node, ResolvedGraph, UnaryOp, ValueId};

use crate::dev::DevValue;
use crate::elementwise::Elementwise;
use crate::unary::Unary;
use crate::{CachedDevice, error};

/// What the executor needs to know before it runs the nodes.
struct Analysis {
    /// Gathers of matrices that only a product reads as its right operand.
    /// The product selects from the matrices itself, as the CPU does.
    skip: Vec<bool>,
    /// Position of the last node that reads each value. Outputs never end.
    last_use: Vec<usize>,
}

impl CachedDevice {
    /// Computes the outputs of `graph` from `inputs` on the device.
    ///
    /// `cache_keys[i]` names the input `i` when it is a constant, so that its
    /// device copy is reused by later calls. Operators that the device does not
    /// run fail; nothing is computed on the CPU.
    pub fn execute(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        if !graph.graph().states().is_empty() {
            return Err(error(
                ErrorCode::InvalidGraph,
                "a graph with a state runs in a session, see `execute_session`",
            ));
        }
        self.run(None, graph, inputs, cache_keys, outputs)
    }

    /// Runs `graph` in `session`. An input that the graph updates takes the
    /// value that the session kept for it, and `inputs` for that position is
    /// ignored; the first run of a session takes it from `inputs`. After a
    /// successful run, the session keeps the values of the updates, on the
    /// device. The state is not copied to the host.
    pub fn execute_session(
        &mut self,
        session: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        self.run(Some(session), graph, inputs, cache_keys, outputs)
    }

    /// Descriptor of the state that `session` keeps for input `index`, if any.
    /// A caller resolves the graph with it.
    pub fn state_descriptor(&self, session: u64, index: usize) -> Option<TensorDescriptor> {
        self.sessions
            .get(&session)?
            .get(&index)
            .map(|value| value.desc.clone())
    }

    /// Frees the state of `session`.
    pub fn release_session(&mut self, session: u64) {
        self.sessions.remove(&session);
    }

    fn run(
        &mut self,
        session: Option<u64>,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        let rows = tensor_engine_runtime::check_outputs(graph, outputs)?;
        match session {
            None => tensor_engine_runtime::check_inputs(graph, inputs, rows)?,
            Some(session) => self.check_session_inputs(session, graph, inputs, rows)?,
        }
        if rows == 0 {
            return Ok(());
        }
        let (values, fault) = self.run_nodes(session, graph, inputs, cache_keys, rows)?;
        self.run_tail(session, graph, &values, &fault, outputs)
    }

    /// Runs the nodes of `graph` on the device, and returns every value that is
    /// still live at the end (the outputs among them), with the fault flag of
    /// the run. Makes no host copy of a result, so that the run can be captured
    /// in a CUDA graph. Inputs are read as `run` reads them.
    pub(crate) fn run_nodes(
        &mut self,
        session: Option<u64>,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        rows: usize,
    ) -> Result<(Vec<Option<DevValue>>, CudaSlice<u32>), TensorError> {
        let ir = graph.graph();
        let analysis = analyze(graph);
        let fault = self.device.new_fault()?;
        let mut values: Vec<Option<DevValue>> = (0..ir.nodes().count()).map(|_| None).collect();
        // The values and the positions of a top-k come from one run, which serves both nodes.
        let mut top_k: HashMap<(usize, usize), (DevValue, DevValue)> = HashMap::new();

        for (id, node) in ir.nodes() {
            if !ir.is_required(id) || analysis.skip[id.index()] {
                continue;
            }
            let (rows_op, shared) = match ir.cardinality(id) {
                Cardinality::PerRow => (rows, false),
                Cardinality::Shared => (1, true),
            };
            let desc = graph
                .descriptor(id)
                .ok_or_else(|| internal(id, "has no type"))?;
            let value = match *node {
                Node::Input { index } => {
                    // A pinned input keeps its device copy, which the caller refreshes.
                    let pinned = cache_keys
                        .get(index)
                        .copied()
                        .flatten()
                        .and_then(|key| self.pinned.get(&key))
                        .cloned();
                    let kept = pinned.or_else(|| {
                        session
                            .and_then(|session| self.sessions.get(&session))
                            .and_then(|state| state.get(&index))
                            .cloned()
                    });
                    match kept {
                        Some(value) => value,
                        None => {
                            let batch = &inputs[index];
                            match cache_keys.get(index).copied().flatten() {
                                Some(key) if batch.is_constant => self.cached_value(&key, batch)?,
                                _ => self.device.upload_batch(batch)?,
                            }
                        }
                    }
                }
                Node::Scalar { dtype, value } => {
                    if dtype != DType::Float32 {
                        return Err(unsupported("a Scalar of this type"));
                    }
                    // Values are not written after they are made, so a scalar can be shared.
                    let key = (value.to_bits(), desc.shape.clone(), rows_op, shared);
                    match self.scalars.get(&key) {
                        Some(made) => made.clone(),
                        None => {
                            let made = self.device.fill_dev(value, desc, rows_op, shared)?;
                            self.scalars.insert(key, made.clone());
                            made
                        }
                    }
                }
                Node::MatMul { lhs, rhs } => {
                    let a = operand(&values, lhs)?;
                    // A vector on the left is a matrix with one row, which has
                    // the same elements in the same order.
                    let (a, out_desc) = if a.desc.rank() == 1 {
                        let k = a.desc.shape[0];
                        let mut lhs_desc = a.desc.clone();
                        lhs_desc.shape = vec![1, k];
                        let mut matrix = a.clone();
                        matrix.desc = lhs_desc;
                        let mut shape = vec![1];
                        shape.extend_from_slice(&desc.shape);
                        let mut out = desc.clone();
                        out.shape = shape;
                        (matrix, out)
                    } else {
                        (a.clone(), desc.clone())
                    };
                    let value = match selection(graph, rhs, &analysis) {
                        Some((matrices, indices)) => {
                            let m = operand(&values, matrices)?;
                            let s = operand(&values, indices)?;
                            self.device.matmul_nd_dev(
                                &a,
                                m,
                                Some(s),
                                &out_desc,
                                rows_op,
                                shared,
                                &fault,
                            )?
                        }
                        None => {
                            let b = operand(&values, rhs)?;
                            self.device
                                .matmul_nd_dev(&a, b, None, &out_desc, rows_op, shared, &fault)?
                        }
                    };
                    // The result of a vector has the shape of the graph, with the same bytes.
                    DevValue {
                        desc: desc.clone(),
                        ..value
                    }
                }
                Node::Unary { op, input } => {
                    let a = operand(&values, input)?;
                    let op = match op {
                        UnaryOp::Exp => Unary::Exp,
                        UnaryOp::Sqrt => Unary::Sqrt,
                        UnaryOp::Reciprocal => Unary::Reciprocal,
                        _ => return Err(unsupported("this unary operator")),
                    };
                    self.device.unary_dev(op, a, desc, rows_op, shared)?
                }
                Node::Binary { op, lhs, rhs } => {
                    let (a, b) = (operand(&values, lhs)?, operand(&values, rhs)?);
                    let op = match op {
                        BinaryOp::Add => Elementwise::Add,
                        BinaryOp::Mul => Elementwise::Mul,
                        _ => return Err(unsupported("this binary operator")),
                    };
                    self.device
                        .elementwise_dev(op, a, b, desc, rows_op, shared)?
                }
                Node::ReduceSum { input, axis } => {
                    let a = operand(&values, input)?;
                    self.device.reduce_sum_dev(a, axis, desc, rows_op, shared)?
                }
                Node::Softmax { input } => {
                    let a = operand(&values, input)?;
                    self.device.softmax_dev(a, desc, rows_op, shared)?
                }
                Node::RmsNorm {
                    input,
                    weight,
                    epsilon,
                } => {
                    let (a, w) = (operand(&values, input)?, operand(&values, weight)?);
                    self.device
                        .rms_norm_dev(a, w, epsilon, desc, rows_op, shared)?
                }
                Node::SiluMul { gate, up } => {
                    let (g, u) = (operand(&values, gate)?, operand(&values, up)?);
                    self.device.silu_mul_dev(g, u, desc, rows_op, shared)?
                }
                Node::Attention {
                    query,
                    mask,
                    ref blocks,
                } => {
                    let (q, m) = (operand(&values, query)?, operand(&values, mask)?);
                    let mut pairs = Vec::with_capacity(blocks.len());
                    for &(keys, vals) in blocks {
                        pairs.push((operand(&values, keys)?, operand(&values, vals)?));
                    }
                    self.device
                        .attention_dev(q, m, &pairs, desc, rows_op, shared)?
                }
                Node::Rope { input, cos, sin } => {
                    let (x, c, s) = (
                        operand(&values, input)?,
                        operand(&values, cos)?,
                        operand(&values, sin)?,
                    );
                    self.device.rope_dev(x, c, s, desc, rows_op, shared)?
                }
                Node::Concat { lhs, rhs, axis } => {
                    let (a, b) = (operand(&values, lhs)?, operand(&values, rhs)?);
                    self.device.concat_dev(a, b, axis, desc, rows_op, shared)?
                }
                Node::Slice {
                    input, axis, start, ..
                } => {
                    let a = operand(&values, input)?;
                    self.device
                        .slice_dev(a, axis, start, desc, rows_op, shared)?
                }
                Node::Reshape { input, .. } => {
                    // The same elements in the same order: the buffer is shared.
                    let a = operand(&values, input)?;
                    DevValue {
                        buf: a.buf.clone(),
                        desc: desc.clone(),
                        rows: a.rows,
                        shared: a.shared,
                    }
                }
                Node::Transpose {
                    input,
                    ref permutation,
                } => {
                    let a = operand(&values, input)?;
                    self.device
                        .transpose_dev(a, permutation, desc, rows_op, shared)?
                }
                Node::Gather {
                    input,
                    indices,
                    axis,
                } => {
                    let (a, idx) = (operand(&values, input)?, operand(&values, indices)?);
                    self.device
                        .gather_dev(a, idx, axis, desc, rows_op, shared, &fault)?
                }
                Node::Dequantize { input } => {
                    let a = operand(&values, input)?;
                    self.device.dequantize_dev(a, desc, rows_op, shared)?
                }
                Node::TopKValues { input, k } | Node::TopKIndices { input, k } => {
                    let key = (input.index(), k);
                    if !top_k.contains_key(&key) {
                        let a = operand(&values, input)?;
                        let pair = self.device.top_k_dev(a, desc, rows_op, shared)?;
                        top_k.insert(key, pair);
                    }
                    let (both_values, both_positions) = &top_k[&key];
                    match *node {
                        Node::TopKValues { .. } => both_values.clone(),
                        _ => both_positions.clone(),
                    }
                }
                Node::SoftmaxWeightedSum { ref blocks } => {
                    let mut scores = Vec::with_capacity(blocks.len());
                    let mut block_values = Vec::with_capacity(blocks.len());
                    for &(s, v) in blocks {
                        scores.push(operand(&values, s)?);
                        block_values.push(operand(&values, v)?);
                    }
                    self.device.softmax_weighted_sum_dev(
                        &scores,
                        &block_values,
                        desc,
                        rows_op,
                        shared,
                    )?
                }
                _ => return Err(unsupported("this operator")),
            };
            values[id.index()] = Some(value);
            for read in reads(graph, node, &analysis) {
                if analysis.last_use[read.index()] == id.index() {
                    if let Some(gone) = values[read.index()].take() {
                        self.device.recycle(gone);
                    }
                }
            }
        }

        Ok((values, fault))
    }

    /// The end of a run: checks the fault flag, updates the session, and copies
    /// the outputs to the host.
    fn run_tail(
        &mut self,
        session: Option<u64>,
        graph: &ResolvedGraph<'_>,
        values: &[Option<DevValue>],
        fault: &CudaSlice<u32>,
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        let ir = graph.graph();
        self.device.check_fault(fault, "the graph")?;
        if let Some(session) = session {
            // Only now, when the whole run has succeeded, does the state change.
            let mut kept = HashMap::new();
            for &(input, value) in ir.states() {
                let index = ir
                    .inputs()
                    .iter()
                    .position(|&id| id == input)
                    .ok_or_else(|| internal(input, "is not an input"))?;
                kept.insert(index, operand(values, value)?.clone());
            }
            self.sessions.insert(session, kept);
        }
        for (&id, output) in ir.outputs().iter().zip(outputs.iter_mut()) {
            let value = operand(values, id)?;
            self.device.download_to(value, output)?;
        }
        Ok(())
    }
}

impl CachedDevice {
    /// Checks the inputs of a run in a session. An input with state takes the
    /// state, which has the descriptor of the graph input.
    fn check_session_inputs(
        &self,
        session: u64,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
    ) -> Result<(), TensorError> {
        let ir = graph.graph();
        if inputs.len() != ir.inputs().len() {
            return Err(error(
                ErrorCode::InputMismatch,
                format!(
                    "graph has {} inputs, got {}",
                    ir.inputs().len(),
                    inputs.len()
                ),
            ));
        }
        let kept = self.sessions.get(&session);
        for (index, (&id, batch)) in ir.inputs().iter().zip(inputs).enumerate() {
            let declared = graph
                .descriptor(id)
                .ok_or_else(|| internal(id, "has no type"))?;
            match kept.and_then(|state| state.get(&index)) {
                Some(value) => {
                    if value.desc != *declared {
                        return Err(error(
                            ErrorCode::InputMismatch,
                            format!(
                                "state {index} is {:?}, resolved as {declared:?}",
                                value.desc
                            ),
                        ));
                    }
                    if value.rows != rows && !value.shared {
                        return Err(error(
                            ErrorCode::RowCountMismatch,
                            format!("state {index} has {} rows, output has {rows}", value.rows),
                        ));
                    }
                }
                None => {
                    if batch.descriptor != *declared {
                        return Err(error(
                            ErrorCode::InputMismatch,
                            format!(
                                "input {index} is {:?}, resolved as {declared:?}",
                                batch.descriptor
                            ),
                        ));
                    }
                    if ir.cardinality(id) == Cardinality::Shared && !batch.is_constant {
                        return Err(error(
                            ErrorCode::InputMismatch,
                            format!("input {index} is shared but not constant"),
                        ));
                    }
                    if batch.rows != rows {
                        return Err(error(
                            ErrorCode::RowCountMismatch,
                            format!("input {index} has {} rows, output has {rows}", batch.rows),
                        ));
                    }
                    batch.check(&format!("input {index}"))?;
                }
            }
        }
        Ok(())
    }
}

/// The value of `id`, computed before this node.
fn operand(values: &[Option<DevValue>], id: ValueId) -> Result<&DevValue, TensorError> {
    values[id.index()]
        .as_ref()
        .ok_or_else(|| internal(id, "was used before it was computed"))
}

/// The matrices and indices of a product's right operand that is selected in place.
fn selection(
    graph: &ResolvedGraph<'_>,
    rhs: ValueId,
    analysis: &Analysis,
) -> Option<(ValueId, ValueId)> {
    if !analysis.skip[rhs.index()] {
        return None;
    }
    match *graph.graph().node(rhs) {
        Node::Gather { input, indices, .. } => Some((input, indices)),
        _ => None,
    }
}

/// The values that the call for `node` reads.
fn reads(graph: &ResolvedGraph<'_>, node: &Node, analysis: &Analysis) -> Vec<ValueId> {
    match *node {
        Node::MatMul { lhs, rhs } => match selection(graph, rhs, analysis) {
            Some((matrices, indices)) => vec![lhs, matrices, indices],
            None => vec![lhs, rhs],
        },
        _ => node.operands().collect(),
    }
}

fn analyze(graph: &ResolvedGraph<'_>) -> Analysis {
    let ir: &Graph = graph.graph();
    let count = ir.nodes().count();
    let mut uses = vec![0usize; count];
    let mut product_uses = vec![0usize; count];
    for (id, node) in ir.nodes() {
        if !ir.is_required(id) {
            continue;
        }
        for operand in node.operands() {
            uses[operand.index()] += 1;
        }
        if let Node::MatMul { rhs, .. } = *node {
            product_uses[rhs.index()] += 1;
        }
    }
    let mut is_output = vec![false; count];
    // A state is read after the run, so it is kept like an output.
    for &id in ir
        .outputs()
        .iter()
        .chain(ir.states().iter().map(|(_, value)| value))
    {
        is_output[id.index()] = true;
    }

    let mut skip = vec![false; count];
    for (id, node) in ir.nodes() {
        if let Node::Gather { input, axis: 0, .. } = *node {
            let index = id.index();
            let matrices = graph.descriptor(input).is_some_and(|ty| ty.rank() == 3);
            if matrices
                && !is_output[index]
                && uses[index] > 0
                && uses[index] == product_uses[index]
            {
                skip[index] = true;
            }
        }
    }

    let mut last_use = vec![0usize; count];
    for (id, node) in ir.nodes() {
        if !ir.is_required(id) || skip[id.index()] {
            continue;
        }
        let analysis_so_far = Analysis {
            skip: skip.clone(),
            last_use: Vec::new(),
        };
        for read in reads(graph, node, &analysis_so_far) {
            last_use[read.index()] = last_use[read.index()].max(id.index());
        }
    }
    for (index, &output) in is_output.iter().enumerate() {
        if output {
            last_use[index] = usize::MAX;
        }
    }
    Analysis { skip, last_use }
}

fn internal(id: ValueId, problem: &str) -> TensorError {
    TensorError::new(
        ErrorCode::Internal,
        format!("value {} {problem}", id.index()),
    )
}

fn unsupported(what: &str) -> TensorError {
    error(
        ErrorCode::UnsupportedDType,
        format!("the device does not run {what}"),
    )
}
