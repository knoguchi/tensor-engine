#![doc = include_str!("../docs/memory-management.md")]

mod scratch;

use scratch::{Pool, Scratch};
use std::cell::RefCell;

use tensor_engine_core::{
    BufferView, ErrorCode, MatmulAccelerator, TensorBatch, TensorBatchOutput, TensorError,
};
use tensor_engine_cpu::{matmul, ops};
use tensor_engine_ir::{BinaryOp, Cardinality, Node, ResolvedGraph, UnaryOp, ValueId};

/// Computes the graph outputs for every row.
///
/// `inputs` follow the declaration order of the graph inputs, and `outputs`
/// the order given to `finish`. If this fails, the outputs must be
/// discarded.
pub fn execute(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    outputs: &mut [TensorBatchOutput<'_>],
) -> Result<(), TensorError> {
    execute_with(graph, inputs, &[], outputs, None)
}

/// Like `execute`, with the cache_keys of constant inputs and an optional
/// device for products.
///
/// `cache_keys` follow the inputs, and a missing or `None` entry means the
/// input has no cache_key. A product is given to `accelerator` only if its
/// right operand is a whole constant input with an cache_key. Otherwise, or
/// if the device does not handle it, the CPU computes it.
pub fn execute_with(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    cache_keys: &[Option<[u8; 16]>],
    outputs: &mut [TensorBatchOutput<'_>],
    accelerator: Option<&mut dyn MatmulAccelerator>,
) -> Result<(), TensorError> {
    let rows = check_outputs(graph, outputs)?;
    check_inputs(graph, inputs, rows)?;

    if rows == 0 {
        return Ok(());
    }

    let ir = graph.graph();
    let plan = Plan::new(graph, rows)?;
    let mut pool = Pool::default();
    let mut state = State {
        graph,
        inputs,
        cache_keys,
        accelerator: RefCell::new(accelerator),
        // Results of operators, by value position.
        results: Vec::new(),
        rows,
    };
    state.results.resize_with(ir.nodes().count(), || None);

    for (id, node) in ir.nodes() {
        if !ir.is_required(id) || plan.skip[id.index()] {
            continue;
        }
        match plan.direct_output[id.index()] {
            Some(position) => state.compute(id, &plan, rows, &mut outputs[position])?,
            None => {
                // A shared intermediate is computed once. Its operands are
                // shared too, so they are valid as one-row batches.
                let rows = match ir.cardinality(id) {
                    Cardinality::PerRow => rows,
                    Cardinality::Shared => 1,
                };
                let descriptor = graph
                    .descriptor(id)
                    .ok_or_else(|| internal(id, "has no type"))?;
                let result = Scratch::compute(&mut pool, plan.byte_len[id.index()], |data| {
                    state.compute(
                        id,
                        &plan,
                        rows,
                        &mut TensorBatchOutput {
                            descriptor: descriptor.clone(),
                            data,
                            rows,
                        },
                    )
                })?;
                state.results[id.index()] = Some(result);
            }
        }
        for operand in plan.reads(node) {
            if plan.last_use[operand.index()] == id.index()
                && let Some(result) = state.results[operand.index()].take()
            {
                pool.put(result);
            }
        }
    }

    for (position, (&id, output)) in ir.outputs().iter().zip(outputs).enumerate() {
        if plan.direct_output[id.index()] != Some(position) {
            // The value is also used elsewhere, or a part of another value.
            ops::copy_all(&state.operand(id, &plan, rows)?, output)?;
        }
    }
    Ok(())
}

/// How the operators of a graph map to calls of the backend.
struct Plan<'g> {
    graph: &'g ResolvedGraph<'g>,
    /// The value that holds the elements. A reshaped value and a slice that
    /// is contiguous in its operand have none themselves.
    storage: Vec<ValueId>,
    /// Checked size of a materialized value. Shared intermediates use one row.
    byte_len: Vec<usize>,
    /// Where a value starts in its storage, in bytes, if it is a part of it.
    start: Vec<Option<usize>>,
    /// Values that are never computed on their own.
    skip: Vec<bool>,
    /// The output that a value is computed into, if nothing else reads it.
    direct_output: Vec<Option<usize>>,
    /// Position of the last operator that reads a stored value.
    last_use: Vec<usize>,
}

impl<'g> Plan<'g> {
    fn new(graph: &'g ResolvedGraph<'g>, rows: usize) -> Result<Self, TensorError> {
        let ir = graph.graph();
        let mut plan = Plan {
            graph,
            storage: Vec::new(),
            byte_len: Vec::with_capacity(ir.nodes().count()),
            start: Vec::new(),
            skip: Vec::new(),
            direct_output: Vec::new(),
            last_use: Vec::new(),
        };
        for (id, node) in ir.nodes() {
            let one_row = rows == 1 || ir.cardinality(id) == Cardinality::Shared;
            // Check before planning dependent slice offsets or writing any output.
            // Reducing an empty axis can give a nonempty, oversized result.
            let bytes = if ir.is_required(id) && !matches!(node, Node::Input { .. }) {
                graph
                    .descriptor(id)
                    .ok_or_else(|| internal(id, "has no type"))?
                    .byte_size(if one_row { 1 } else { rows })?
            } else {
                0
            };
            plan.byte_len.push(bytes);
            let part = match *node {
                Node::Reshape { input, .. } => Some((input, plan.start[input.index()])),
                Node::Slice {
                    input, axis, start, ..
                } if one_row => plan
                    .start_of_slice(input, axis, start)
                    .map(|start| (input, Some(start))),
                _ => None,
            };
            plan.skip
                .push(part.is_some() || matches!(node, Node::Input { .. }));
            let (storage, start) = match part {
                Some((input, start)) => (plan.storage[input.index()], start),
                None => (id, None),
            };
            plan.storage.push(storage);
            plan.start.push(start);
        }

        // `matmul` can use selected matrices in place. Do that if it makes
        // the copy that `gather` would produce unnecessary.
        let mut selects = vec![false; plan.skip.len()];
        for (id, node) in ir.nodes() {
            if let Node::Gather { input, axis: 0, .. } = *node {
                selects[id.index()] = plan.rank(input) == 3;
            }
        }
        for (id, node) in ir.nodes().filter(|&(id, _)| ir.is_required(id)) {
            let selected = match *node {
                Node::MatMul { lhs, rhs } if lhs != rhs && plan.rank(lhs) >= 2 => Some(rhs),
                _ => None,
            };
            for operand in node.operands().filter(|&operand| Some(operand) != selected) {
                selects[operand.index()] = false;
            }
            if ir.outputs().contains(&id) {
                selects[id.index()] = false;
            }
        }
        for (skip, selects) in plan.skip.iter_mut().zip(selects) {
            *skip |= selects;
        }

        plan.last_use = vec![0; plan.skip.len()];
        for (id, node) in ir.nodes() {
            if ir.is_required(id) && !plan.skip[id.index()] {
                for operand in plan.reads(node) {
                    plan.last_use[operand.index()] = id.index();
                }
            }
        }
        plan.direct_output = vec![None; plan.skip.len()];
        for (position, &output) in ir.outputs().iter().enumerate() {
            let storage = plan.storage[output.index()].index();
            let is_free = storage == output.index() && plan.last_use[storage] == 0;
            let is_only = ir
                .outputs()
                .iter()
                .filter(|other| plan.storage[other.index()].index() == storage)
                .count()
                == 1;
            if is_free && is_only {
                plan.direct_output[storage] = Some(position);
            }
            // Never reached, so the value is kept until the end.
            plan.last_use[storage] = usize::MAX;
        }
        Ok(plan)
    }

    /// Where a slice of `input` starts in the storage of `input`, in bytes, if
    /// it is contiguous.
    fn start_of_slice(&self, input: ValueId, axis: usize, start: usize) -> Option<usize> {
        let ty = self.graph.descriptor(input)?;
        // An empty tensor can have dimensions whose product overflows.
        if ty.shape.contains(&0) || ty.shape[..axis].iter().any(|&dim| dim != 1) {
            return None;
        }
        let (elements, bytes) = ty.dtype.block();
        let offset = start * ty.shape[axis + 1..].iter().product::<usize>() / elements * bytes;
        Some(self.start[input.index()].unwrap_or(0) + offset)
    }

    fn rank(&self, id: ValueId) -> usize {
        self.graph.descriptor(id).map_or(0, |ty| ty.rank())
    }

    /// The matrices and indices of a right operand that is used in place.
    fn selection(&self, rhs: ValueId) -> Option<(ValueId, ValueId)> {
        match *self.graph.graph().node(rhs) {
            Node::Gather { input, indices, .. } if self.skip[rhs.index()] => Some((input, indices)),
            _ => None,
        }
    }

    /// The stored values that the call for `node` reads.
    fn reads(&self, node: &Node) -> Vec<ValueId> {
        let mut reads = Vec::with_capacity(3);
        for operand in node.operands() {
            match self.selection(operand) {
                Some((matrices, indices)) => reads.extend([matrices, indices]),
                None => reads.push(operand),
            }
        }
        for id in &mut reads {
            *id = self.storage[id.index()];
        }
        reads
    }
}

struct State<'a, 'd> {
    graph: &'a ResolvedGraph<'a>,
    inputs: &'a [TensorBatch<'a>],
    cache_keys: &'a [Option<[u8; 16]>],
    accelerator: RefCell<Option<&'d mut dyn MatmulAccelerator>>,
    results: Vec<Option<Scratch>>,
    rows: usize,
}

impl State<'_, '_> {
    /// The cache_key of `id` if it is a whole constant input, as stored in the
    /// graph's input order.
    fn constant_cache_key(&self, id: ValueId, plan: &Plan<'_>) -> Option<[u8; 16]> {
        if plan.start[id.index()].is_some() {
            return None;
        }
        let storage = plan.storage[id.index()];
        match *self.graph.graph().node(storage) {
            Node::Input { index } => {
                let input = self.inputs.get(index)?;
                let declared = self.graph.descriptor(id)?;
                if !input.is_constant || input.descriptor != *declared {
                    return None;
                }
                self.cache_keys.get(index).copied().flatten()
            }
            _ => None,
        }
    }

    /// Computes one operator for `rows` rows.
    fn compute(
        &self,
        id: ValueId,
        plan: &Plan<'_>,
        rows: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        debug_assert!(rows == 1 || rows == self.rows);
        let get = |id| self.operand(id, plan, rows);
        match *self.graph.graph().node(id) {
            Node::MatMul { lhs, rhs: rhs_id } => {
                if let Some((matrices, indices)) = plan.selection(rhs_id) {
                    let selection = get(indices)?;
                    return ops::matmul_nd(&get(lhs)?, &get(matrices)?, Some(&selection), output);
                }
                let (lhs, rhs) = (get(lhs)?, get(rhs_id)?);
                if lhs.descriptor.rank() <= 2 && rhs.descriptor.rank() == 2 {
                    if let Some(cache_key) = self.constant_cache_key(rhs_id, plan) {
                        let mut accelerator = self.accelerator.borrow_mut();
                        if let Some(device) = accelerator.as_deref_mut()
                            && device.matmul(&cache_key, &lhs, &rhs, output)?
                        {
                            return Ok(());
                        }
                    }
                    matmul(&lhs, &rhs, output)
                } else {
                    ops::matmul_nd(&lhs, &rhs, None, output)
                }
            }
            Node::Scalar { value, .. } => ops::fill(value, output),
            Node::Unary { op, input } => {
                let input = get(input)?;
                match op {
                    UnaryOp::Exp => ops::exp(&input, output),
                    UnaryOp::Sqrt => ops::sqrt(&input, output),
                    UnaryOp::Reciprocal => ops::reciprocal(&input, output),
                    _ => Err(internal(id, "has an unknown operator")),
                }
            }
            Node::Binary { op, lhs, rhs } => {
                let (lhs, rhs) = (get(lhs)?, get(rhs)?);
                match op {
                    BinaryOp::Add => ops::add(&lhs, &rhs, output),
                    BinaryOp::Mul => ops::mul(&lhs, &rhs, output),
                    _ => Err(internal(id, "has an unknown operator")),
                }
            }
            Node::ReduceSum { input, axis } => ops::reduce_sum(&get(input)?, axis, output),
            Node::Softmax { input } => ops::softmax(&get(input)?, output),
            Node::RmsNorm {
                input,
                weight,
                epsilon,
            } => ops::rms_norm(&get(input)?, &get(weight)?, epsilon, output),
            Node::SiluMul { gate, up } => ops::silu_mul(&get(gate)?, &get(up)?, output),
            Node::Rope { input, cos, sin } => {
                ops::rope(&get(input)?, &get(cos)?, &get(sin)?, output)
            }
            Node::Attention {
                query,
                mask,
                ref blocks,
            } => {
                let pairs = blocks
                    .iter()
                    .map(|&(keys, values)| Ok((get(keys)?, get(values)?)))
                    .collect::<Result<Vec<_>, TensorError>>()?;
                ops::attention(&get(query)?, &get(mask)?, &pairs, output)
            }
            Node::Concat { lhs, rhs, axis } => ops::concat(&get(lhs)?, &get(rhs)?, axis, output),
            Node::Slice {
                input, axis, start, ..
            } => ops::slice(&get(input)?, axis, start, output),
            Node::Transpose {
                input,
                ref permutation,
            } => ops::transpose(&get(input)?, permutation, output),
            Node::Gather {
                input,
                indices,
                axis,
            } => ops::gather(&get(input)?, &get(indices)?, axis, output),
            Node::Dequantize { input } => ops::dequantize(&get(input)?, output),
            Node::TopKValues { input, .. } => ops::top_k_values(&get(input)?, output),
            Node::TopKIndices { input, .. } => ops::top_k_indices(&get(input)?, output),
            Node::SoftmaxWeightedSum { ref blocks } => {
                let pairs = blocks
                    .iter()
                    .map(|&(scores, values)| Ok((get(scores)?, get(values)?)))
                    .collect::<Result<Vec<_>, TensorError>>()?;
                ops::softmax_weighted_sum(&pairs, output)
            }
            _ => Err(internal(id, "is not computed by the backend")),
        }
    }

    /// Returns a value that has already been bound or computed, as a batch
    /// of `rows` rows.
    fn operand(
        &self,
        id: ValueId,
        plan: &Plan<'_>,
        rows: usize,
    ) -> Result<TensorBatch<'_>, TensorError> {
        let ir = self.graph.graph();
        let storage = plan.storage[id.index()];
        let (data, is_constant): (BufferView<'_>, bool) = match *ir.node(storage) {
            Node::Input { index } => (self.inputs[index].data, self.inputs[index].is_constant),
            _ => match &self.results[storage.index()] {
                Some(result) => (
                    result.view(),
                    ir.cardinality(storage) == Cardinality::Shared,
                ),
                None => return Err(internal(id, "was used before it was computed")),
            },
        };
        let descriptor = self
            .graph
            .descriptor(id)
            .ok_or_else(|| internal(id, "has no type"))?
            .clone();
        let data = match plan.start[id.index()] {
            Some(start) => data.subview(start, descriptor.byte_size(1)?),
            None => data,
        };
        Ok(TensorBatch {
            descriptor,
            data,
            rows,
            is_constant,
        })
    }
}

/// Returns the row count.
pub fn check_outputs(
    graph: &ResolvedGraph<'_>,
    outputs: &[TensorBatchOutput<'_>],
) -> Result<usize, TensorError> {
    let expected = graph.output_descriptors();
    if outputs.len() != expected.len() {
        return Err(TensorError::new(
            ErrorCode::OutputMismatch,
            format!(
                "graph has {} outputs, got {}",
                expected.len(),
                outputs.len()
            ),
        ));
    }
    let rows = outputs[0].rows;
    for (index, (output, expected)) in outputs.iter().zip(expected).enumerate() {
        if output.descriptor != *expected {
            return Err(TensorError::new(
                ErrorCode::OutputMismatch,
                format!(
                    "output {index} is {:?}, expected {expected:?}",
                    output.descriptor
                ),
            ));
        }
        if output.rows != rows {
            return Err(TensorError::new(
                ErrorCode::RowCountMismatch,
                format!(
                    "output {index} has {} rows, output 0 has {rows}",
                    output.rows
                ),
            ));
        }
        output.check(&format!("output {index}"))?;
    }
    Ok(rows)
}

pub fn check_inputs(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    rows: usize,
) -> Result<(), TensorError> {
    let ir = graph.graph();
    let mismatch = |message| Err(TensorError::new(ErrorCode::InputMismatch, message));

    if inputs.len() != ir.inputs().len() {
        return mismatch(format!(
            "graph has {} inputs, got {}",
            ir.inputs().len(),
            inputs.len()
        ));
    }
    for (index, (&id, batch)) in ir.inputs().iter().zip(inputs).enumerate() {
        if graph.descriptor(id) != Some(&batch.descriptor) {
            return mismatch(format!(
                "input {index} is {:?}, resolved as {:?}",
                batch.descriptor,
                graph.descriptor(id)
            ));
        }
        if ir.cardinality(id) == Cardinality::Shared && !batch.is_constant {
            return mismatch(format!("input {index} is shared but not constant"));
        }
    }
    for (index, batch) in inputs.iter().enumerate() {
        if batch.rows != rows {
            return Err(TensorError::new(
                ErrorCode::RowCountMismatch,
                format!("input {index} has {} rows, output has {rows}", batch.rows),
            ));
        }
        batch.check(&format!("input {index}"))?;
    }
    Ok(())
}

fn internal(id: ValueId, problem: &str) -> TensorError {
    TensorError::new(
        ErrorCode::Internal,
        format!("value {} {problem}", id.index()),
    )
}

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
