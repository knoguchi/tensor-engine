#![doc = include_str!("../docs/memory-management.md")]

mod budgets;
pub use budgets::{DeviceBudgets, DeviceLease, DeviceUsage};
mod buffer;
mod cost;
pub mod dense;
mod device;
mod grouped_rows;
pub use grouped_rows::GroupedRows;
pub mod expression;
mod model_cache;
mod numerical;
pub use numerical::{NumericalPolicy, NumericalReport, Tolerance};
mod packed;
pub mod partition;
mod placement;
mod plan;
mod query;
mod read_cache;
pub mod resources;
pub use query::{
    ModelRequest, Query, QueryContext, QueryQueue, QueryReport, QueueStats, RetainedReservation,
};
pub use read_cache::{ReadCacheLease, ReadCacheUsage, ReadOutcome, SharedReadCache};
pub use resources::ResourceGraph;
mod row_batch;
pub use row_batch::RowBatch;
mod scan;
pub use scan::RankOneScan;
mod scratch;
pub mod streaming;
pub mod strided;
mod tiles;
mod weight_blocks;
#[cfg(unix)]
pub use weight_blocks::WeightFile;
pub use weight_blocks::{
    BlockGenerator, DeviceWeightBlocks, PartitionBudget, PartitionStats, ResidentWeights,
    SelectedWeights, TrafficCosts, TrafficPolicy, TrafficStats, WeightBlocks, WeightPartition,
    WeightPipelineStats,
};
mod worker;
pub use tiles::Tiles as MatmulTiles;
pub use worker::WorkerStats;

pub use buffer::{Allocation, BufferPlan};
pub use cost::{
    CostModel, ExecutionPolicy, Float64Op, FusionChoice, FusionCosts, JointCosts, JointSearch,
    JointStats, MatmulSharing, MatmulWorkload, Operation, Partition, PolicySample, execution_key,
};
pub use device::{
    Admission, BackendPlan, BackendStep, BatchDecision, BatchStats, Device, DeviceCache, DeviceOp,
    DeviceSession, Fallback, Fusion, FusionCandidate, HostStreamStats, ObservationDevice,
    OpProfile, Operand, PlanCache, PlanCacheStats, PreparedRegions, RegionStats, RepeatResult,
    RepeatedRegion, Replacement, ReservedInputLoader, ResidentChain, ResidentMemory,
    ResidentOutputs, ResidentPipeline, ResidentPoolStats, ResidentSlice, ResidentStorage,
    SharedDeviceBudget, SharedModelCache, SliceUpdate, StepBoundary, StorageIdentity, StreamStats,
    TileIo, execute_on, rows_per_batch,
};
pub use model_cache::{EvictionPolicy, ModelCache};
pub use packed::PackedInputs;
pub use placement::DeviceResources;
use plan::Plan;
pub use plan::StoragePlan;
use scratch::{Pool, Scratch};
use std::cell::RefCell;

use tensor_engine_core::{
    BufferView, ErrorCode, MatmulAccelerator, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cpu::{matmul, matmul_packed, ops};
use tensor_engine_ir::{
    BinaryOp, Cardinality, CumulativeOp, Extent, Node, ReduceOp, ResolvedGraph, UnaryOp, ValueId,
};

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
    run(graph, inputs, cache_keys, outputs, accelerator, None)
}

/// Like `execute_with`, and keeps copies of shared matrices in `packed` for the
/// next call. The results are the same to the last bit.
///
/// `packed` must have been made for the same graph. Every call with it must
/// pass shared inputs with the same contents.
pub fn execute_packed(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    cache_keys: &[Option<[u8; 16]>],
    outputs: &mut [TensorBatchOutput<'_>],
    accelerator: Option<&mut dyn MatmulAccelerator>,
    packed: &PackedInputs,
) -> Result<(), TensorError> {
    run(
        graph,
        inputs,
        cache_keys,
        outputs,
        accelerator,
        Some(packed),
    )
}

fn run(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    cache_keys: &[Option<[u8; 16]>],
    outputs: &mut [TensorBatchOutput<'_>],
    accelerator: Option<&mut dyn MatmulAccelerator>,
    packed: Option<&PackedInputs>,
) -> Result<(), TensorError> {
    let rows = check_outputs(graph, outputs)?;
    check_inputs::<()>(graph, inputs, &[], rows)?;

    if rows == 0 {
        return Ok(());
    }

    let ir = graph.graph();
    let plan = Plan::new(graph, rows, inputs, true)?;
    let mut pool = Pool::default();
    let mut state = State::new(graph, inputs, cache_keys, accelerator, packed, rows);
    for (id, node) in ir.nodes() {
        if !ir.is_required(id) || plan.skip[id.index()] {
            continue;
        }
        state.compute_host(id, &plan, &mut pool, outputs)?;
        for operand in plan.reads(id, node) {
            if plan.last_use[operand.index()] == id.index() {
                state.release(operand, &mut pool);
            }
        }
    }
    state.finish(&plan, outputs)
}

struct State<'a, 'd> {
    graph: &'a ResolvedGraph<'a>,
    inputs: &'a [TensorBatch<'a>],
    cache_keys: &'a [Option<[u8; 16]>],
    accelerator: RefCell<Option<&'d mut dyn MatmulAccelerator>>,
    packed: Option<&'a PackedInputs>,
    results: Vec<Option<Scratch>>,
    /// Inputs without data on the host. Copies of them are in `results`.
    is_on_device: Vec<bool>,
    rows: usize,
}

impl<'a, 'd> State<'a, 'd> {
    fn new(
        graph: &'a ResolvedGraph<'a>,
        inputs: &'a [TensorBatch<'a>],
        cache_keys: &'a [Option<[u8; 16]>],
        accelerator: Option<&'d mut dyn MatmulAccelerator>,
        packed: Option<&'a PackedInputs>,
        rows: usize,
    ) -> Self {
        Self {
            graph,
            inputs,
            cache_keys,
            accelerator: RefCell::new(accelerator),
            packed,
            results: (0..graph.graph().nodes().count()).map(|_| None).collect(),
            is_on_device: Vec::new(),
            rows,
        }
    }

    fn descriptor(&self, id: ValueId) -> Result<&TensorDescriptor, TensorError> {
        self.graph
            .descriptor(id)
            .ok_or_else(|| internal(id, "has no type"))
    }

    fn release(&mut self, id: ValueId, pool: &mut Pool) {
        if let Some(result) = self.results[id.index()].take() {
            pool.put(result);
        }
    }

    fn compute_host(
        &mut self,
        id: ValueId,
        plan: &Plan<'_>,
        pool: &mut Pool,
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        let rows = self.rows;
        match plan.direct_output[id.index()] {
            Some(position) => self.compute(id, plan, rows, &mut outputs[position])?,
            None => {
                // A shared intermediate is computed once. Its operands are
                // shared too, so they are valid as one-row batches.
                let rows = match self.graph.graph().cardinality(id) {
                    Cardinality::PerRow => rows,
                    Cardinality::Shared => 1,
                };
                let descriptor = self
                    .graph
                    .descriptor(id)
                    .ok_or_else(|| internal(id, "has no type"))?;
                let result = Scratch::compute(pool, plan.byte_len[id.index()], |data| {
                    self.compute(
                        id,
                        plan,
                        rows,
                        &mut TensorBatchOutput {
                            descriptor: descriptor.clone(),
                            data,
                            rows,
                        },
                    )
                })?;
                self.results[id.index()] = Some(result);
            }
        }
        Ok(())
    }

    fn finish(
        &self,
        plan: &Plan<'_>,
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        for (position, (&id, output)) in
            self.graph.graph().outputs().iter().zip(outputs).enumerate()
        {
            if plan.direct_output[id.index()] != Some(position)
                || self.results[id.index()].is_some()
            {
                // Views, reused values and downloaded results need a final copy.
                ops::copy_all(&self.operand(id, plan, self.rows)?, output)?;
            }
        }
        Ok(())
    }

    /// The position of `id` in the graph's inputs if it is a whole constant
    /// input.
    fn constant_input(&self, id: ValueId, plan: &Plan<'_>) -> Option<usize> {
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
                Some(index)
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
        match *self.graph.node(id) {
            Node::MatMul { lhs, rhs: rhs_id } => {
                if let Some(selection) = plan.selection(rhs_id) {
                    let (lhs, matrices) = (get(lhs)?, get(selection.matrices)?);
                    let mut indices = get(selection.indices)?;
                    let Some(descriptor) = selection.converted else {
                        return ops::matmul_nd(&lhs, &matrices, Some(&indices), output);
                    };
                    indices.descriptor = descriptor.clone();
                    return ops::matmul_converted(&lhs, &matrices, Some(&indices), output);
                }
                if let Some(matrix) = plan.converted(rhs_id) {
                    return ops::matmul_converted(&get(lhs)?, &get(matrix)?, None, output);
                }
                let (lhs, rhs) = (get(lhs)?, get(rhs_id)?);
                if lhs.descriptor.rank() <= 2 && rhs.descriptor.rank() == 2 {
                    let input = self.constant_input(rhs_id, plan);
                    if let Some(index) = input
                        && let Some(&Some(cache_key)) = self.cache_keys.get(index)
                    {
                        let mut accelerator = self.accelerator.borrow_mut();
                        if let Some(device) = accelerator.as_deref_mut()
                            && device.matmul(&cache_key, &lhs, &rhs, output)?
                        {
                            return Ok(());
                        }
                    }
                    // Per-row inputs can change between calls.
                    if let (Some(index), Some(packed)) = (input, self.packed)
                        && self.graph.graph().cardinality(rhs_id) == Cardinality::Shared
                        && let Some(matrix) = packed.get(index, &lhs, &rhs)
                    {
                        return matmul_packed(&lhs, &rhs, matrix, output);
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
                    UnaryOp::Abs => ops::abs(&input, output),
                    _ => Err(internal(id, "has an unknown operator")),
                }
            }
            Node::Binary { op, lhs, rhs } => {
                let (lhs, rhs) = (get(lhs)?, get(rhs)?);
                match op {
                    BinaryOp::Sub => ops::sub(&lhs, &rhs, output),
                    BinaryOp::Add => ops::add(&lhs, &rhs, output),
                    BinaryOp::Mul => ops::mul(&lhs, &rhs, output),
                    BinaryOp::Max => ops::max(&lhs, &rhs, output),
                    BinaryOp::Min => ops::min(&lhs, &rhs, output),
                    BinaryOp::Less => ops::less(&lhs, &rhs, output),
                    BinaryOp::Equal => ops::equal(&lhs, &rhs, output),
                    BinaryOp::Keep => ops::keep(&lhs, &rhs, output),
                    _ => Err(internal(id, "has an unknown operator")),
                }
            }
            Node::SumPartial { input } => tensor_engine_cpu::sum_partial(&get(input)?, output),
            Node::ReduceSum { input, axis } => ops::reduce_sum(&get(input)?, axis, output),
            Node::Reduce { op, input, axis } => {
                let input = get(input)?;
                match op {
                    ReduceOp::Max => ops::reduce_max(&input, axis, output),
                    ReduceOp::Min => ops::reduce_min(&input, axis, output),
                    ReduceOp::Prod => ops::reduce_prod(&input, axis, output),
                    _ => Err(internal(id, "has an unknown operator")),
                }
            }
            Node::Cumulative { op, input } => {
                let input = get(input)?;
                match op {
                    CumulativeOp::Sum => ops::cumulative_sum(&input, output),
                    CumulativeOp::Max => ops::cumulative_max(&input, output),
                    CumulativeOp::Min => ops::cumulative_min(&input, output),
                    _ => Err(internal(id, "has an unknown operator")),
                }
            }
            Node::Softmax { input } => ops::softmax(&get(input)?, output),
            Node::Concat { lhs, rhs, axis } => ops::concat(&get(lhs)?, &get(rhs)?, axis, output),
            Node::Slice {
                input,
                axis,
                start: Extent::Fixed(start),
                ..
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
            Node::Convert { input, .. } => ops::convert(&get(input)?, output),
            Node::TopKValues { input, .. } => ops::top_k_values(&get(input)?, output),
            Node::TopKIndices { input, .. } => ops::top_k_indices(&get(input)?, output),
            Node::Scatter {
                input,
                indices,
                updates,
                axis,
                add,
            } => ops::scatter(
                &get(input)?,
                &get(indices)?,
                &get(updates)?,
                axis,
                add,
                output,
            ),
            Node::Conv2d {
                input,
                filter,
                params,
            } => ops::conv2d(&get(input)?, &get(filter)?, params, output),
            Node::Contains { set, input } => ops::contains(&get(set)?, &get(input)?, output),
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
            Node::Input { index } => match &self.results[storage.index()] {
                Some(copy) => (copy.view(), self.inputs[index].is_constant),
                None => (self.inputs[index].data, self.inputs[index].is_constant),
            },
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
fn check_outputs(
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

/// Inputs that are on a device have no data to check.
fn check_inputs<B>(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    on_device: &[Option<B>],
    rows: usize,
) -> Result<(), TensorError> {
    check_input_metadata(graph, inputs, rows)?;
    for (index, batch) in inputs.iter().enumerate() {
        if !on_device.get(index).is_some_and(Option::is_some) {
            batch.check(&format!("input {index}"))?;
        }
    }
    Ok(())
}

fn check_input_metadata(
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
