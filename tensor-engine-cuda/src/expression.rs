//! Fusion of elementwise operations.
//!
//! A chain of `add`, `mul`, `exp` and the like needs one kernel launch for
//! each operation, which takes longer than the work itself when the tensors
//! are small. [Expressions] evaluates the whole chain for each output element
//! in one launch instead. It looks through `reshape`, `slice` and `transpose`,
//! which only change where an element is, and computes the parts of nested
//! `concat` directly into the result. It works on any graph.
mod epilogue;
mod selected_column;
mod u8_product;
use super::graph::GraphBuffer;
use super::strided::{Adders, blocks};
use super::{Device, driver_error, error};
use cudarc::driver::{
    CudaFunction, CudaModule, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg,
};
use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;
use tensor_engine_core::{ErrorCode, TensorDescriptor, TensorError};
use tensor_engine_ir::{ResolvedGraph, ValueId};
pub use tensor_engine_runtime::expression::{Cones, EpilogueMode};
use tensor_engine_runtime::expression::{
    Expression, Kernel, LEAVES, RmsNorm, stencil, transpose_product,
};
use tensor_engine_runtime::strided::ViewMap;
#[cfg(not(te_rocm))]
use tensor_engine_runtime::strided::ViewReduction;
use tensor_engine_runtime::{DeviceOp, Fusion, Operand, Replacement};

pub(super) struct Functions {
    selected_column: CudaFunction,
    pack: CudaFunction,
    gemv_u8: CudaFunction,
    gemm_u8: CudaFunction,
    gemv_bias: CudaFunction,
    gemm_bias: CudaFunction,
    rms_norm: CudaFunction,
    register_map: CudaFunction,
    register_sum: CudaFunction,
    register_long: CudaFunction,
    map: CudaFunction,
    stencil: CudaFunction,
    chain: CudaFunction,
    warp_sum: CudaFunction,
    sum: CudaFunction,
    long_sum: CudaFunction,
    join_sums: CudaFunction,
    post_sum: CudaFunction,
    post_warp_sum: CudaFunction,
    post_long_sum: CudaFunction,
    post_join_sums: CudaFunction,
}

impl Functions {
    pub fn load(module: &Arc<CudaModule>) -> Result<Self, TensorError> {
        let function = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| driver_error("find a kernel", &e))
        };
        Ok(Self {
            selected_column: function("selected_column_f32")?,
            pack: function("pack_rows_f32")?,
            gemv_u8: function("gemv_u8_f32")?,
            gemm_u8: function("gemm_u8_f32")?,
            gemv_bias: function("gemv_bias")?,
            gemm_bias: function("gemm_bias")?,
            stencil: function("expression_stencil")?,
            rms_norm: function("expression_rms_norm")?,
            register_map: function("expression_register_map")?,
            register_sum: function("expression_register_sum")?,
            register_long: function("expression_register_long_sum")?,
            map: function("expression_map")?,
            chain: function("expression_chain")?,
            warp_sum: function("expression_warp_sum")?,
            sum: function("expression_sum")?,
            long_sum: function("expression_long_sum")?,
            join_sums: function("expression_join_sums")?,
            post_sum: function("expression_post_sum")?,
            post_warp_sum: function("expression_post_warp_sum")?,
            post_long_sum: function("expression_post_long_sum")?,
            post_join_sums: function("expression_post_join_sums")?,
        })
    }
}

// A register program is valid for one logical row of 32-bit leaves.
// Match complete instruction and operand sequences. Shape and scalar
// parameters are still supplied by each invocation.
fn register_program(e: &Expression, sums: bool) -> Option<u32> {
    if e.row_step != 0 || e.leaf[..e.leaves as usize].iter().any(|l| l.kind != 0) {
        return None;
    }
    #[derive(Clone, Copy)]
    enum Op {
        Input(u8),
        Scalar,
        Mul(u8, u8),
        Add(u8, u8),
        Max(u8, u8),
        Lt(u8, u8),
        Exp(u8),
        Sqrt(u8),
        Inv(u8),
        Abs(u8),
    }
    use Op::*;
    let mut ops = [Scalar; 24];
    let pattern = ops.get_mut(..e.steps as usize)?;
    for (op, s) in pattern.iter_mut().zip(&e.step) {
        *op = match s.op {
            0 => Add(s.a, s.b),
            1 => Mul(s.a, s.b),
            2 => Exp(s.a),
            3 => Sqrt(s.a),
            4 => Inv(s.a),
            5 if u32::from(s.a) < e.leaves => Input(s.a),
            6 => Scalar,
            7 => Max(s.a, s.b),
            9 => Lt(s.a, s.b),
            12 => Abs(s.a),
            _ => return None,
        };
    }
    // In a post-sum program only register split-1 survives the reduction.
    // Match both sides and the exact split before selecting a short sum.
    if sums && e.step[0].unused != 0 {
        #[rustfmt::skip]
        return match (e.step[0].unused, &*pattern) {
            (3, [Input(0), Input(1), Mul(0, 1), Scalar, Scalar, Mul(2, 4),
                 Exp(5), Add(3, 6), Inv(7), Mul(2, 8)]) => Some(4),
            (3, [Input(2), Input(3), Mul(0, 1), Input(0), Input(1), Add(3, 4),
                 Scalar, Scalar, Mul(2, 7), Exp(8), Add(6, 9), Inv(10),
                 Mul(2, 11), Add(5, 12)]) => Some(5),
            (9, [Input(0), Scalar, Input(1), Scalar, Mul(2, 3), Exp(4),
                 Add(1, 5), Inv(6), Mul(0, 7), Scalar, Mul(8, 9)]) => Some(7),
            _ => None,
        };
    }
    // Inputs index leaves. All other operands are earlier instruction
    // positions. Match exactly, including shared constants (same register).
    #[rustfmt::skip]
    let which = match (sums, &*pattern) {
        (false, [Input(0)]) => 0,
        (false, [Input(0), Input(1), Mul(0, 1)]) => 1,
        (false, [Input(0), Input(1), Add(0, 1)]) => 2,
        (false, [Input(0), Input(1), Input(2), Mul(1, 2), Add(0, 3)]) => 3,
        (false, [
            Input(0), Input(1), Scalar, Mul(1, 2), Scalar, Add(3, 4), Sqrt(5), Inv(6),
            Mul(0, 7), Input(2), Scalar, Add(9, 10), Mul(8, 11),
        ]) => 4,
        (false, [
            Input(0), Scalar, Input(1), Scalar, Mul(2, 3), Abs(4), Scalar, Max(5, 6),
            Sqrt(7), Scalar, Lt(9, 4), Lt(4, 9), Scalar, Mul(11, 12), Add(10, 13),
            Mul(8, 14), Mul(15, 12), Exp(16), Add(1, 17), Inv(18), Mul(0, 19),
        ]) => 5,
        (false, [
            Input(0), Input(1), Add(0, 1), Input(2), Scalar, Scalar, Mul(3, 5), Exp(6),
            Add(4, 7), Inv(8), Mul(3, 9), Add(2, 10),
        ]) => 6,
        (false, [Input(0), Scalar, Mul(0, 1)]) => 7,
        (false, [Input(0), Scalar, Add(0, 1)]) => 8,
        (false, [Input(0), Scalar, Scalar, Mul(0, 2), Exp(3), Add(1, 4), Inv(5), Mul(0, 6)]) => 9,
        (false, [
            Input(0), Scalar, Input(1), Scalar, Mul(2, 3), Exp(4), Add(1, 5), Inv(6),
            Mul(0, 7),
        ]) => 10,
        // Compose the gated map (10) with two scaled additions. All
        // coefficients and broadcast strides remain launch parameters.
        (false, [
            Input(0), Input(1), Input(2), Scalar, Input(3), Scalar, Mul(4, 5),
            Exp(6), Add(3, 7), Inv(8), Mul(2, 9), Add(1, 10),
            Input(4), Mul(11, 12), Add(0, 13),
        ]) => 11,
        (true, [Input(0), Mul(0, 0)]) => 1,
        (true, [Input(0), Input(1), Mul(0, 1)]) => 2,
        (true, [
            Input(0), Scalar, Input(1), Scalar, Mul(2, 3), Exp(4), Add(1, 5), Inv(6),
            Mul(0, 7),
        ]) => 3,
        (true, [
            Input(0), Input(1), Scalar, Mul(1, 2), Scalar, Add(3, 4), Sqrt(5), Inv(6),
            Mul(0, 7), Input(2), Scalar, Add(9, 10), Mul(8, 11), Input(3), Input(4),
            Mul(14, 2), Add(15, 4), Sqrt(16), Inv(17), Mul(13, 18), Input(5), Add(20, 10),
            Mul(19, 21), Mul(12, 22),
        ]) => 6,
        _ => return None,
    };
    Some(which)
}

#[repr(transparent)]
struct Params(Expression);
// SAFETY: transparent wrapper over the repr(C) kernel parameters containing only numbers.
unsafe impl DeviceRepr for Params {}

#[repr(transparent)]
struct Indices([u64; LEAVES]);
// SAFETY: matches the array of 64-bit device addresses in StencilIndices.
unsafe impl DeviceRepr for Indices {}

enum Program {
    View(ViewMap),
    #[cfg(not(te_rocm))]
    ViewReduction(ViewReduction),
    Column(selected_column::Column),
    RmsNorm(RmsNorm),
    Standard(Kernel, Vec<stencil::Lookup>),
    Product {
        logical: [TensorDescriptor; 2],
        output: TensorDescriptor,
        transpose: [bool; 2],
    },
}

/// Evaluates chains of elementwise operations in one launch. Make one for each
/// execution.
pub struct Expressions<'a> {
    cones: std::borrow::Cow<'a, Cones>,
    candidates: OnceCell<Vec<bool>>,
    rms_norm: bool,
    stencil: bool,
    programs: RefCell<HashMap<ValueId, Program>>,
    mode: EpilogueMode,
}

impl<'a> Expressions<'a> {
    /// `cones` must be from the graph that is executed.
    pub fn new(cones: &'a Cones) -> Self {
        Self::from_cones(std::borrow::Cow::Borrowed(cones))
    }

    pub(super) fn resident(graph: &ResolvedGraph<'_>) -> Expressions<'static> {
        Expressions::from_cones(std::borrow::Cow::Owned(Cones::new(graph.graph())))
    }

    fn from_cones(cones: std::borrow::Cow<'a, Cones>) -> Self {
        Self {
            cones,
            candidates: OnceCell::new(),
            rms_norm: true,
            stencil: true,
            programs: RefCell::default(),
            mode: EpilogueMode::Auto,
        }
    }
    /// Override automatic selection for dense projections and UInt8 input fusion.
    pub fn with_epilogues(mut self, mode: EpilogueMode) -> Self {
        self.mode = mode;
        self
    }

    /// Disable folding neighbor reads while retaining elementwise fusion.
    pub fn with_stencil(mut self, enabled: bool) -> Self {
        self.stencil = enabled;
        self
    }

    /// Control wide RMS normalization independently of expression fusion.
    pub fn with_rms_norm(mut self, enabled: bool) -> Self {
        self.rms_norm = enabled;
        self
    }

    fn select_rows(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        mode: EpilogueMode,
    ) -> Option<Replacement> {
        if rows == 1
            && mode != EpilogueMode::Separate
            && let Some((spec, layout)) = selected_column::Column::select(graph, id)
        {
            self.programs
                .borrow_mut()
                .insert(id, Program::Column(layout));
            return Some(spec);
        }
        let (replacement, kernel) = if self.rms_norm
            && let Some((spec, norm)) = RmsNorm::select(graph, id)
            && norm.width > 256
            && rows > 0
            && graph.descriptor(id)?.byte_size(rows).ok()? <= u32::MAX as usize
        {
            (spec, Program::RmsNorm(norm))
        } else if mode != EpilogueMode::Separate
            && let Some((spec, logical, transpose)) = transpose_product(graph, id, rows)
        {
            (
                spec,
                Program::Product {
                    logical,
                    transpose,
                    output: graph.descriptor(id)?.clone(),
                },
            )
        } else if let Some((mut spec, mut kernel)) = self.cones.select(graph, id, rows, mode) {
            let lookups = if self.stencil {
                let candidates = self.candidates.get_or_init(|| stencil::candidates(graph));
                stencil::fold(graph, candidates, &mut spec, &mut kernel)
            } else {
                Vec::new()
            };
            (spec, Program::Standard(kernel, lookups))
        } else {
            #[cfg(not(te_rocm))]
            if let Some((spec, plan)) = ViewReduction::select(graph, id, rows) {
                self.programs
                    .borrow_mut()
                    .insert(id, Program::ViewReduction(plan));
                return Some(spec);
            }
            // Larger expression cones already fold views. A single consumer
            // with only views below it can instead use the strided map.
            let (spec, plan) = ViewMap::select(graph, id, rows)?;
            (spec, Program::View(plan))
        };
        self.programs.borrow_mut().insert(id, kernel);
        Some(replacement)
    }
}

impl Fusion<Device> for Expressions<'_> {
    fn select(&self, graph: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
        self.select_rows(graph, id, 1, self.mode)
    }

    fn select_batch(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
    ) -> Option<Replacement> {
        self.select_rows(graph, id, rows, self.mode)
    }

    fn select_region(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        fused: bool,
    ) -> Option<Replacement> {
        // The projection belongs to this root, regardless of output order.
        let mode = if fused {
            EpilogueMode::Fused
        } else if self.cones.has_projection(id) {
            EpilogueMode::Separate
        } else {
            return None;
        };
        self.select_rows(graph, id, rows, mode)
    }

    fn select_priced(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        fused: bool,
    ) -> Option<Replacement> {
        // For a projection the separate baseline still combines bias and
        // activation. For an expression-only graph it runs each operation.
        let mode = if fused {
            EpilogueMode::Fused
        } else if self.cones.has_projection(*graph.graph().outputs().first()?) {
            EpilogueMode::Separate
        } else {
            return None;
        };
        self.select_rows(graph, id, rows, mode)
    }

    fn compute(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let result = self.enqueue(device, op, inputs)?;
        tensor_engine_runtime::Device::finish(device)?;
        Ok(result)
    }

    fn enqueue(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        self.submit_expression(device, op, inputs, None)
    }

    #[cfg(not(te_rocm))]
    fn stage_region(
        &self,
        device: &mut Device,
        graph: u64,
        op: &DeviceOp<'_>,
        inputs: &[Arc<GraphBuffer>],
    ) -> Result<Option<Arc<GraphBuffer>>, TensorError> {
        if device.regions.is_none()
            || inputs.iter().any(|b| !b.is_on(device))
            || !matches!(
                self.programs.borrow().get(&op.id),
                Some(Program::Standard(Kernel::Expression(_), _))
            )
        {
            return Ok(None);
        }
        let refs: Vec<_> = inputs.iter().map(AsRef::as_ref).collect();
        let out = self.submit_expression(device, op, &refs, Some(graph))?;
        Ok(Some(
            device.regions.as_mut().unwrap().pin(graph, op, inputs, out),
        ))
    }
}

impl Expressions<'_> {
    fn submit_expression(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
        _region: Option<u64>,
    ) -> Result<GraphBuffer, TensorError> {
        let programs = self.programs.borrow();
        let (program, lookups) = match programs
            .get(&op.id)
            .ok_or_else(|| error(ErrorCode::Internal, "the expression was not selected"))?
        {
            #[cfg(not(te_rocm))]
            Program::ViewReduction(plan) => {
                let call = plan
                    .call(op)
                    .ok_or_else(|| error(ErrorCode::InvalidGraph, "invalid strided reduction"))?;
                return device.strided_reduction(call, op, inputs);
            }
            Program::View(plan) => {
                if inputs.iter().any(|b| !b.is_on(device)) {
                    return Err(error(
                        ErrorCode::InvalidBuffer,
                        "view belongs to another stream",
                    ));
                }
                let call = plan.call(op).ok_or_else(|| {
                    error(ErrorCode::InvalidGraph, "invalid strided view operands")
                })?;
                return device.strided_call(call, op, inputs, [false; 2]);
            }
            Program::Column(layout) => return layout.run(device, op, inputs),
            Program::RmsNorm(norm) => return launch_rms_norm(norm, device, op, inputs),
            Program::Product {
                logical,
                transpose,
                output,
            } => {
                if op.output != output
                    || !matches!(op.node, tensor_engine_ir::Node::MatMul { .. })
                    || op.rows == 0
                    || output.byte_size(op.rows)? > u32::MAX as usize
                    || op.operands.len() != 2
                    || op.operands.iter().any(|v| v.offset != 0 || v.is_converted)
                    || inputs.len() != 2
                    || inputs.iter().any(|b| !b.is_on(device))
                {
                    return Err(error(
                        ErrorCode::InvalidBuffer,
                        "invalid transposed product operands",
                    ));
                }
                // Batch strides depend on the matrix area, which is unchanged.
                // Select the usual product using its logical matrix dimensions.
                let operands = [0, 1].map(|i| Operand {
                    descriptor: &logical[i],
                    offset: op.operands[i].offset,
                    is_constant: op.operands[i].is_constant,
                    is_converted: false,
                });
                return device.strided_product(
                    &DeviceOp {
                        operands: &operands,
                        ..*op
                    },
                    inputs,
                    *transpose,
                );
            }
            Program::Standard(kernel, lookups) => (kernel, lookups),
        };
        let program = match program {
            Kernel::UInt8MatMul => return u8_product::launch(device, op, inputs),
            Kernel::Projection(activation) => {
                return epilogue::launch(*activation, device, op, inputs);
            }
            Kernel::Expression(program) => program,
        };
        if !lookups.is_empty() {
            Device::validate_strided_inputs(op, inputs)?;
            if inputs.iter().any(|v| !v.is_on(device))
                || op
                    .operands
                    .iter()
                    .any(|v| v.is_converted || !v.offset.is_multiple_of(4))
            {
                return Err(error(ErrorCode::InvalidBuffer, "invalid stencil operands"));
            }
        }
        #[cfg(not(te_rocm))]
        let out = if let Some(graph) = _region {
            device.region_output(graph, op)?
        } else {
            device.graph_output(op)?
        };
        #[cfg(te_rocm)]
        let out = device.graph_output(op)?;
        let stream = &device.stream;
        let address = |buffer: &GraphBuffer| buffer.values().device_ptr(stream).0;
        for part in &program.parts {
            #[cfg(not(te_rocm))]
            if _region.is_some()
                && op.rows == 1
                && !program.sums
                && lookups.is_empty()
                && device.regions.as_mut().unwrap().reuse_map(
                    [
                        &device.expression.map,
                        &device.expression.chain,
                        &device.expression.register_map,
                    ],
                    &part.expression,
                    address(&out),
                    |i| address(inputs[part.inputs[i]]),
                )
            {
                continue;
            }
            let mut expression = part.expression;
            expression.out = address(&out);
            if op.rows > 1 {
                // Parts of a concat span only part of each output row.
                // The stride is the entire storage owner, not the part.
                expression.row_step = (op.output.byte_size(1)? / 4) as u32;
                expression.count *= op.rows as u32;
            }
            for (leaf, &index) in expression.leaf[..expression.leaves as usize]
                .iter_mut()
                .zip(&part.inputs)
            {
                leaf.data = address(inputs[index]);
                let operand = &op.operands[index];
                if !lookups.is_empty() {
                    leaf.data += operand.offset as u64;
                }
                if op.rows > 1 && !operand.is_constant {
                    let bytes = operand.descriptor.byte_size(1)?;
                    leaf.row_step = (if leaf.kind != 0 { bytes } else { bytes / 4 }) as u32;
                }
            }
            // A map never reduces. Use the otherwise idle reduction stride
            // for the independent UInt32 map stride, keeping the launch ABI.
            for lookup in lookups {
                let map = &op.operands[lookup.indices];
                expression.leaf[lookup.leaf].reduce_step = if op.rows > 1 && !map.is_constant {
                    expression.dims[0]
                } else {
                    0
                };
            }
            let kernels = &device.expression;
            let post = program.sums && expression.step[0].unused != 0;
            let join = if post {
                &kernels.post_join_sums
            } else {
                &kernels.join_sums
            };
            let mut parts = None;
            let (function, count) = if !program.sums {
                let function = if !lookups.is_empty() {
                    &kernels.stencil
                } else if expression.is_chain() {
                    &kernels.chain
                } else {
                    &kernels.map
                };
                (function, expression.count.div_ceil(256))
            } else {
                match Adders::select(expression.count, expression.reduce_len) {
                    Adders::Thread => (
                        if post {
                            &kernels.post_sum
                        } else {
                            &kernels.sum
                        },
                        expression.count.div_ceil(256),
                    ),
                    Adders::Warp => (
                        if post {
                            &kernels.post_warp_sum
                        } else {
                            &kernels.warp_sum
                        },
                        expression.count.div_ceil(8),
                    ),
                    Adders::Blocks(n) => {
                        parts = Some(n);
                        (
                            if post {
                                &kernels.post_long_sum
                            } else {
                                &kernels.long_sum
                            },
                            expression.count * n,
                        )
                    }
                }
            };
            let mut register = None;
            if lookups.is_empty()
                && let Some(op) = register_program(&expression, program.sums)
            {
                if !program.sums {
                    register = Some((&kernels.register_map, op));
                } else if parts.is_some() && matches!(op, 1 | 2 | 6) {
                    register = Some((&kernels.register_long, op));
                } else if matches!(
                    Adders::select(expression.count, expression.reduce_len),
                    Adders::Thread
                ) && matches!(op, 2..=5 | 7)
                {
                    register = Some((&kernels.register_sum, op));
                }
            }
            let function = register.map_or(function, |(f, _)| f);
            #[cfg(not(te_rocm))]
            let function = if device.specialization.enabled && parts.is_none() {
                let stencil = lookups.iter().fold(0u8, |mask, l| mask | (1 << l.leaf));
                let warp = program.sums
                    && matches!(
                        Adders::select(expression.count, expression.reduce_len),
                        Adders::Warp
                    );
                if let Some(compiled) =
                    device
                        .specialization
                        .select(stream, &expression, program.sums, warp, stencil)
                {
                    register = None;
                    compiled
                } else {
                    function
                }
            } else {
                function
            };
            // Count both stages of split reductions, including queued nodes.
            if post {
                device.reduction_dispatches += 1 + u64::from(parts.is_some_and(|n| n > 1));
            }
            #[cfg(not(te_rocm))]
            if _region.is_some() {
                let stencil = (!lookups.is_empty()).then(|| {
                    let mut indices = [0; LEAVES];
                    for lookup in lookups {
                        indices[lookup.leaf] = address(inputs[lookup.indices])
                            + op.operands[lookup.indices].offset as u64;
                    }
                    device.check_status = true;
                    (indices, device.status.device_ptr(stream).0)
                });
                let partial = parts.map(|n| (device.partial_sums.device_ptr(stream).0, n));
                let queue = device.regions.as_mut().unwrap();
                queue.expression(
                    function,
                    count,
                    expression,
                    register.map(|(_, code)| code),
                    stencil,
                    partial,
                );
                if let Some((_, n)) = partial
                    && n > 1
                {
                    queue.expression(join, expression.count, expression, None, None, partial);
                }
                continue;
            }
            let expression = Params(expression);
            let failed = |e| driver_error("launch an expression", &e);
            let mut launch = stream.launch_builder(function);
            launch.arg(&expression);
            if let Some((_, op)) = &register {
                launch.arg(op);
            }
            let mut indices = Indices([0; LEAVES]);
            if !lookups.is_empty() {
                // Use the same deferred error as a standalone gather. No host
                // read or stream barrier is needed between dependent kernels.
                for lookup in lookups {
                    indices.0[lookup.leaf] =
                        address(inputs[lookup.indices]) + op.operands[lookup.indices].offset as u64;
                }
                device.check_status = true;
                launch.arg(&indices).arg(&mut device.status);
            }
            if let Some(parts) = &parts {
                launch.arg(&mut device.partial_sums).arg(parts);
            }
            // SAFETY: every leaf stays inside of a value of the graph, whose
            // buffer the runtime provides, and the parts cover the output.
            // The stream frees memory in order, after this launch.
            unsafe { launch.launch(blocks(count)) }.map_err(failed)?;
            if let Some(parts) = parts.filter(|&parts| parts > 1) {
                let mut launch = stream.launch_builder(join);
                launch
                    .arg(&expression)
                    .arg(&device.partial_sums)
                    .arg(&parts);
                // SAFETY: the launch above wrote the parts, on the same stream.
                unsafe { launch.launch(blocks(expression.0.count)) }.map_err(failed)?;
            }
        }
        Ok(out)
    }
}

/// Fuse leading-axis concatenations of up to 256 equal-width Float32
/// rows. Use with DeviceSession::set_fusion on an auto-batched graph.
pub struct PackRows;

#[repr(transparent)]
struct Pointers([u64; 256]);
// SAFETY: same layout as RowPointers on 64-bit CUDA.
unsafe impl DeviceRepr for Pointers {}

impl Fusion<Device> for PackRows {
    fn select(&self, g: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
        use tensor_engine_core::{DType, Encoding};
        use tensor_engine_ir::Node;
        let t = g.descriptor(id)?;
        let &[rows, width] = t.shape.as_slice() else {
            return None;
        };
        if !(2..=256).contains(&rows)
            || width == 0
            || width > u32::MAX as usize
            || t.dtype != DType::Float32
            || t.encoding != Encoding::Plain
            || !matches!(g.node(id), Node::Concat { axis: 0, .. })
        {
            return None;
        }
        let mut pending = vec![id];
        let mut inputs = Vec::with_capacity(rows);
        while let Some(v) = pending.pop() {
            match *g.node(v) {
                Node::Concat { lhs, rhs, axis: 0 } => {
                    pending.push(rhs);
                    pending.push(lhs);
                }
                Node::Reshape { input, .. } => {
                    if g.descriptor(v)?.shape != [1, width] {
                        return None;
                    }
                    inputs.push(input)
                }
                _ if g.descriptor(v)?.shape == [1, width] => inputs.push(v),
                _ => return None,
            }
            if pending.len() + inputs.len() > rows {
                return None;
            }
        }
        (inputs.len() == rows).then_some(Replacement {
            name: "pack_rows_f32",
            inputs,
        })
    }
    fn compute(
        &self,
        d: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let out = self.enqueue(d, op, inputs)?;
        tensor_engine_runtime::Device::finish(d)?;
        Ok(out)
    }
    fn enqueue(
        &self,
        d: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let invalid = || error(ErrorCode::InvalidGraph, "invalid packed rows");
        let &[rows, width] = op.output.shape.as_slice() else {
            return Err(invalid());
        };
        if rows != inputs.len()
            || !(2..=256).contains(&rows)
            || op.rows != 1
            || op.output.dtype != tensor_engine_core::DType::Float32
            || op.output.encoding != tensor_engine_core::Encoding::Plain
            || width == 0
            || width > u32::MAX as usize
            || inputs.iter().any(|x| x.byte_len() < width * 4)
        {
            return Err(invalid());
        }
        let mut out = d.graph_output(op)?;
        let mut ptrs = Pointers([0; 256]);
        for (p, x) in ptrs.0.iter_mut().zip(inputs) {
            *p = x.values().device_ptr(&d.stream).0;
        }
        let width = width as u32;
        let mut launch = d.stream.launch_builder(&d.expression.pack);
        launch.arg(&ptrs).arg(out.values_mut()).arg(&width);
        let cfg = LaunchConfig {
            grid_dim: (width.div_ceil(256), rows as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one grid row per checked buffer, covering every output
        // exactly once. Inputs stay live through submission on this stream.
        unsafe { launch.launch(cfg) }.map_err(|e| driver_error("pack rows", &e))?;
        Ok(out)
    }
}

fn launch_rms_norm(
    norm: &RmsNorm,
    device: &mut Device,
    op: &DeviceOp<'_>,
    inputs: &[&GraphBuffer],
) -> Result<GraphBuffer, TensorError> {
    let invalid = || {
        error(
            ErrorCode::InvalidBuffer,
            "invalid RMS normalization operands",
        )
    };
    let bytes = op.output.byte_size(op.rows)?;
    if bytes == 0 || bytes > u32::MAX as usize || inputs.len() != 2 || op.operands.len() != 2 {
        return Err(invalid());
    }
    let line_bytes = norm.width * 4;
    let row_bytes = op.output.byte_size(1)?;
    let weight_bytes = op.operands[1].descriptor.byte_size(1)?;
    if row_bytes % line_bytes != 0
        || !(weight_bytes == row_bytes || weight_bytes == line_bytes)
        || op.operands[0].descriptor != op.output
    {
        return Err(invalid());
    }
    for (operand, input) in op.operands.iter().zip(inputs) {
        let rows = if operand.is_constant { 1 } else { op.rows };
        if operand.offset != 0
            || operand.is_converted
            || !input.is_on(device)
            || input.byte_len() < operand.descriptor.byte_size(rows)?
        {
            return Err(invalid());
        }
    }
    let width = norm.width as u32;
    let lines = (row_bytes / line_bytes) as u32;
    let weights = (weight_bytes / line_bytes) as u32;
    let x_stride = if op.operands[0].is_constant { 0 } else { lines };
    let w_stride = if op.operands[1].is_constant {
        0
    } else {
        weights
    };
    let mut out = device.graph_output(op)?;
    let mut call = device
        .kernel_stream()
        .launch_builder(&device.expression.rms_norm);
    call.arg(inputs[0].values())
        .arg(inputs[1].values())
        .arg(out.values_mut())
        .arg(&width)
        .arg(&lines)
        .arg(&weights)
        .arg(&x_stride)
        .arg(&w_stride)
        .arg(&norm.scale)
        .arg(&norm.epsilon);
    // SAFETY: one block per output line, with complete input rows and
    // either a full weight row or a single broadcast vector checked above.
    unsafe { call.launch(blocks((bytes / line_bytes) as u32)) }
        .map_err(|e| driver_error("launch RMS normalization", &e))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_runtime::expression::Step;

    #[test]
    fn post_sum_requires_the_exact_split_and_gate() {
        let mut e = Expression {
            leaves: 2,
            steps: 10,
            ..Default::default()
        };
        let ops = [
            (5, 0, 0),
            (5, 1, 0),
            (1, 0, 1),
            (6, 0, 0),
            (6, 0, 0),
            (1, 2, 4),
            (2, 5, 2),
            (0, 3, 6),
            (4, 7, 2),
            (1, 2, 8),
        ];
        for (step, (op, a, b)) in e.step.iter_mut().zip(ops) {
            *step = Step {
                op,
                a,
                b,
                ..Default::default()
            };
        }
        e.step[0].unused = 3;
        assert_eq!(register_program(&e, true), Some(4));
        e.step[0].unused = 5;
        assert_eq!(register_program(&e, true), None);
        e.step[0].unused = 3;
        e.step[9].a = 4;
        assert_eq!(register_program(&e, true), None);
    }

    #[test]
    fn register_program_requires_exact_operands_and_layout() {
        let mut e = Expression {
            leaves: 3,
            steps: 5,
            ..Default::default()
        };
        for (s, (op, a, b)) in
            e.step
                .iter_mut()
                .zip([(5, 0, 0), (5, 1, 0), (5, 2, 0), (1, 1, 2), (0, 0, 3)])
        {
            *s = Step {
                op,
                a,
                b,
                ..Default::default()
            };
        }
        assert_eq!(register_program(&e, false), Some(3));
        assert_eq!(register_program(&e, true), None);
        e.row_step = 64;
        assert_eq!(register_program(&e, false), None);
        e.row_step = 0;
        e.leaf[2].kind = 1;
        assert_eq!(register_program(&e, false), None);
        e.leaf[2].kind = 0;
        e.step[3].a = 0;
        assert_eq!(register_program(&e, false), None);
        e.steps = 25;
        assert_eq!(register_program(&e, false), None);
    }

    #[test]
    fn composed_gate_checks_operand_order() {
        let mut e = Expression {
            leaves: 5,
            steps: 15,
            ..Default::default()
        };
        for (s, (op, a, b)) in e.step.iter_mut().zip([
            (5, 0, 0),
            (5, 1, 0),
            (5, 2, 0),
            (6, 0, 0),
            (5, 3, 0),
            (6, 0, 0),
            (1, 4, 5),
            (2, 6, 0),
            (0, 3, 7),
            (4, 8, 0),
            (1, 2, 9),
            (0, 1, 10),
            (5, 4, 0),
            (1, 11, 12),
            (0, 0, 13),
        ]) {
            *s = Step {
                op,
                a,
                b,
                ..Default::default()
            };
        }
        assert_eq!(register_program(&e, false), Some(11));
        assert_eq!(register_program(&e, true), None);
        e.step[13].a = 10;
        assert_eq!(register_program(&e, false), None);
    }

    #[test]
    fn square_and_product_reductions_read_different_leaves() {
        let mut e = Expression {
            leaves: 1,
            steps: 2,
            ..Default::default()
        };
        e.step[0].op = 5;
        e.step[1].op = 1;
        assert_eq!(register_program(&e, true), Some(1));
        e.steps = 3;
        e.leaves = 2;
        e.step[1] = Step {
            op: 5,
            a: 1,
            ..Default::default()
        };
        e.step[2] = Step {
            op: 1,
            b: 1,
            ..Default::default()
        };
        assert_eq!(register_program(&e, true), Some(2));
        assert_eq!(register_program(&e, false), Some(1));
    }
}
