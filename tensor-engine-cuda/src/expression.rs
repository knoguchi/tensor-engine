//! Fusion of elementwise operations.
//!
//! A chain of `add`, `mul`, `exp` and the like needs one kernel launch for
//! each operation, which takes longer than the work itself when the tensors
//! are small. [Expressions] evaluates the whole chain for each output element
//! in one launch instead. It looks through `reshape`, `slice` and `transpose`,
//! which only change where an element is, and computes the parts of nested
//! `concat` directly into the result. It works on any graph.
mod epilogue;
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
use tensor_engine_runtime::{DeviceOp, Fusion, Operand, Replacement};

pub(super) struct Functions {
    pack: CudaFunction,
    gemv_u8: CudaFunction,
    gemm_u8: CudaFunction,
    gemv_bias: CudaFunction,
    gemm_bias: CudaFunction,
    rms_norm: CudaFunction,
    map: CudaFunction,
    stencil: CudaFunction,
    chain: CudaFunction,
    warp_sum: CudaFunction,
    sum: CudaFunction,
    long_sum: CudaFunction,
    join_sums: CudaFunction,
}

impl Functions {
    pub fn load(module: &Arc<CudaModule>) -> Result<Self, TensorError> {
        let function = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| driver_error("find a kernel", &e))
        };
        Ok(Self {
            pack: function("pack_rows_f32")?,
            gemv_u8: function("gemv_u8_f32")?,
            gemm_u8: function("gemm_u8_f32")?,
            gemv_bias: function("gemv_bias")?,
            gemm_bias: function("gemm_bias")?,
            stencil: function("expression_stencil")?,
            rms_norm: function("expression_rms_norm")?,
            map: function("expression_map")?,
            chain: function("expression_chain")?,
            warp_sum: function("expression_warp_sum")?,
            sum: function("expression_sum")?,
            long_sum: function("expression_long_sum")?,
            join_sums: function("expression_join_sums")?,
        })
    }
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
        } else {
            let (mut spec, mut kernel) = self.cones.select(graph, id, rows, mode)?;
            let lookups = if self.stencil && rows == 1 {
                let candidates = self.candidates.get_or_init(|| stencil::candidates(graph));
                stencil::fold(graph, candidates, &mut spec, &mut kernel)
            } else {
                Vec::new()
            };
            (spec, Program::Standard(kernel, lookups))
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
        let programs = self.programs.borrow();
        let (program, lookups) = match programs
            .get(&op.id)
            .ok_or_else(|| error(ErrorCode::Internal, "the expression was not selected"))?
        {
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
        let out = device.graph_output(op)?;
        let stream = &device.stream;
        let address = |buffer: &GraphBuffer| buffer.values().device_ptr(stream).0;
        for part in &program.parts {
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
                if op.rows > 1 && !operand.is_constant {
                    let bytes = operand.descriptor.byte_size(1)?;
                    leaf.row_step = (if leaf.kind != 0 { bytes } else { bytes / 4 }) as u32;
                }
            }
            let kernels = &device.expression;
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
                    Adders::Thread => (&kernels.sum, expression.count.div_ceil(256)),
                    Adders::Warp => (&kernels.warp_sum, expression.count.div_ceil(8)),
                    Adders::Blocks(n) => {
                        parts = Some(n);
                        (&kernels.long_sum, expression.count * n)
                    }
                }
            };
            let expression = Params(expression);
            let failed = |e| driver_error("launch an expression", &e);
            let mut launch = stream.launch_builder(function);
            launch.arg(&expression);
            let mut indices = Indices([0; LEAVES]);
            if !lookups.is_empty() {
                // Use the same deferred error as a standalone gather. No host
                // read or stream barrier is needed between dependent kernels.
                for lookup in lookups {
                    indices.0[lookup.leaf] = address(inputs[lookup.indices]);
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
                let mut launch = stream.launch_builder(&kernels.join_sums);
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
