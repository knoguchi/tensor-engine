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
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;
use tensor_engine_core::{ErrorCode, TensorError};
use tensor_engine_ir::{ResolvedGraph, ValueId};
pub use tensor_engine_runtime::expression::{Cones, EpilogueMode};
use tensor_engine_runtime::expression::{Expression, Kernel};
use tensor_engine_runtime::{DeviceOp, Fusion, Replacement};

pub(super) struct Functions {
    gemv_u8: CudaFunction,
    gemm_u8: CudaFunction,
    gemv_bias: CudaFunction,
    gemm_bias: CudaFunction,
    map: CudaFunction,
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
            gemv_u8: function("gemv_u8_f32")?,
            gemm_u8: function("gemm_u8_f32")?,
            gemv_bias: function("gemv_bias")?,
            gemm_bias: function("gemm_bias")?,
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

/// Evaluates chains of elementwise operations in one launch. Make one for each
/// execution.
pub struct Expressions<'a> {
    cones: &'a Cones,
    programs: RefCell<HashMap<ValueId, Kernel>>,
    mode: EpilogueMode,
}

impl<'a> Expressions<'a> {
    /// `cones` must be from the graph that is executed.
    pub fn new(cones: &'a Cones) -> Self {
        Self {
            cones,
            programs: RefCell::default(),
            mode: EpilogueMode::Auto,
        }
    }
    /// Override automatic selection for dense projections and UInt8 input fusion.
    pub fn with_epilogues(mut self, mode: EpilogueMode) -> Self {
        self.mode = mode;
        self
    }

    fn select_rows(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        mode: EpilogueMode,
    ) -> Option<Replacement> {
        let (replacement, kernel) = self.cones.select(graph, id, rows, mode)?;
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
        let program = match programs
            .get(&op.id)
            .ok_or_else(|| error(ErrorCode::Internal, "the expression was not selected"))?
        {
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
                let function = if expression.is_chain() {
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
