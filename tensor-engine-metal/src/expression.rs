//! Compile the shared expression plan to Metal, once per resolved model shape.
mod source;
mod stencil;
use super::{Device, GraphBuffer, Pipeline, error, ns_error, product::Product};
use objc2_foundation::NSString;
use objc2_metal::{MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLLibrary};
use std::cell::{OnceCell, RefCell};
use tensor_engine_core::{DType, ErrorCode, TensorDescriptor, TensorError};
use tensor_engine_ir::{Node, ResolvedGraph, ValueId};
use tensor_engine_runtime::{
    DeviceOp, Fusion, Operand, Replacement,
    expression::{Cones, EpilogueMode, Kernel, LEAVES},
};

enum MetalKernel {
    RmsNorm(super::operators::RmsNorm),
    Generated(Kernel),
    Product {
        logical: [TensorDescriptor; 2],
        transpose: [bool; 2],
    },
}

// A transpose may change the physical order within each matrix, never
// the batch axes. Keep externally visible transposes materialized.
fn transpose_product(
    g: &ResolvedGraph<'_>,
    id: ValueId,
    rows: usize,
) -> Option<(Replacement, MetalKernel)> {
    let Node::MatMul { lhs, rhs } = *g.node(id) else {
        return None;
    };
    let mut inputs = [lhs, rhs];
    let mut transpose = [false; 2];
    for (side, v) in inputs.iter_mut().enumerate() {
        if let Node::Transpose { input, permutation } = g.node(*v)
            && let [batch @ .., a, b] = permutation.as_slice()
            && *a == batch.len() + 1
            && *b == batch.len()
            && batch.iter().copied().eq(0..batch.len())
            && !g.graph().outputs().contains(v)
        {
            *v = *input;
            transpose[side] = true;
        }
    }
    if !transpose.contains(&true) {
        return None;
    }
    let logical = [g.descriptor(lhs)?.clone(), g.descriptor(rhs)?.clone()];
    // Bound every possible row stride before pruning the original nodes.
    for d in logical.iter().chain([g.descriptor(id)?]) {
        if d.plain() != Some(DType::Float32)
            || d.shape.contains(&0)
            || d.rank() > tensor_engine_runtime::strided::AXES + 1
            || d.byte_size(rows).ok()? > u32::MAX as usize
        {
            return None;
        }
    }
    Some((
        Replacement {
            name: "TransposeMatMul",
            inputs: inputs.to_vec(),
        },
        MetalKernel::Product { logical, transpose },
    ))
}

struct Selected {
    replacement: Replacement,
    kernel: MetalKernel,
    input_types: Vec<TensorDescriptor>,
    output: TensorDescriptor,
    pipelines: Vec<Pipeline>,
    lookups: Vec<stencil::Lookup>,
}

/// Cache for one immutable graph. Register a reference with
/// `DeviceSession::set_fusion`. Recreate it when `matches` returns false.
/// This keeps only the latest shape for each model in the C API.
pub struct Expressions {
    cones: Cones,
    candidates: Vec<bool>,
    shapes: Vec<Option<TensorDescriptor>>,
    rows: usize,
    selections: Vec<OnceCell<Option<RefCell<Selected>>>>,
}

impl Expressions {
    pub fn new(graph: &ResolvedGraph<'_>, rows: usize) -> Self {
        let ir = graph.graph();
        Self {
            cones: Cones::new(ir),
            candidates: stencil::candidates(graph),
            shapes: ir
                .inputs()
                .iter()
                .map(|&id| graph.descriptor(id).cloned())
                .collect(),
            rows,
            selections: ir.nodes().map(|_| OnceCell::new()).collect(),
        }
    }

    /// Check a new call to the same model, including dynamic dimensions.
    pub fn matches(&self, graph: &ResolvedGraph<'_>, rows: usize) -> bool {
        self.rows == rows
            && graph
                .graph()
                .inputs()
                .iter()
                .map(|&id| graph.descriptor(id))
                .eq(self.shapes.iter().map(Option::as_ref))
    }

    fn plan(&self, graph: &ResolvedGraph<'_>, id: ValueId, rows: usize) -> Option<Selected> {
        let (mut replacement, mut kernel) = transpose_product(graph, id, rows)
            .or_else(|| {
                super::operators::RmsNorm::select(graph, id)
                    .map(|(r, p)| (r, MetalKernel::RmsNorm(p)))
            })
            .or_else(|| {
                self.cones
                    .select(graph, id, rows, EpilogueMode::Auto)
                    .map(|(spec, kernel)| (spec, MetalKernel::Generated(kernel)))
            })?;
        let lookups = if rows == 1 {
            stencil::fold(graph, &self.candidates, &mut replacement, &mut kernel)
        } else {
            vec![]
        };
        let output = graph.descriptor(id)?.clone();
        let input_types = replacement
            .inputs
            .iter()
            .map(|&v| graph.descriptor(v).cloned())
            .collect::<Option<Vec<_>>>()?;
        // Metal grid indices and outer strides are unsigned 32-bit values.
        if rows == 0
            || output.byte_size(rows).ok()? / 4 > u32::MAX as usize
            || input_types
                .iter()
                .any(|t| t.byte_size(1).ok().is_none_or(|n| n > u32::MAX as usize))
        {
            return None;
        }
        Some(Selected {
            replacement,
            kernel,
            input_types,
            output,
            pipelines: Vec::new(),
            lookups,
        })
    }
}

fn compile(device: &Device, source: String) -> Result<Pipeline, TensorError> {
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let library = device
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
        .map_err(|e| ns_error("compile fused expression", &e))?;
    let function = library
        .newFunctionWithName(&NSString::from_str("fused"))
        .ok_or_else(|| error(ErrorCode::Internal, "missing fused function"))?;
    device
        .device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| ns_error("create fused pipeline", &e))
}

impl Fusion<Device> for &Expressions {
    fn select(&self, g: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
        self.select_batch(g, id, 1)
    }
    fn select_batch(&self, g: &ResolvedGraph<'_>, id: ValueId, rows: usize) -> Option<Replacement> {
        if self.rows != rows {
            return None;
        }
        let selected = self
            .selections
            .get(id.index())?
            .get_or_init(|| self.plan(g, id, rows).map(RefCell::new));
        selected.as_ref().map(|s| s.borrow().replacement.clone())
    }

    fn compute(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let result = self.enqueue(device, op, inputs);
        let done = tensor_engine_runtime::Device::finish(device);
        let out = result?;
        done.map(|()| out)
    }
    fn enqueue(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let invalid = || {
            error(
                ErrorCode::InvalidBuffer,
                "incompatible Metal expression inputs",
            )
        };
        let mut s = self
            .selections
            .get(op.id.index())
            .and_then(OnceCell::get)
            .and_then(Option::as_ref)
            .ok_or_else(invalid)?
            .borrow_mut();
        if op.output != &s.output
            || op.rows == 0
            || op.rows > self.rows
            || inputs.len() != s.input_types.len()
            || op.operands.len() != inputs.len()
            || inputs.iter().any(|b| !b.is_on(device))
            || op
                .operands
                .iter()
                .zip(&s.input_types)
                .any(|(arg, ty)| arg.offset != 0 || arg.descriptor != ty)
        {
            return Err(invalid());
        }
        super::graph::check_lengths(op, inputs)?;
        let Selected {
            kernel,
            pipelines,
            lookups,
            ..
        } = &mut *s;
        let kernel = match &*kernel {
            MetalKernel::Generated(kernel) => kernel,
            MetalKernel::RmsNorm(norm) => return norm.enqueue(device, op, inputs),
            MetalKernel::Product { logical, transpose } => {
                let operands = [0, 1].map(|i| Operand {
                    descriptor: &logical[i],
                    offset: 0,
                    is_constant: op.operands[i].is_constant,
                    is_converted: false,
                });
                let product = Product::strided(
                    &DeviceOp {
                        operands: &operands,
                        ..*op
                    },
                    *transpose,
                )
                .ok_or_else(invalid)?;
                let out = device.graph_buffer(op.output.byte_size(op.rows)?)?;
                device.queued(|d, q| {
                    d.product(
                        q,
                        &product,
                        [&inputs[0].buffer, &inputs[1].buffer, &out.buffer],
                    )
                })?;
                return Ok(out);
            }
        };
        if pipelines
            .first()
            .is_none_or(|p| p.device() != device.device)
        {
            *pipelines = match kernel {
                Kernel::Expression(program) => program
                    .parts
                    .iter()
                    .map(|p| compile(device, source::map(&p.expression, program.sums, lookups)))
                    .collect::<Result<_, _>>()?,
                Kernel::Projection(code) => vec![compile(device, source::product(Some(*code)))?],
                Kernel::UInt8MatMul => vec![compile(device, source::product(None))?],
            };
        }
        let bytes = op.output.byte_size(op.rows)?;
        let out = device.graph_buffer(bytes)?;
        let mut buffers =
            Vec::with_capacity(LEAVES + 1 + lookups.len() + usize::from(!lookups.is_empty()));
        let mut params = [0u32; LEAVES + 1];
        if let Kernel::Expression(program) = kernel {
            for (part, pipeline) in program.parts.iter().zip(pipelines.iter()) {
                buffers.clear();
                let e = &part.expression;
                for (slot, leaf) in e.leaf[..e.leaves as usize].iter().enumerate() {
                    let i = part.inputs[slot];
                    let arg = &op.operands[i];
                    params[slot] = if arg.is_constant {
                        0
                    } else {
                        (arg.descriptor.byte_size(1)? / if leaf.kind == 0 { 4 } else { 1 }) as u32
                    };
                    buffers.push(&inputs[i].buffer);
                }
                params[buffers.len()] = (op.output.byte_size(1)? / 4) as u32;
                buffers.push(&out.buffer);
                if !lookups.is_empty() {
                    for lookup in lookups.iter() {
                        buffers.push(&inputs[lookup.indices].buffer);
                    }
                    buffers.push(&device.invalid_index);
                }
                device.queued(|d, q| {
                    d.step(
                        &*q.encoder()?,
                        pipeline,
                        &buffers,
                        &params,
                        [e.count as usize * op.rows, 1, 1],
                    );
                    Ok(())
                })?;
            }
        } else {
            let [k, n] = *op.operands[1].descriptor.shape.as_slice() else {
                return Err(invalid());
            };
            let period = bytes
                / 4
                / n
                / if op.operands[0].is_constant {
                    op.rows
                } else {
                    1
                };
            if period == 0 {
                return Err(invalid());
            }
            buffers.extend(inputs.iter().map(|b| &b.buffer));
            buffers.push(&out.buffer);
            device.queued(|d, q| {
                d.step(
                    &*q.encoder()?,
                    &pipelines[0],
                    &buffers,
                    &[n as u32, k as u32, period as u32],
                    [bytes / 4, 1, 1],
                );
                Ok(())
            })?;
        }
        Ok(out)
    }
}
