//! Compile the shared expression plan to Metal, once per resolved model shape.
mod column;
mod source;
use super::{Device, GraphBuffer, Pipeline, error, ns_error, product::Product};
use objc2_foundation::NSString;
use objc2_metal::{MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLLibrary};
use std::cell::{OnceCell, RefCell};
use tensor_engine_core::{ErrorCode, TensorDescriptor, TensorError};
use tensor_engine_ir::{ResolvedGraph, ValueId};
use tensor_engine_runtime::{
    DeviceOp, Fusion, Operand, Replacement,
    expression::{Cones, EpilogueMode, Kernel, LEAVES, RmsNorm, stencil, transpose_product},
    strided::{ViewMap, ViewReduction},
};

enum MetalKernel {
    Column([u32; 4]),
    RmsNorm(RmsNorm),
    Generated(Kernel),
    View(ViewMap),
    Reduction(ViewReduction),
    Product {
        logical: [TensorDescriptor; 2],
        transpose: [bool; 2],
    },
}

// The provider already fixes graph, descriptors and leaf order. Batch
// tails and operand sharing can still change strides between submissions.
struct Prepared {
    slot: u64,
    rows: usize,
    shared: Vec<bool>,
    parts: Vec<super::bindings::Dispatch<{ LEAVES + 1 }>>,
}
struct Selected {
    prepared: Option<Prepared>,
    replacement: Replacement,
    kernel: MetalKernel,
    input_types: Vec<TensorDescriptor>,
    output: TensorDescriptor,
    pipelines: Vec<Pipeline>,
    lookups: Vec<stencil::Lookup>,
}

/// Cache for one immutable graph. Register a reference with
/// `DeviceSession::set_fusion`. Recreate it when `matches` returns false.
/// The C API keeps each shape with its own structural and dispatch plans.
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

    /// Set before selecting kernels for the first time.
    pub fn with_reduction_fusion(mut self, enabled: bool) -> Self {
        self.cones = self.cones.with_reduction_fusion(enabled);
        self.selections.iter_mut().for_each(|s| {
            s.take();
        });
        self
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
        let (mut replacement, mut kernel) = (rows == 1)
            .then(|| column::select(graph, id))
            .flatten()
            .or_else(|| {
                transpose_product(graph, id, rows).map(|(spec, logical, transpose)| {
                    (spec, MetalKernel::Product { logical, transpose })
                })
            })
            .or_else(|| {
                RmsNorm::select(graph, id)
                    // Short lines do not amortize a full threadgroup and barriers.
                    .filter(|(_, norm)| norm.width > super::operators::THREADS)
                    .map(|(r, p)| (r, MetalKernel::RmsNorm(p)))
            })
            .or_else(|| {
                self.cones
                    .select(graph, id, rows, EpilogueMode::Auto)
                    .map(|(spec, kernel)| (spec, MetalKernel::Generated(kernel)))
            })
            // A larger expression already folds its input views. A single
            // consumer can read them directly with the built-in map kernel.
            .or_else(|| {
                ViewReduction::select(graph, id, rows).map(|(r, p)| (r, MetalKernel::Reduction(p)))
            })
            .or_else(|| ViewMap::select(graph, id, rows).map(|(r, p)| (r, MetalKernel::View(p))))?;
        // Larger bare sums may require the dedicated multi-group tree.
        if let MetalKernel::Generated(Kernel::Expression(program)) = &kernel
            && program.parts.iter().any(|p| {
                source::compensated(&p.expression)
                    && p.expression.reduce_len > 256
                    && p.expression.count < 2048
            })
        {
            return None;
        }
        let lookups = if rows == 1
            && let MetalKernel::Generated(program) = &mut kernel
        {
            stencil::fold(graph, &self.candidates, &mut replacement, program)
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
            prepared: None,
            replacement,
            kernel,
            input_types,
            output,
            pipelines: Vec::new(),
            lookups,
        })
    }
}

// A changing graph (for example a growing cache) can still reuse identical
// Metal programs. Retain only compiled code, never the submitted tensors.
fn compile(device: &Device, source: String) -> Result<Pipeline, TensorError> {
    use std::collections::VecDeque;
    thread_local! {
        static PROGRAMS: RefCell<VecDeque<(String, Pipeline)>> = const { RefCell::new(VecDeque::new()) };
    }
    PROGRAMS.with_borrow_mut(|entries| {
        if let Some(i) = entries
            .iter()
            .rposition(|(s, p)| s == &source && p.device() == device.device)
        {
            let entry = entries.remove(i).unwrap();
            let result = entry.1.clone();
            entries.push_back(entry);
            return Ok(result);
        }
        let result = build(device, &source)?;
        if entries.len() == 256 {
            entries.pop_front();
        }
        entries.push_back((source, result.clone()));
        Ok(result)
    })
}

fn build(device: &Device, source: &str) -> Result<Pipeline, TensorError> {
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let library = device
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(|e| ns_error("compile fused expression", &e))?;
    let function = library
        .newFunctionWithName(&NSString::from_str("fused"))
        .ok_or_else(|| error(ErrorCode::Internal, "missing fused function"))?;
    device
        .device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| ns_error("create fused pipeline", &e))
}

impl Fusion<Device> for Expressions {
    fn select(&self, g: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
        <&Expressions as Fusion<Device>>::select(&self, g, id)
    }
    fn select_batch(&self, g: &ResolvedGraph<'_>, id: ValueId, rows: usize) -> Option<Replacement> {
        <&Expressions as Fusion<Device>>::select_batch(&self, g, id, rows)
    }
    fn compute(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        <&Expressions as Fusion<Device>>::compute(&self, device, op, inputs)
    }
    fn enqueue(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        <&Expressions as Fusion<Device>>::enqueue(&self, device, op, inputs)
    }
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
            || op.operands.iter().zip(&s.input_types).any(|(arg, ty)| {
                arg.descriptor != ty
                    || (arg.offset != 0 && !matches!(s.kernel, MetalKernel::Reduction(_)))
            })
        {
            return Err(invalid());
        }
        super::graph::check_lengths(op, inputs)?;
        let Selected {
            kernel,
            prepared,
            pipelines,
            lookups,
            ..
        } = &mut *s;
        let kernel = match &*kernel {
            MetalKernel::Generated(kernel) => kernel,
            MetalKernel::Reduction(plan) => {
                let (view, len, stride) = plan.call(op).ok_or_else(invalid)?;
                let out = device.graph_buffer(op.output.byte_size(op.rows)?)?;
                device.queued(|d, q| {
                    d.reduce_lines(
                        &q.encoder()?,
                        &inputs[0].buffer,
                        &out.buffer,
                        [view.count, len, stride],
                        view.op.checked_sub(1),
                        view,
                    )
                })?;
                return Ok(out);
            }
            MetalKernel::View(plan) => {
                let call = plan.call(op).ok_or_else(invalid)?;
                let buffers = [
                    &inputs[0].buffer,
                    &inputs.get(1).unwrap_or(&inputs[0]).buffer,
                ];
                let out = device.graph_buffer(op.output.byte_size(op.rows)?)?;
                device.queued(|d, q| d.operator(&q.encoder()?, op, &call, &buffers, &out))?;
                return Ok(out);
            }
            MetalKernel::Column(args) => {
                if op.rows != 1 || op.operands.iter().any(|v| v.is_converted) {
                    return Err(invalid());
                }
                if pipelines
                    .first()
                    .is_none_or(|p| p.device() != device.device)
                {
                    *pipelines = vec![compile(device, column::SOURCE.to_owned())?];
                }
                let pipeline = &pipelines[0];
                let bytes = op.output.byte_size(1)?;
                let out = device.graph_buffer(bytes)?;
                device.queued(|d, q| {
                    d.step(
                        &*q.encoder()?,
                        pipeline,
                        &[
                            &inputs[0].buffer,
                            &inputs[1].buffer,
                            &inputs[2].buffer,
                            &out.buffer,
                            &d.invalid_index,
                        ],
                        args,
                        [pipeline.threadExecutionWidth(), bytes / 4, 1],
                    );
                    Ok(())
                })?;
                return Ok(out);
            }
            MetalKernel::RmsNorm(norm) => return device.enqueue_rms_norm(norm, op, inputs),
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
                device.queued(|d, q| d.graph_product(q, &product, inputs[0], inputs[1], &out))?;
                return Ok(out);
            }
        };
        if pipelines
            .first()
            .is_none_or(|p| p.device() != device.device)
        {
            *prepared = None;
            *pipelines = match kernel {
                Kernel::Expression(program) => program
                    .parts
                    .iter()
                    .map(|p| {
                        compile(
                            device,
                            source::map(&p.expression, program.sums, lookups, self.rows == 1),
                        )
                    })
                    .collect::<Result<_, _>>()?,
                Kernel::Projection(code) => vec![compile(device, source::product(Some(*code)))?],
                Kernel::UInt8MatMul => vec![compile(device, source::product(None))?],
            };
        }
        let bytes = op.output.byte_size(op.rows)?;
        if let Kernel::Expression(program) = kernel
            && program.sums
            && program.parts[0].expression.step[0].unused != 0
        {
            device
                .reduction_dispatches
                .set(device.reduction_dispatches.get() + 1);
        }
        if device.bindings.enabled
            && let Kernel::Expression(program) = kernel
        {
            let plan = if let Some(plan) = prepared.as_ref().filter(|p| {
                p.rows == op.rows
                    && p.shared
                        .iter()
                        .copied()
                        .eq(op.operands.iter().map(|a| a.is_constant))
            }) {
                device.bindings.hit();
                plan
            } else {
                let mut parts = Vec::with_capacity(program.parts.len());
                for (part, pipeline) in program.parts.iter().zip(pipelines.iter()) {
                    let e = &part.expression;
                    let mut args = [0u32; LEAVES + 1];
                    for (i, leaf) in e.leaf[..e.leaves as usize].iter().enumerate() {
                        let arg = &op.operands[part.inputs[i]];
                        if !arg.is_constant {
                            args[i] = (arg.descriptor.byte_size(1)?
                                / if leaf.kind == 0 { 4 } else { 1 })
                                as u32;
                        }
                    }
                    args[e.leaves as usize] = (op.output.byte_size(1)? / 4) as u32;
                    let count = e.count as usize * op.rows;
                    let grid = if source::parallel(e, program.sums, lookups) {
                        [pipeline.threadExecutionWidth(), count, 1]
                    } else {
                        [count, 1, 1]
                    };
                    parts.push(super::bindings::Dispatch::new(pipeline, args, grid));
                }
                prepared.insert(Prepared {
                    slot: device.bindings.build(),
                    rows: op.rows,
                    shared: op.operands.iter().map(|a| a.is_constant).collect(),
                    parts,
                })
            };
            let out = device.slot_buffer(bytes, Some(plan.slot))?;
            for ((part, pipeline), dispatch) in
                program.parts.iter().zip(pipelines.iter()).zip(&plan.parts)
            {
                // Resolve live handles and slice offsets anew. Each lookup
                // corresponds to one leaf, plus a shared invalid-index flag.
                let mut buffers = [&out.buffer; 2 * LEAVES + 2];
                let n = part.expression.leaves as usize;
                for (b, &i) in buffers[..n].iter_mut().zip(&part.inputs) {
                    *b = &inputs[i].buffer;
                }
                let mut len = n + 1;
                if !lookups.is_empty() {
                    for lookup in lookups.iter() {
                        buffers[len] = &inputs[lookup.indices].buffer;
                        len += 1;
                    }
                    buffers[len] = &device.invalid_index;
                    len += 1;
                }
                device.queued(|d, q| d.prepared_step(q, pipeline, &buffers[..len], dispatch))?;
            }
            return Ok(out);
        }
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
                        if source::parallel(e, program.sums, lookups) {
                            [
                                pipeline.threadExecutionWidth(),
                                e.count as usize * op.rows,
                                1,
                            ]
                        } else {
                            [e.count as usize * op.rows, 1, 1]
                        },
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
