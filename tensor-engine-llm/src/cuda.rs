//! Only the session graph built alongside these operations can use them.
use super::{Granite, Kernel, Op};
use cudarc::{
    driver::{CudaFunction, DriverError, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::{collections::HashMap, sync::Arc};
use tensor_engine_core::{ErrorCode, TensorError};
use tensor_engine_cuda::{Device, GraphBuffer};
use tensor_engine_ir::{Graph, Node, ResolvedGraph, ValueId};
use tensor_engine_runtime::{DeviceOp, Fusion, Replacement};

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/granite.ptx"));

fn error(e: DriverError) -> TensorError {
    TensorError::new(ErrorCode::Internal, format!("Granite CUDA fusion: {e:?}"))
}

pub(super) struct Kernels<'a> {
    graph: &'a Graph,
    operations: HashMap<ValueId, (Kernel, Replacement)>,
    rms: CudaFunction,
    silu: CudaFunction,
    residual: CudaFunction,
    rope: CudaFunction,
}

impl<'a> Kernels<'a> {
    pub fn new(model: &'a Granite, device: &Device) -> Result<Self, TensorError> {
        let graph = model.session_graph();
        // Reshapes preserve the flat storage consumed by these kernels.
        let owner = |mut id| {
            while let Node::Reshape { input, .. } = *graph.node(id) {
                id = input;
            }
            id
        };
        let mut operations = HashMap::new();
        for &(id, kernel) in &model.kernels {
            let (name, inputs) = match kernel {
                Kernel::Composite(Op::RmsNorm { x, weight, .. }) => ("RmsNorm", vec![x, weight]),
                Kernel::Composite(Op::SiluMul { gate, up }) => ("SiluMul", vec![gate, up]),
                Kernel::Composite(Op::Rope { x, cos, sin, .. }) => ("RoPE", vec![x, cos, sin]),
                Kernel::Residual(x, h, _) => ("Residual", vec![x, h]),
                _ => continue,
            };
            operations.insert(
                owner(id),
                (
                    kernel,
                    Replacement {
                        name,
                        inputs: inputs.into_iter().map(owner).collect(),
                    },
                ),
            );
        }
        let module = device
            .graph_stream()
            .context()
            .load_module(Ptx::from_src(PTX))
            .map_err(error)?;
        Ok(Self {
            graph,
            operations,
            rms: module.load_function("rms").map_err(error)?,
            silu: module.load_function("silu_mul").map_err(error)?,
            residual: module.load_function("residual").map_err(error)?,
            rope: module.load_function("rope").map_err(error)?,
        })
    }
}

impl Fusion<Device> for Kernels<'_> {
    fn select(&self, graph: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
        if !std::ptr::eq(graph.graph(), self.graph) {
            return None;
        }
        let (kernel, spec) = self.operations.get(&id)?;
        let n = u32::try_from(graph.descriptor(id)?.byte_size(1).ok()? / 4).ok()?;
        if n == 0
            || matches!(kernel,Kernel::Composite(Op::RmsNorm{width,..}) if n as usize/width>i32::MAX as usize)
        {
            return None;
        }
        Some(spec.clone())
    }

    fn compute(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let stream = device.graph_stream();
        let n = (op.output.byte_size(1)? / 4) as u32;
        let bad = || TensorError::new(ErrorCode::InvalidBuffer, "invalid Granite fusion operands");
        if inputs
            .iter()
            .any(|b| !Arc::ptr_eq(b.values().stream(), stream))
        {
            return Err(bad());
        }
        let mut output = stream.alloc_zeros::<f32>(n as usize).map_err(error)?;
        let mut cfg = LaunchConfig {
            grid_dim: (n.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let kernel = self.operations[&op.id].0;
        let len = |b: &&GraphBuffer| b.values().len();
        match (kernel, inputs) {
            (Kernel::Composite(Op::RmsNorm { width, epsilon, .. }), [x, w])
                if width > 0
                    && len(x) == n as usize
                    && len(w) == width
                    && len(x).is_multiple_of(width) =>
            {
                let width = width as u32;
                let epsilon = epsilon as f32;
                cfg.grid_dim.0 = n / width;
                let mut launch = stream.launch_builder(&self.rms);
                launch
                    .arg(x.values())
                    .arg(w.values())
                    .arg(&mut output)
                    .arg(&width)
                    .arg(&epsilon);
                // SAFETY: one block per complete row, with 256 shared reduction slots.
                unsafe { launch.launch(cfg) }.map_err(error)?;
            }
            (Kernel::Composite(Op::Rope { .. }), [x, c, s])
                if len(x) == n as usize
                    && n.is_multiple_of(2)
                    && len(c) == len(s)
                    && len(c) > 0
                    && len(c) <= len(x) / 2 =>
            {
                let pairs = n / 2;
                let period = len(c) as u32;
                cfg.grid_dim.0 = pairs.div_ceil(256);
                let mut launch = stream.launch_builder(&self.rope);
                launch
                    .arg(x.values())
                    .arg(c.values())
                    .arg(s.values())
                    .arg(&mut output)
                    .arg(&pairs)
                    .arg(&period);
                // SAFETY: each pair fits x and output. Angle indices wrap at both tables' length.
                unsafe { launch.launch(cfg) }.map_err(error)?;
            }
            (Kernel::Composite(Op::SiluMul { .. }) | Kernel::Residual(..), [x, y])
                if len(x) == n as usize && len(y) == n as usize =>
            {
                let function = if matches!(kernel, Kernel::Residual(..)) {
                    &self.residual
                } else {
                    &self.silu
                };
                let mut launch = stream.launch_builder(function);
                launch
                    .arg(x.values())
                    .arg(y.values())
                    .arg(&mut output)
                    .arg(&n);
                let scale;
                if let Kernel::Residual(_, _, factor) = kernel {
                    scale = factor;
                    launch.arg(&scale);
                }
                // SAFETY: both kernels bound indices by n and only residual takes a scale.
                unsafe { launch.launch(cfg) }.map_err(error)?;
            }
            _ => return Err(bad()),
        }
        stream.synchronize().map_err(error)?;
        Ok(GraphBuffer::from_values(output))
    }
}
