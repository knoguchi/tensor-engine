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
    expert_residual: CudaFunction,
    rope: CudaFunction,
    grouped: CudaFunction,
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
                Kernel::Expert {
                    x, bank, indices, ..
                } => ("GroupedExpertGEMM", vec![x, bank, indices]),
                Kernel::ExpertResidual {
                    residual,
                    down,
                    shares,
                    ..
                } => ("ExpertResidual", vec![residual, down, shares]),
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
            expert_residual: module.load_function("expert_residual").map_err(error)?,
            residual: module.load_function("residual").map_err(error)?,
            grouped: module.load_function("grouped_expert_gemm").map_err(error)?,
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
        if let Kernel::ExpertResidual { down, .. } = *kernel {
            let &[_, choices, 1, _] = graph.descriptor(down)?.shape.as_slice() else {
                return None;
            };
            u32::try_from(choices).ok()?;
        }
        if let Kernel::Expert { bank, indices, .. } = *kernel {
            let &[experts, k, cols] = graph.descriptor(bank)?.shape.as_slice() else {
                return None;
            };
            let &[tokens, choices] = graph.descriptor(indices)?.shape.as_slice() else {
                return None;
            };
            // Short prompts and decode use the existing selected vector path.
            let pairs = tokens.checked_mul(choices)?;
            if experts > 65535
                || k > u32::MAX as usize
                || cols > u32::MAX as usize
                || pairs.div_ceil(1024) > 65535
                || tokens <= 1
                || pairs < 8 * experts
            {
                return None;
            }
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
            (Kernel::ExpertResidual { factor, .. }, [residual, down, shares]) => {
                let &[tokens, width] = op.output.shape.as_slice() else {
                    return Err(bad());
                };
                let &[t, choices, 1, w] = op.operands[1].descriptor.shape.as_slice() else {
                    return Err(bad());
                };
                if t != tokens
                    || w != width
                    || width == 0
                    || choices == 0
                    || len(residual) != n as usize
                    || tokens.checked_mul(choices) != Some(len(shares))
                    || len(shares).checked_mul(width) != Some(len(down))
                {
                    return Err(bad());
                }
                let width = u32::try_from(width).map_err(|_| bad())?;
                let choices = u32::try_from(choices).map_err(|_| bad())?;
                let mut launch = stream.launch_builder(&self.expert_residual);
                launch
                    .arg(residual.values())
                    .arg(down.values())
                    .arg(shares.values())
                    .arg(&mut output)
                    .arg(&n)
                    .arg(&width)
                    .arg(&choices)
                    .arg(&factor);
                // SAFETY: checked one share per (token, choice) and a full row
                // of down features for each share. The kernel guards the last tile.
                unsafe { launch.launch(cfg) }.map_err(error)?;
            }
            (Kernel::Expert { broadcast, .. }, [x, bank, ids]) => {
                let &[experts, k, cols] = op.operands[1].descriptor.shape.as_slice() else {
                    return Err(bad());
                };
                let &[tokens, choices] = op.operands[2].descriptor.shape.as_slice() else {
                    return Err(bad());
                };
                let pairs = tokens * choices;
                let divisor = if broadcast { choices } else { 1 };
                if divisor == 0
                    || len(x) != pairs / divisor * k
                    || len(bank) != experts * k * cols
                    || len(ids) != pairs
                    || pairs * cols != n as usize
                {
                    return Err(bad());
                }
                let (pairs, divisor, k, cols) =
                    (pairs as u32, divisor as u32, k as u32, cols as u32);
                cfg.grid_dim = (cols.div_ceil(128), experts as u32, pairs.div_ceil(1024));
                cfg.block_dim = (32, 8, 1);
                let mut launch = stream.launch_builder(&self.grouped);
                launch
                    .arg(x.values())
                    .arg(bank.values())
                    .arg(ids.values())
                    .arg(&mut output)
                    .arg(&pairs)
                    .arg(&divisor)
                    .arg(&k)
                    .arg(&cols);
                // SAFETY: the model's TopK produces indices into this bank. Only
                // blockIdx.y addresses weights. Each chunk compacts at most 1024
                // distinct pair positions and the checked buffers cover all tiles.
                unsafe { launch.launch(cfg) }.map_err(error)?;
            }
            _ => return Err(bad()),
        }
        stream.synchronize().map_err(error)?;
        Ok(GraphBuffer::from_values(output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::{DType, TensorDescriptor};
    use tensor_engine_runtime::Operand;

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn grouped_products_scatter_every_pair_including_partial_tiles() {
        let model =
            Granite::read(include_str!("../tests/tiny.txt"), &vec![0u8; 452 * 4][..]).unwrap();
        let mut device = Device::new().unwrap();
        let kernels = Kernels::new(&model, &device).unwrap();
        let stream = device.graph_stream().clone();
        // Cross the 1024-pair chunk boundary, leave one expert idle and
        // heavily skew the remaining groups. K and N both have tails.
        let (tokens, choices, experts, k, n) = (347, 3, 5, 19, 137);
        let pairs = tokens * choices;
        let ids: Vec<_> = (0..pairs)
            .map(|i| match i % 3 {
                0 => 0,
                1 => 1,
                _ => 2 + (i % 5 == 2) as usize,
            })
            .collect();
        let bank: Vec<_> = (0..experts * k * n).map(|i| (i % 17) as f32 - 8.).collect();
        let upload = |v: &[f32]| GraphBuffer::from_values(stream.clone_htod(v).unwrap());
        let weights = upload(&bank);
        let indices = upload(
            &ids.iter()
                .map(|&i| f32::from_bits(i as u32))
                .collect::<Vec<_>>(),
        );
        for broadcast in [true, false] {
            let divisor = if broadcast { choices } else { 1 };
            let data: Vec<_> = (0..pairs / divisor * k)
                .map(|i| (i % 13) as f32 - 6.)
                .collect();
            let x = upload(&data);
            let types = [
                TensorDescriptor::new(DType::Float32, [pairs / divisor, k]),
                TensorDescriptor::new(DType::Float32, [experts, k, n]),
                TensorDescriptor::new(DType::UInt32, [tokens, choices]),
            ];
            let operands = types.each_ref().map(|descriptor| Operand {
                descriptor,
                offset: 0,
                is_constant: true,
            });
            let id = model
                .kernels
                .iter()
                .find_map(|&(id, op)| {
                    matches!(op,Kernel::Expert{broadcast:b,..} if b==broadcast).then_some(id)
                })
                .unwrap();
            let op = DeviceOp {
                id,
                node: model.session_graph().node(id),
                operands: &operands,
                output: &TensorDescriptor::new(DType::Float32, [tokens, choices, 1, n]),
                rows: 1,
            };
            let result = kernels
                .compute(&mut device, &op, &[&x, &weights, &indices])
                .unwrap();
            let got = stream.clone_dtoh(result.values()).unwrap();
            for (pair, &expert) in ids.iter().enumerate() {
                for col in 0..n {
                    let dot: f32 = (0..k)
                        .map(|i| data[pair / divisor * k + i] * bank[(expert * k + i) * n + col])
                        .sum();
                    assert_eq!(
                        got[pair * n + col],
                        dot,
                        "pair={pair} col={col} broadcast={broadcast}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn expert_residual_matches_ordered_f32_reduction() {
        let model =
            Granite::read(include_str!("../tests/tiny.txt"), &vec![0u8; 452 * 4][..]).unwrap();
        let mut device = Device::new().unwrap();
        let kernels = Kernels::new(&model, &device).unwrap();
        let stream = device.graph_stream().clone();
        let upload = |v: &[f32]| GraphBuffer::from_values(stream.clone_htod(v).unwrap());
        let (id, scale) = model
            .kernels
            .iter()
            .find_map(|&(id, op)| match op {
                Kernel::ExpertResidual { factor, .. } => Some((id, factor)),
                _ => None,
            })
            .unwrap();
        // Cover decode, multiple tokens, a partial block and non-power-of-two routing.
        for (tokens, choices, width) in [(1, 1, 17), (1, 8, 1024), (5, 3, 257)] {
            let values = |size: usize, prime: usize| {
                (0..size)
                    .map(|i| (i % prime) as f32 / prime as f32 - 0.3)
                    .collect::<Vec<_>>()
            };
            let residual = values(tokens * width, 13);
            let down = values(tokens * choices * width, 19);
            let shares: Vec<f32> = (0..tokens * choices)
                .map(|i| ((i * 7) % 11) as f32 / 11.)
                .collect();
            let types = [
                TensorDescriptor::new(DType::Float32, [tokens, width]),
                TensorDescriptor::new(DType::Float32, [tokens, choices, 1, width]),
                TensorDescriptor::new(DType::Float32, [tokens, choices]),
            ];
            let operands = types.each_ref().map(|descriptor| Operand {
                descriptor,
                offset: 0,
                is_constant: true,
            });
            let op = DeviceOp {
                id,
                node: model.session_graph().node(id),
                operands: &operands,
                output: &types[0],
                rows: 1,
            };
            let x = upload(&residual);
            let h = upload(&down);
            let w = upload(&shares);
            let result = kernels.compute(&mut device, &op, &[&x, &h, &w]).unwrap();
            let got = stream.clone_dtoh(result.values()).unwrap();
            for (i, value) in got.iter().enumerate() {
                let first = i / width * choices;
                let mut sum = 0f32;
                for j in first..first + choices {
                    sum += shares[j] * down[j * width + i % width];
                }
                assert_eq!(*value, residual[i] + scale * sum, "feature {i}");
            }
            let short = upload(&shares[..shares.len() - 1]);
            assert!(
                kernels
                    .compute(&mut device, &op, &[&x, &h, &short])
                    .is_err()
            );
        }
    }
}
