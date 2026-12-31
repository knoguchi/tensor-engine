//! Only the session graph built alongside these operations can use them.
use super::{Granite, Kernel, Op, kv::Kv};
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

pub(super) fn error(e: DriverError) -> TensorError {
    TensorError::new(ErrorCode::Internal, format!("Granite CUDA fusion: {e:?}"))
}

#[path = "decode.rs"]
mod decode;
pub(super) use decode::Decoder;
pub use decode::{
    BatchToken, ContinuousBatch, ExpertRankStats, ExternalExperts, GraniteQ8, KvPagePool,
    KvPageStats, PreparedQ8, Q8Session,
};

#[derive(Clone)]
pub(super) struct Kernels<'a> {
    graph: &'a Graph,
    resident: &'a Graph,
    pub(super) kv: Kv,
    embed: CudaFunction,
    rotary: CudaFunction,
    append: CudaFunction,
    attention: CudaFunction,
    prefill: CudaFunction,
    flash: CudaFunction,
    split: CudaFunction,
    merge: CudaFunction,
    operations: Arc<HashMap<ValueId, (Kernel, Replacement)>>,
    rms: CudaFunction,
    silu: CudaFunction,
    residual: CudaFunction,
    expert_residual: CudaFunction,
    rope: CudaFunction,
    grouped: CudaFunction,
    selected: CudaFunction,
    gate_up: CudaFunction,
    route_topk: CudaFunction,
    route_weights: CudaFunction,
    token_top1: CudaFunction,
}

impl<'a> Kernels<'a> {
    // The tiled kernel has a fixed width and takes the token count for
    // its last tile. The original kernel takes the runtime head width.
    fn attention_launch(
        &self,
        rows: u32,
        heads: u32,
        width: u32,
    ) -> (&CudaFunction, LaunchConfig, u32) {
        let (kernel, blocks, threads, size) = if rows >= 64 && width == 64 {
            (&self.flash, rows.div_ceil(64) * heads, 128, rows)
        } else if rows > 1 && width == 64 {
            (&self.prefill, rows.div_ceil(4) * heads, 128, rows)
        } else {
            (&self.attention, rows * heads, 256, width)
        };
        (
            kernel,
            LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            },
            size,
        )
    }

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
                Kernel::Embedding(w, ids, _) => ("Embedding", vec![w, ids]),
                Kernel::RouteTopK(logits) => ("RouteTopK", vec![logits]),
                Kernel::RouteWeights(logits, ids) => ("RouteWeights", vec![logits, ids]),
                Kernel::LastRow(hidden) => ("LastRow", vec![hidden]),
                Kernel::TokenTop1(logits) => ("TokenTop1", vec![logits]),
                Kernel::Attention { inputs, .. } => ("CudaAttention", inputs.to_vec()),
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
            operations: Arc::new(operations),
            resident: &model.resident,
            kv: Kv::new(&model.model, device.graph_stream().clone()),
            embed: module.load_function("embed").map_err(error)?,
            rotary: module.load_function("rotary_table").map_err(error)?,
            append: module.load_function("append_kv").map_err(error)?,
            split: module.load_function("attention_split").map_err(error)?,
            merge: module.load_function("attention_merge").map_err(error)?,
            flash: module.load_function("flash_prefill").map_err(error)?,
            prefill: module.load_function("prefill_attention").map_err(error)?,
            attention: module.load_function("causal_attention").map_err(error)?,

            rms: module.load_function("rms").map_err(error)?,
            silu: module.load_function("silu_mul").map_err(error)?,
            expert_residual: module.load_function("expert_residual").map_err(error)?,
            residual: module.load_function("residual").map_err(error)?,
            route_topk: module.load_function("route_topk").map_err(error)?,
            route_weights: module.load_function("route_weights").map_err(error)?,
            token_top1: module.load_function("token_top1").map_err(error)?,
            gate_up: module.load_function("expert_gate_up").map_err(error)?,
            selected: module
                .load_function("selected_expert_gemv")
                .map_err(error)?,
            grouped: module.load_function("grouped_expert_gemm").map_err(error)?,
            rope: module.load_function("rope").map_err(error)?,
        })
    }
}

impl Fusion<Device> for Kernels<'_> {
    fn select(&self, graph: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
        let resident = std::ptr::eq(graph.graph(), self.resident);
        if !resident && !std::ptr::eq(graph.graph(), self.graph) {
            return None;
        }
        let (kernel, spec) = self.operations.get(&id)?;
        if !resident && matches!(kernel, Kernel::Attention { .. }) {
            return None;
        }
        let n = u32::try_from(graph.descriptor(id)?.byte_size(1).ok()? / 4).ok()?;
        if n == 0
            || matches!(kernel,Kernel::Composite(Op::RmsNorm{width,..}) if n as usize/width>i32::MAX as usize)
        {
            return None;
        }
        match *kernel {
            Kernel::Embedding(w, _, _) => {
                let &[_, vocab] = graph.descriptor(w)?.shape.as_slice() else {
                    return None;
                };
                u32::try_from(vocab).ok()?;
            }
            Kernel::RouteTopK(logits) | Kernel::RouteWeights(logits, _) => {
                let &[rows, experts] = graph.descriptor(logits)?.shape.as_slice() else {
                    return None;
                };
                if experts > 32 || rows > i32::MAX as usize {
                    return None;
                }
            }
            Kernel::TokenTop1(logits) => {
                let &[1, vocab] = graph.descriptor(logits)?.shape.as_slice() else {
                    return None;
                };
                u32::try_from(vocab).ok()?;
            }
            _ => {}
        }
        // Only fuse the two projections from the same TopK and token.
        // The stored replacement inputs already point to storage owners.
        if matches!(kernel, Kernel::Composite(Op::SiluMul { .. }))
            && let [gate, up] = spec.inputs.as_slice()
            && let Some((
                Kernel::Expert {
                    broadcast: true, ..
                },
                g,
            )) = self.operations.get(gate)
            && let Some((
                Kernel::Expert {
                    broadcast: true, ..
                },
                u,
            )) = self.operations.get(up)
            && let ([x, a, ids], [y, b, other]) = (g.inputs.as_slice(), u.inputs.as_slice())
            && x == y
            && ids == other
            && let &[1, choices] = graph.descriptor(*ids)?.shape.as_slice()
            && let &[experts, k, cols] = graph.descriptor(*a)?.shape.as_slice()
            && graph.descriptor(*a)? == graph.descriptor(*b)?
            && choices <= 65535
            && experts <= 65535
            && k <= u32::MAX as usize
            && k.is_multiple_of(64)
            && cols.is_multiple_of(32)
        {
            return Some(Replacement {
                name: "ExpertGateUp",
                inputs: vec![*x, *a, *b, *ids],
            });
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
            // Short prompts and irregular vectors keep the generic checked path.
            let pairs = tokens.checked_mul(choices)?;
            if experts > 65535
                || k > u32::MAX as usize
                || cols > u32::MAX as usize
                || pairs.div_ceil(1024) > 65535
            {
                return None;
            }
            if tokens == 1 && k.is_multiple_of(64) && cols.is_multiple_of(32) && choices <= 65535 {
                return Some(Replacement {
                    name: "SelectedMatMul",
                    inputs: spec.inputs.clone(),
                });
            }
            if tokens <= 1 || pairs < 8 * experts {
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
        let result = self.enqueue(device, op, inputs)?;
        device.graph_stream().synchronize().map_err(error)?;
        Ok(result)
    }

    fn enqueue(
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
            (Kernel::RouteTopK(_), [logits]) | (Kernel::RouteWeights(..), [logits, _]) => {
                let &[rows, experts] = op.operands[0].descriptor.shape.as_slice() else {
                    return Err(bad());
                };
                let &[tokens, choices] = op.output.shape.as_slice() else {
                    return Err(bad());
                };
                if tokens != rows
                    || rows == 0
                    || rows > i32::MAX as usize
                    || experts > 32
                    || choices == 0
                    || choices > experts
                    || len(logits) != rows * experts
                    || rows * choices != n as usize
                    || inputs.get(1).is_some_and(|ids| len(ids) != n as usize)
                {
                    return Err(bad());
                }
                let (experts, choices) = (experts as u32, choices as u32);
                cfg.grid_dim = (rows as u32, 1, 1);
                cfg.block_dim = (32, 1, 1);
                let function = if inputs.len() == 2 {
                    &self.route_weights
                } else {
                    &self.route_topk
                };
                let mut launch = stream.launch_builder(function);
                launch.arg(logits.values());
                if let Some(ids) = inputs.get(1) {
                    launch.arg(ids.values());
                }
                launch.arg(&mut output).arg(&experts).arg(&choices);
                // SAFETY: one full warp per checked row. Each rank has a unique
                // writer and the weights kernel bounds the selected IDs.
                unsafe { launch.launch(cfg) }.map_err(error)?;
            }
            (Kernel::LastRow(_), [hidden])
                if n != 0
                    && len(hidden) >= n as usize
                    && len(hidden).is_multiple_of(n as usize) =>
            {
                // The private session always supplies n_tokens - 1 as "last".
                let start = len(hidden) - n as usize;
                stream
                    .memcpy_dtod(&hidden.values().slice(start..), &mut output)
                    .map_err(error)?;
            }
            (Kernel::TokenTop1(_), [logits]) if n == 1 && len(logits) > 0 => {
                let vocab = u32::try_from(len(logits)).map_err(|_| bad())?;
                cfg.block_dim = (1024, 1, 1);
                let mut launch = stream.launch_builder(&self.token_top1);
                launch.arg(logits.values()).arg(&mut output).arg(&vocab);
                // SAFETY: exactly 32 warps share 32 partials and write one ID.
                unsafe { launch.launch(cfg) }.map_err(error)?;
            }
            (Kernel::Embedding(_, _, scale), [w, ids]) => {
                let &[width, vocab] = op.operands[0].descriptor.shape.as_slice() else {
                    return Err(bad());
                };
                if width == 0 || len(w) != width * vocab || len(ids) * width != n as usize {
                    return Err(bad());
                }
                let (width, vocab) = (width as u32, vocab as u32);
                let mut launch = stream.launch_builder(&self.embed);
                launch
                    .arg(w.values())
                    .arg(ids.values())
                    .arg(&mut output)
                    .arg(&n)
                    .arg(&width)
                    .arg(&vocab)
                    .arg(&scale);
                // SAFETY: step validates all IDs and the kernel checks bounds.
                unsafe { launch.launch(cfg) }.map_err(error)?;
            }
            (Kernel::Attention { layer, .. }, [q, k, v]) => {
                let kv = &self.kv;
                let mut state = kv.state.borrow_mut();
                let width = kv.width;
                let stride = kv.kv_heads * width;
                let embedding = kv.heads * width;
                let tokens = len(q) / embedding;
                let plane = state.capacity * stride;
                let offset = layer * 2 * plane;
                if layer != state.written
                    || tokens == 0
                    || tokens + state.old > state.capacity
                    || len(q) != n as usize
                    || len(q) != tokens * embedding
                    || len(k) != tokens * stride
                    || len(v) != len(k)
                    || width > 256
                    || !width.is_multiple_of(2)
                {
                    return Err(bad());
                }
                let old = state.old as u32;
                if layer == 0 {
                    let mut table = stream
                        .alloc_zeros::<f32>(kv.table_bytes(tokens) / 4)
                        .map_err(error)?;
                    let pairs = (tokens * width / 2) as u32;
                    let half = (width / 2) as u32;
                    let null = 0u64;
                    let mut launch = stream.launch_builder(&self.rotary);
                    launch
                        .arg(&null)
                        .arg(&mut table)
                        .arg(&old)
                        .arg(&pairs)
                        .arg(&half)
                        .arg(&kv.base);
                    cfg.grid_dim.0 = pairs.div_ceil(256);
                    // SAFETY: a null step selects the scalar position. The table
                    // holds the position and two floats for every rotary pair.
                    unsafe { launch.launch(cfg) }.map_err(error)?;
                    state.table = Some(table);
                }
                let super::kv::Storage { data, table, .. } = &mut *state;
                let table = table.as_ref().ok_or_else(bad)?;
                let data = data.as_mut().ok_or_else(bad)?;
                let mut cache = data
                    .try_slice_mut(offset..offset + 2 * plane)
                    .ok_or_else(bad)?;
                let (pairs, heads, kv_heads, width, stride, plane) = (
                    (len(k) / 2) as u32,
                    kv.heads as u32,
                    kv.kv_heads as u32,
                    width as u32,
                    stride as u32,
                    plane as u64,
                );
                cfg.grid_dim.0 = pairs.div_ceil(256);
                let mut append = stream.launch_builder(&self.append);
                append
                    .arg(k.values())
                    .arg(v.values())
                    .arg(table)
                    .arg(&mut cache)
                    .arg(&pairs)
                    .arg(&stride)
                    .arg(&width)
                    .arg(&plane);
                // SAFETY: the layer slice has two capacity-sized planes. Checked
                // even head width and tail bounds cover both elements of every pair.
                unsafe { append.launch(cfg) }.map_err(error)?;
                let (kernel, cfg, size) = self.attention_launch(tokens as u32, heads, width);
                let mut launch = stream.launch_builder(kernel);
                let cache = cache.as_view();
                launch
                    .arg(q.values())
                    .arg(table)
                    .arg(&cache)
                    .arg(&mut output)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&size)
                    .arg(&plane)
                    .arg(&kv.scale);
                // SAFETY: width 64 gives aligned float4 rows and planes. The validated
                // grouped-head mapping and causal limit stay inside both planes.
                unsafe { launch.launch(cfg) }.map_err(error)?;
                state.written += 1;
            }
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
            (Kernel::Composite(Op::SiluMul { .. }), [x, gate, up, ids]) => {
                let &[experts, k, cols] = op.operands[1].descriptor.shape.as_slice() else {
                    return Err(bad());
                };
                let choices = len(ids);
                if choices == 0
                    || choices > 65535
                    || experts > 65535
                    || k > u32::MAX as usize
                    || !k.is_multiple_of(64)
                    || !cols.is_multiple_of(32)
                    || len(x) != k
                    || len(gate) != experts * k * cols
                    || len(up) != len(gate)
                    || choices * cols != n as usize
                {
                    return Err(bad());
                }
                let (experts, k, cols) = (experts as u32, k as u32, cols as u32);
                cfg.grid_dim = (cols / 32, choices as u32, 1);
                cfg.block_dim = (32, 8, 1);
                let mut launch = stream.launch_builder(&self.gate_up);
                launch
                    .arg(x.values())
                    .arg(gate.values())
                    .arg(up.values())
                    .arg(ids.values())
                    .arg(&mut output)
                    .arg(&experts)
                    .arg(&k)
                    .arg(&cols);
                // SAFETY: both banks have the same checked shape, the kernel
                // bounds expert IDs and every block owns 32 complete columns.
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
                let decode = tokens == 1;
                let experts = experts as u32;
                let function = if decode {
                    if !k.is_multiple_of(64) || !cols.is_multiple_of(32) || pairs > 65535 {
                        return Err(bad());
                    }
                    cfg.grid_dim = (cols / 32, pairs, 1);
                    cfg.block_dim = (32, 8, 1);
                    &self.selected
                } else {
                    cfg.grid_dim = (cols.div_ceil(64) * 4, experts, pairs.div_ceil(1024));
                    cfg.block_dim = (32, 4, 1);
                    &self.grouped
                };
                let limit = if decode { experts } else { pairs };
                let mut launch = stream.launch_builder(function);
                launch
                    .arg(x.values())
                    .arg(bank.values())
                    .arg(ids.values())
                    .arg(&mut output)
                    .arg(&limit)
                    .arg(&divisor)
                    .arg(&k)
                    .arg(&cols);
                // SAFETY: model validation matches the router width to the bank.
                // TopK produces in-range IDs. Decode covers full 64x32 tiles,
                // grouped blocks bound their accesses and rank at most 1024 rows.
                unsafe { launch.launch(cfg) }.map_err(error)?;
            }
            _ => return Err(bad()),
        }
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
    fn split_attention_matches_reference_across_partition_boundaries() {
        let model =
            Granite::read(include_str!("../tests/tiny.txt"), &vec![0u8; 452 * 4][..]).unwrap();
        let device = Device::new().unwrap();
        let kernels = Kernels::new(&model, &device).unwrap();
        let stream = device.graph_stream().clone();
        for (width, groups, parts, visible) in [
            (32u32, 1u32, 4u32, 1u32),
            (64, 2, 16, 129),
            (64, 2, 16, 192),
            (64, 2, 16, 256),
            (128, 4, 7, 227),
            (256, 2, 32, 2051),
        ] {
            let heads = 4u32;
            let stride = (groups * width) as usize;
            let plane = (visible as usize + 3) * stride;
            let scale = 0.125f32;
            let mut table = vec![f32::from_bits(visible - 1)];
            for i in 0..width / 2 {
                let (s, c) = (i as f32 * 0.13).sin_cos();
                table.extend([c, s]);
            }
            let q: Vec<_> = (0..width * heads)
                .map(|i| ((i * 17 % 53) as f32 - 26.) / 8.)
                .collect();
            // Poison the unused tail and vary maxima across partitions.
            let mut cache = vec![f32::NAN; 2 * plane];
            for j in 0..visible as usize * stride {
                cache[j] = ((j * 19 % 101) as f32 - 50.) / 4.;
                cache[plane + j] = ((j * 7 % 43) as f32 - 21.) / 21.;
            }
            let query = stream.clone_htod(&q).unwrap();
            let rotary = stream.clone_htod(&table).unwrap();
            let kv = stream.clone_htod(&cache).unwrap();
            let mut tmp = stream
                .alloc_zeros::<f32>((heads * parts * (width + 2)) as usize)
                .unwrap();
            let mut out = stream.alloc_zeros::<f32>(q.len()).unwrap();
            let plane_arg = plane as u64;
            // SAFETY: one 256-thread block per head/part and one complete
            // record per block. The merge uses width threads and <=32 parts.
            unsafe {
                stream
                    .launch_builder(&kernels.split)
                    .arg(&query)
                    .arg(&rotary)
                    .arg(&kv)
                    .arg(&mut tmp)
                    .arg(&groups)
                    .arg(&width)
                    .arg(&plane_arg)
                    .arg(&scale)
                    .launch(LaunchConfig {
                        grid_dim: (heads, parts, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&kernels.merge)
                    .arg(&tmp)
                    .arg(&mut out)
                    .arg(&width)
                    .arg(&parts)
                    .launch(LaunchConfig {
                        grid_dim: (heads, 1, 1),
                        block_dim: (width, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let result = stream.clone_dtoh(&out).unwrap();
            let w = width as usize;
            for (head, x) in q.chunks_exact(w).enumerate() {
                let base = head / (heads / groups) as usize * w;
                let mut rotated = Vec::new();
                for (i, &[a, b]) in x.as_chunks::<2>().0.iter().enumerate() {
                    let (c, s) = (table[1 + 2 * i], table[2 + 2 * i]);
                    rotated.extend([a * c - b * s, b * c + a * s]);
                }
                let mut scores: Vec<f64> = (0..visible as usize)
                    .map(|j| {
                        rotated
                            .iter()
                            .enumerate()
                            .map(|(i, &v)| v as f64 * cache[base + j * stride + i] as f64)
                            .sum::<f64>()
                            * scale as f64
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for s in &mut scores {
                    *s = (*s - max).exp();
                }
                let denom = scores.iter().sum::<f64>();
                for col in 0..w {
                    let expected = scores
                        .iter()
                        .enumerate()
                        .map(|(j, &p)| p * cache[plane + base + j * stride + col] as f64)
                        .sum::<f64>()
                        / denom;
                    let got = result[head * w + col] as f64;
                    assert!(
                        (got - expected).abs() < 2e-5,
                        "width {w} visible {visible} head {head} col {col}: {got} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn router_ranks_ties_and_reuses_indices_for_softmax() {
        let model =
            Granite::read(include_str!("../tests/tiny.txt"), &vec![0u8; 452 * 4][..]).unwrap();
        let mut device = Device::new().unwrap();
        let kernels = Kernels::new(&model, &device).unwrap();
        let stream = device.graph_stream().clone();
        let rows = 3;
        let mut data = vec![-1000.; rows * 32];
        data[..8].copy_from_slice(&[f32::NAN, -0., 0., -1., -2., -3., -4., -5.]);
        data[31] = 1.;
        data[32..64].fill(f32::NAN);
        data[64..].fill(1000.);
        let logits = GraphBuffer::from_values(stream.clone_htod(&data).unwrap());
        let types = [
            TensorDescriptor::new(DType::Float32, [rows, 32]),
            TensorDescriptor::new(DType::UInt32, [rows, 8]),
        ];
        let operands = types.each_ref().map(|descriptor| Operand {
            descriptor,
            offset: 0,
            is_constant: true,
            is_converted: false,
        });
        let mut run = |name, inputs: &[&GraphBuffer], dtype| {
            let id = *kernels
                .operations
                .iter()
                .find(|(_, (_, r))| r.name == name)
                .unwrap()
                .0;
            let op = DeviceOp {
                id,
                node: model.session_graph().node(id),
                operands: &operands[..inputs.len()],
                output: &TensorDescriptor::new(dtype, [rows, 8]),
                rows: 1,
            };
            kernels.compute(&mut device, &op, inputs).unwrap()
        };
        let ids = run("RouteTopK", &[&logits], DType::UInt32);
        let got: Vec<_> = stream
            .clone_dtoh(ids.values())
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(&got[..8], &[31, 1, 2, 3, 4, 5, 6, 7]);
        for row in got[8..].as_chunks::<8>().0 {
            assert_eq!(row, &[0, 1, 2, 3, 4, 5, 6, 7]);
        }
        let weights = run("RouteWeights", &[&logits, &ids], DType::Float32);
        let probs = stream.clone_dtoh(weights.values()).unwrap();
        let exp: Vec<_> = got[..8]
            .iter()
            .map(|&id| (data[id as usize] - 1.).exp())
            .collect();
        let sum = exp.iter().sum::<f32>();
        for (p, e) in probs.iter().zip(exp) {
            assert!((p - e / sum).abs() < 1e-6);
        }
        assert!(probs[8..16].iter().all(|p| p.is_nan()));
        assert_eq!(&probs[16..], &[0.125; 8]);
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn vocabulary_top1_orders_across_warps_and_strides() {
        let model =
            Granite::read(include_str!("../tests/tiny.txt"), &vec![0u8; 452 * 4][..]).unwrap();
        let mut device = Device::new().unwrap();
        let kernels = Kernels::new(&model, &device).unwrap();
        let stream = device.graph_stream().clone();
        let id = model
            .kernels
            .iter()
            .find_map(|&(id, k)| matches!(k, Kernel::TokenTop1(_)).then_some(id))
            .unwrap();
        let op = DeviceOp {
            id,
            node: model.session_graph().node(id),
            operands: &[],
            output: &TensorDescriptor::new(DType::UInt32, [1, 1]),
            rows: 1,
        };
        let mut scores = vec![f32::NAN; 49157];
        for (i, v, expected) in [
            (0, f32::NAN, 0),
            (49156, f32::NEG_INFINITY, 49156),
            (2048, 2., 2048),
            (63, 2., 63),
            (1024, f32::INFINITY, 1024),
        ] {
            scores[i] = v;
            let logits = GraphBuffer::from_values(stream.clone_htod(&scores).unwrap());
            let result = kernels.compute(&mut device, &op, &[&logits]).unwrap();
            assert_eq!(
                stream.clone_dtoh(result.values()).unwrap()[0].to_bits(),
                expected
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn fused_gate_up_matches_separate_projections_and_activation() {
        let model =
            Granite::read(include_str!("../tests/tiny.txt"), &vec![0u8; 452 * 4][..]).unwrap();
        let mut device = Device::new().unwrap();
        let kernels = Kernels::new(&model, &device).unwrap();
        let stream = device.graph_stream().clone();
        let (experts, k, n) = (5, 128, 96);
        let routes = [4usize, 0, 2];
        let values = |count: usize, m: usize| {
            (0..count)
                .map(|i| ((i * m % 31) as f32 - 15.) / 32.)
                .collect::<Vec<_>>()
        };
        let x = values(k, 7);
        let gate = values(experts * k * n, 11);
        let up = values(experts * k * n, 17);
        let upload = |data: &[f32]| GraphBuffer::from_values(stream.clone_htod(data).unwrap());
        let inputs = [
            upload(&x),
            upload(&gate),
            upload(&up),
            upload(&routes.map(|i| f32::from_bits(i as u32))),
        ];
        let types = [
            TensorDescriptor::new(DType::Float32, [1, k]),
            TensorDescriptor::new(DType::Float32, [experts, k, n]),
            TensorDescriptor::new(DType::Float32, [experts, k, n]),
            TensorDescriptor::new(DType::UInt32, [1, routes.len()]),
        ];
        let operands = types.each_ref().map(|descriptor| Operand {
            descriptor,
            offset: 0,
            is_constant: true,
            is_converted: false,
        });
        let id = model
            .kernels
            .iter()
            .find_map(|&(id, k)| matches!(k, Kernel::Composite(Op::SiluMul { .. })).then_some(id))
            .unwrap();
        let op = DeviceOp {
            id,
            node: model.session_graph().node(id),
            operands: &operands,
            output: &TensorDescriptor::new(DType::Float32, [1, routes.len(), 1, n]),
            rows: 1,
        };
        let result = kernels
            .compute(&mut device, &op, &inputs.each_ref())
            .unwrap();
        let got = stream.clone_dtoh(result.values()).unwrap();
        for (pair, expert) in routes.into_iter().enumerate() {
            for col in 0..n {
                let dot = |bank: &[f32]| {
                    (0..k)
                        .map(|i| x[i] * bank[(expert * k + i) * n + col])
                        .sum::<f32>()
                };
                let g = dot(&gate);
                let expected = g * (1. / (1. + (-g).exp())) * dot(&up);
                assert!((got[pair * n + col] - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn attention_matches_causal_gqa_across_softmax_tiles() {
        // Partial query groups, prefixes crossing a 64-key tile, a full
        // prompt, and the original single-row and other-width kernels.
        for (old, tokens, groups, width) in [
            (0, 2, 1, 64),
            (0, 3, 4, 64),
            (0, 63, 2, 64),
            (0, 64, 1, 64),
            (0, 65, 2, 64),
            (0, 128, 2, 64),
            (35, 71, 4, 64),
            (127, 129, 2, 64),
            (62, 7, 2, 64),
            (127, 5, 1, 64),
            (255, 4, 2, 64),
            (255, 1, 2, 64),
            (255, 4, 2, 128),
        ] {
            check_attention(old, tokens, groups, width);
        }
    }

    fn check_attention(old: usize, tokens: usize, groups: usize, width: usize) {
        let model =
            Granite::read(include_str!("../tests/tiny.txt"), &vec![0u8; 452 * 4][..]).unwrap();
        let mut device = Device::new().unwrap();
        let mut kernels = Kernels::new(&model, &device).unwrap();
        let stream = device.graph_stream().clone();
        let heads = 4;
        let stride = groups * width;
        let capacity = old + tokens;
        let plane = capacity * stride;
        kernels.kv.heads = heads;
        kernels.kv.kv_heads = groups;
        kernels.kv.width = width;
        let values = |n, salt| {
            (0..n)
                .map(|i: usize| ((i * salt + 13) % 97) as f32 / 48. - 1.)
                .collect::<Vec<_>>()
        };
        let mut cache = values(2 * plane, 37usize);
        {
            let mut state = kernels.kv.state.borrow_mut();
            state.capacity = capacity;
            state.old = old;
            state.data = Some(stream.clone_htod(&cache).unwrap());
        }
        let mut q = values(tokens * heads * width, 43);
        let mut k = values(tokens * stride, 17);
        let mut v = values(tokens * stride, 31);
        if tokens == 3 {
            // Any contribution from a masked future row poisons the result.
            v[2 * stride..].fill(f32::NAN);
        } else if tokens == 65 {
            v[33 * stride] = f32::NAN;
            v[63 * stride + 3] = f32::NAN;
            v[64 * stride + 3] = f32::NAN;
        }
        let upload = |v: &[f32]| GraphBuffer::from_values(stream.clone_htod(v).unwrap());
        let inputs = [upload(&q), upload(&k), upload(&v)];
        let id = model
            .kernels
            .iter()
            .find_map(|&(id, op)| matches!(op, Kernel::Attention { layer: 0, .. }).then_some(id))
            .unwrap();
        let op = DeviceOp {
            id,
            node: model.session_graph().node(id),
            operands: &[],
            output: &TensorDescriptor::new(DType::Float32, [tokens, heads * width]),
            rows: 1,
        };
        let result = kernels
            .compute(&mut device, &op, &inputs.each_ref())
            .unwrap();
        let got = stream.clone_dtoh(result.values()).unwrap();

        // Reference rotation at absolute positions across a tile boundary.
        for (data, count) in [(&mut q, heads), (&mut k, groups)] {
            for (i, pair) in data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let pos = old + i / (count * width / 2);
                let power = (i % (width / 2)) as f64 / (width / 2) as f64;
                let (s, c) = (pos as f64 * kernels.kv.base.powf(-power)).sin_cos();
                let [a, b] = *pair;
                *pair = [a * c as f32 - b * s as f32, b * c as f32 + a * s as f32];
            }
        }
        cache[old * stride..plane].copy_from_slice(&k);
        cache[plane + old * stride..].copy_from_slice(&v);
        for (i, query) in q.chunks_exact(width).enumerate() {
            let group = i % heads / (heads / groups);
            let start = |j: usize| j * stride + group * width;
            let logits: Vec<_> = (0..=old + i / heads)
                .map(|j| {
                    query
                        .iter()
                        .zip(&cache[start(j)..])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * kernels.kv.scale
                })
                .collect();
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<_> = logits.iter().map(|x| (x - max).exp()).collect();
            let sum = weights.iter().sum::<f32>();
            for col in 0..width {
                let expected = weights
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w * cache[plane + start(j) + col])
                    .sum::<f32>()
                    / sum;
                let actual = got[i * width + col];
                // Flash rounds rotated Q/K, V and softmax weights to half.
                let tolerance = if tokens >= 64 && width == 64 {
                    1e-3
                } else {
                    1e-5
                };
                assert!(
                    (actual - expected).abs() < tolerance || (actual.is_nan() && expected.is_nan()),
                    "prefix {old} tokens {tokens} width {width} query {i} col {col}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn grouped_products_scatter_every_pair_including_partial_tiles() {
        // Cross a chunk boundary with skewed routes, one idle expert and tails.
        check_experts(347, 19, 137);
        // Vector loads with partial row and column tiles.
        check_experts(128, 68, 100);
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn selected_vectors_match_both_input_layouts() {
        check_experts(1, 1024, 512);
        check_experts(1, 512, 1024);
    }

    fn check_experts(tokens: usize, k: usize, n: usize) {
        let model =
            Granite::read(include_str!("../tests/tiny.txt"), &vec![0u8; 452 * 4][..]).unwrap();
        let mut device = Device::new().unwrap();
        let kernels = Kernels::new(&model, &device).unwrap();
        let stream = device.graph_stream().clone();
        let (choices, experts) = (3, 5);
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
                is_converted: false,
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
                is_converted: false,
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
