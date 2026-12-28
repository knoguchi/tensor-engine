use crate::{
    ir::{Op, scale},
    weights::Model,
};
use std::collections::HashMap;
use std::error::Error;
use std::io::Read;

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_ir::{
    BinaryOp::{Add, Mul},
    Cardinality, Dim, Graph, GraphBuilder, ShapeConstraint, TensorType, ValueId,
};
use tensor_engine_runtime::{Device, DeviceSession, execute};

type Result<T, E = TensorError> = std::result::Result<T, E>;

/// A Granite MoE model with tied embeddings and its portable graph.
pub struct Granite {
    model: Model,
    graph: Graph,
    execution: Graph,
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    kernels: Vec<(ValueId, Kernel)>,
}

impl Granite {
    /// Load model.txt and the corresponding little-endian F32 weight stream
    /// produced by the Granite exporter.
    pub fn read(metadata: &str, weights: impl Read) -> Result<Self, Box<dyn Error>> {
        let model = Model::read(metadata, weights)?;
        let graph = build(&model, false, &mut Vec::new())?;
        let mut kernels = Vec::new();
        let execution = build(&model, true, &mut kernels)?;
        Ok(Self {
            model,
            graph,
            execution,
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            kernels,
        })
    }

    /// The same graph can be serialized for the C API.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Bind immutable weights to one device. Reset the sequence to reuse
    /// resident weights for another prompt on this model.
    pub fn device_session<'a, D: Device>(&'a self, device: &'a mut D) -> DeviceGranite<'a, D> {
        DeviceGranite {
            sequence: self.session(),
            placement: None,
            device: DeviceSession::new(device),
            // This private session never changes models. A slot identifies
            // immutable contents for its full lifetime. Dynamic inputs follow
            // the weight prefix and have no keys.
            keys: (0..self.model.weights.len())
                .map(|i| Some((i as u128).to_le_bytes()))
                .collect(),
        }
    }

    /// Bind the session to CUDA with Granite-specific fused kernels.
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    pub fn cuda_session<'a>(
        &'a self,
        device: &'a mut tensor_engine_cuda::Device,
    ) -> Result<DeviceGranite<'a, tensor_engine_cuda::Device>> {
        let fusion = cuda::Kernels::new(self, device)?;
        let mut session = self.device_session(device);
        session.device.set_fusion(fusion);
        Ok(session)
    }

    /// Graph used for session profiling, with one output per KV update.
    pub fn session_graph(&self) -> &Graph {
        &self.execution
    }

    /// Start an independent sequence with an empty KV cache.
    pub fn session(&self) -> Session<'_> {
        Session {
            granite: self,
            cache: Cache::default(),
        }
    }
}

/// Sequence state. Weights and the graph are borrowed from the model.
pub struct Session<'a> {
    granite: &'a Granite,
    cache: Cache,
}

impl Session<'_> {
    /// Append a nonempty prompt or continuation and predict the next token.
    /// A failed step leaves the previous cache intact.
    pub fn step(&mut self, tokens: &[u32]) -> Result<u32> {
        step(self.granite, tokens, &mut self.cache, execute)
    }

    /// Number of tokens processed by successful steps.
    pub fn tokens(&self) -> usize {
        self.cache.tokens
    }
}

/// A sequence with a device cache scoped to one immutable model.
pub struct DeviceGranite<'a, D: Device> {
    sequence: Session<'a>,
    placement: Option<(usize, bool)>,
    device: DeviceSession<'a, D>,
    keys: Vec<Option<[u8; 16]>>,
}

impl<D: Device> DeviceGranite<'_, D> {
    /// Run one step with the given byte budget. Zero selects CPU execution.
    pub fn step(&mut self, tokens: &[u32], budget: usize) -> Result<u32> {
        // Prefill can amortize a whole matrix upload across many tokens.
        // On decode, avoid rotating the entire expert set through a small cache.
        let decode = tokens.len() == 1;
        if self.placement != Some((budget, decode)) {
            let model = &self.sequence.granite.model;
            let host = if decode && budget < std::mem::size_of_val(model.data.as_slice()) {
                model.host_experts(budget)
            } else {
                Vec::new()
            };
            self.device.set_host_inputs(host);
            self.placement = Some((budget, decode));
        }
        step(
            self.sequence.granite,
            tokens,
            &mut self.sequence.cache,
            |graph, inputs, outputs| {
                self.device
                    .execute(graph, inputs, &self.keys, outputs, budget)
            },
        )
    }

    /// Forget the sequence while keeping the weight cache.
    pub fn reset(&mut self) {
        self.sequence.cache = Cache::default();
    }

    pub fn tokens(&self) -> usize {
        self.sequence.tokens()
    }

    /// Enable per-node wall-clock timing. Disabled by default.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.device.set_profiling(enabled);
    }

    pub fn profile(&self) -> &[tensor_engine_runtime::OpProfile] {
        self.device.profile()
    }

    /// Logical bytes of weights held between steps.
    pub fn cached_bytes(&self) -> usize {
        self.device.cached_bytes()
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[path = "cuda.rs"]
mod cuda;

#[derive(Clone, Copy)]
#[cfg_attr(not(all(target_os = "linux", feature = "cuda")), allow(dead_code))]
enum Kernel {
    Composite(Op),
    Expert {
        x: ValueId,
        bank: ValueId,
        indices: ValueId,
        broadcast: bool,
    },
    ExpertResidual {
        residual: ValueId,
        down: ValueId,
        shares: ValueId,
        factor: f32,
    },
    Residual(ValueId, ValueId, f32),
}

/// Operators composed of the ones that the engine has.
struct Builder<'a> {
    graph: GraphBuilder,
    incremental: bool,
    kernels: &'a mut Vec<(ValueId, Kernel)>,
    model: &'a Model,
    weights: HashMap<&'a str, ValueId>,
}

impl Builder<'_> {
    fn weight(&self, name: &str) -> ValueId {
        self.weights[name]
    }

    fn composite(&mut self, op: Op) -> Result<ValueId> {
        let id = op.lower(&mut self.graph)?;
        self.kernels.push((id, Kernel::Composite(op)));
        Ok(id)
    }

    fn residual(&mut self, x: ValueId, h: ValueId, factor: f64) -> Result<ValueId> {
        let scaled = scale(&mut self.graph, h, factor)?;
        let id = self.graph.binary(Add, x, scaled)?;
        self.kernels
            .push((id, Kernel::Residual(x, h, factor as f32)));
        Ok(id)
    }

    fn rms_norm(&mut self, x: ValueId, weight: &str) -> Result<ValueId> {
        self.composite(Op::RmsNorm {
            x,
            weight: self.weight(weight),
            width: self.model.size("embedding"),
            epsilon: self.model.parameter("rms_epsilon"),
        })
    }

    fn rope(&mut self, x: ValueId, rank: usize, angles: &Angles) -> Result<ValueId> {
        self.composite(Op::Rope {
            x,
            rank,
            cos: angles.cos,
            sin: angles.sin,
            minus_sin: angles.minus_sin,
        })
    }

    /// Returns the result, and the keys and values of the new tokens.
    fn attention(
        &mut self,
        layer: usize,
        x: ValueId,
        old: (ValueId, ValueId),
        mask: ValueId,
        angles: &Angles,
    ) -> Result<(ValueId, (ValueId, ValueId))> {
        let kv_heads = self.model.size("kv_heads");
        let groups = self.model.size("heads") / kv_heads;
        let name = |kind| format!("blk.{layer}.attn_{kind}.weight");

        // [kv_heads, groups, tokens, head]
        let q = self.graph.matmul(x, self.weight(&name("q")))?;
        let q = self.graph.reshape(
            q,
            [
                Dim::Same(0),
                Dim::Fixed(kv_heads),
                Dim::Fixed(groups),
                Dim::Infer,
            ],
        )?;
        let q = self.graph.transpose(q, [1, 2, 0, 3])?;
        let q = self.rope(q, 4, angles)?;

        // [kv_heads, tokens, head]
        let mut split_heads = |kind| {
            let x = self.graph.matmul(x, self.weight(&name(kind)))?;
            let x = self
                .graph
                .reshape(x, [Dim::Same(0), Dim::Fixed(kv_heads), Dim::Infer])?;
            if self.incremental && kind == "v" {
                Ok(x)
            } else {
                self.graph.transpose(x, [1, 0, 2])
            }
        };
        let (k, v) = (split_heads("k")?, split_heads("v")?);
        let k = self.rope(k, 3, angles)?;
        let g = &mut self.graph;
        let scale = self.model.parameter("attention_scale");
        let (mixed, new) = if self.incremental {
            // Store each projection in token order. Attention can transpose
            // the combined keys directly into its dot-product layout.
            let k = g.transpose(k, [1, 0, 2])?;

            let keys = g.concat(old.0, k, 0)?;
            let values = g.concat(old.1, v, 0)?;
            let keys = g.transpose(keys, [1, 2, 0])?;
            let values = g.transpose(values, [1, 0, 2])?;
            (
                crate::ir::attention(g, q, keys, values, mask, scale)?,
                (k, v),
            )
        } else {
            let keys = g.concat(old.0, k, 1)?;
            let values = g.concat(old.1, v, 1)?;
            (
                Op::Attention {
                    query: q,
                    keys,
                    values,
                    mask,
                    scale,
                }
                .lower(g)?,
                (k, v),
            )
        };
        let mixed = g.transpose(mixed, [2, 0, 1, 3])?;
        let mixed = g.reshape(mixed, [Dim::Same(0), Dim::Infer])?;
        let result = g.matmul(mixed, self.weights[name("output").as_str()])?;
        Ok((result, new))
    }

    fn expert_product(
        &mut self,
        x: ValueId,
        name: &str,
        indices: ValueId,
        broadcast: bool,
    ) -> Result<ValueId> {
        let bank = self.weight(name);
        let matrices = self.graph.gather(bank, indices, 0)?;
        let product = self.graph.matmul(x, matrices)?;
        self.kernels.push((
            product,
            Kernel::Expert {
                x,
                bank,
                indices,
                broadcast,
            },
        ));
        Ok(product)
    }

    /// Mixture of experts and the skip connection around the feed-forward block.
    fn experts(
        &mut self,
        layer: usize,
        x: ValueId,
        residual: ValueId,
        factor: f64,
    ) -> Result<ValueId> {
        let used = self.model.size("experts_used");
        let name = |kind| format!("blk.{layer}.ffn_{kind}.weight");

        let logits = self.graph.matmul(x, self.weight(&name("gate_inp")))?;
        let selected = self.graph.top_k_indices(logits, used)?;
        let shares = self.graph.top_k_values(logits, used)?;
        let shares = self.graph.softmax(shares)?;
        let one = Dim::Fixed(1);
        let shares = self
            .graph
            .reshape(shares, [Dim::Same(0), Dim::Same(1), one, one])?;

        // [tokens, experts used, 1, features]
        let x = self
            .graph
            .reshape(x, [Dim::Same(0), one, one, Dim::Same(1)])?;
        let gate = self.expert_product(x, &name("gate_exps"), selected, true)?;
        let up = self.expert_product(x, &name("up_exps"), selected, true)?;
        let hidden = self.composite(Op::SiluMul { gate, up })?;
        let down = self.expert_product(hidden, &name("down_exps"), selected, false)?;
        let g = &mut self.graph;
        let weighted = g.binary(Mul, down, shares)?;
        let sum = g.reduce_sum(weighted, 1)?;
        let sum = g.reshape(sum, [Dim::Same(0), Dim::Infer])?;
        let scaled = scale(g, sum, factor)?;
        let result = g.binary(Add, residual, scaled)?;
        self.kernels.push((
            result,
            Kernel::ExpertResidual {
                residual,
                down,
                shares,
                factor: factor as f32,
            },
        ));
        Ok(result)
    }
}

struct Angles {
    cos: ValueId,
    sin: ValueId,
    minus_sin: ValueId,
}

/// Inputs: the weights in file order, tokens [n], cos and sin [n, head / 2,
/// 1], mask [n, all tokens], position of the last token [1], and the cache
/// [2 * layers, kv_heads, old tokens, head], with the keys and the values of
/// every layer in turn.
///
/// Outputs: the next token [1, 1], and the cache for all tokens.
fn build(model: &Model, incremental: bool, kernels: &mut Vec<(ValueId, Kernel)>) -> Result<Graph> {
    let mut graph = GraphBuilder::new();
    let weights = model
        .weights
        .iter()
        .map(|weight| {
            let ty = TensorType {
                dtype: DType::Float32,
                shape: ShapeConstraint::Fixed(weight.shape.clone()),
            };
            (weight.name.as_str(), graph.input(ty, Cardinality::Shared))
        })
        .collect();
    let mut input = |dtype| {
        let shape = ShapeConstraint::Unknown;
        graph.input(TensorType { dtype, shape }, Cardinality::PerRow)
    };
    let tokens = input(DType::UInt32);
    let (cos, sin) = (input(DType::Float32), input(DType::Float32));
    let mask = input(DType::Float32);
    let last = input(DType::UInt32);
    let cache: Vec<_> = (0..if incremental {
        2 * model.size("layers")
    } else {
        1
    })
        .map(|_| input(DType::Float32))
        .collect();

    let mut b = Builder {
        incremental,
        kernels,
        graph,
        model,
        weights,
    };
    let minus_sin = scale(&mut b.graph, sin, -1.0)?;
    let angles = Angles {
        cos,
        sin,
        minus_sin,
    };
    let residual_scale = model.parameter("residual_scale");

    // The embeddings are the columns of the matrix that gives the logits.
    let embeddings = b.weight("token_embd.weight");
    let x = b.graph.gather(embeddings, tokens, 1)?;
    let x = b.graph.transpose(x, [1, 0])?;
    let mut x = scale(&mut b.graph, x, model.parameter("embedding_scale"))?;
    let mut new_parts = Vec::new();
    for layer in 0..model.size("layers") {
        let mut part = |index| {
            if incremental {
                return Ok(cache[index]);
            }
            let part = b.graph.slice(cache[0], 0, index, 1)?;
            b.graph
                .reshape(part, [Dim::Same(1), Dim::Same(2), Dim::Same(3)])
        };
        let old = (part(2 * layer)?, part(2 * layer + 1)?);
        let h = b.rms_norm(x, &format!("blk.{layer}.attn_norm.weight"))?;
        let (h, new) = b.attention(layer, h, old, mask, &angles)?;
        x = b.residual(x, h, residual_scale)?;
        let h = b.rms_norm(x, &format!("blk.{layer}.ffn_norm.weight"))?;
        x = b.experts(layer, h, x, residual_scale)?;
        for part in [new.0, new.1] {
            if incremental {
                new_parts.push(part);
                continue;
            }
            let dims = [Dim::Fixed(1), Dim::Same(0), Dim::Same(1), Dim::Same(2)];
            new_parts.push(b.graph.reshape(part, dims)?);
        }
    }
    let x = b.graph.gather(x, last, 0)?;
    let x = b.rms_norm(x, "output_norm.weight")?;
    // `logit_scale` divides all logits, which does not change the largest.
    let logits = b.graph.matmul(x, embeddings)?;
    let next = b.graph.top_k_indices(logits, 1)?;

    if incremental {
        new_parts.insert(0, next);
        return b.graph.finish(new_parts);
    }
    // Joining neighbours copies each part only a few times.
    while new_parts.len() > 1 {
        new_parts = new_parts
            .chunks(2)
            .map(|parts| match *parts {
                [first, second] => b.graph.concat(first, second, 0),
                _ => Ok(parts[0]),
            })
            .collect::<Result<_>>()?;
    }
    let cache = b.graph.concat(cache[0], new_parts[0], 2)?;
    b.graph.finish([next, cache])
}

#[derive(Default)]
struct Cache {
    tokens: usize,
    parts: Vec<Vec<f32>>,
}

fn step(
    granite: &Granite,
    tokens: &[u32],
    cache: &mut Cache,
    run: impl FnOnce(
        &tensor_engine_ir::ResolvedGraph<'_>,
        &[TensorBatch<'_>],
        &mut [TensorBatchOutput<'_>],
    ) -> Result<()>,
) -> Result<u32> {
    if tokens.is_empty() {
        return Err(TensorError::new(
            tensor_engine_core::ErrorCode::InvalidBuffer,
            "empty token sequence",
        ));
    }
    let Granite {
        model,
        execution: graph,
        ..
    } = granite;
    let kv_heads = model.size("kv_heads");
    let head = model.size("embedding") / model.size("heads");
    let (n, old) = (tokens.len(), cache.tokens);
    let all = old + n;

    let angles: Vec<f64> = (old..all)
        .flat_map(|position| {
            (0..head / 2).map(move |pair| (position, pair as f64 * 2.0 / head as f64))
        })
        .map(|(position, power)| position as f64 * model.parameter("rope_base").powf(-power))
        .collect();
    let cos: Vec<_> = angles.iter().map(|angle| angle.cos() as f32).collect();
    let sin: Vec<_> = angles.iter().map(|angle| angle.sin() as f32).collect();
    let mask: Vec<_> = (old..all)
        .flat_map(|to| (0..all).map(move |from| if from <= to { 0.0 } else { f32::NEG_INFINITY }))
        .collect();
    let last = [n as u32 - 1];

    let input = |shape: &[usize], dtype, data| TensorBatch {
        descriptor: TensorDescriptor::new(dtype, shape),
        data,
        rows: 1,
        is_constant: true,
    };
    let mut inputs: Vec<_> = model
        .weights
        .iter()
        .map(|weight| {
            let len = weight.shape.iter().product::<usize>();
            let data = &model.data[weight.position..][..len];
            input(&weight.shape, DType::Float32, BufferView::from_slice(data))
        })
        .collect();
    inputs.extend([
        input(&[n], DType::UInt32, BufferView::from_slice(tokens)),
        input(
            &[n, head / 2, 1],
            DType::Float32,
            BufferView::from_slice(&cos),
        ),
        input(
            &[n, head / 2, 1],
            DType::Float32,
            BufferView::from_slice(&sin),
        ),
        input(&[n, all], DType::Float32, BufferView::from_slice(&mask)),
        input(&[1], DType::UInt32, BufferView::from_slice(&last)),
    ]);
    cache.parts.resize_with(2 * model.size("layers"), Vec::new);
    for part in &cache.parts {
        inputs.push(input(
            &[old, kv_heads, head],
            DType::Float32,
            BufferView::from_slice(part),
        ));
    }
    let types: Vec<_> = inputs
        .iter()
        .map(|input| input.descriptor.clone())
        .collect();
    let resolved = graph.resolve(&types)?;
    let mut next = [0u32];
    let mut delta = vec![vec![0f32; n * kv_heads * head]; cache.parts.len()];
    let mut outputs: Vec<_> = std::iter::once(MutableBufferView::from_slice(&mut next))
        .chain(
            delta
                .iter_mut()
                .map(|part| MutableBufferView::from_slice(part)),
        )
        .zip(resolved.output_descriptors())
        .map(|(data, descriptor)| TensorBatchOutput {
            descriptor: descriptor.clone(),
            data,
            rows: 1,
        })
        .collect();
    run(&resolved, &inputs, &mut outputs)?;
    drop(outputs);
    // Commit only after every output succeeded. Capacity grows geometrically.
    for (part, mut tail) in cache.parts.iter_mut().zip(delta) {
        if part.is_empty() {
            *part = tail;
        } else {
            part.append(&mut tail);
        }
    }
    cache.tokens = all;
    Ok(next[0])
}
