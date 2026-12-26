//! Runs a Granite MoE language model on the GPU with fixed shapes, so that a
//! decode step can be replayed as a CUDA graph.
//!
//! The cache of each layer has a capacity that grows in buckets of
//! `GRANITE_BUCKET` tokens (default 256). A step with `n` new tokens at capacity
//! `c` is one graph. Its inputs are pinned device values, refreshed before each
//! step; its outputs are the next token and the keys and values of the new
//! tokens, which are copied into the cache after the step. The first step of
//! each shape runs eagerly and is then captured.
//!
//! ```text
//! cargo run --release --example granite_graph -- model 40 1318 18926 432 971
//! ```
//!
//! The arguments after the directory are the number of tokens to generate
//! and the tokens of the prompt.

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::time::Instant;

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, Q8Block, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_cuda::{CachedDevice, Step};
use tensor_engine_ir::{
    BinaryOp::{Add, Mul},
    Cardinality, Dim, Graph, GraphBuilder, ShapeConstraint, TensorType, ValueId,
};

type Result<T, E = TensorError> = std::result::Result<T, E>;

struct Weight {
    name: String,
    /// In blocks of `Q8Block` if `q8`, else in `f32` values.
    position: usize,
    q8: bool,
    shape: Vec<usize>,
}

struct Model {
    parameters: HashMap<String, f64>,
    weights: Vec<Weight>,
    data: Vec<f32>,
    blocks: Vec<Q8Block>,
}

impl Model {
    fn load(directory: &str) -> Result<Self, Box<dyn Error>> {
        let mut parameters = HashMap::new();
        let mut weights = Vec::new();
        for line in fs::read_to_string(format!("{directory}/model.txt"))?.lines() {
            let words: Vec<_> = line.split(' ').collect();
            if words[0] == "parameter" {
                parameters.insert(words[1].to_owned(), words[2].parse()?);
            } else {
                weights.push(Weight {
                    name: words[1].to_owned(),
                    position: words[2].parse()?,
                    q8: words[3] == "q8",
                    shape: words[4..]
                        .iter()
                        .map(|dim| dim.parse())
                        .collect::<Result<_, _>>()?,
                });
            }
        }
        let bytes = fs::read(format!("{directory}/weights.bin"))?;
        let data = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect();
        let blocks = fs::read(format!("{directory}/weights_q8.bin"))?
            .chunks_exact(34)
            .map(|c| Q8Block {
                scale: [c[0], c[1]],
                values: std::array::from_fn(|i| c[2 + i] as i8),
            })
            .collect();
        Ok(Self {
            parameters,
            weights,
            data,
            blocks,
        })
    }

    fn parameter(&self, name: &str) -> f64 {
        self.parameters[name]
    }

    fn size(&self, name: &str) -> usize {
        self.parameter(name) as usize
    }
}

/// Operators composed of the ones that the engine has.
struct Builder<'a> {
    graph: GraphBuilder,
    model: &'a Model,
    weights: HashMap<&'a str, ValueId>,
}

impl Builder<'_> {
    fn weight(&self, name: &str) -> ValueId {
        self.weights[name]
    }

    fn scale(&mut self, x: ValueId, factor: f64) -> Result<ValueId> {
        let factor = self.graph.scalar(DType::Float32, factor)?;
        self.graph.binary(Mul, x, factor)
    }

    /// `x` is [tokens, embedding].
    fn rms_norm(&mut self, x: ValueId, weight: &str) -> Result<ValueId> {
        let epsilon = self.model.parameter("rms_epsilon");
        let weight = self.weight(weight);
        self.graph.rms_norm(x, weight, epsilon)
    }

    /// Rotates each pair of adjacent elements. The last axis of `x` is that
    /// of a head, the one before it that of the tokens.
    fn rope(&mut self, x: ValueId, angles: &Angles) -> Result<ValueId> {
        self.graph.rope(x, angles.cos, angles.sin)
    }

    /// One attention layer over the cache of this layer, `cache` = (keys, values)
    /// of [kv_heads, rows, head], and the new tokens. Returns the output, and the
    /// keys and values of the new tokens, [kv_heads, tokens, head], which the
    /// caller appends to the cache after the step.
    fn attention(
        &mut self,
        layer: usize,
        x: ValueId,
        cache: (ValueId, ValueId),
        mask: ValueId,
        angles: &Angles,
    ) -> Result<(ValueId, ValueId, ValueId)> {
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
        let q = self.rope(q, angles)?;
        // The scale of the scores, put on the query.
        let factor = self.model.parameter("attention_scale");
        let q = self.scale(q, factor)?;

        // [kv_heads, tokens, head]
        let mut split_heads = |kind| {
            let x = self.graph.matmul(x, self.weight(&name(kind)))?;
            let x = self
                .graph
                .reshape(x, [Dim::Same(0), Dim::Fixed(kv_heads), Dim::Infer])?;
            self.graph.transpose(x, [1, 0, 2])
        };
        let (k, v) = (split_heads("k")?, split_heads("v")?);
        let k = self.rope(k, angles)?;

        // The cache and the new tokens are two blocks of the scores: nothing is copied.
        let mixed = self.graph.attention(q, mask, vec![cache, (k, v)])?;
        let mixed = self.graph.transpose(mixed, [2, 0, 1, 3])?;
        let mixed = self.graph.reshape(mixed, [Dim::Same(0), Dim::Infer])?;
        let out = self
            .graph
            .matmul(mixed, self.weights[name("output").as_str()])?;
        Ok((out, k, v))
    }

    /// Mixture of experts. `x` is [tokens, embedding].
    fn experts(&mut self, layer: usize, x: ValueId) -> Result<ValueId> {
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
        let mut expert = |x, kind| {
            let matrices = self.weight(&name(kind));
            let matrices = self.graph.gather(matrices, selected, 0)?;
            self.graph.matmul(x, matrices)
        };
        let (gate, up) = (expert(x, "gate_exps")?, expert(x, "up_exps")?);
        let hidden = self.graph.silu_mul(gate, up)?;
        let matrices = self.weight(&name("down_exps"));
        let g = &mut self.graph;
        let matrices = g.gather(matrices, selected, 0)?;
        let down = g.matmul(hidden, matrices)?;
        let weighted = g.binary(Mul, down, shares)?;
        let sum = g.reduce_sum(weighted, 1)?;
        g.reshape(sum, [Dim::Same(0), Dim::Infer])
    }
}

struct Angles {
    cos: ValueId,
    sin: ValueId,
}

/// A key for a pinned value: its kind, and two numbers its shape depends on.
fn key(kind: u8, a: usize, b: usize) -> [u8; 16] {
    let mut key = [0u8; 16];
    key[0] = kind;
    key[1..9].copy_from_slice(&(a as u64).to_le_bytes());
    key[9..16].copy_from_slice(&(b as u64).to_le_bytes()[..7]);
    key
}

const TOKENS: u8 = 1;
const COS: u8 = 2;
const SIN: u8 = 3;
const MASK: u8 = 4;
const KEYS: u8 = 5;
const VALUES: u8 = 6;

/// The graph of one step: `n` new tokens on a cache of `capacity` rows per layer.
/// Inputs: the weights in file order; tokens [n]; cos and sin [n, head / 2, 1];
/// mask [n, capacity + n]; then the keys and values of each layer, [kv_heads,
/// capacity, head]. Outputs: the next token of each new position [n, 1], then the
/// keys and values of the new tokens of each layer, [kv_heads, n, head].
fn build(model: &Model, n: usize, capacity: usize) -> Result<Graph> {
    let head = model.size("embedding") / model.size("heads");
    let kv_heads = model.size("kv_heads");
    let layers = model.size("layers");
    let mut graph = GraphBuilder::new();
    let weights: HashMap<&str, ValueId> = model
        .weights
        .iter()
        .map(|weight| {
            let ty = TensorType {
                dtype: if weight.q8 {
                    DType::Q8_0
                } else {
                    DType::Float32
                },
                shape: ShapeConstraint::Fixed(weight.shape.clone()),
            };
            (weight.name.as_str(), graph.input(ty, Cardinality::Shared))
        })
        .collect();
    // The tokens are per row, so that the states of the step follow them.
    let tokens = graph.input(
        TensorType {
            dtype: DType::UInt32,
            shape: ShapeConstraint::Fixed(vec![n]),
        },
        Cardinality::PerRow,
    );
    let mut table = |dtype, shape: Vec<usize>| {
        let ty = TensorType {
            dtype,
            shape: ShapeConstraint::Fixed(shape),
        };
        graph.input(ty, Cardinality::Shared)
    };
    let cos = table(DType::Float32, vec![n, head / 2, 1]);
    let sin = table(DType::Float32, vec![n, head / 2, 1]);
    let mask = table(DType::Float32, vec![n, capacity + n]);
    let caches: Vec<_> = (0..2 * layers)
        .map(|_| table(DType::Float32, vec![kv_heads, capacity, head]))
        .collect();
    let mut b = Builder {
        graph,
        model,
        weights,
    };
    let angles = Angles { cos, sin };
    let residual_scale = model.parameter("residual_scale");

    let embeddings = b.weight("token_embd.weight");
    let x = b.graph.gather(embeddings, tokens, 1)?;
    let x = b.graph.transpose(x, [1, 0])?;
    let mut x = b.scale(x, model.parameter("embedding_scale"))?;
    let mut new_kv = Vec::new();
    for layer in 0..layers {
        let cache = (caches[2 * layer], caches[2 * layer + 1]);
        let h = b.rms_norm(x, &format!("blk.{layer}.attn_norm.weight"))?;
        let (h, k, v) = b.attention(layer, h, cache, mask, &angles)?;
        new_kv.extend([k, v]);
        let h = b.scale(h, residual_scale)?;
        x = b.graph.binary(Add, x, h)?;
        let h = b.rms_norm(x, &format!("blk.{layer}.ffn_norm.weight"))?;
        let h = b.experts(layer, h)?;
        let h = b.scale(h, residual_scale)?;
        x = b.graph.binary(Add, x, h)?;
    }
    let x = b.rms_norm(x, "output_norm.weight")?;
    // `logit_scale` divides all logits, which does not change the largest. The
    // logits use the Q8_0 copy of the embeddings.
    let logits = b.graph.matmul(x, b.weight("output.weight"))?;
    let next = b.graph.top_k_indices(logits, 1)?;
    let mut outputs = vec![next];
    outputs.extend(new_kv);
    b.graph.finish(outputs)
}

fn constant<'a>(data: &'a [f32], shape: &[usize]) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(data),
        rows: 1,
        is_constant: true,
    }
}

fn constant_q8<'a>(blocks: &'a [Q8Block], shape: &[usize]) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Q8_0, shape),
        data: BufferView::from_slice(blocks),
        rows: 1,
        is_constant: true,
    }
}

/// Keeps the caches and the steps of one model on the device.
struct Decoder<'m> {
    model: &'m Model,
    device: CachedDevice,
    bucket: usize,
    /// Rows per layer of the caches, and the tokens they hold.
    capacity: usize,
    len: usize,
    /// The captured steps, by (new tokens, capacity).
    steps: HashMap<(usize, usize), Step>,
    /// Zeros of the size of a cache. The caches are pinned, so the host never
    /// sends them; the inputs only need a buffer of the right size.
    zeros: Vec<f32>,
}

impl<'m> Decoder<'m> {
    fn new(model: &'m Model, device: CachedDevice, bucket: usize) -> Self {
        Self {
            model,
            device,
            bucket,
            capacity: 0,
            len: 0,
            steps: HashMap::new(),
            zeros: Vec::new(),
        }
    }

    /// Enlarges the caches to `capacity` rows, keeping the tokens they hold.
    fn grow(&mut self, capacity: usize) -> Result<()> {
        let layers = self.model.size("layers");
        let kv_heads = self.model.size("kv_heads");
        let head = self.model.size("embedding") / self.model.size("heads");
        // The captured steps refer to the old caches, so they go first.
        self.steps.clear();
        let zeros = vec![0f32; kv_heads * capacity * head];
        let shape = [kv_heads, capacity, head];
        for layer in 0..layers {
            for kind in [KEYS, VALUES] {
                self.device
                    .pin(key(kind, layer, capacity), &constant(&zeros, &shape))?;
                if self.capacity > 0 {
                    self.device.copy_pinned_rows(
                        key(kind, layer, self.capacity),
                        key(kind, layer, capacity),
                        0,
                        self.len,
                    )?;
                    self.device.unpin(key(kind, layer, self.capacity));
                }
            }
        }
        self.zeros = zeros;
        self.capacity = capacity;
        Ok(())
    }

    /// Runs `tokens` and returns the next token after the last of them.
    fn step(&mut self, tokens: &[u32]) -> Result<u32> {
        let n = tokens.len();
        let model = self.model;
        let head = model.size("embedding") / model.size("heads");
        let layers = model.size("layers");
        let kv_heads = model.size("kv_heads");
        let needed = self.len + n;
        if needed > self.capacity {
            let capacity = needed.div_ceil(self.bucket) * self.bucket;
            self.grow(capacity)?;
        }
        let capacity = self.capacity;
        let len = self.len;

        // What the host computes for the new positions: the rotation and the mask.
        let base = model.parameter("rope_base");
        let mut cos = Vec::with_capacity(n * head / 2);
        let mut sin = Vec::with_capacity(n * head / 2);
        for position in len..len + n {
            for pair in 0..head / 2 {
                let angle = position as f64 * base.powf(-(pair as f64 * 2.0 / head as f64));
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let mut mask = Vec::with_capacity(n * (capacity + n));
        for t in 0..n {
            for column in 0..capacity + n {
                let visible = if column < len {
                    true
                } else if column < capacity {
                    false
                } else {
                    column - capacity <= t
                };
                mask.push(if visible { 0.0 } else { f32::NEG_INFINITY });
            }
        }
        let token_data: Vec<u32> = tokens.to_vec();
        let token_shape = [n];
        let tokens_batch = || TensorBatch {
            descriptor: TensorDescriptor::new(DType::UInt32, &token_shape),
            data: BufferView::from_slice(&token_data),
            rows: 1,
            is_constant: false,
        };
        let cache_shape = [kv_heads, capacity, head];
        let cache_len = kv_heads * capacity * head;

        self.device.pin(key(TOKENS, n, 0), &tokens_batch())?;
        self.device
            .pin(key(COS, n, 0), &constant(&cos, &[n, head / 2, 1]))?;
        self.device
            .pin(key(SIN, n, 0), &constant(&sin, &[n, head / 2, 1]))?;
        self.device
            .pin(key(MASK, n, capacity), &constant(&mask, &[n, capacity + n]))?;

        let mut keys: Vec<Option<[u8; 16]>> = (0..model.weights.len())
            .map(|i| Some(key(0, i, 0)))
            .collect();
        keys.extend([
            Some(key(TOKENS, n, 0)),
            Some(key(COS, n, 0)),
            Some(key(SIN, n, 0)),
            Some(key(MASK, n, capacity)),
        ]);
        for layer in 0..layers {
            keys.push(Some(key(KEYS, layer, capacity)));
            keys.push(Some(key(VALUES, layer, capacity)));
        }

        let mut inputs: Vec<TensorBatch<'_>> = model
            .weights
            .iter()
            .map(|weight| {
                let len = weight.shape.iter().product::<usize>();
                if weight.q8 {
                    let blocks = &model.blocks[weight.position..][..len / 32];
                    constant_q8(blocks, &weight.shape)
                } else {
                    let data = &model.data[weight.position..][..len];
                    constant(data, &weight.shape)
                }
            })
            .collect();
        inputs.push(tokens_batch());
        inputs.push(constant(&cos, &[n, head / 2, 1]));
        inputs.push(constant(&sin, &[n, head / 2, 1]));
        inputs.push(constant(&mask, &[n, capacity + n]));
        for _ in 0..2 * layers {
            inputs.push(TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, &cache_shape),
                data: BufferView::from_slice(&self.zeros[..cache_len]),
                rows: 1,
                is_constant: true,
            });
        }

        let mut next = vec![0u32; n];
        let step = match self.steps.remove(&(n, capacity)) {
            // The captured graph reads the pinned inputs that were just refreshed.
            Some(step) => {
                self.device.replay_step(&step)?;
                step
            }
            None => {
                let graph = build(model, n, capacity)?;
                let types: Vec<_> = inputs
                    .iter()
                    .map(|input| input.descriptor.clone())
                    .collect();
                let resolved = graph.resolve(&types)?;
                let eager = self.device.eager_step(&resolved, &inputs, &keys)?;
                let recorded = self.device.capture_step(&resolved, &inputs, &keys)?;
                self.steps.insert((n, capacity), recorded);
                eager
            }
        };
        self.device.check_step(&step)?;
        let mut out = TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::UInt32, &[n, 1]),
            data: MutableBufferView::from_slice(&mut next),
            rows: 1,
        };
        self.device.step_download(&step, 0, &mut out)?;
        for layer in 0..layers {
            self.device
                .copy_step_rows(&step, 1 + 2 * layer, key(KEYS, layer, capacity), len, n)?;
            self.device.copy_step_rows(
                &step,
                2 + 2 * layer,
                key(VALUES, layer, capacity),
                len,
                n,
            )?;
        }
        // The step is kept for the next time its shape comes up.
        self.steps.entry((n, capacity)).or_insert(step);
        self.len += n;
        Ok(next[n - 1])
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [directory, count, prompt @ ..] = arguments.as_slice() else {
        return Err("usage: granite_graph <directory> <count> <token>...".into());
    };
    let count: usize = count.parse()?;
    let prompt: Vec<u32> = prompt.iter().map(|x| x.parse()).collect::<Result<_, _>>()?;
    let bucket: usize = std::env::var("GRANITE_BUCKET")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(256);
    let model = Model::load(directory)?;
    let mut decoder = Decoder::new(&model, CachedDevice::with_limit(0, 8 << 30)?, bucket);
    let mut result = Vec::new();
    let mut times = Vec::new();
    let mut tokens = prompt.clone();
    for _ in 0..count {
        let start = Instant::now();
        let next = decoder.step(&tokens)?;
        times.push(start.elapsed().as_secs_f64());
        result.push(next);
        tokens = vec![next];
    }
    println!("{result:?}");
    let decode = &times[1..];
    eprintln!(
        "prompt: {:.3} s for {} tokens; then {:.4} s per token",
        times[0],
        prompt.len(),
        decode.iter().sum::<f64>() / decode.len() as f64
    );
    Ok(())
}
