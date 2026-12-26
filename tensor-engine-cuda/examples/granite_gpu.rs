//! Runs a Granite MoE language model on the GPU, as a test of the graph operators
//! on a complete model. The same as the CPU example in `tensor-engine-runtime`,
//! but the weights stay in the device cache between steps.
//!
//! ```text
//! python3 export.py granite-3.1-1b-a400m-instruct-Q8_0.gguf model
//! cargo run --release --example granite -- model 40 1318 18926 432 971
//! ```
//!
//! The arguments after the directory are the number of tokens to generate
//! and the tokens of the prompt. The graph is also written to `graph.txt`
//! in the directory, for `tensor-engine/examples/granite.c`. The engine knows nothing about the model:
//! its structure is the graph built here. One execution computes
//! `(next token, new cache) = step(weights, tokens, cache)`.

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::time::Instant;

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, Q8Block, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_cuda::CachedDevice;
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

    /// Attention over blocks of the cache. `caches[i]` holds the keys and values of
    /// block `i` before the step. The new tokens are appended to the blocks they
    /// fall in, and the blocks keep their state. Scores are joined across blocks,
    /// so the keys and values of a block are never copied.
    fn attention(
        &mut self,
        layer: usize,
        x: ValueId,
        caches: &[(ValueId, ValueId)],
        plan: &Plan,
        mask: ValueId,
        angles: &Angles,
    ) -> Result<ValueId> {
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

        // Each block takes the new tokens that fall in it, and keeps the result.
        let mut used = Vec::new();
        for (index, &(old_k, old_v)) in caches.iter().enumerate() {
            let (k_use, v_use) = match plan.pieces.iter().find(|piece| piece.0 == index) {
                Some(&(_, at, count)) => {
                    let new_k = self.graph.slice(k, 1, at, count)?;
                    let new_v = self.graph.slice(v, 1, at, count)?;
                    let grown_k = self.graph.concat(old_k, new_k, 1)?;
                    let grown_v = self.graph.concat(old_v, new_v, 1)?;
                    self.graph.state(old_k, grown_k)?;
                    self.graph.state(old_v, grown_v)?;
                    (grown_k, grown_v)
                }
                None => {
                    let kept = [Dim::Same(0), Dim::Same(1), Dim::Same(2)];
                    let kept_k = self.graph.reshape(old_k, kept)?;
                    let kept_v = self.graph.reshape(old_v, kept)?;
                    self.graph.state(old_k, kept_k)?;
                    self.graph.state(old_v, kept_v)?;
                    (old_k, old_v)
                }
            };
            used.push((k_use, v_use));
        }

        let mixed = self.graph.attention(q, mask, used)?;
        let mixed = self.graph.transpose(mixed, [2, 0, 1, 3])?;
        let mixed = self.graph.reshape(mixed, [Dim::Same(0), Dim::Infer])?;
        self.graph
            .matmul(mixed, self.weights[name("output").as_str()])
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

/// Inputs: the weights in file order, tokens [n], cos and sin [n, head / 2,
/// 1], mask [n, all tokens], position of the last token [1], and the cache
/// [2 * layers, kv_heads, old tokens, head], with the keys and the values of
/// every layer in turn.
///
/// Outputs: the next token [1, 1], and the cache for all tokens.
/// Where the new tokens of a step go. `lens` are the rows of each block after the
/// step, and `pieces` are (block, first new token, count) for each block that gets rows.
struct Plan {
    lens: Vec<usize>,
    pieces: Vec<(usize, usize, usize)>,
}

fn plan_step(before: &[usize], n: usize, size: usize) -> Plan {
    let mut lens = before.to_vec();
    let mut pieces = Vec::new();
    let (mut at, mut left) = (0, n);
    if let Some(index) = lens.len().checked_sub(1).filter(|&i| lens[i] < size) {
        let take = (size - lens[index]).min(left);
        lens[index] += take;
        pieces.push((index, at, take));
        at += take;
        left -= take;
    }
    while left > 0 {
        let take = size.min(left);
        lens.push(take);
        pieces.push((lens.len() - 1, at, take));
        at += take;
        left -= take;
    }
    Plan { lens, pieces }
}

/// Constant tables for every position below `context`. A step slices its rows,
/// so the host sends only the tokens.
struct Tables {
    cos: Vec<f32>,
    sin: Vec<f32>,
    mask: Vec<f32>,
    positions: Vec<u32>,
    context: usize,
}

impl Tables {
    fn new(model: &Model, context: usize) -> Self {
        let head = model.size("embedding") / model.size("heads");
        let angles: Vec<f64> = (0..context)
            .flat_map(|position| {
                (0..head / 2).map(move |pair| (position, pair as f64 * 2.0 / head as f64))
            })
            .map(|(position, power)| position as f64 * model.parameter("rope_base").powf(-power))
            .collect();
        Self {
            cos: angles.iter().map(|angle| angle.cos() as f32).collect(),
            sin: angles.iter().map(|angle| angle.sin() as f32).collect(),
            mask: (0..context)
                .flat_map(|to| {
                    (0..context).map(move |from| if from <= to { 0.0 } else { f32::NEG_INFINITY })
                })
                .collect(),
            positions: (0..context as u32).collect(),
            context,
        }
    }
}

/// The graph of one step. Inputs: the weights; the tokens, angles, mask and last
/// position; then the keys and values of each block and layer, in that order, as
/// the blocks were before the step.
fn build(model: &Model, plan: &Plan, old: usize, n: usize, context: usize) -> Result<Graph> {
    let all = old + n;
    let head = model.size("embedding") / model.size("heads");
    let mut graph = GraphBuilder::new();
    let weights = model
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
    let mut table = |dtype, shape: Vec<usize>| {
        let ty = TensorType {
            dtype,
            shape: ShapeConstraint::Fixed(shape),
        };
        graph.input(ty, Cardinality::Shared)
    };
    let cos_table = table(DType::Float32, vec![context, head / 2, 1]);
    let sin_table = table(DType::Float32, vec![context, head / 2, 1]);
    let mask_table = table(DType::Float32, vec![context, context]);
    let positions = table(DType::UInt32, vec![context]);
    let mut input = |dtype| {
        let shape = ShapeConstraint::Unknown;
        graph.input(TensorType { dtype, shape }, Cardinality::PerRow)
    };
    let tokens = input(DType::UInt32);
    let layers = model.size("layers");
    let mut blocks: Vec<Vec<(ValueId, ValueId)>> = Vec::new();
    for _ in &plan.lens {
        let mut layer_inputs = Vec::new();
        for _ in 0..layers {
            let k = input(DType::Float32);
            let v = input(DType::Float32);
            layer_inputs.push((k, v));
        }
        blocks.push(layer_inputs);
    }

    let mut b = Builder {
        graph,
        model,
        weights,
    };
    // The rows of this step are the positions old..all. `last` is the position of
    // the last token.
    let cos = b.graph.slice(cos_table, 0, old, n)?;
    let sin = b.graph.slice(sin_table, 0, old, n)?;
    let mask = b.graph.slice(mask_table, 0, old, n)?;
    let mask = b.graph.slice(mask, 1, 0, all)?;
    let last = b.graph.slice(positions, 0, n - 1, 1)?;
    let angles = Angles { cos, sin };
    let residual_scale = model.parameter("residual_scale");

    let embeddings = b.weight("token_embd.weight");
    let x = b.graph.gather(embeddings, tokens, 1)?;
    let x = b.graph.transpose(x, [1, 0])?;
    let mut x = b.scale(x, model.parameter("embedding_scale"))?;
    for layer in 0..layers {
        let caches: Vec<_> = blocks.iter().map(|block| block[layer]).collect();
        let h = b.rms_norm(x, &format!("blk.{layer}.attn_norm.weight"))?;
        let h = b.attention(layer, h, &caches, plan, mask, &angles)?;
        let h = b.scale(h, residual_scale)?;
        x = b.graph.binary(Add, x, h)?;
        let h = b.rms_norm(x, &format!("blk.{layer}.ffn_norm.weight"))?;
        let h = b.experts(layer, h)?;
        let h = b.scale(h, residual_scale)?;
        x = b.graph.binary(Add, x, h)?;
    }
    let x = b.graph.gather(x, last, 0)?;
    let x = b.rms_norm(x, "output_norm.weight")?;
    // `logit_scale` divides all logits, which does not change the largest. The
    // logits use the Q8_0 copy of the embeddings, which reads a quarter of the bytes.
    let logits = b.graph.matmul(x, b.weight("output.weight"))?;
    let next = b.graph.top_k_indices(logits, 1)?;
    b.graph.finish([next])
}

const SESSION: u64 = 1;

/// Runs one step on the device. The blocks of the cache are the state of the
/// session, so only the tokens, positions and block lengths go to the device.
fn step(
    device: &mut CachedDevice,
    model: &Model,
    tables: &Tables,
    lens: &mut Vec<usize>,
    tokens: &[u32],
    size: usize,
) -> Result<u32> {
    let kv_heads = model.size("kv_heads");
    let head = model.size("embedding") / model.size("heads");
    let layers = model.size("layers");
    let old: usize = lens.iter().sum();
    let n = tokens.len();
    let plan = plan_step(lens, n, size);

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
            if weight.q8 {
                let blocks = &model.blocks[weight.position..][..len / 32];
                input(&weight.shape, DType::Q8_0, BufferView::from_slice(blocks))
            } else {
                let data = &model.data[weight.position..][..len];
                input(&weight.shape, DType::Float32, BufferView::from_slice(data))
            }
        })
        .collect();
    let weights = inputs.len();
    let context = tables.context;
    inputs.extend([
        input(
            &[context, head / 2, 1],
            DType::Float32,
            BufferView::from_slice(&tables.cos),
        ),
        input(
            &[context, head / 2, 1],
            DType::Float32,
            BufferView::from_slice(&tables.sin),
        ),
        input(
            &[context, context],
            DType::Float32,
            BufferView::from_slice(&tables.mask),
        ),
        input(
            &[context],
            DType::UInt32,
            BufferView::from_slice(&tables.positions),
        ),
        input(&[n], DType::UInt32, BufferView::from_slice(tokens)),
    ]);
    // A block that is new has no rows yet. The session supplies the rest.
    for index in 0..plan.lens.len() {
        let before = lens.get(index).copied().unwrap_or(0);
        for _ in 0..2 * layers {
            inputs.push(input(
                &[kv_heads, before, head],
                DType::Float32,
                BufferView::from_slice::<f32>(&[]),
            ));
        }
    }

    // The weights are the first inputs. Each one keeps its position as its cache key.
    let keys: Vec<Option<[u8; 16]>> = (0..inputs.len())
        .map(|i| {
            (i < weights + 4).then(|| {
                let mut key = [0u8; 16];
                key[..8].copy_from_slice(&(i as u64).to_le_bytes());
                key
            })
        })
        .collect();
    let types: Vec<_> = inputs
        .iter()
        .map(|input| input.descriptor.clone())
        .collect();
    let graph = build(model, &plan, old, n, context)?;
    let resolved = graph.resolve(&types)?;
    let mut next = [0u32];
    let mut outputs = [TensorBatchOutput {
        descriptor: resolved.output_descriptors()[0].clone(),
        data: MutableBufferView::from_slice(&mut next),
        rows: 1,
    }];
    device.execute_session(SESSION, &resolved, &inputs, &keys, &mut outputs)?;
    drop(outputs);
    *lens = plan.lens;
    Ok(next[0])
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [directory, count, prompt @ ..] = arguments.as_slice() else {
        return Err("usage: granite_gpu <directory> <count> <token>...".into());
    };
    let count: usize = count.parse()?;
    let mut tokens: Vec<u32> = prompt.iter().map(|x| x.parse()).collect::<Result<_, _>>()?;
    // Tokens per block of the cache. GRANITE_BLOCK changes it, for tests.
    let size: usize = std::env::var("GRANITE_BLOCK")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(1024);

    // Positions the tables cover. GRANITE_CONTEXT changes it.
    let context: usize = std::env::var("GRANITE_CONTEXT")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(4096);

    let model = Model::load(directory)?;
    let tables = Tables::new(&model, context);
    // The weights of the model stay in device memory between steps.
    let mut device = CachedDevice::with_limit(0, 8 << 30)?;
    let mut lens = Vec::new();
    let mut result = Vec::new();
    let mut times = Vec::new();
    for _ in 0..count {
        let start = Instant::now();
        let total: usize = lens.iter().sum::<usize>() + tokens.len();
        if total > context {
            return Err(format!("the context has {context} positions; set GRANITE_CONTEXT").into());
        }
        let next = step(&mut device, &model, &tables, &mut lens, &tokens, size)?;
        times.push(start.elapsed().as_secs_f64());
        result.push(next);
        tokens = vec![next];
    }
    device.release_session(SESSION);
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
