//! Runs a Granite MoE language model, as a test of the graph operators on a
//! complete model.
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
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_ir::{
    BinaryOp::{Add, Mul},
    Cardinality, Dim, Graph, GraphBuilder, ShapeConstraint, TensorType,
    UnaryOp::{Exp, Reciprocal, Sqrt},
    ValueId,
};
use tensor_engine_runtime::execute;

type Result<T, E = TensorError> = std::result::Result<T, E>;

struct Weight {
    name: String,
    position: usize,
    shape: Vec<usize>,
}

struct Model {
    parameters: HashMap<String, f64>,
    weights: Vec<Weight>,
    data: Vec<f32>,
}

impl Model {
    fn load(directory: &str, stream: bool) -> Result<Self, Box<dyn Error>> {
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
                    shape: words[3..]
                        .iter()
                        .map(|dim| dim.parse())
                        .collect::<Result<_, _>>()?,
                });
            }
        }
        let bytes = if stream {
            use std::io::Read;
            let n = weights
                .iter()
                .map(|w| w.shape.iter().product::<usize>())
                .sum::<usize>();
            let mut bytes = vec![0; n * 4];
            std::io::stdin().lock().read_exact(&mut bytes)?;
            bytes
        } else {
            fs::read(format!("{directory}/weights.bin"))?
        };
        let data = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect();
        Ok(Self {
            parameters,
            weights,
            data,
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
        let square = self.graph.binary(Mul, x, x)?;
        let sum = self.graph.reduce_sum(square, 1)?;
        let mean = self.scale(sum, 1.0 / self.model.parameter("embedding"))?;
        let epsilon = self
            .graph
            .scalar(DType::Float32, self.model.parameter("rms_epsilon"))?;
        let mean = self.graph.binary(Add, mean, epsilon)?;
        let root = self.graph.unary(Sqrt, mean)?;
        let factor = self.graph.unary(Reciprocal, root)?;
        let normal = self.graph.binary(Mul, x, factor)?;
        self.graph.binary(Mul, normal, self.weight(weight))
    }

    fn silu(&mut self, x: ValueId) -> Result<ValueId> {
        let negative = self.scale(x, -1.0)?;
        let exp = self.graph.unary(Exp, negative)?;
        let one = self.graph.scalar(DType::Float32, 1.0)?;
        let sum = self.graph.binary(Add, exp, one)?;
        let sigmoid = self.graph.unary(Reciprocal, sum)?;
        self.graph.binary(Mul, x, sigmoid)
    }

    /// Rotates each pair of adjacent elements. The last axis of `x` is that
    /// of a head, the one before it that of the tokens.
    fn rope(&mut self, x: ValueId, rank: usize, angles: &Angles) -> Result<ValueId> {
        let g = &mut self.graph;
        let mut pairs: Vec<_> = (0..rank - 1).map(Dim::Same).collect();
        pairs.extend([Dim::Infer, Dim::Fixed(2)]);
        let pairs = g.reshape(x, pairs)?;
        let first = g.slice(pairs, rank, 0, 1)?;
        let second = g.slice(pairs, rank, 1, 1)?;

        let a = g.binary(Mul, first, angles.cos)?;
        let b = g.binary(Mul, second, angles.minus_sin)?;
        let new_first = g.binary(Add, a, b)?;
        let a = g.binary(Mul, second, angles.cos)?;
        let b = g.binary(Mul, first, angles.sin)?;
        let new_second = g.binary(Add, a, b)?;

        let rotated = g.concat(new_first, new_second, rank)?;
        let mut shape: Vec<_> = (0..rank - 1).map(Dim::Same).collect();
        shape.push(Dim::Infer);
        g.reshape(rotated, shape)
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
            self.graph.transpose(x, [1, 0, 2])
        };
        let (k, v) = (split_heads("k")?, split_heads("v")?);
        let k = self.rope(k, 3, angles)?;
        let new = (k, v);
        let k = self.graph.concat(old.0, k, 1)?;
        let v = self.graph.concat(old.1, v, 1)?;

        let g = &mut self.graph;
        let one_group = [Dim::Same(0), Dim::Fixed(1), Dim::Same(1), Dim::Same(2)];
        let keys = g.transpose(k, [0, 2, 1])?;
        let keys = g.reshape(keys, one_group)?;
        let values = g.reshape(v, one_group)?;
        let scores = g.matmul(q, keys)?;
        let scale = self.model.parameter("attention_scale");
        let scores = self.scale(scores, scale)?;
        let g = &mut self.graph;
        let scores = g.binary(Add, scores, mask)?;
        let shares = g.softmax(scores)?;
        let mixed = g.matmul(shares, values)?;
        let mixed = g.transpose(mixed, [2, 0, 1, 3])?;
        let mixed = g.reshape(mixed, [Dim::Same(0), Dim::Infer])?;
        let result = g.matmul(mixed, self.weights[name("output").as_str()])?;
        Ok((result, new))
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
        let gate = self.silu(gate)?;
        let hidden = self.graph.binary(Mul, gate, up)?;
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
    minus_sin: ValueId,
}

/// Inputs: the weights in file order, tokens [n], cos and sin [n, head / 2,
/// 1], mask [n, all tokens], position of the last token [1], and the cache
/// [2 * layers, kv_heads, old tokens, head], with the keys and the values of
/// every layer in turn.
///
/// Outputs: the next token [1, 1], and the cache for all tokens.
fn build(model: &Model) -> Result<Graph> {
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
    let cache = input(DType::Float32);

    let mut b = Builder {
        graph,
        model,
        weights,
    };
    let minus_sin = b.scale(sin, -1.0)?;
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
    let mut x = b.scale(x, model.parameter("embedding_scale"))?;
    let mut new_parts = Vec::new();
    for layer in 0..model.size("layers") {
        let mut part = |index| {
            let part = b.graph.slice(cache, 0, index, 1)?;
            b.graph
                .reshape(part, [Dim::Same(1), Dim::Same(2), Dim::Same(3)])
        };
        let old = (part(2 * layer)?, part(2 * layer + 1)?);
        let h = b.rms_norm(x, &format!("blk.{layer}.attn_norm.weight"))?;
        let (h, new) = b.attention(layer, h, old, mask, &angles)?;
        let h = b.scale(h, residual_scale)?;
        x = b.graph.binary(Add, x, h)?;
        let h = b.rms_norm(x, &format!("blk.{layer}.ffn_norm.weight"))?;
        let h = b.experts(layer, h)?;
        let h = b.scale(h, residual_scale)?;
        x = b.graph.binary(Add, x, h)?;
        for part in [new.0, new.1] {
            let dims = [Dim::Fixed(1), Dim::Same(0), Dim::Same(1), Dim::Same(2)];
            new_parts.push(b.graph.reshape(part, dims)?);
        }
    }
    let x = b.graph.gather(x, last, 0)?;
    let x = b.rms_norm(x, "output_norm.weight")?;
    // `logit_scale` divides all logits, which does not change the largest.
    let logits = b.graph.matmul(x, embeddings)?;
    let next = b.graph.top_k_indices(logits, 1)?;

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
    let cache = b.graph.concat(cache, new_parts[0], 2)?;
    b.graph.finish([next, cache])
}

struct Cache {
    tokens: usize,
    data: Vec<f32>,
}

fn step(model: &Model, graph: &Graph, tokens: &[u32], cache: &Cache) -> Result<(u32, Cache)> {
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
        input(
            &[2 * model.size("layers"), kv_heads, old, head],
            DType::Float32,
            BufferView::from_slice(&cache.data),
        ),
    ]);

    let types: Vec<_> = inputs
        .iter()
        .map(|input| input.descriptor.clone())
        .collect();
    let resolved = graph.resolve(&types)?;
    let mut next = [0u32];
    let mut data = vec![0f32; 2 * model.size("layers") * kv_heads * all * head];
    let data_views = [
        MutableBufferView::from_slice(&mut next),
        MutableBufferView::from_slice(&mut data),
    ];
    let mut outputs: Vec<_> = data_views
        .into_iter()
        .zip(resolved.output_descriptors())
        .map(|(data, descriptor)| TensorBatchOutput {
            descriptor: descriptor.clone(),
            data,
            rows: 1,
        })
        .collect();
    execute(&resolved, &inputs, &mut outputs)?;
    drop(outputs);
    Ok((next[0], Cache { tokens: all, data }))
}

// Replay fixed tokens so differences in predictions cannot change later inputs.
// The first pass warms the model. Every pass starts with an empty KV cache.
fn benchmark(
    directory: &str,
    repeats: usize,
    prompt: usize,
    tokens: &[String],
) -> Result<(), Box<dyn Error>> {
    let tokens = tokens
        .iter()
        .map(|x| x.parse())
        .collect::<Result<Vec<u32>, _>>()?;
    if repeats == 0 || prompt == 0 || prompt >= tokens.len() {
        return Err("expected repetitions, prompt and decode tokens".into());
    }
    let model = Model::load(directory, true)?;
    let graph = build(&model)?;
    for run in 0..=repeats {
        let mut cache = Cache {
            tokens: 0,
            data: Vec::new(),
        };
        let mut samples = Vec::new();
        for batch in std::iter::once(&tokens[..prompt]).chain(tokens[prompt..].chunks(1)) {
            let start = Instant::now();
            let (next, new) = step(&model, &graph, batch, &cache)?;
            cache = new;
            samples.push((start.elapsed().as_nanos(), next));
        }
        if run != 0 {
            for (ns, id) in samples {
                println!("{ns} {id}");
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    if let [mode, directory, repeats, prompt, tokens @ ..] = arguments.as_slice()
        && mode == "--benchmark"
    {
        return benchmark(directory, repeats.parse()?, prompt.parse()?, tokens);
    }
    let [directory, count, prompt @ ..] = arguments.as_slice() else {
        return Err("usage: granite <directory> <count> <token>...".into());
    };
    let count: usize = count.parse()?;
    let mut tokens: Vec<u32> = prompt.iter().map(|x| x.parse()).collect::<Result<_, _>>()?;

    let model = Model::load(directory, false)?;
    let graph = build(&model)?;
    fs::write(format!("{directory}/graph.txt"), graph.to_string())?;
    let mut cache = Cache {
        tokens: 0,
        data: Vec::new(),
    };
    let mut result = Vec::new();
    let mut times = Vec::new();
    for _ in 0..count {
        let start = Instant::now();
        let (next, new) = step(&model, &graph, &tokens, &cache)?;
        times.push(start.elapsed().as_secs_f64());
        cache = new;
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
