//! One-token forward pass. State grows only for attention keys and values.
use super::*;
use std::collections::VecDeque;

#[derive(Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layer_types: Vec<String>,
    pub num_hidden_layers: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub hc_count: usize,
    pub rms_norm_eps: f64,
    pub eos_token_id: u32,
    pub ple_layer_ids: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub split_ngram_parts: usize,
    pub linear_num_value_heads: usize,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub indexer_head_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub rope_parameters: Rope,
    pub output_gate_type: Option<String>,
    pub norm_topk_prob: Option<bool>,
    pub max_position_embeddings: usize,
}
#[derive(Deserialize)]
pub struct Rope {
    pub rope_theta: f64,
    pub partial_rotary_factor: Option<f64>,
}

pub fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
pub fn add_scaled(dst: &mut [f32], x: &[f32], factor: f32) {
    assert_eq!(dst.len(), x.len());
    for (a, b) in dst.iter_mut().zip(x) {
        *a += factor * b
    }
}
impl Weights {
    pub fn linear(&mut self, key: &str, x: &[f32]) -> Result<Vec<f32>> {
        let key = format!("{key}.weight");
        if !matches!(self.shape(&key)?,[_,k] if *k==x.len()) {
            return Err(format!("bad projection {key}").into());
        }
        let weight = self.get(&key)?;
        self.ops.project(&weight, x, Some((&key, 0)))
    }
    pub fn rms(&mut self, key: &str, x: &[f32], width: usize, c: &Config) -> Result<Vec<f32>> {
        let weight = self.get(&format!("{key}.weight"))?;
        self.ops.norm(x, &weight, width, c.rms_norm_eps, 1.)
    }
}

#[derive(Default)]
pub struct Conv(VecDeque<Vec<f32>>);
impl Conv {
    pub fn step(&mut self, x: Vec<f32>, w: &[f32], dilation: usize) -> Result<Vec<f32>> {
        if x.is_empty() || w.is_empty() || !w.len().is_multiple_of(x.len()) {
            return Err("invalid convolution".into());
        }
        let taps = w.len() / x.len();
        self.0.push_front(x);
        self.0.truncate(1 + (taps - 1) * dilation);
        Ok(w.chunks_exact(taps)
            .enumerate()
            .map(|(i, filter)| {
                silu(
                    self.0
                        .iter()
                        .step_by(dilation)
                        .zip(filter.iter().rev())
                        .map(|(row, f)| row[i] * f)
                        .sum(),
                )
            })
            .collect())
    }
}

fn mix(
    w: &mut Weights,
    c: &Config,
    name: &str,
    x: &[f32],
    final_layer: bool,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let h = c.hidden_size;
    let n = c.hc_count as f32;
    let z = w.rms(&format!("{name}.hc_norm"), x, h, c)?;
    let mut low = w.linear(&format!("{name}.input_mix_weight_down"), &z)?;
    low.iter_mut().for_each(|a| *a = silu(*a / n));
    let weights = w.linear(&format!("{name}.input_mix_weight_up"), &low)?;
    let mut mixed = vec![0.; h];
    for (i, (a, b)) in weights.iter().zip(&z).enumerate() {
        mixed[i % h] += sigmoid(*a) * b / n
    }
    let mut inject = Vec::new();
    if !final_layer {
        inject = w.linear(&format!("{name}.block_inject_weight"), &z)?;
        inject.iter_mut().for_each(|a| *a = 2. * sigmoid(*a / n));
    }
    Ok((mixed, inject))
}

fn moe(w: &mut Weights, c: &Config, p: &str, x: &[f32]) -> Result<Vec<f32>> {
    let router = format!("{p}.gate.weight");
    if w.shape(&router)? != [c.num_experts, x.len()] {
        return Err("invalid router shape".into());
    }
    let matrix = w.get(&router)?;
    let chosen = w.ops.route(&router, &matrix, x, c.num_experts_per_tok)?;
    let sum = if c.norm_topk_prob.unwrap_or(true) {
        chosen.iter().map(|(_, v)| v).sum()
    } else {
        1.
    };
    let mut y = vec![0.; x.len()];
    let gu = format!("{p}.experts.gate_up_proj");
    let down = format!("{p}.experts.down_proj");
    let [experts, width, h] = *w.shape(&gu)? else {
        return Err("expected packed experts".into());
    };
    if experts != c.num_experts
        || !width.is_multiple_of(2)
        || h != x.len()
        || w.shape(&down)? != [experts, h, width / 2]
    {
        return Err("expert dimensions disagree".into());
    }
    let stride = width * h;
    for (index, prob) in chosen {
        let pair = w.range(&gu, index * stride, stride)?;
        let weights = w.range(&down, index * (stride / 2), stride / 2)?;
        let value = w.ops.expert(&gu, index, x, &pair, &weights)?;
        add_scaled(&mut y, &value, prob / sum);
    }
    let name = format!("{p}.shared_expert");
    let gate = w.get(&format!("{name}.gate_proj.weight"))?;
    let up = w.get(&format!("{name}.up_proj.weight"))?;
    let down = w.get(&format!("{name}.down_proj.weight"))?;
    let scale = w.get(&format!("{name}_gate.weight"))?;
    w.ops
        .shared_expert(&name, x, &y, [&gate, &up, &down, &scale])
}

fn lexical(
    w: &mut Weights,
    c: &Config,
    p: &str,
    history: &[u32],
    x: &mut [f32],
    conv: &mut Conv,
) -> Result<()> {
    let mut embedding = Vec::new();
    for (key, row, width) in lexical_rows(w, c, p, history)? {
        embedding.extend_from_slice(&w.range(&key, row * width, width)?);
    }
    let h = c.hidden_size;
    let k = w.linear(&format!("{p}.key_proj"), &embedding)?;
    let v = w.linear(&format!("{p}.value_proj"), &embedding)?;
    let keys = w.rms(&format!("{p}.norm_key"), &k, h, c)?;
    let queries = w.rms(&format!("{p}.norm_query"), x, h, c)?;
    let mut gated = vec![0.; x.len()];
    for ((dst, key), q) in gated
        .chunks_exact_mut(h)
        .zip(keys.chunks_exact(h))
        .zip(queries.chunks_exact(h))
    {
        let dot = w.ops.project(key, q, None)?[0] / (h as f32).sqrt();
        let gate = if dot == 0. {
            0.
        } else {
            dot.signum() * dot.abs().max(1e-6).sqrt()
        };
        add_scaled(dst, &v, sigmoid(gate));
    }
    let z = w.rms(&format!("{p}.norm_conv"), &gated, h, c)?;
    let local = conv.step(z, &w.get(&format!("{p}.conv1d.weight"))?, c.ngram_size)?;
    add_scaled(x, &gated, 1.);
    add_scaled(x, &local, 1.);
    Ok(())
}

#[derive(Default)]
pub struct Layer {
    pub ple: Conv,
    pub qkv: Conv,
    pub recurrent: Vec<f32>,
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    pub pending: Vec<f32>,
    pub compressed: Vec<f32>,
}
pub struct Decoder {
    pub c: Config,
    pub weights: Weights,
    layers: Vec<Layer>,
    history: Vec<u32>,
}
impl Decoder {
    pub fn new(c: Config, weights: Weights) -> Result<Self> {
        if c.layer_types.len() != c.num_hidden_layers
            || c.hidden_size == 0
            || c.num_hidden_layers == 0
            || c.head_dim == 0
            || c.indexer_head_dim == 0
            || c.indexer_n_heads == 0
            || c.linear_num_value_heads == 0
            || c.linear_key_head_dim == 0
            || c.linear_value_head_dim == 0
            || c.num_attention_heads == 0
            || c.num_experts_per_tok > c.num_experts
            || c.ngram_size < 2
            || c.heads_per_ngram == 0
            || !matches!(
                c.output_gate_type.as_deref(),
                None | Some("sigmoid" | "silu")
            )
            || c.hc_count == 0
            || c.linear_num_key_heads == 0
            || !c
                .linear_num_value_heads
                .is_multiple_of(c.linear_num_key_heads)
            || c.num_key_value_heads == 0
            || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
            || c.indexer_compress_ratio == 0
            || c.indexer_budget < c.indexer_compress_ratio
            || c.ple_layer_ids.len() > 1
            || c.num_experts_per_tok == 0
            || weights.shape("embed_tokens.weight")? != [c.vocab_size, c.hidden_size]
            || weights.shape("lm_head.weight")? != [c.vocab_size, c.hidden_size]
        {
            return Err("unsupported Qwen4 MoE configuration".into());
        }
        let layers = (0..c.num_hidden_layers).map(|_| Layer::default()).collect();
        Ok(Self {
            c,
            weights,
            layers,
            history: vec![],
        })
    }
    pub fn reset(&mut self) {
        self.history.clear();
        self.layers.fill_with(Layer::default);
    }
    pub fn step(&mut self, id: u32) -> Result<Vec<f32>> {
        let c = &self.c;
        let w = &mut self.weights;
        let h = c.hidden_size;
        let pos = self.history.len();
        if pos >= c.max_position_embeddings || id as usize >= c.vocab_size {
            return Err("context or token out of range".into());
        }
        self.history.push(id);
        let mut x = w
            .range("embed_tokens.weight", id as usize * h, h)?
            .repeat(c.hc_count);
        for (i, state) in self.layers.iter_mut().enumerate() {
            let root = format!("layers.{i}");
            if c.ple_layer_ids.contains(&(i + 1)) {
                lexical(
                    w,
                    c,
                    &format!("{root}.ple"),
                    &self.history,
                    &mut x,
                    &mut state.ple,
                )?;
            }
            for block in ["attn", "mlp"] {
                let (z, gains) = mix(w, c, &format!("{root}.{block}_hyper_connection"), &x, false)?;
                let y = if block == "mlp" {
                    moe(w, c, &format!("{root}.mlp"), &z)?
                } else {
                    match c.layer_types[i].as_str() {
                        "linear_attention" => {
                            state.linear(w, c, &format!("{root}.linear_attn"), &z)?
                        }
                        "full_attention" | "indexed_attention" => {
                            state.indexed(w, c, &format!("{root}.self_attn"), &z, pos)?
                        }
                        _ => return Err("unknown layer type".into()),
                    }
                };
                for (stream, gain) in x.chunks_exact_mut(h).zip(gains) {
                    add_scaled(stream, &y, gain)
                }
            }
        }
        Ok(mix(w, c, "hyper_connection_mixer", &x, true)?.0)
    }
    pub fn logits(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let mut scores = Vec::with_capacity(self.c.vocab_size);
        for start in (0..self.c.vocab_size).step_by(4096) {
            let len = 4096.min(self.c.vocab_size - start);
            let tile = self
                .weights
                .range("lm_head.weight", start * x.len(), len * x.len())?;
            scores.extend(
                self.weights
                    .ops
                    .project(&tile, x, Some(("lm_head.weight", start)))?,
            );
        }
        Ok(scores)
    }
}

pub fn lexical_rows(
    w: &mut Weights,
    c: &Config,
    p: &str,
    history: &[u32],
) -> Result<Vec<(String, usize, usize)>> {
    LexicalTable::load(w, c, p)?.rows(w, c, history)
}

pub(super) struct LexicalTable {
    root: String,
    factors: Vec<i64>,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
}
impl LexicalTable {
    pub(super) fn load(w: &mut Weights, c: &Config, p: &str) -> Result<Self> {
        let root = format!("{p}.ple_embedding");
        let factors = w.multipliers(&format!("{root}.layer_multipliers"))?;
        if factors.len() != c.ngram_size {
            return Err("invalid ngram multipliers".into());
        }

        let offsets = w.multipliers(&format!("{root}.ngram_heads_offsets"))?;
        let sizes = w.multipliers(&format!("{root}.ngram_heads_vocab_sizes"))?;
        if sizes.len() != offsets.len()
            || sizes.len() != (c.ngram_size - 1) * c.heads_per_ngram
            || sizes.iter().any(|&s| s <= 0)
        {
            return Err("invalid ngram head tables".into());
        }
        Ok(Self {
            root,
            factors,
            offsets,
            sizes,
        })
    }
    pub(super) fn rows(
        &self,
        w: &Weights,
        c: &Config,
        history: &[u32],
    ) -> Result<Vec<(String, usize, usize)>> {
        let mut embedding = Vec::new();
        let mut start = 0;
        let mut shard = 0;
        let root = &self.root;
        self.visit(c, history, |row| {
            if row < start {
                return Err("unordered ngram offsets".into());
            }
            loop {
                if shard >= c.split_ngram_parts {
                    return Err("ngram row outside shards".into());
                }
                let key = format!("{root}.ngram_embedding.shard_{shard}.weight");
                let [rows, width] = *w.shape(&key)? else {
                    return Err("invalid ngram shard".into());
                };
                if row - start < rows {
                    embedding.push((key, row - start, width));
                    break;
                }
                start += rows;
                shard += 1;
            }
            Ok(())
        })?;
        Ok(embedding)
    }

    fn visit(
        &self,
        c: &Config,
        history: &[u32],
        mut emit: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        let Self {
            root: _,
            factors,
            offsets,
            sizes,
        } = self;
        let mut mixed = 0i64;

        let mut previous = history
            .iter()
            .rev()
            .copied()
            .take_while(|t| *t != c.eos_token_id);

        for (i, m) in factors.iter().copied().enumerate() {
            mixed ^= i64::from(previous.next().unwrap_or(c.eos_token_id)).wrapping_mul(m);
            if i == 0 {
                continue;
            }
            for j in 0..c.heads_per_ngram {
                let head = (i - 1) * c.heads_per_ngram + j;
                let row = usize::try_from(
                    offsets[head]
                        .checked_add(mixed.rem_euclid(sizes[head]))
                        .ok_or("ngram overflow")?,
                )?;
                emit(row)?;
            }
        }
        Ok(())
    }

    // Load a small dense shard once if the batch would otherwise visit
    // a comparable number of rows. Large tables remain range reads.
    pub(super) fn batch(
        &self,
        w: &mut Weights,
        c: &Config,
        history: &[u32],
        t: usize,
    ) -> Result<Vec<f32>> {
        let mut shards = Vec::new();
        let mut values = Vec::new();
        for end in history.len() - t + 1..=history.len() {
            let mut start = 0;
            let mut i = 0;
            self.visit(c, &history[..end], |row| {
                loop {
                    if i >= c.split_ngram_parts || row < start {
                        return Err("invalid ngram offset".into());
                    }
                    if i == shards.len() {
                        let key = format!("{}.ngram_embedding.shard_{i}.weight", self.root);
                        let [rows, width] = *w.shape(&key)? else {
                            return Err("invalid ngram shard".into());
                        };
                        let data = if rows <= t.saturating_mul(self.sizes.len())
                            && rows * width <= t.saturating_mul(c.hidden_size)
                        {
                            Some(w.get(&key)?)
                        } else {
                            None
                        };
                        shards.push((key, rows, width, data));
                    }
                    let (name, rows, width, data) = &shards[i];
                    if row - start < *rows {
                        let offset = (row - start) * width;
                        if let Some(data) = data {
                            values.extend_from_slice(&data[offset..offset + width]);
                        } else {
                            values.extend_from_slice(&w.range(name, offset, *width)?);
                        }
                        return Ok(());
                    }
                    start += rows;
                    i += 1;
                }
            })?;
        }
        Ok(values)
    }
}
