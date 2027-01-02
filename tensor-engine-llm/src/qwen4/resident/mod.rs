//! Strict GPU execution. A submission boundary never materializes activations
//! on the host. Routing IDs choose file ranges for the out-of-core expert bank.
use super::{Config, DeviceStats, Result, Weights, model::lexical_rows};
use crate::{Op, ir::scale};
use tensor_engine_core::{DType, MutableBufferView};
use tensor_engine_ir::{BinaryOp::*, Dim, GraphBuilder, UnaryOp::*, ValueId as Id};
use tensor_engine_runtime::Device;
mod attention;
mod graph;
mod prefill;
mod recurrent;
use graph::{Build, Engine, Tensor};

pub(super) trait Resident {
    fn reset(&mut self);
    fn prefill(&mut self, w: &mut Weights, c: &Config, ids: &[u32]) -> Result<u32>;
    fn stats(&self) -> DeviceStats;
    fn pool_stats(&self) -> Option<tensor_engine_runtime::ResidentPoolStats>;
    fn step(
        &mut self,
        w: &mut Weights,
        c: &Config,
        token: u32,
        scores: bool,
        greedy: Option<&mut u32>,
    ) -> Result<Option<Vec<f32>>>;
}
struct Residual<'a, B> {
    previous: &'a Tensor<B>,
    gain: &'a Tensor<B>,
}
impl<B> Residual<'_, B> {
    fn build(&self, b: &mut Build<B>, y: Id) -> Result<Id> {
        let prev = b.resident(self.previous);
        let y = match self.previous.desc.shape.as_slice() {
            [_, h] => b.shape(y, &[1, *h])?,
            [t, _, h] => {
                let y = b.g.transpose(y, [1, 0])?;
                b.shape(y, &[*t, 1, *h])?
            }
            _ => return Err("invalid residual shape".into()),
        };
        let gain = b.resident(self.gain);
        let update = b.g.binary(Mul, y, gain)?;
        Ok(b.g.binary(Add, prev, update)?)
    }
}
struct Layer<B> {
    ple: Option<Tensor<B>>,
    conv: Option<Tensor<B>>,
    delta: Option<Tensor<B>>,
    kv: Option<Tensor<B>>,
    pending: Option<Tensor<B>>,
    pool: Option<Tensor<B>>,
}
impl<B> Layer<B> {
    fn empty() -> Self {
        Self {
            ple: None,
            conv: None,
            delta: None,
            kv: None,
            pending: None,
            pool: None,
        }
    }
}
struct Sequence<D: Device> {
    layers: Vec<Layer<D::Buffer>>,
    history: Vec<u32>,
    engine: Engine<D>,
}
pub(super) fn new<D: Device + 'static>(
    device: D,
    budget: usize,
    n: usize,
    combine: bool,
) -> Box<dyn Resident> {
    Box::new(Sequence {
        engine: Engine::new(device, budget, combine),
        layers: (0..n).map(|_| Layer::empty()).collect(),
        history: vec![],
    })
}

impl<D: Device> Resident for Sequence<D> {
    fn reset(&mut self) {
        self.history.clear();
        self.layers.fill_with(Layer::empty)
    }
    fn prefill(&mut self, w: &mut Weights, c: &Config, mut ids: &[u32]) -> Result<u32> {
        while ids.len() > 1 && self.can_batch(w, c, ids) {
            let rows = self.prefix_rows(w, c, ids.len())?;
            if rows < 2 {
                break;
            }
            let (chunk, rest) = ids.split_at(rows);
            let result = self.batch(w, c, chunk, rest.is_empty());
            let result = match result {
                Ok(Some(x)) => self.finish_prompt(w, c, x).map(Some),
                Ok(None) => Ok(None),
                Err(e) => Err(e),
            };
            let finished = self.engine.device.finish();
            let next = result?;
            finished?;
            if let Some(id) = next {
                return Ok(id);
            }
            ids = rest;
        }
        // Bound in-flight host uploads. A streamed model can replace a
        // device's worth of weights in one step, so drain it per token.
        let chunk = if w.total.saturating_mul(2) <= self.engine.budget as u64 {
            4
        } else {
            1
        };
        let (&last, ids) = ids.split_last().ok_or("missing final token")?;
        for tokens in ids.chunks(chunk) {
            let result = tokens
                .iter()
                .try_for_each(|&token| self.append_token(w, c, token, false, None).map(|_| ()));
            let finished = self.engine.device.finish();
            result?;
            finished?;
        }
        let mut id = 0;
        self.step(w, c, last, true, Some(&mut id))?;
        Ok(id)
    }
    fn pool_stats(&self) -> Option<tensor_engine_runtime::ResidentPoolStats> {
        self.engine.device.pool_stats()
    }
    fn stats(&self) -> DeviceStats {
        DeviceStats {
            plan_hits: self.engine.device.plan_hits(),
            plan_misses: self.engine.device.plan_stats().misses,
            resolution_hits: self.engine.device.resolution_hits(),
            regions: self.engine.device.region_stats(),
            peak_pool_bytes: self
                .engine
                .device
                .pool_stats()
                .map(|s| s.peak_reserved_bytes),
            scan_dispatches: self.engine.device.scan_dispatches(),
            grouped_dispatches: self
                .engine
                .device
                .grouped_row_dispatches()
                .unwrap_or_default(),
            resident_bytes: self.engine.live_bytes(),
            ..self.engine.stats
        }
    }
    fn step(
        &mut self,
        w: &mut Weights,
        c: &Config,
        token: u32,
        scores: bool,
        greedy: Option<&mut u32>,
    ) -> Result<Option<Vec<f32>>> {
        let result = self.append_token(w, c, token, scores, greedy);
        // Prefill can finish without a readback. Drain even on an early
        // error so queued work cannot leak into a reset sequence.
        let finished = self.engine.device.finish();
        let output = result?;
        finished?;
        Ok(output)
    }
}
impl<D: Device> Sequence<D> {
    fn append_token(
        &mut self,
        w: &mut Weights,
        c: &Config,
        token: u32,
        scores: bool,
        greedy: Option<&mut u32>,
    ) -> Result<Option<Vec<f32>>> {
        let pos = self.history.len();
        if pos >= c.max_position_embeddings || token as usize >= c.vocab_size {
            return Err("context or token out of range".into());
        }
        self.history.push(token);
        let e = &mut self.engine;
        let mut b = Build::new();
        let row = b.input_shared(
            w.range(
                "embed_tokens.weight",
                token as usize * c.hidden_size,
                c.hidden_size,
            )?,
            [1, c.hidden_size],
        );
        let copies = b.input(vec![1.; c.hc_count], [c.hc_count, 1]);
        let repeated = b.g.binary(Mul, row, copies)?;
        let [mut x] = e.run("embedding", b, [repeated])?;
        for (i, state) in self.layers.iter_mut().enumerate() {
            let root = format!("layers.{i}");
            if c.ple_layer_ids.contains(&(i + 1)) {
                x = e.lexical(
                    w,
                    c,
                    &format!("{root}.ple"),
                    &x,
                    &self.history,
                    &mut state.ple,
                )?;
            }
            // No later layer consumes this token. Keep only the state
            // needed by the next token, including the last partial pool.
            if !scores && i + 1 == c.num_hidden_layers {
                let mut b = Build::new();
                let name = format!("{root}.attn_hyper_connection");
                let (mixed, _) = b.mix(w, c, &name, &x, false)?;
                let [z] = e.run(&format!("{name}.mix_only"), b, [mixed])?;
                match c.layer_types[i].as_str() {
                    "linear_attention" => {
                        e.linear(w, c, &format!("{root}.linear_attn"), &z, state)?;
                    }
                    "full_attention" | "indexed_attention" => {
                        e.cache_only(w, c, &format!("{root}.self_attn"), &z, state, pos)?
                    }
                    _ => return Err("unknown layer type".into()),
                }
                return Ok(None);
            }
            x = e.layer(w, c, i, state, pos, x)?;
        }
        e.scores(w, c, x, greedy)
    }

    fn finish_prompt(&mut self, w: &mut Weights, c: &Config, x: Tensor<D::Buffer>) -> Result<u32> {
        let i = c.num_hidden_layers - 1;
        let x = self
            .engine
            .layer(w, c, i, &mut self.layers[i], self.history.len() - 1, x)?;
        let mut id = 0;
        self.engine.scores(w, c, x, Some(&mut id))?;
        Ok(id)
    }
}
impl<D: Device> Engine<D> {
    fn layer(
        &mut self,
        w: &mut Weights,
        c: &Config,
        i: usize,
        state: &mut Layer<D::Buffer>,
        pos: usize,
        mut x: Tensor<D::Buffer>,
    ) -> Result<Tensor<D::Buffer>> {
        let root = format!("layers.{i}");
        let e = self;
        for kind in ["attn", "mlp"] {
            let name = format!("{root}.{kind}_hyper_connection");
            let [z, gain] = e.mix(w, c, &name, &x)?;
            let residual = Residual {
                previous: &x,
                gain: &gain,
            };
            if kind == "mlp" {
                x = e.moe(w, c, &format!("{root}.mlp"), &z, residual)?;
                continue;
            }
            let y = {
                match c.layer_types[i].as_str() {
                    "linear_attention" => {
                        e.linear(w, c, &format!("{root}.linear_attn"), &z, state)?
                    }
                    "full_attention" | "indexed_attention" => {
                        e.indexed(w, c, &format!("{root}.self_attn"), &z, state, pos)?
                    }
                    _ => return Err("unknown layer type".into()),
                }
            };
            let mut b = Build::new();
            let y = b.resident(&y);
            let sum = residual.build(&mut b, y)?;
            [x] = e.run("residual", b, [sum])?;
        }
        Ok(x)
    }
    fn scores(
        &mut self,
        w: &mut Weights,
        c: &Config,
        x: Tensor<D::Buffer>,
        greedy: Option<&mut u32>,
    ) -> Result<Option<Vec<f32>>> {
        let e = self;
        let mut b = Build::new();
        let (mixed, _) = b.mix(w, c, "hyper_connection_mixer", &x, false)?;
        let [hidden] = e.run("final", b, [mixed])?;
        let mut tiles = Vec::new();
        for start in (0..c.vocab_size).step_by(4096) {
            let mut b = Build::new();
            let x = b.resident(&hidden);
            let rows = 4096.min(c.vocab_size - start);
            let matrix = b.constant(
                w.range(
                    "lm_head.weight",
                    start * c.hidden_size,
                    rows * c.hidden_size,
                )?,
                [rows, c.hidden_size],
            );
            let scores = b.g.matmul(matrix, x)?;
            let scores = b.shape(scores, &[rows])?;
            let [scores] = e.run(&format!("head.{start}"), b, [scores])?;
            tiles.push(scores);
        }
        if let Some(next) = greedy {
            let mut b = Build::new();
            let mut scores = b.resident(&tiles[0]);
            for tile in &tiles[1..] {
                let part = b.resident(tile);
                scores = b.g.concat(scores, part, 0)?;
            }
            let best = b.g.top_k_indices(scores, 1)?;
            let [best] = e.run("greedy", b, [best])?;
            e.device.download_output(
                &best.buffer,
                &mut MutableBufferView::from_slice(std::slice::from_mut(next)),
            )?;
            e.stats.downloaded_bytes += 4;
            return Ok(None);
        }
        let mut result = vec![0.; c.vocab_size];
        for (scores, chunk) in tiles.iter().zip(result.chunks_mut(4096)) {
            e.device
                .download_output(&scores.buffer, &mut MutableBufferView::from_slice(chunk))?;
            e.stats.downloaded_bytes += chunk.len() * 4;
        }
        Ok(Some(result))
    }
}
impl<B> Build<B> {
    fn mix(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<B>,
        inject: bool,
    ) -> Result<(Id, Option<Id>)> {
        let h = c.hidden_size;
        let n = c.hc_count;
        let x = self.resident(x);
        let z = self.rms(w, &format!("{p}.hc_norm"), x, h, c.rms_norm_eps, true)?;
        let flat = self.shape(z, &[h * n, 1])?;
        let (low, gain) = self.mix_inputs(w, p, flat, inject)?;
        let low = scale(&mut self.g, low, 1. / n as f64)?;
        let low = self.silu(low)?;
        let weights = self.matrix(w, &format!("{p}.input_mix_weight_up"), low)?;
        let weights = self.sigmoid(weights)?;
        let weights = self.shape(weights, &[n, h])?;
        let mixed = self.g.binary(Mul, z, weights)?;
        let mixed = self.g.reduce_sum(mixed, 0)?;
        let mixed = scale(&mut self.g, mixed, 1. / n as f64)?;
        Ok((self.shape(mixed, &[h, 1])?, gain))
    }
    fn mix_inputs(
        &mut self,
        w: &mut Weights,
        p: &str,
        flat: Id,
        inject: bool,
    ) -> Result<(Id, Option<Id>)> {
        if inject {
            let [low, gain] =
                self.projections(w, p, ["input_mix_weight_down", "block_inject_weight"], flat)?;
            Ok((low, Some(gain)))
        } else {
            Ok((
                self.matrix(w, &format!("{p}.input_mix_weight_down"), flat)?,
                None,
            ))
        }
    }
}
impl<D: Device> Engine<D> {
    fn mix(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<D::Buffer>,
    ) -> Result<[Tensor<D::Buffer>; 2]> {
        let mut b = Build::new();
        let (mixed, gains) = b.mix(w, c, p, x, true)?;
        let gains = gains.ok_or("missing injection")?;
        let gains = scale(&mut b.g, gains, 1. / c.hc_count as f64)?;
        let gains = b.sigmoid(gains)?;
        let gains = scale(&mut b.g, gains, 2.)?;
        self.run(p, b, [mixed, gains])
    }
    fn moe(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<D::Buffer>,
        residual: Residual<'_, D::Buffer>,
    ) -> Result<Tensor<D::Buffer>> {
        let k = c.num_experts_per_tok;
        let mut b = Build::new();
        let input = b.resident(x);
        let logits = b.matrix(w, &format!("{p}.gate"), input)?;
        let row = b.shape(logits, &[c.num_experts])?;
        let probs = b.g.softmax(row)?;
        let ids = b.g.top_k_indices(probs, k)?;
        let mut shares = b.g.top_k_values(probs, k)?;
        if c.norm_topk_prob.unwrap_or(true) {
            let sum = b.g.reduce_sum(shares, 0)?;
            let inv = b.g.unary(Reciprocal, sum)?;
            shares = b.g.binary(Mul, shares, inv)?;
        }
        let [indices, shares] = self.run(p, b, [ids, shares])?;
        let gu = format!("{p}.experts.gate_up_proj");
        let down = format!("{p}.experts.down_proj");
        let [experts, width, h] = *w.shape(&gu)? else {
            return Err("expected packed experts".into());
        };
        let mid = width / 2;
        if experts != c.num_experts
            || h != c.hidden_size
            || width != 2 * mid
            || w.shape(&down)? != [experts, h, mid]
        {
            return Err("bad expert shape".into());
        }
        let stride = mid * h;
        // When the decoded model fits, follow Granite's device gather path.
        // For out-of-core decoding read back only the k file selectors.
        let total = if w.total.saturating_mul(2)
            <= self.budget.saturating_sub(self.live_bytes()) as u64
        {
            let mut b = Build::new();
            let pair = b.constant(w.get(&gu)?, [experts, width, h]);
            let down = b.constant(w.get(&down)?, [experts, h, mid]);
            let x = b.resident(x);
            let ids = b.resident(&indices);
            let shares = b.resident(&shares);
            let pair = b.g.gather(pair, ids, 0)?;
            let down = b.g.gather(down, ids, 0)?;
            let projected = b.g.matmul(pair, x)?;
            let gate = b.g.slice(projected, 1, 0, mid)?;
            let up = b.g.slice(projected, 1, mid, mid)?;
            let hidden = Op::SiluMul { gate, up }.lower(&mut b.g)?;
            let values = b.g.matmul(down, hidden)?;
            let shares = b.shape(shares, &[k, 1, 1])?;
            let weighted = b.g.binary(Mul, values, shares)?;
            let sum = b.g.reduce_sum(weighted, 0)?;
            let sum = b.shape(sum, &[h, 1])?;
            let [sum] = self.run(&format!("{p}.bank"), b, [sum])?;
            sum
        } else {
            let mut selected = vec![0u32; k];
            self.device.download_output(
                &indices.buffer,
                &mut MutableBufferView::from_slice(&mut selected),
            )?;
            self.stats.downloaded_bytes += k * 4;
            let mut total = None;
            for (rank, index) in selected.into_iter().enumerate() {
                let index = index as usize;
                if index >= experts {
                    return Err("invalid device route".into());
                }
                let mut b = Build::new();
                let pair = b.constant(w.range(&gu, index * 2 * stride, 2 * stride)?, [width, h]);
                let down = b.constant(w.range(&down, index * stride, stride)?, [h, mid]);
                let x = b.resident(x);
                let probs = b.resident(&shares);
                let projected = b.g.matmul(pair, x)?;
                let gate = b.g.slice(projected, 0, 0, mid)?;
                let up = b.g.slice(projected, 0, mid, mid)?;
                let hidden = Op::SiluMul { gate, up }.lower(&mut b.g)?;
                let value = b.g.matmul(down, hidden)?;
                let prob = b.g.slice(probs, 0, rank, 1)?;
                let mut y = b.g.binary(Mul, value, prob)?;
                if let Some(prev) = &total {
                    let prev = b.resident(prev);
                    y = b.g.binary(Add, y, prev)?;
                }
                let [y] = self.run(&format!("{p}.{index}"), b, [y])?;
                total = Some(y);
            }
            total.ok_or("no experts")?
        };
        self.shared_expert(w, p, x, &total, residual)
    }

    fn shared_expert(
        &mut self,
        w: &mut Weights,
        p: &str,
        x: &Tensor<D::Buffer>,
        total: &Tensor<D::Buffer>,
        residual: Residual<'_, D::Buffer>,
    ) -> Result<Tensor<D::Buffer>> {
        let mut b = Build::new();
        let x = b.resident(x);
        let y = b.resident(total);
        let name = format!("{p}.shared_expert");
        let [gate, up] = b.projections(w, &name, ["gate_proj", "up_proj"], x)?;
        let hidden = Op::SiluMul { gate, up }.lower(&mut b.g)?;
        let value = b.matrix(w, &format!("{name}.down_proj"), hidden)?;
        let gain = b.matrix(w, &format!("{name}_gate"), x)?;
        let gain = b.sigmoid(gain)?;
        let extra = b.g.binary(Mul, value, gain)?;
        let y = b.g.binary(Add, y, extra)?;
        let next = if residual.previous.desc.shape.len() == 3 {
            "prefix.residual"
        } else {
            "residual"
        };
        self.run_then(&name, b, y, next, |b, y| residual.build(b, y))
    }
}
