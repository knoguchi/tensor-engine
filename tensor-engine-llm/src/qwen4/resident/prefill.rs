//! Layer-major prefill. All arithmetic uses ordinary tensor graphs.
//! Activations are token-major between stages and columns during projections.
use super::*;

impl<D: Device> Sequence<D> {
    pub(super) fn can_batch(&self, w: &Weights, c: &Config, ids: &[u32]) -> bool {
        // Keep streamed weights and intermediate sparse attention on the
        // sequential path. Only a terminal attention layer can omit queries.
        ids.len() > 1
            && c.layer_types.split_last().is_some_and(|(last, rest)| {
                matches!(last.as_str(), "full_attention" | "indexed_attention")
                    && rest.iter().all(|s| s == "linear_attention")
            })
            && w.total.saturating_mul(2) <= (self.engine.budget / 2) as u64
    }

    // Model the live frontiers of the layer-major graphs in F32 elements.
    // The standalone scan keeps two states regardless of sequence length.
    // Reserve a state per row only for the unrolled fallback.
    pub(super) fn prefix_rows(&self, w: &Weights, c: &Config, rows: usize) -> Result<usize> {
        use tensor_engine_runtime::RowBatch;
        let weights = usize::try_from(w.total)
            .unwrap_or(usize::MAX)
            .saturating_mul(2);
        let live = self.engine.live_bytes();
        // Cache append can hold the previous cache and its replacement.
        let persistent = weights.saturating_add(live.saturating_mul(2));
        let mut batch = RowBatch::new(rows, self.engine.budget, persistent);
        let product = |dims: &[usize]| dims.iter().copied().fold(1usize, usize::saturating_mul);
        let h = c.hidden_size;
        let residual = product(&[h, c.hc_count]);
        let state = product(&[
            c.linear_num_value_heads,
            c.linear_key_head_dim,
            c.linear_value_head_dim,
        ]);
        let kv = product(&[2, c.num_key_value_heads, c.head_dim]);
        let index = product(&[c.indexer_head_dim, c.indexer_n_heads.saturating_add(1)]);
        let mut stage = |fixed: usize, parts: &[usize]| {
            let row = parts.iter().copied().fold(residual, usize::saturating_add);
            batch.stage(fixed.saturating_mul(4), row.saturating_mul(4));
        };
        // Normalization, mixing and residual update.
        stage(0, &[residual, residual, residual, h, h]);
        for i in 0..c.num_hidden_layers {
            let terminal = i + 1 == c.num_hidden_layers;
            for (kind, dilation, enabled) in [
                ("ple", c.ngram_size, c.ple_layer_ids.contains(&(i + 1))),
                ("linear_attn", 1, !terminal),
            ] {
                if !enabled {
                    continue;
                }
                let [width, 1, taps] = *w.shape(&format!("layers.{i}.{kind}.conv1d.weight"))?
                else {
                    return Err("invalid convolution shape".into());
                };
                let history = product(&[width, taps.saturating_sub(1), dilation]);
                // Concatenated input, gathered windows and filter products.
                stage(
                    history,
                    &[residual, width, product(&[2, taps, width]), taps],
                );
            }
            if !terminal {
                let heads = c.linear_num_value_heads;
                let qk = product(&[2, heads, c.linear_key_head_dim]);
                let value = product(&[heads, c.linear_value_head_dim]);
                if self.engine.device.supports_scan() && c.linear_key_head_dim <= 128 {
                    stage(
                        state.saturating_mul(2),
                        &[qk, value, value, heads, heads, h],
                    );
                } else {
                    stage(state, &[state, qk, value, value, heads, heads, h]);
                }
                let [_, pair, _] = *w.shape(&format!("layers.{i}.mlp.experts.gate_up_proj"))?
                else {
                    return Err("expected packed experts".into());
                };
                let routed = product(&[c.num_experts_per_tok, h]);
                let gates = product(&[c.num_experts_per_tok, pair]);
                stage(0, &[h, c.num_experts, routed, routed, routed, gates, gates]);
            }
        }
        stage(0, &[h, kv, kv, index, index]);
        // GroupedRows uses a 16-bit route count. Split at token boundaries.
        let rows = batch.rows();
        if self.engine.device_routes && (1..=u16::MAX as usize).contains(&c.num_experts_per_tok) {
            return Ok(rows.min(u16::MAX as usize / c.num_experts_per_tok));
        }
        Ok(rows)
    }

    pub(super) fn batch(
        &mut self,
        w: &mut Weights,
        c: &Config,
        ids: &[u32],
        final_chunk: bool,
    ) -> Result<Option<Tensor<D::Buffer>>> {
        let t = ids.len();
        let start = self.history.len();
        if start.saturating_add(t) > c.max_position_embeddings
            || ids.iter().any(|&i| i as usize >= c.vocab_size)
        {
            return Err("context or token out of range".into());
        }
        self.history.extend_from_slice(ids);
        let h = c.hidden_size;
        let n = c.hc_count;
        let e = &mut self.engine;
        let mut b = Build::new();
        let row = if w.fits_decoded() {
            let table = b.constant(w.get("embed_tokens.weight")?, [c.vocab_size, h]);
            let ids = b.ids(ids.to_vec());
            let rows = b.g.gather(table, ids, 0)?;
            b.shape(rows, &[t, 1, h])?
        } else {
            let mut rows = Vec::with_capacity(t * h);
            for &i in ids {
                rows.extend_from_slice(&w.range("embed_tokens.weight", i as usize * h, h)?);
            }
            b.input(rows, [t, 1, h])
        };
        let copies = b.input(vec![1.; n], [1, n, 1]);
        let repeated = b.g.binary(Mul, row, copies)?;
        let [mut x] = e.run("prefix.embed", b, [repeated])?;
        for (i, state) in self.layers.iter_mut().enumerate() {
            let root = format!("layers.{i}");
            if c.ple_layer_ids.contains(&(i + 1)) {
                x = e.lexical_batch(
                    w,
                    c,
                    &format!("{root}.ple"),
                    &x,
                    &self.history,
                    &mut state.ple,
                )?;
            }
            // The last token shares all upstream work, including the
            // ordered recurrence. Only terminal attention needs its query.
            let mut last = None;
            let mut t = t;
            if final_chunk && i + 1 == c.num_hidden_layers {
                let mut b = Build::new();
                let full = b.resident(&x);
                let prefix = b.g.slice(full, 0, 0, t - 1)?;
                let id = b.ids(vec![(t - 1) as u32]);
                let tail = b.g.gather(full, id, 0)?;
                let tail = b.shape(tail, &[n, h])?;
                let [prev, row] = e.run("prefix.split", b, [prefix, tail])?;
                x = prev;
                last = Some(row);
                t -= 1;
            }
            for kind in ["attn", "mlp"] {
                let p = format!("{root}.{kind}_hyper_connection");
                let mut b = Build::new();
                let prev = b.resident(&x);
                let z = b.norm_channels(w, &format!("{p}.hc_norm"), prev, c, t)?;
                let flat = b.shape(z, &[t, h * n])?;
                let flat = b.g.transpose(flat, [1, 0])?;
                let (low, gain) = b.mix_inputs(w, &p, flat, i + 1 != c.num_hidden_layers)?;
                let low = scale(&mut b.g, low, 1. / n as f64)?;
                let low = b.silu(low)?;
                let weights = b.matrix(w, &format!("{p}.input_mix_weight_up"), low)?;
                let weights = b.sigmoid(weights)?;
                let weights = b.g.transpose(weights, [1, 0])?;
                let weights = b.shape(weights, &[t, n, h])?;
                let mix = b.g.binary(Mul, z, weights)?;
                let mix = b.g.reduce_sum(mix, 1)?;
                let mix = scale(&mut b.g, mix, 1. / n as f64)?;
                let mix = b.shape(mix, &[t, h])?;
                let mix = b.g.transpose(mix, [1, 0])?;
                if i + 1 == c.num_hidden_layers {
                    let [mix] = e.run(&format!("{p}.prefix"), b, [mix])?;
                    e.cache_batch(w, c, &format!("{root}.self_attn"), &mix, state, start)?;
                    return Ok(last);
                }
                let gain = gain.ok_or("missing injection")?;
                let gain = scale(&mut b.g, gain, 1. / n as f64)?;
                let gain = b.sigmoid(gain)?;
                let gain = scale(&mut b.g, gain, 2.)?;
                let gain = b.g.transpose(gain, [1, 0])?;
                let gain = b.shape(gain, &[t, n, 1])?;
                let [mix, gain] = e.run(&format!("{p}.prefix"), b, [mix, gain])?;
                let residual = Residual {
                    previous: &x,
                    gain: &gain,
                };
                if kind == "mlp" {
                    x = e.expert_batch(w, c, &format!("{root}.mlp"), &mix, residual)?;
                    continue;
                }
                let y = e.linear_batch(w, c, &format!("{root}.linear_attn"), &mix, state)?;
                let mut b = Build::new();
                let y = b.resident(&y);
                let sum = residual.build(&mut b, y)?;
                [x] = e.run("prefix.residual", b, [sum])?;
            }
        }
        Err("missing terminal attention".into())
    }
}

impl<B> Build<B> {
    // Normalize each [token, channel] independently before applying the
    // channel-specific scale shared by all tokens.
    fn norm_channels(
        &mut self,
        w: &mut Weights,
        p: &str,
        x: Id,
        c: &Config,
        t: usize,
    ) -> Result<Id> {
        let (n, h) = (c.hc_count, c.hidden_size);
        let x = self.shape(x, &[t * n, h])?;
        let sq = self.g.binary(Mul, x, x)?;
        let sum = self.g.reduce_sum(sq, 1)?;
        let mean = scale(&mut self.g, sum, 1. / h as f64)?;
        let eps = self.scalar(c.rms_norm_eps)?;
        let mean = self.g.binary(Add, mean, eps)?;
        let root = self.g.unary(Sqrt, mean)?;
        let inv = self.g.unary(Reciprocal, root)?;
        let y = self.g.binary(Mul, x, inv)?;
        let y = self.shape(y, &[t, n, h])?;
        let weight = self.constant(w.get(&format!("{p}.weight"))?, [n, h]);
        let one = self.scalar(1.)?;
        let weight = self.g.binary(Add, weight, one)?;
        Ok(self.g.binary(Mul, y, weight)?)
    }

    fn windows(
        &mut self,
        w: &mut Weights,
        p: &str,
        x: Id,
        history: Option<&Tensor<B>>,
        dilation: usize,
        t: usize,
    ) -> Result<(Id, Id)> {
        let [width, 1, taps] = *w.shape(&format!("{p}.conv1d.weight"))? else {
            return Err("invalid convolution shape".into());
        };
        if taps == 0 {
            return Err("empty convolution".into());
        }
        let kernel = w.get(&format!("{p}.conv1d.weight"))?;
        let filter = self.constant(kernel, [width, taps]);
        let filter = self.g.transpose(filter, [1, 0])?;
        let past = (taps - 1) * dilation;
        let x = self.shape(x, &[t, width])?;
        if past == 0 {
            let y = self.g.binary(Mul, x, filter)?;
            let last = self.ids(vec![(t - 1) as u32]);
            return Ok((self.silu(y)?, self.g.gather(x, last, 0)?));
        }
        let prev = match history {
            Some(v) => self.resident(v),
            None => self.input(vec![0.; past * width], [past, width]),
        };
        let all = self.g.concat(prev, x, 0)?;
        // Compact the small persistent history so a view cannot pin
        // the complete temporary window between calls.
        let keep = self.ids((t..t + past).map(|i| i as u32).collect());
        let next = self.g.gather(all, keep, 0)?;
        let idx = self.ids(
            (0..t)
                .flat_map(|i| (0..taps).map(move |j| (i + j * dilation) as u32))
                .collect(),
        );
        let windows = self.g.gather(all, idx, 0)?;
        let windows = self.shape(windows, &[t, taps, width])?;
        let prod = self.g.binary(Mul, windows, filter)?;
        let sum = self.g.reduce_sum(prod, 1)?;
        let sum = self.shape(sum, &[t, width])?;
        Ok((self.silu(sum)?, next))
    }
}

impl<D: Device> Engine<D> {
    fn lexical_batch(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<D::Buffer>,
        history: &[u32],
        state: &mut Option<Tensor<D::Buffer>>,
    ) -> Result<Tensor<D::Buffer>> {
        let (t, n, h) = (x.desc.shape[0], c.hc_count, c.hidden_size);
        let table = super::super::model::LexicalTable::load(w, c, p)?;
        let rows = table.batch(w, c, history, t)?;
        let mut b = Build::new();
        let len = rows.len() / t;
        let emb = b.input(rows, [t, len]);
        let emb = b.g.transpose(emb, [1, 0])?;
        let x = b.resident(x);
        let k = b.matrix(w, &format!("{p}.key_proj"), emb)?;
        let v = b.matrix(w, &format!("{p}.value_proj"), emb)?;
        let k = b.g.transpose(k, [1, 0])?;
        let v = b.g.transpose(v, [1, 0])?;
        let v = b.shape(v, &[t, 1, h])?;
        let k = b.norm_channels(w, &format!("{p}.norm_key"), k, c, t)?;
        let q = b.norm_channels(w, &format!("{p}.norm_query"), x, c, t)?;
        let prod = b.g.binary(Mul, k, q)?;
        let dot = b.g.reduce_sum(prod, 2)?;
        let gate = b.lexical_gate(dot, h)?;
        let gated = b.g.binary(Mul, v, gate)?;
        let z = b.norm_channels(w, &format!("{p}.norm_conv"), gated, c, t)?;
        let (local, next) = b.windows(w, p, z, state.as_ref(), c.ngram_size, t)?;
        let local = b.shape(local, &[t, n, h])?;
        let y = b.g.binary(Add, x, gated)?;
        let y = b.g.binary(Add, y, local)?;
        let [out, next] = self.run(&format!("{p}.prefix"), b, [y, next])?;
        *state = Some(next);
        Ok(out)
    }

    fn linear_batch(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<D::Buffer>,
        state: &mut Layer<D::Buffer>,
    ) -> Result<Tensor<D::Buffer>> {
        let (h, k, d, n) = (
            c.linear_num_value_heads,
            c.linear_num_key_heads,
            c.linear_key_head_dim,
            c.linear_value_head_dim,
        );
        let t = x.desc.shape[1];
        let mut b = Build::new();
        let original = x;
        let x = b.resident(x);
        let qkv = b.matrix(w, &format!("{p}.in_proj_qkv"), x)?;
        let qkv = b.g.transpose(qkv, [1, 0])?;
        let (qkv, conv) = b.windows(w, p, qkv, state.conv.as_ref(), 1, t)?;
        let q = b.g.slice(qkv, 1, 0, k * d)?;
        let key = b.g.slice(qkv, 1, k * d, k * d)?;
        let v = b.g.slice(qkv, 1, 2 * k * d, h * n)?;
        let q = b.expand(q, t * h, t * k, d, 1. / (d as f64).sqrt())?;
        let key = b.expand(key, t * h, t * k, d, 1.)?;
        let q = b.shape(q, &[t, h, d])?;
        let key = b.shape(key, &[t, h, d])?;
        let [a, beta] = b.projections(w, p, ["in_proj_a", "in_proj_b"], x)?;
        let bias = b.constant(w.get(&format!("{p}.dt_bias"))?, [h, 1]);
        let log = b.constant(w.get(&format!("{p}.A_log"))?, [h, 1]);
        let a = b.g.binary(Add, a, bias)?;
        let softplus = b.softplus(a)?;
        let exp = b.g.unary(Exp, log)?;
        let step = b.g.binary(Mul, softplus, exp)?;
        let neg = scale(&mut b.g, step, -1.)?;
        let decay = b.g.unary(Exp, neg)?;
        let decay = b.g.transpose(decay, [1, 0])?;
        let beta = b.sigmoid(beta)?;
        let beta = b.g.transpose(beta, [1, 0])?;
        let mut s = match &state.delta {
            Some(v) => b.resident(v),
            None => b.input(vec![0.; h * d * n], [h, d, n]),
        };
        // A single queue operation avoids building an O(T) recurrence
        // graph when the backend supports the same two-output primitive.
        let mut saved = None;
        let mut x = x;
        let y = if self.device.supports_scan() && d <= 128 {
            let s = b.shape(s, &[h * d, n])?;
            let [q, key, v, decay, beta, history, initial] =
                self.run(&format!("{p}.inputs"), b, [q, key, v, decay, beta, conv, s])?;
            let scan = tensor_engine_runtime::RankOneScan {
                shape: [t, h, d, n],
                initial: initial.buffer.as_ref(),
                key: key.buffer.as_ref(),
                target: v.buffer.as_ref(),
                query: q.buffer.as_ref(),
                decay: decay.buffer.as_ref(),
                gain: beta.buffer.as_ref(),
            };
            let out = self.device.submit_scan(scan)?;
            let [next, y] = self.track(out)?;

            b = Build::new();
            x = b.resident(original);
            let id = b.resident(&y);
            saved = Some((history, next, y));
            id
        } else {
            let mut results = Vec::new();
            for i in 0..t {
                let q = b.token(q, i, &[h, 1, d])?;
                let key = b.token(key, i, &[h, d, 1])?;
                let v = b.token(v, i, &[h, 1, n])?;
                let decay = b.token(decay, i, &[h, 1, 1])?;
                let beta = b.token(beta, i, &[h, 1, 1])?;
                let (y, next) = b.delta(s, q, key, v, decay, beta)?;
                s = next;
                results.push(y);
            }
            b.g.concat_many(&results, 0)?
        };
        let y = b.shape(y, &[t * h, n])?;
        let y = b.rms(w, &format!("{p}.norm"), y, n, c.rms_norm_eps, false)?;
        let gate = b.matrix(w, &format!("{p}.in_proj_z"), x)?;
        let gate = if c.output_gate_type.as_deref() == Some("sigmoid") {
            b.sigmoid(gate)?
        } else {
            b.silu(gate)?
        };
        let y = b.shape(y, &[t, h * n])?;
        let y = b.g.transpose(y, [1, 0])?;
        let y = b.g.binary(Mul, y, gate)?;
        let y = b.matrix(w, &format!("{p}.out_proj"), y)?;
        let [out, conv, next] = if let Some((history, next, _projections)) = saved {
            let [out] = self.run(&format!("{p}.projection"), b, [y])?;
            [out, history, next]
        } else {
            self.run(&format!("{p}.prefix"), b, [y, conv, s])?
        };
        state.conv = Some(conv);
        state.delta = Some(next);
        Ok(out)
    }
}
impl<B> Build<B> {
    fn token(&mut self, x: Id, i: usize, shape: &[usize]) -> Result<Id> {
        let row = self.g.slice(x, 0, i, 1)?;
        self.shape(row, shape)
    }
}

impl<D: Device> Engine<D> {
    fn expert_batch(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<D::Buffer>,
        residual: Residual<'_, D::Buffer>,
    ) -> Result<Tensor<D::Buffer>> {
        let (t, k, h) = (x.desc.shape[1], c.num_experts_per_tok, c.hidden_size);
        let mut b = Build::new();
        let input = b.resident(x);
        let logits = b.matrix(w, &format!("{p}.gate"), input)?;
        let logits = b.g.transpose(logits, [1, 0])?;
        let probs = b.g.softmax(logits)?;
        let ids = b.g.top_k_indices(probs, k)?;
        let mut shares = b.g.top_k_values(probs, k)?;
        if c.norm_topk_prob.unwrap_or(true) {
            let sum = b.g.reduce_sum(shares, 1)?;
            let inv = b.g.unary(Reciprocal, sum)?;
            shares = b.g.binary(Mul, shares, inv)?;
        }
        let gu = format!("{p}.experts.gate_up_proj");
        let down = format!("{p}.experts.down_proj");
        let [experts, width, hidden] = *w.shape(&gu)? else {
            return Err("expected packed experts".into());
        };
        let mid = width / 2;
        if experts != c.num_experts
            || hidden != h
            || width != 2 * mid
            || w.shape(&down)? != [experts, h, mid]
        {
            return Err("bad expert shape".into());
        }
        // Keep the route tensor in the graph. Both products restore
        // [token, choice] order, including repeated choices across tokens.
        if self.device_routes && t.checked_mul(k).is_some_and(|n| u16::try_from(n).is_ok()) {
            let bank = b.constant(w.transposed_bank(&gu)?, [experts, h, width]);
            let output = b.constant(w.transposed_bank(&down)?, [experts, mid, h]);
            let tokens = b.g.transpose(input, [1, 0])?;
            let tokens = b.shape(tokens, &[t, 1, 1, h])?;
            let pair = b.g.grouped_matmul(tokens, bank, ids)?;
            let gate = b.g.slice(pair, 3, 0, mid)?;
            let up = b.g.slice(pair, 3, mid, mid)?;
            let hidden = Op::SiluMul { gate, up }.lower(&mut b.g)?;
            let values = b.g.grouped_matmul(hidden, output, ids)?;
            let values = b.shape(values, &[t, k, h])?;
            let shares = b.shape(shares, &[t, k, 1])?;
            let weighted = b.g.binary(Mul, values, shares)?;
            let sum = b.g.reduce_sum(weighted, 1)?;
            let sum = b.shape(sum, &[t, h])?;
            let sum = b.g.transpose(sum, [1, 0])?;
            let [total] = self.run(&format!("{p}.prefix.resident_groups"), b, [sum])?;
            return self.shared_expert(w, p, x, &total, residual);
        }
        let [ids, shares] = self.run(&format!("{p}.prefix.route"), b, [ids, shares])?;
        // Only routing metadata crosses the boundary. The activations,
        // scores and expert bank stay resident.
        let mut selected = vec![0u32; t * k];
        self.device.download_output(
            &ids.buffer,
            &mut MutableBufferView::from_slice(&mut selected),
        )?;
        self.stats.downloaded_bytes += selected.len() * 4;
        let mut groups = vec![vec![]; c.num_experts];
        for (rank, id) in selected.into_iter().enumerate() {
            groups
                .get_mut(id as usize)
                .ok_or("invalid device route")?
                .push(rank);
        }
        let mut b = Build::new();
        let features = b.resident(x);
        let tokens = b.g.transpose(features, [1, 0])?;
        let bank = b.constant(w.get(&gu)?, [experts, width, h]);
        let output = b.constant(w.get(&down)?, [experts, h, mid]);
        let mut inverse = vec![0; t * k];
        let mut pos = 0;
        let mut results = vec![];
        for (id, ranks) in groups.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
            let mut rows = vec![];
            for &rank in ranks {
                inverse[rank] = pos;
                pos += 1;
                rows.push((rank / k) as u32);
            }
            let rows = b.ids(rows);
            let input = b.g.gather(tokens, rows, 0)?;
            let input = b.g.transpose(input, [1, 0])?;
            let pair = b.token(bank, id, &[width, h])?;
            let down = b.token(output, id, &[h, mid])?;
            let pair = b.g.matmul(pair, input)?;
            let gate = b.g.slice(pair, 0, 0, mid)?;
            let up = b.g.slice(pair, 0, mid, mid)?;
            let hidden = Op::SiluMul { gate, up }.lower(&mut b.g)?;
            let value = b.g.matmul(down, hidden)?;
            results.push(b.g.transpose(value, [1, 0])?);
        }
        let joined = b.g.concat_many(&results, 0)?;
        let inverse = b.ids(inverse);
        let y = b.g.gather(joined, inverse, 0)?;
        let y = b.shape(y, &[t, k, h])?;
        let shares = b.resident(&shares);
        let shares = b.shape(shares, &[t, k, 1])?;
        let y = b.g.binary(Mul, y, shares)?;
        let y = b.g.reduce_sum(y, 1)?;
        let y = b.shape(y, &[t, h])?;
        let y = b.g.transpose(y, [1, 0])?;
        // Keep the shared expert's weight slots independent of the
        // number of selected experts.
        let [total] = self.run(&format!("{p}.prefix.groups"), b, [y])?;
        self.shared_expert(w, p, x, &total, residual)
    }
}

impl<D: Device> Engine<D> {
    fn cache_batch(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<D::Buffer>,
        state: &mut Layer<D::Buffer>,
        start: usize,
    ) -> Result<()> {
        let (t, kv, d) = (x.desc.shape[1], c.num_key_value_heads, c.head_dim);
        let mut b = Build::new();
        let x = b.resident(x);
        let [key, value] = b.projections(w, p, ["k_proj", "v_proj"], x)?;
        let key = b.g.transpose(key, [1, 0])?;
        let key = b.shape(key, &[t * kv, d])?;
        let key = b.rms(w, &format!("{p}.k_norm"), key, d, c.rms_norm_eps, true)?;
        let key = b.rotate_rows(c, key, d, (0..t * kv).map(|i| start + i / kv))?;
        let key = b.shape(key, &[t, kv * d])?;
        let value = b.g.transpose(value, [1, 0])?;
        let pair = b.g.concat(key, value, 1)?;
        let cache = if let Some(old) = &state.kv {
            let old = b.resident(old);
            b.g.concat(old, pair, 0)?
        } else {
            pair
        };
        let index = format!("{p}.indexer");
        let width = c.indexer_head_dim;
        let qk = b.matrix(w, &format!("{index}.index_qk_proj"), x)?;
        let keys = b.g.slice(qk, 0, c.indexer_n_heads * width, width)?;
        let keys = b.g.transpose(keys, [1, 0])?;
        let group = c.indexer_compress_ratio;
        let keys = scale(&mut b.g, keys, 1. / group as f64)?;
        let mut tail = state.pending.as_ref().map(|v| b.resident(v));
        // Only the leading and trailing partial groups need state.
        // Reduce complete groups together, keeping the same time order.
        let mut done = vec![];
        let first = if tail.is_some() {
            t.min(group - start % group)
        } else {
            0
        };
        let groups = (t - first) / group;
        let end = first + groups * group;
        for i in (0..first).chain(end..t) {
            let key = b.g.slice(keys, 0, i, 1)?;
            let next = match tail {
                Some(old) => b.g.binary(Add, old, key)?,
                None => key,
            };
            if (start + i + 1).is_multiple_of(group) {
                done.push(next);
                tail = None;
            } else {
                tail = Some(next);
            }
        }
        let count = done.len() + groups;
        if groups > 0 {
            let rows = if first == 0 {
                b.g.slice(keys, 0, 0, end)?
            } else {
                // Reduction kernels require a base-aligned input.
                let indices = b.ids((first..end).map(|i| i as u32).collect());
                b.g.gather(keys, indices, 0)?
            };
            let rows = b.shape(rows, &[groups, group, width])?;
            let sums = b.g.reduce_sum(rows, 1)?;
            done.push(b.shape(sums, &[groups, width])?);
        }
        let mut pool = None;
        if count != 0 {
            pool = state.pool.as_ref().map(|v| b.resident(v));
            let keys = b.g.concat_many(&done, 0)?;
            let keys = b.rms(
                w,
                &format!("{index}.k_layernorm"),
                keys,
                width,
                c.rms_norm_eps,
                true,
            )?;
            let keys = b.rotate_rows(
                c,
                keys,
                width,
                (0..count).map(|i| (start / group + i) * group),
            )?;
            pool = Some(match pool {
                Some(old) => b.g.concat(old, keys, 0)?,
                None => keys,
            });
        }
        if (start + t) % group == 1 && tail.is_some() {
            // Gather requires a whole input. Read the final key directly
            // instead of gathering from a slice with a nonzero offset.
            let row = b.ids(vec![(t - 1) as u32]);
            tail = Some(b.g.gather(keys, row, 0)?);
        }
        let slot = format!("{p}.prefix.{}.{}", pool.is_some(), tail.is_some());
        match (pool, tail) {
            (Some(pool), Some(tail)) => {
                let [cache, pool, tail] = self.run(&slot, b, [cache, pool, tail])?;
                state.kv = Some(cache);
                state.pool = Some(pool);
                state.pending = Some(tail);
            }
            (Some(pool), None) => {
                let [cache, pool] = self.run(&slot, b, [cache, pool])?;
                state.kv = Some(cache);
                state.pool = Some(pool);
                state.pending = None;
            }
            (None, Some(tail)) => {
                let [cache, tail] = self.run(&slot, b, [cache, tail])?;
                state.kv = Some(cache);
                state.pending = Some(tail);
            }
            _ => return Err("missing index state".into()),
        }
        Ok(())
    }
}
