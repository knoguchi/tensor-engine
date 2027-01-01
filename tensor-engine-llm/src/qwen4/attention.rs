use super::{Result, model::*, ops::*, weights::Weights};

fn rotate(x: &mut [f32], d: usize, c: &Config, pos: usize) -> Result<()> {
    let width =
        (c.head_dim as f64 * c.rope_parameters.partial_rotary_factor.unwrap_or(1.)) as usize;
    if width > d || !width.is_multiple_of(2) {
        return Err("invalid rotary width".into());
    }
    for i in 0..width / 2 {
        let angle = pos as f64
            / c.rope_parameters
                .rope_theta
                .powf(2. * i as f64 / width as f64);
        let (s, cos) = (angle as f32).sin_cos();
        for head in x.chunks_exact_mut(d) {
            let j = i + width / 2;
            (head[i], head[j]) = (head[i] * cos - head[j] * s, head[j] * cos + head[i] * s);
        }
    }
    Ok(())
}
impl Layer {
    pub fn linear(&mut self, w: &mut Weights, c: &Config, p: &str, x: &[f32]) -> Result<Vec<f32>> {
        let (h, k, d, n) = (
            c.linear_num_value_heads,
            c.linear_num_key_heads,
            c.linear_key_head_dim,
            c.linear_value_head_dim,
        );
        let qkv = w.linear(&format!("{p}.in_proj_qkv"), x)?;
        let qkv = self
            .qkv
            .step(qkv, &w.get(&format!("{p}.conv1d.weight"))?, 1)?;
        if qkv.len() != 2 * k * d + h * n {
            return Err("invalid QKV widths".into());
        }
        let expand = |input: &[f32], scale: f32| {
            let mut heads = Vec::with_capacity(h * d);
            for head in input.chunks_exact(d) {
                let f = scale / (head.iter().map(|a| a * a).sum::<f32>() + 1e-6).sqrt();
                for _ in 0..h / k {
                    heads.extend(head.iter().map(|a| a * f))
                }
            }
            heads
        };
        let q = expand(&qkv[..k * d], 1. / (d as f32).sqrt());
        let key = expand(&qkv[k * d..2 * k * d], 1.);
        let a = w.linear(&format!("{p}.in_proj_a"), x)?;
        let b = w.linear(&format!("{p}.in_proj_b"), x)?;
        let bias = w.get(&format!("{p}.dt_bias"))?;
        let log = w.get(&format!("{p}.A_log"))?;
        if [a.len(), b.len(), bias.len(), log.len()]
            .iter()
            .any(|&v| v != h)
        {
            return Err("invalid delta heads".into());
        }
        let decay: Vec<_> = (0..h)
            .map(|i| {
                let t = a[i] + bias[i];
                let softplus = t.max(0.) + (-t.abs()).exp().ln_1p();
                (-log[i].exp() * softplus).exp()
            })
            .collect();
        let beta: Vec<_> = b.into_iter().map(sigmoid).collect();
        let y = w.ops.delta(
            &mut self.recurrent,
            &q,
            &key,
            &qkv[2 * k * d..],
            &decay,
            &beta,
        )?;
        let weight = w.get(&format!("{p}.norm.weight"))?;
        let mut y = w.ops.norm(&y, &weight, n, c.rms_norm_eps, 0.)?;
        let gate = w.linear(&format!("{p}.in_proj_z"), x)?;
        if c.output_gate_type.as_deref() == Some("sigmoid") {
            for (a, g) in y.iter_mut().zip(gate) {
                *a *= sigmoid(g)
            }
        } else {
            y = w.ops.swiglu(&gate, &y)?
        }
        w.linear(&format!("{p}.out_proj"), &y)
    }

    // Score complete groups and always include the uncompressed tail.
    fn select(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &[f32],
        pos: usize,
    ) -> Result<Vec<usize>> {
        let d = c.indexer_head_dim;
        let group = c.indexer_compress_ratio;
        let qk = w.linear(&format!("{p}.index_qk_proj"), x)?;
        if qk.len() != d * (c.indexer_n_heads + 1) {
            return Err("invalid indexer width".into());
        }
        let (q, k) = qk.split_at(d * c.indexer_n_heads);
        if self.pending.is_empty() {
            self.pending.resize(d, 0.)
        }
        add_scaled(&mut self.pending, k, 1. / group as f32);
        let len = pos + 1;
        if len.is_multiple_of(group) {
            let mut key = w.rms(&format!("{p}.k_layernorm"), &self.pending, d, c)?;
            rotate(&mut key, d, c, len - group)?;
            self.compressed.extend(key);
            self.pending.fill(0.);
        }
        let count = len / group;
        let keep = c.indexer_budget / group;
        if count <= keep {
            return Ok((0..len).collect());
        }
        let mut q = w.rms(&format!("{p}.q_layernorm"), q, d, c)?;
        rotate(&mut q, d, c, pos)?;
        let mut scores = vec![0.; count];
        for head in q.chunks_exact(d) {
            for (a, b) in scores
                .iter_mut()
                .zip(w.ops.project(&self.compressed, head, None)?)
            {
                *a += b.max(0.)
            }
        }
        let mut selected = Vec::new();
        for (i, _) in top(&scores, keep, false)? {
            selected.extend(i * group..(i + 1) * group)
        }
        selected.sort_unstable();
        selected.extend(count * group..len);
        Ok(selected)
    }

    pub fn indexed(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>> {
        let d = c.head_dim;
        let kv = c.num_key_value_heads;
        let combined = w.linear(&format!("{p}.q_proj"), x)?;
        let k = w.linear(&format!("{p}.k_proj"), x)?;
        let v = w.linear(&format!("{p}.v_proj"), x)?;
        if combined.len() != 2 * c.num_attention_heads * d || k.len() != kv * d || v.len() != kv * d
        {
            return Err("invalid attention shapes".into());
        }
        let mut query = Vec::new();
        let mut gate = Vec::new();
        for head in combined.chunks_exact(2 * d) {
            query.extend_from_slice(&head[..d]);
            gate.extend_from_slice(&head[d..]);
        }
        let mut q = w.rms(&format!("{p}.q_norm"), &query, d, c)?;
        let mut k = w.rms(&format!("{p}.k_norm"), &k, d, c)?;
        rotate(&mut q, d, c, pos)?;
        rotate(&mut k, d, c, pos)?;
        self.keys.push(k);
        self.values.push(v);
        let indices = self.select(w, c, &format!("{p}.indexer"), x, pos)?;
        let gather = |cache: &[Vec<f32>]| {
            let mut out = Vec::with_capacity(indices.len() * kv * d);
            for i in 0..kv {
                for &token in &indices {
                    out.extend_from_slice(&cache[token][i * d..(i + 1) * d])
                }
            }
            out
        };
        let mut y = w
            .ops
            .attention(&q, &gather(&self.keys), &gather(&self.values), kv, d)?;
        for (a, g) in y.iter_mut().zip(gate) {
            *a *= sigmoid(g)
        }
        w.linear(&format!("{p}.o_proj"), &y)
    }
}
