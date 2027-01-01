//! Token-major KV and compressed index keys remain on device. Top-k indices
//! directly gather complete groups before appending the uncompressed tail.
use super::*;

impl<B> Build<B> {
    fn rotate(&mut self, c: &Config, x: Id, d: usize, pos: usize) -> Result<Id> {
        self.rotate_rows(c, x, d, std::iter::once(pos))
    }

    pub(super) fn rotate_rows(
        &mut self,
        c: &Config,
        x: Id,
        d: usize,
        positions: impl Iterator<Item = usize>,
    ) -> Result<Id> {
        let width =
            (c.head_dim as f64 * c.rope_parameters.partial_rotary_factor.unwrap_or(1.)) as usize;
        if width > d || !width.is_multiple_of(2) {
            return Err("invalid rotary width".into());
        }
        if width == 0 {
            return Ok(x);
        }
        let half = width / 2;
        // Same approach as Granite: position tables are graph inputs.
        let (sin, cos): (Vec<_>, Vec<_>) = positions
            .flat_map(|pos| {
                (0..half).map(move |i| {
                    let angle = pos as f64
                        / c.rope_parameters
                            .rope_theta
                            .powf(2. * i as f64 / width as f64);
                    (angle as f32).sin_cos()
                })
            })
            .unzip();
        let rows = sin.len() / half;
        let sin = self.input(sin, [rows, half]);
        let cos = self.input(cos, [rows, half]);
        let a = self.g.slice(x, 1, 0, half)?;
        let b = self.g.slice(x, 1, half, half)?;
        let ac = self.g.binary(Mul, a, cos)?;
        let bs = self.g.binary(Mul, b, sin)?;
        let minus_bs = scale(&mut self.g, bs, -1.)?;
        let first = self.g.binary(Add, ac, minus_bs)?;
        let bc = self.g.binary(Mul, b, cos)?;
        let asin = self.g.binary(Mul, a, sin)?;
        let second = self.g.binary(Add, bc, asin)?;
        let rot = self.g.concat(first, second, 1)?;
        if width == d {
            return Ok(rot);
        }
        let tail = self.g.slice(x, 1, width, d - width)?;
        Ok(self.g.concat(rot, tail, 1)?)
    }
}

struct CacheUpdate {
    cache: Id,
    pool: Option<Id>,
    pending: Id,
    qk: Id,
}

impl<B> Build<B> {
    // These are the only attention values needed by subsequent tokens.
    fn append_kv(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: Id,
        state: &Layer<B>,
        pos: usize,
    ) -> Result<CacheUpdate> {
        let (d, kv) = (c.head_dim, c.num_key_value_heads);
        let k = self.matrix(w, &format!("{p}.k_proj"), x)?;
        let v = self.matrix(w, &format!("{p}.v_proj"), x)?;
        let k = self.shape(k, &[kv, d])?;
        let k = self.rms(w, &format!("{p}.k_norm"), k, d, c.rms_norm_eps, true)?;
        let k = self.rotate(c, k, d, pos)?;
        let k = self.shape(k, &[1, kv * d])?;
        let v = self.shape(v, &[1, kv * d])?;
        let pair = self.g.concat(k, v, 1)?;
        let cache = if let Some(prev) = &state.kv {
            let prev = self.resident(prev);
            self.g.concat(prev, pair, 0)?
        } else {
            pair
        };
        let len = pos + 1;
        let group = c.indexer_compress_ratio;
        let tail = len % group;
        let index = format!("{p}.indexer");
        let width = c.indexer_head_dim;
        let heads = c.indexer_n_heads;
        let qk = self.matrix(w, &format!("{index}.index_qk_proj"), x)?;
        let key = self.g.slice(qk, 0, heads * width, width)?;
        let key = self.shape(key, &[1, width])?;
        let mut pending = scale(&mut self.g, key, 1. / group as f64)?;
        if let Some(prev) = &state.pending {
            let prev = self.resident(prev);
            pending = self.g.binary(Add, prev, pending)?;
        }
        let mut pool = state.pool.as_ref().map(|prev| self.resident(prev));
        if tail == 0 {
            let k = self.rms(
                w,
                &format!("{index}.k_layernorm"),
                pending,
                width,
                c.rms_norm_eps,
                true,
            )?;
            let k = self.rotate(c, k, width, len - group)?;
            pool = Some(if let Some(rows) = pool {
                self.g.concat(rows, k, 0)?
            } else {
                k
            });
        }
        Ok(CacheUpdate {
            cache,
            pool,
            pending,
            qk,
        })
    }
}

impl<D: Device> Engine<D> {
    pub(super) fn cache_only(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<D::Buffer>,
        state: &mut Layer<D::Buffer>,
        pos: usize,
    ) -> Result<()> {
        let mut b = Build::new();
        let x = b.resident(x);
        let CacheUpdate {
            cache,
            pool,
            pending,
            ..
        } = b.append_kv(w, c, p, x, state, pos)?;
        let complete = (pos + 1).is_multiple_of(c.indexer_compress_ratio);
        let next = if complete {
            pool.ok_or("missing pooled key")?
        } else {
            pending
        };
        let slot = format!(
            "{p}.cache.{}.{}.{}.{}",
            pos > 0,
            state.pending.is_some(),
            state.pool.is_some(),
            complete
        );
        let [cache, next] = self.run(&slot, b, [cache, next])?;
        state.kv = Some(cache);
        if complete {
            state.pool = Some(next);
            state.pending = None;
        } else {
            state.pending = Some(next);
        }
        Ok(())
    }
}
impl<D: Device> Engine<D> {
    pub(super) fn indexed(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<D::Buffer>,
        state: &mut Layer<D::Buffer>,
        pos: usize,
    ) -> Result<Tensor<D::Buffer>> {
        let (d, h, kv) = (c.head_dim, c.num_attention_heads, c.num_key_value_heads);
        let mut b = Build::new();
        let x = b.resident(x);
        let CacheUpdate {
            cache,
            pool,
            pending,
            qk,
        } = b.append_kv(w, c, p, x, state, pos)?;
        let len = pos + 1;
        let group = c.indexer_compress_ratio;
        let count = len / group;
        let tail = len % group;
        let keep = c.indexer_budget / group;
        let index = format!("{p}.indexer");
        let width = c.indexer_head_dim;
        let heads = c.indexer_n_heads;
        let combined = b.matrix(w, &format!("{p}.q_proj"), x)?;
        let combined = b.shape(combined, &[h, 2 * d])?;
        let query = b.g.slice(combined, 1, 0, d)?;
        let gate = b.g.slice(combined, 1, d, d)?;
        let q = b.rms(w, &format!("{p}.q_norm"), query, d, c.rms_norm_eps, true)?;
        let q = b.rotate(c, q, d, pos)?;
        let (selected, n) = if count > keep {
            let q = b.g.slice(qk, 0, 0, heads * width)?;
            let q = b.shape(q, &[heads, width])?;
            let q = b.rms(
                w,
                &format!("{index}.q_layernorm"),
                q,
                width,
                c.rms_norm_eps,
                true,
            )?;
            let q = b.rotate(c, q, width, pos)?;
            let keys = b.g.transpose(pool.ok_or("missing key pool")?, [1, 0])?;
            let dots = b.g.matmul(q, keys)?;
            let zero = b.scalar(0.)?;
            let positive = b.g.binary(Max, dots, zero)?;
            let scores = b.g.reduce_sum(positive, 0)?;
            let scores = b.shape(scores, &[count])?;
            let ids = b.g.top_k_indices(scores, keep)?;
            let full = if tail == 0 {
                cache
            } else {
                b.g.slice(cache, 0, 0, count * group)?
            };
            let groups = b.shape(full, &[count, group * 2 * kv * d])?;
            let gathered = b.g.gather(groups, ids, 0)?;
            let mut selected = b.shape(gathered, &[keep * group, 2 * kv * d])?;
            if tail != 0 {
                let end = b.g.slice(cache, 0, count * group, tail)?;
                selected = b.g.concat(selected, end, 0)?;
            }
            (selected, keep * group + tail)
        } else {
            (cache, len)
        };
        let keys = b.g.slice(selected, 1, 0, kv * d)?;
        let values = b.g.slice(selected, 1, kv * d, kv * d)?;
        let keys = b.shape(keys, &[n, kv, d])?;
        let keys = b.g.transpose(keys, [1, 0, 2])?;
        let values = b.shape(values, &[n, kv, d])?;
        let values = b.g.transpose(values, [1, 0, 2])?;
        let query = b.shape(q, &[kv, h / kv, 1, d])?;
        let mask = b.input(vec![0.; n], [1, n]);
        let y = Op::Attention {
            query,
            keys,
            values,
            mask,
            scale: 1. / (d as f64).sqrt(),
        }
        .lower(&mut b.g)?;
        let y = b.shape(y, &[h, d])?;
        let gain = b.sigmoid(gate)?;
        let y = b.g.binary(Mul, y, gain)?;
        let y = b.shape(y, &[h * d, 1])?;
        let y = b.matrix(w, &format!("{p}.o_proj"), y)?;
        // Slots differ when optional inputs shift, even for equal shapes.
        let slot = format!(
            "{p}.{}.{}.{}.{}.{}",
            pos > 0,
            state.pending.is_some(),
            state.pool.is_some(),
            tail == 0,
            count > keep
        );
        if tail == 0 {
            let [out, cache, pool] =
                self.run(&slot, b, [y, cache, pool.ok_or("missing pooled key")?])?;
            state.kv = Some(cache);
            state.pool = Some(pool);
            state.pending = None;
            Ok(out)
        } else {
            let [out, cache, pending] = self.run(&slot, b, [y, cache, pending])?;
            state.kv = Some(cache);
            state.pending = Some(pending);
            Ok(out)
        }
    }
}
