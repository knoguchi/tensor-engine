//! Dilated PLE convolution, causal QKV convolution and gated DeltaNet.
use super::*;

impl<B> Build<B> {
    fn conv(
        &mut self,
        w: &mut Weights,
        p: &str,
        x: Id,
        history: Option<&Tensor<B>>,
        width: usize,
        dilation: usize,
    ) -> Result<(Id, Id)> {
        let kernel = w.get(&format!("{p}.conv1d.weight"))?;
        if !kernel.len().is_multiple_of(width) {
            return Err("invalid convolution width".into());
        }
        let taps = kernel.len() / width;
        let past = (taps - 1) * dilation;
        let filter = self.constant(kernel, [width, taps]);
        let x = self.shape(x, &[1, width])?;
        if past == 0 {
            let filter = self.shape(filter, &[1, width])?;
            let y = self.g.binary(Mul, x, filter)?;
            return Ok((self.silu(y)?, x));
        }
        let prev = match history {
            Some(v) => self.resident(v),
            None => self.input(vec![0.; past * width], [past, width]),
        };
        let all = self.g.concat(prev, x, 0)?;
        // A resident output needs its own whole allocation. Exporting a
        // contiguous slice of 'all' would copy it through the host and
        // drain the queue. Slice the input instead and append on device.
        let next = if past == 1 {
            x
        } else {
            let retained = self.g.slice(prev, 0, 1, past - 1)?;
            self.g.concat(retained, x, 0)?
        };
        let rows = if dilation == 1 {
            all
        } else {
            let idx = self.ids((0..taps).map(|i| (i * dilation) as u32).collect());
            self.g.gather(all, idx, 0)?
        };
        let filter = self.g.transpose(filter, [1, 0])?;
        let products = self.g.binary(Mul, rows, filter)?;
        let y = self.g.reduce_sum(products, 0)?;
        Ok((self.silu(y)?, next))
    }

    // log(1+exp(x)) = max(x,0) + 2 atanh(t), t = exp(-|x|)/(2+exp(-|x|)).
    // t <= 1/3, so the omitted odd powers after t^15 sum to < 1.1e-9.
    pub(super) fn softplus(&mut self, x: Id) -> Result<Id> {
        let abs = self.g.unary(Abs, x)?;
        let neg = scale(&mut self.g, abs, -1.)?;
        let u = self.g.unary(Exp, neg)?;
        let two = self.scalar(2.)?;
        let denom = self.g.binary(Add, two, u)?;
        let inv = self.g.unary(Reciprocal, denom)?;
        let t = self.g.binary(Mul, u, inv)?;
        let square = self.g.binary(Mul, t, t)?;
        let mut poly = self.scalar(2. / 15.)?;
        for i in (0..7).rev() {
            let coeff = self.scalar(2. / (2 * i + 1) as f64)?;
            let term = self.g.binary(Mul, poly, square)?;
            poly = self.g.binary(Add, term, coeff)?;
        }
        let correction = self.g.binary(Mul, t, poly)?;
        let zero = self.scalar(0.)?;
        let positive = self.g.binary(Max, x, zero)?;
        Ok(self.g.binary(Add, positive, correction)?)
    }

    pub(super) fn expand(
        &mut self,
        x: Id,
        h: usize,
        k: usize,
        d: usize,
        factor: f64,
    ) -> Result<Id> {
        let x = self.shape(x, &[k, d])?;
        let square = self.g.binary(Mul, x, x)?;
        let sum = self.g.reduce_sum(square, 1)?;
        let eps = self.scalar(1e-6)?;
        let sum = self.g.binary(Add, sum, eps)?;
        let length = self.g.unary(Sqrt, sum)?;
        let inv = self.g.unary(Reciprocal, length)?;
        let f = scale(&mut self.g, inv, factor)?;
        let unit = self.g.binary(Mul, x, f)?;
        if h == k {
            return Ok(unit);
        }
        let rows = self.ids((0..h).map(|i| (i / (h / k)) as u32).collect());
        Ok(self.g.gather(unit, rows, 0)?)
    }
}
impl<D: Device> Engine<D> {
    pub(super) fn lexical(
        &mut self,
        w: &mut Weights,
        c: &Config,
        p: &str,
        x: &Tensor<D::Buffer>,
        history: &[u32],
        state: &mut Option<Tensor<D::Buffer>>,
    ) -> Result<Tensor<D::Buffer>> {
        let mut b = Build::new();
        let h = c.hidden_size;
        let mut emb = None;
        for (name, row, width) in lexical_rows(w, c, p, history)? {
            let v = b.row(w, &name, row, width)?;
            emb = Some(match emb {
                None => v,
                Some(prev) => b.g.concat(prev, v, 1)?,
            });
        }
        let emb = b.g.transpose(emb.ok_or("empty n-grams")?, [1, 0])?;
        let x = b.resident(x);
        let k = b.matrix(w, &format!("{p}.key_proj"), emb)?;
        let v = b.matrix(w, &format!("{p}.value_proj"), emb)?;
        let k = b.shape(k, &[c.hc_count, h])?;
        let v = b.shape(v, &[1, h])?;
        let k = b.rms(w, &format!("{p}.norm_key"), k, h, c.rms_norm_eps, true)?;
        let q = b.rms(w, &format!("{p}.norm_query"), x, h, c.rms_norm_eps, true)?;
        let prod = b.g.binary(Mul, k, q)?;
        let dot = b.g.reduce_sum(prod, 1)?;
        let gate = b.lexical_gate(dot, h)?;
        let gated = b.g.binary(Mul, v, gate)?;
        let z = b.rms(w, &format!("{p}.norm_conv"), gated, h, c.rms_norm_eps, true)?;
        let (local, next) = b.conv(w, p, z, state.as_ref(), h * c.hc_count, c.ngram_size)?;
        let local = b.shape(local, &[c.hc_count, h])?;
        let y = b.g.binary(Add, x, gated)?;
        let y = b.g.binary(Add, y, local)?;
        let [out, next] = self.run(p, b, [y, next])?;
        *state = Some(next);
        Ok(out)
    }

    pub(super) fn linear(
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
        let mut b = Build::new();
        let x = b.resident(x);
        let qkv = b.matrix(w, &format!("{p}.in_proj_qkv"), x)?;
        let (qkv, conv) = b.conv(w, p, qkv, state.conv.as_ref(), 2 * k * d + h * n, 1)?;
        let q = b.g.slice(qkv, 1, 0, k * d)?;
        let key = b.g.slice(qkv, 1, k * d, k * d)?;
        let v = b.g.slice(qkv, 1, 2 * k * d, h * n)?;
        let q = b.expand(q, h, k, d, 1. / (d as f64).sqrt())?;
        let key = b.expand(key, h, k, d, 1.)?;
        let q = b.shape(q, &[h, 1, d])?;
        let key = b.shape(key, &[h, d, 1])?;
        let v = b.shape(v, &[h, 1, n])?;
        let a = b.matrix(w, &format!("{p}.in_proj_a"), x)?;
        let beta = b.matrix(w, &format!("{p}.in_proj_b"), x)?;
        let bias = b.constant(w.get(&format!("{p}.dt_bias"))?, [h, 1]);
        let log = b.constant(w.get(&format!("{p}.A_log"))?, [h, 1]);
        let a = b.g.binary(Add, a, bias)?;
        let softplus = b.softplus(a)?;
        let exp = b.g.unary(Exp, log)?;
        let step = b.g.binary(Mul, softplus, exp)?;
        let neg = scale(&mut b.g, step, -1.)?;
        let decay = b.g.unary(Exp, neg)?;
        let decay = b.shape(decay, &[h, 1, 1])?;
        let beta = b.sigmoid(beta)?;
        let beta = b.shape(beta, &[h, 1, 1])?;
        let s = match &state.delta {
            Some(v) => b.resident(v),
            None => b.input(vec![0.; h * d * n], [h, d, n]),
        };
        let (y, next) = b.delta(s, q, key, v, decay, beta)?;
        let y = b.shape(y, &[h, n])?;
        let y = b.rms(w, &format!("{p}.norm"), y, n, c.rms_norm_eps, false)?;
        let gate = b.matrix(w, &format!("{p}.in_proj_z"), x)?;
        let gate = if c.output_gate_type.as_deref() == Some("sigmoid") {
            b.sigmoid(gate)?
        } else {
            b.silu(gate)?
        };
        let y = b.shape(y, &[h * n, 1])?;
        let y = b.g.binary(Mul, y, gate)?;
        let y = b.matrix(w, &format!("{p}.out_proj"), y)?;
        let [out, conv, next] = self.run(p, b, [y, conv, next])?;
        state.conv = Some(conv);
        state.delta = Some(next);
        Ok(out)
    }
}
impl<B> Build<B> {
    pub(super) fn lexical_gate(&mut self, dot: Id, h: usize) -> Result<Id> {
        let dot = scale(&mut self.g, dot, 1. / (h as f64).sqrt())?;
        let zero = self.scalar(0.)?;
        let pos = self.g.binary(Less, zero, dot)?;
        let neg = self.g.binary(Less, dot, zero)?;
        let neg = scale(&mut self.g, neg, -1.)?;
        let sign = self.g.binary(Add, pos, neg)?;
        let magnitude = self.g.unary(Abs, dot)?;
        let floor = self.scalar(1e-6)?;
        let magnitude = self.g.binary(Max, magnitude, floor)?;
        let root = self.g.unary(Sqrt, magnitude)?;
        let signed = self.g.binary(Mul, root, sign)?;
        let gate = self.sigmoid(signed)?;
        Ok(gate)
    }
    pub(super) fn delta(
        &mut self,
        s: Id,
        q: Id,
        key: Id,
        v: Id,
        decay: Id,
        beta: Id,
    ) -> Result<(Id, Id)> {
        let s = self.g.binary(Mul, s, decay)?;
        let kt = self.g.transpose(key, [0, 2, 1])?;
        let pred = self.g.matmul(kt, s)?;
        let neg = scale(&mut self.g, pred, -1.)?;
        let diff = self.g.binary(Add, v, neg)?;
        let correction = self.g.binary(Mul, beta, diff)?;
        let update = self.g.matmul(key, correction)?;
        let next = self.g.binary(Add, s, update)?;
        let y = self.g.matmul(q, next)?;
        Ok((y, next))
    }
}
