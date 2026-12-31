//! Stream dense panels along the contraction dimension. Only one output
//! tile and one pair of input panels are live at a time.
use super::*;

pub(crate) struct Contraction {
    shape: [usize; 3],
    tile: [usize; 3],
    pub(crate) peak: usize,
}

impl Contraction {
    pub(crate) fn plan<D: Device>(device: &D, op: &DeviceOp<'_>, budget: usize) -> Option<Self> {
        let [a, b] = op.operands else { return None };
        let ([prefix @ .., k], [inner, n]) =
            (a.descriptor.shape.as_slice(), b.descriptor.shape.as_slice())
        else {
            return None;
        };
        let (k, n) = (*k, *n);
        let m = prefix.iter().try_fold(op.rows, |v, &d| v.checked_mul(d))?;
        if !matches!(op.node, Node::MatMul { .. })
            || a.is_constant
            || !b.is_constant
            || a.is_converted
            || b.is_converted
            || [a.descriptor, b.descriptor, op.output]
                .iter()
                .any(|d| d.plain() != Some(DType::Float32))
            || op.output.shape.split_last() != Some((&n, prefix))
            || k != *inner
            || [m, k, n].contains(&0)
        {
            return None;
        }
        let mut best = None;
        let mut score = None;
        for r in halves(m) {
            for c in halves(n) {
                let Some(room) = (budget / 4).checked_sub(r * c) else {
                    continue;
                };
                // Each individual kernel must be indexable, even for a
                // backing matrix with more than 2^32 elements.
                if r * c > u32::MAX as usize {
                    continue;
                }
                let mut d = k.min(room / (r + c)).min(u32::MAX as usize / r.max(c));
                let (h, w) = (m.div_ceil(r), n.div_ceil(c));
                let traffic = (m as u128 * w as u128 + n as u128 * h as u128) * k as u128;
                while d > 0 {
                    let cost = (traffic, h as u128 * w as u128 * k.div_ceil(d) as u128, w);
                    if score.is_some_and(|s| s <= cost) {
                        break;
                    }
                    let mut peak = 0;
                    let mut valid = true;
                    'check: for (rows, _) in parts(m, r) {
                        for (cols, _) in parts(n, c) {
                            for (depth, _) in parts(k, d) {
                                let bytes = 4 * (rows * cols + depth * (rows + cols));
                                let scratch =
                                    product(op, rows, depth, cols, |t| device.workspace(t));
                                if let Some(extra) = scratch.filter(|&v| v <= budget - bytes) {
                                    peak = peak.max(bytes + extra);
                                } else {
                                    valid = false;
                                    break 'check;
                                }
                            }
                        }
                    }
                    if valid {
                        score = Some(cost);
                        best = Some(Self {
                            shape: [m, k, n],
                            tile: [r, d, c],
                            peak,
                        });
                        break;
                    }
                    d /= 2;
                }
            }
        }
        best
    }

    pub(crate) fn pipeline(
        &self,
        model: &CostModel,
        sessions: usize,
        capacity: [usize; 5],
    ) -> bool {
        model.k_schedule(self.shape, self.tile, sessions, capacity)
    }
    pub(crate) fn run<D: Device>(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        x: &[f32],
        w: &[f32],
        out: &mut [u8],
        pipeline: bool,
    ) -> Result<(usize, usize, usize, bool), TensorError> {
        let [m, k, n] = self.shape;
        let [height, depth, width] = self.tile;
        let _device = hold(Space::Device, self.peak);
        if pipeline
            && depth >= 2
            && depth < k
            && let Some((up, peak)) =
                device.pipeline_contraction(self.shape, self.tile, x, w, out)?
        {
            debug_assert!(peak <= self.peak);
            return Ok((up, 4 * m * n, peak, true));
        }
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut tile = Vec::new();
        let failure = |e| {
            TensorError::new(
                tensor_engine_core::ErrorCode::ResourceExhausted,
                format!("MatMul panel allocation: {e}"),
            )
        };
        if depth < k && height > 1 {
            left.try_reserve_exact(height * depth).map_err(failure)?;
        }
        if width < n {
            right.try_reserve_exact(depth * width).map_err(failure)?;
        }
        tile.try_reserve_exact(height * width * 4)
            .map_err(failure)?;
        let _host = hold(
            Space::Host,
            (left.capacity() + right.capacity()) * 4 + tile.capacity(),
        );
        let (mut up, mut down) = (0, 0);
        for row in (0..m).step_by(height) {
            let r = height.min(m - row);
            for col in (0..n).step_by(width) {
                let c = width.min(n - col);
                let mut acc = None;
                let mut first = true;
                tile.resize(r * c * 4, 0u8);
                let mut flush = |device: &mut D, y: &D::Buffer| -> Result<(), TensorError> {
                    device.download(y, &mut tile)?;
                    down += tile.len();
                    for (i, src) in tile.chunks_exact(c * 4).enumerate() {
                        let start = ((row + i) * n + col) * 4;
                        let dst = &mut out[start..start + c * 4];
                        if first {
                            dst.copy_from_slice(src);
                        } else {
                            for (a, b) in dst
                                .as_chunks_mut::<4>()
                                .0
                                .iter_mut()
                                .zip(src.as_chunks::<4>().0)
                            {
                                *a =
                                    (f32::from_ne_bytes(*a) + f32::from_ne_bytes(*b)).to_ne_bytes();
                            }
                        }
                    }
                    first = false;
                    Ok(())
                };
                for p in (0..k).step_by(depth) {
                    let d = depth.min(k - p);
                    let a = device.upload(BufferView::from_slice(panel(
                        &x[row * k + p..],
                        r,
                        d,
                        k,
                        &mut left,
                    )))?;
                    let b = device.upload(BufferView::from_slice(panel(
                        &w[p * n + col..],
                        d,
                        c,
                        n,
                        &mut right,
                    )))?;
                    up += 4 * d * (r + c);
                    if let Some(y) = &mut acc {
                        if device.accumulate_matmul((r, d, c), &a, &b, y)? {
                            continue;
                        }
                        // A backend without beta=1 can still stream; merge
                        // the partial on the host before allocating another.
                        flush(device, y)?;
                        drop(acc.take());
                    }
                    acc = Some(product(op, r, d, c, |t| device.compute(t, &[&a, &b]))?);
                }
                flush(device, acc.as_ref().unwrap())?;
            }
        }
        Ok((up, down, self.peak, false))
    }
}

fn panel<'a>(
    src: &'a [f32],
    rows: usize,
    cols: usize,
    stride: usize,
    packed: &'a mut Vec<f32>,
) -> &'a [f32] {
    if cols == stride || rows == 1 {
        return &src[..rows * cols];
    }
    packed.clear();
    for line in src.chunks(stride).take(rows) {
        packed.extend_from_slice(&line[..cols]);
    }
    packed
}
