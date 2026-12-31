//! Stream shared matrix panels along the contraction dimension. Only one output
//! tile and one pair of input panels are live at a time.
use super::*;
use tensor_engine_core::{Element, Encoding, Q8Block};

/// K splits preserve the 32-element activation quantization groups even
/// when the weight itself is a plain row-major Int8 matrix.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Dense,
    Int8,
    Columns,
}

impl Layout {
    fn of(w: &TensorDescriptor) -> Option<Self> {
        match (w.dtype, w.encoding) {
            (DType::Float32, Encoding::Plain) => Some(Self::Dense),
            (DType::Int8, Encoding::Plain) => Some(Self::Int8),
            (DType::Float32, Encoding::Q8_0) => Some(Self::Columns),
            _ => None,
        }
    }

    fn bytes(self, k: usize, n: usize) -> usize {
        match self {
            Self::Dense => k * n * 4,
            Self::Int8 => k * n,
            Self::Columns => (k / Q8Block::LEN) * n * size_of::<Q8Block>(),
        }
    }

    fn group(self) -> usize {
        if self == Self::Dense { 1 } else { Q8Block::LEN }
    }
}

pub(crate) struct Contraction {
    layout: Layout,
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
        let layout = Layout::of(b.descriptor)?;
        let group = layout.group();
        let m = prefix.iter().try_fold(op.rows, |v, &d| v.checked_mul(d))?;
        if !matches!(op.node, Node::MatMul { .. })
            || a.is_constant
            || !b.is_constant
            || a.is_converted
            || b.is_converted
            || [a.descriptor, op.output]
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
                let Some(room) = budget.checked_sub(4 * r * c) else {
                    continue;
                };
                // The host matrix can exceed 2^32 elements. A device
                // panel must fit its kernel's element indices.
                if r * c > u32::MAX as usize {
                    continue;
                }
                let per_group = 4 * r * group + layout.bytes(group, c);
                let limit = k.min(u32::MAX as usize / r.max(c));
                let mut d = if limit == k && 4 * r * k + layout.bytes(k, c) <= room {
                    k
                } else {
                    (room / per_group).min(limit / group) * group
                };
                let (h, w) = (m.div_ceil(r), n.div_ceil(c));
                let weights = layout.bytes(k, n) as u128;
                while d > 0 {
                    let passes = if d == k && layout != Layout::Dense {
                        1
                    } else {
                        w
                    };
                    let traffic = 4 * m as u128 * k as u128 * passes as u128 + weights * h as u128;
                    // Prefer contiguous columns over gathering every Q8 block
                    // into a staging buffer when both alternatives fit.
                    let staging = if layout == Layout::Columns && d < k && c > 1 {
                        weights * h as u128
                    } else {
                        0
                    };
                    let cost = (
                        traffic + staging,
                        h as u128 * w as u128 * k.div_ceil(d) as u128,
                        w,
                    );
                    if score.is_some_and(|s| s <= cost) {
                        break;
                    }
                    let mut peak = 0;
                    let mut valid = true;
                    'check: for (rows, _) in parts(m, r) {
                        for (cols, _) in parts(n, c) {
                            for (depth, _) in parts(k, d) {
                                let bytes = 4 * rows * (cols + depth)
                                    + layout.bytes(depth, cols).next_multiple_of(4);
                                let scratch =
                                    product(op, rows, depth, cols, |t| device.workspace(t));
                                if let Some(extra) =
                                    scratch.filter(|&v| bytes <= budget && v <= budget - bytes)
                                {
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
                            layout,
                            shape: [m, k, n],
                            tile: [r, d, c],
                            peak,
                        });
                        break;
                    }
                    // Only the final Int8 group may be incomplete.
                    d = if !d.is_multiple_of(group) {
                        d / group * group
                    } else {
                        (d / group / 2) * group
                    };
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
        self.layout == Layout::Dense && model.k_schedule(self.shape, self.tile, sessions, capacity)
    }
    pub(crate) fn run<D: Device>(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        x: &[f32],
        w: BufferView<'_>,
        out: &mut [u8],
        pipeline: bool,
    ) -> Result<(usize, usize, usize, bool), TensorError> {
        let [m, k, n] = self.shape;
        let depth = self.tile[1];
        let _device = hold(Space::Device, self.peak);
        if self.layout == Layout::Dense
            && pipeline
            && depth >= 2
            && depth < k
            && let Some((up, peak)) =
                device.pipeline_contraction(self.shape, self.tile, x, w.as_slice::<f32>()?, out)?
        {
            debug_assert!(peak <= self.peak);
            return Ok((up, 4 * m * n, peak, true));
        }
        match self.layout {
            Layout::Dense => self.panels(device, op, x, w.as_slice::<f32>()?, out),
            Layout::Int8 => self.panels(device, op, x, w.as_slice::<i8>()?, out),
            Layout::Columns => self.panels(device, op, x, w.as_slice::<Q8Block>()?, out),
        }
    }

    fn panels<D: Device, T: Element>(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        x: &[f32],
        w: &[T],
        out: &mut [u8],
    ) -> Result<(usize, usize, usize, bool), TensorError> {
        let [m, k, n] = self.shape;
        let [height, depth, width] = self.tile;
        let columns = self.layout == Layout::Columns;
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
        if (columns && depth < k && width > 1) || (!columns && width < n && depth > 1) {
            right
                .try_reserve_exact(depth / T::LEN * width)
                .map_err(failure)?;
        }
        tile.try_reserve_exact(height * width * 4)
            .map_err(failure)?;
        let _host = hold(
            Space::Host,
            left.capacity() * 4 + right.capacity() * size_of::<T>() + tile.capacity(),
        );
        let (mut up, mut down) = (0, 0);
        let mut weight_slot = None;
        for row in (0..m).step_by(height) {
            let r = height.min(m - row);
            // Full-depth column strips all consume the same activation.
            let mut input_slot = None;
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
                    if col == 0 || depth < k || self.layout == Layout::Dense {
                        let input = panel(&x[row * k + p..], r, d, k, &mut left);
                        input_slot = Some(
                            device
                                .upload_panel(input_slot.take(), BufferView::from_slice(input))?,
                        );
                        up += size_of_val(input);
                    }
                    let a = input_slot.as_ref().unwrap();
                    let weights = if columns {
                        // Q8 blocks are consecutive down a column, then across columns.
                        panel(
                            &w[(col * k + p) / T::LEN..],
                            c,
                            d / T::LEN,
                            k / T::LEN,
                            &mut right,
                        )
                    } else {
                        panel(&w[p * n + col..], d, c, n, &mut right)
                    };
                    weight_slot = Some(
                        device.upload_panel(weight_slot.take(), BufferView::from_slice(weights))?,
                    );
                    let b = weight_slot.as_ref().unwrap();
                    up += size_of_val(weights);
                    if let Some(y) = &mut acc {
                        let added = if self.layout == Layout::Dense {
                            device.accumulate_matmul((r, d, c), a, b, y)?
                        } else {
                            product(op, r, d, c, |t| device.accumulate_quantized(t, a, b, y))?
                        };
                        if added {
                            continue;
                        }
                        // A backend without beta=1 can still stream; merge
                        // the partial on the host before allocating another.
                        flush(device, y)?;
                        drop(acc.take());
                    }
                    acc = Some(product(op, r, d, c, |t| device.compute(t, &[a, b]))?);
                }
                flush(device, acc.as_ref().unwrap())?;
            }
        }
        Ok((up, down, self.peak, false))
    }
}

fn panel<'a, T: Copy>(
    src: &'a [T],
    rows: usize,
    cols: usize,
    stride: usize,
    packed: &'a mut Vec<T>,
) -> &'a [T] {
    if cols == stride || rows == 1 {
        return &src[..rows * cols];
    }
    packed.clear();
    for line in src.chunks(stride).take(rows) {
        packed.extend_from_slice(&line[..cols]);
    }
    packed
}
