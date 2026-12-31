//! Host-backed matrix products.
mod contraction;
use crate::{CostModel, Device, DeviceOp, Operand, cost::TileCosts};
pub(crate) use contraction::{Contraction, Weights};
use tensor_engine_core::memory::{Space, hold};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_ir::Node;

/// Shape and device storage bound for a dense tiled Float32 product.
pub struct Tiles {
    m: usize,
    rows: usize,
    cols: usize,
    k: usize,
    n: usize,
    pub(crate) peak: usize,
    by_row: bool,
    pub(crate) ns: Option<u128>,
}

// Preserve the physical format even for the last, shorter panel.
fn product<T>(
    op: &DeviceOp<'_>,
    rows: usize,
    k: usize,
    cols: usize,
    apply: impl FnOnce(&DeviceOp<'_>) -> T,
) -> T {
    let input = TensorDescriptor::new(op.operands[0].descriptor.dtype, [k]);
    let rhs = op.operands[1].descriptor;
    let weight = TensorDescriptor::encoded(rhs.dtype, rhs.encoding, [k, cols]);
    let output = TensorDescriptor::new(op.output.dtype, [cols]);
    let operands = [
        Operand {
            descriptor: &input,
            offset: 0,
            is_constant: false,
            is_converted: false,
        },
        Operand {
            descriptor: &weight,
            offset: 0,
            is_constant: true,
            is_converted: false,
        },
    ];
    apply(&DeviceOp {
        id: op.id,
        node: op.node,
        operands: &operands,
        output: &output,
        rows,
    })
}

fn halves(size: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(size), |&x| (x > 1).then_some(x.div_ceil(2)))
}

// At most two distinct shapes per axis, independent of the number of tiles.
pub(crate) fn parts(len: usize, step: usize) -> impl Iterator<Item = (usize, usize)> {
    [(step, len / step), (len % step, 1)]
        .into_iter()
        .filter(|&(size, _)| size != 0)
}

struct StripCost {
    once: f64,
    repeated: f64,
}

fn strip_cost(cost: &TileCosts<'_>, len: usize, step: usize, k: usize, passes: usize) -> StripCost {
    let price = |size| cost.upload(4 * k * size);
    let once = parts(len, step)
        .map(|(size, count)| price(size) * count as f64)
        .sum::<f64>();
    // Reverse direction after each pass. The next pass starts on the
    // preceding pass's last tile, which is still resident.
    let last = (len - 1) % step + 1;
    let repeated = once * passes as f64
        - price(last) * (passes / 2) as f64
        - price(step) * ((passes - 1) / 2) as f64;
    StripCost { once, repeated }
}

impl Tiles {
    /// Full dimensions (M, K, N).
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.m, self.k, self.n)
    }
    /// Maximum tile dimensions (rows, columns).
    pub fn tile(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    /// True if row strips are visited in the outer loop.
    pub fn by_row(&self) -> bool {
        self.by_row
    }
    /// Maximum additional device bytes including workspace.
    pub fn peak_bytes(&self) -> usize {
        self.peak
    }
    pub(crate) fn plan<D: Device>(
        device: &D,
        op: &DeviceOp<'_>,
        budget: usize,
        model: Option<&CostModel>,
    ) -> Option<Self> {
        let [a, b] = op.operands else { return None };
        let ([k], [inner, n]) = (a.descriptor.shape.as_slice(), b.descriptor.shape.as_slice())
        else {
            return None;
        };
        let (m, k, n) = (op.rows, *k, *n);
        if !matches!(op.node, Node::MatMul { .. })
            || a.is_constant
            || !b.is_constant
            || a.is_converted
            || b.is_converted
            || a.descriptor.plain() != Some(DType::Float32)
            || b.descriptor.plain() != Some(DType::Float32)
            || op.output.dtype != DType::Float32
            || op.output.shape != [n]
            || k != *inner
            || m == 0
            || n == 0
            || k == 0
        {
            return None;
        }
        let mut best = None;
        let costs = model.and_then(CostModel::tile_costs);
        let mut priced = None;
        let mut contiguous = None;
        let mut consider = |rows: usize, cols: usize| {
            let mut peak = 0;
            let mut compute = 0.;
            for (r, rc) in parts(m, rows) {
                for (c, cc) in parts(n, cols) {
                    let bytes = 4 * (r * k + k * c + r * c);
                    let Some(w) = product(op, r, k, c, |tile| device.workspace(tile)) else {
                        return false;
                    };
                    if w > budget - bytes {
                        return false;
                    }
                    peak = peak.max(bytes + w);
                    if let Some(cost) = &costs {
                        compute += cost.product_and_export(r, k, c) * (rc * cc) as f64;
                    }
                }
            }
            let height = m.div_ceil(rows);
            let panels = n.div_ceil(cols);
            let calls = height * panels;
            let base = Self {
                m,
                rows,
                cols,
                k,
                n,
                peak,
                by_row: false,
                ns: None,
            };
            if let Some(cost) = &costs {
                let x = strip_cost(cost, m, rows, k, panels);
                let w = strip_cost(cost, n, cols, k, height);
                for (by_row, transfer) in
                    [(false, x.repeated + w.once), (true, x.once + w.repeated)]
                {
                    let ns = (compute + transfer).round() as u128;
                    let score = (ns, calls, panels, by_row);
                    let winner = if panels == 1 {
                        &mut contiguous
                    } else {
                        &mut priced
                    };
                    if winner.as_ref().is_none_or(|(old, _)| score < *old) {
                        *winner = Some((
                            score,
                            Self {
                                by_row,
                                ns: Some(ns),
                                ..base
                            },
                        ));
                    }
                }
            } else {
                // Preserve the uncalibrated #122 shape selection.
                let repeats = if rows == m { 1 } else { panels };
                let score = (calls, (4 * m * k) as u128 * repeats as u128, panels);
                if best.as_ref().is_none_or(|(old, _)| score < *old) {
                    best = Some((score, base));
                }
            }
            true
        };
        // Explore both capacity frontiers. Balance ragged strips so a tiny
        // last tile does not force another pass over the other matrix.
        for transpose in [false, true] {
            if transpose && costs.is_none() {
                break;
            }
            let (outer, inner) = if transpose { (n, m) } else { (m, n) };
            for size in halves(outer) {
                let Some(room) = (budget / 4).checked_sub(size * k) else {
                    continue;
                };
                let width = inner.min(room / (k + size));
                if width == 0 {
                    continue;
                }
                for span in halves(width) {
                    let (r, c) = if transpose {
                        (span, size)
                    } else {
                        (size, span)
                    };
                    let fits = consider(r, c);
                    if costs.is_some() {
                        let balanced = (m.div_ceil(m.div_ceil(r)), n.div_ceil(n.div_ceil(c)));
                        if balanced != (r, c) {
                            consider(balanced.0, balanced.1);
                        }
                    }
                    if fits {
                        break;
                    }
                }
            }
        }
        // A full-width strip uploads each operand once, needs no packing
        // or scatter, and can write directly into the caller's output.
        // Do not trade that away for an estimated copy-size advantage
        // unless the split actually reduces the number of submissions.
        match (contiguous, priced) {
            (Some((a, whole)), Some((b, split))) => Some(if a.1 <= b.1 || a.0 <= b.0 {
                whole
            } else {
                split
            }),
            (Some((_, plan)), _) | (_, Some((_, plan))) => Some(plan),
            _ => best.map(|(_, plan)| plan),
        }
    }

    /// Compare measured worker blocks against the projected device prefix.
    /// Full-device wall time calibrates the tile model for pipeline overlap.
    pub(crate) fn split<D: Device>(
        &self,
        device: &D,
        op: &DeviceOp<'_>,
        budget: usize,
        model: &CostModel,
        pipeline: bool,
        ready: crate::worker::Readiness,
    ) -> Option<Self> {
        let (m, k, n) = self.shape();
        let base = self.ns? as f64;
        let key = ((m, k, n), budget, pipeline);
        let sample = model.sharing.get(&key)?;
        let cpu = sample.cpu_ns as f64;
        let load = model.contention(&key);
        let device_ns = load.and_then(|v| v.gpu).unwrap_or(sample.device_ns);
        let gpu = device_ns as f64;
        let overhead = sample.worker_ns as f64;
        if m < 2 || base == 0. || cpu <= 0. || gpu <= overhead {
            return None;
        }
        // Pool creation delays both lanes. Packing runs concurrently with
        // the GPU prefix and only extends the CPU critical path on a miss.
        let start = if ready.started {
            0
        } else {
            model.worker_start_ns
        };
        let packing = |rows| {
            if ready.packed || rows < tensor_engine_cpu::PackedMatrix::MIN_ROWS {
                0
            } else {
                model.packing.get(&(k, n)).copied().unwrap_or(0)
            }
        };
        if let Some(joined) = load.map(|v| &v.splits).or_else(|| model.joined.get(&key)) {
            let (time, host_rows) = joined
                .iter()
                .map(|(&rows, &warm)| {
                    let pack = packing(rows);
                    // Without an isolated block sample assume no hidden packing.
                    let time = if pack == 0 {
                        warm
                    } else {
                        let host = model
                            .worker_blocks
                            .get(&(k, n, rows))
                            .copied()
                            .unwrap_or(warm);
                        warm.max(host.saturating_add(pack))
                    };
                    (time.saturating_add(start), rows)
                })
                .min()?;
            if time >= device_ns.min(sample.cpu_ns) {
                return None;
            }
            let prefix = DeviceOp {
                rows: m - host_rows,
                ..*op
            };
            return Self::plan(device, &prefix, budget, Some(model));
        }
        let fixed = model.tile_costs()?.upload(4 * k * n).min(gpu);
        // A worker block includes its launch. Only the device side pays
        // the launch delay separately. Prune splits that cannot hide it.
        let mut best = gpu.min(cpu) - start as f64;
        let mut winner = None;
        for (&(_, _, host_rows), &worker_ns) in
            model.worker_blocks.range((k, n, 1)..(k, n, m)).rev()
        {
            let host_time = worker_ns.saturating_add(packing(host_rows)) as f64;
            if host_time >= best || worker_ns == 0 {
                continue;
            }
            let rows = m - host_rows;
            let prefix = DeviceOp { rows, ..*op };
            let Some(plan) = Self::plan(device, &prefix, budget, Some(model)) else {
                continue;
            };
            let gpu_time = gpu * (plan.ns? as f64 / base);
            let elapsed = host_time.max(gpu_time.max(fixed) + overhead);
            if elapsed < best {
                best = elapsed;
                winner = Some(plan);
            }
        }
        winner
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run<D: Device>(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        x: BufferView<'_>,
        w: BufferView<'_>,
        out: &mut [u8],
        pipeline: bool,
        worker: &mut crate::worker::Worker,
        key: Option<crate::worker::WeightId>,
    ) -> Result<usize, TensorError> {
        let (m, k, n) = self.shape();
        let x = x.as_slice::<f32>()?;
        let w = w.as_slice::<f32>()?;
        let rows = op.rows - m;
        if rows == 0 {
            return self.run_device(device, op, x, w, out, pipeline);
        }
        let (gpu_x, cpu_x) = x.split_at(m * k);
        let (gpu_out, cpu_out) = out.split_at_mut(4 * m * n);
        // Keep device ownership on the caller. Both sides read the same
        // immutable weight and write directly to disjoint output rows.
        worker.run(
            key,
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [k]),
                rows,
                is_constant: false,
                data: BufferView::from_slice(cpu_x),
            },
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [k, n]),
                rows,
                is_constant: true,
                data: BufferView::from_slice(w),
            },
            TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [n]),
                rows,
                data: MutableBufferView::from_slice(cpu_out),
            },
            || self.run_device(device, op, gpu_x, w, gpu_out, pipeline),
        )
    }

    fn run_device<D: Device>(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        x: &[f32],
        w: &[f32],
        out: &mut [u8],
        pipeline: bool,
    ) -> Result<usize, TensorError> {
        let (m, k, n) = self.shape();
        let _allocation = hold(Space::Device, self.peak);
        if pipeline && let Some(bytes) = device.pipeline_matmul(self, x, w, out)? {
            return Ok(bytes);
        }
        let mut packed = Vec::new();
        let mut tile = Vec::new();
        // Reuse staging for all panels. A full-width product needs none.
        if self.cols < n {
            let failure = |err: std::collections::TryReserveError| {
                TensorError::new(
                    tensor_engine_core::ErrorCode::ResourceExhausted,
                    format!("cannot allocate MatMul staging: {err}"),
                )
            };
            packed.try_reserve_exact(k * self.cols).map_err(failure)?;
            tile.try_reserve_exact(self.rows * self.cols * 4)
                .map_err(failure)?;
        }
        let _staging = hold(Space::Host, packed.capacity() * 4 + tile.capacity());
        let (height, width) = (m.div_ceil(self.rows), n.div_ceil(self.cols));
        let (outer, inner) = if self.by_row {
            (height, width)
        } else {
            (width, height)
        };
        let mut input = None;
        let mut weight = None;
        let mut uploaded = 0;
        let mut previous = None;
        for i in 0..outer {
            for j in 0..inner {
                let index = if i % 2 == 0 { j } else { inner - 1 - j };
                let (ri, ci) = if self.by_row { (i, index) } else { (index, i) };
                let (row, col) = (ri * self.rows, ci * self.cols);
                let (r, c) = (self.rows.min(m - row), self.cols.min(n - col));
                // Drop the replaced allocation before uploading its successor.
                // A turn replaces only the outer operand.
                if previous.is_none_or(|(last, _)| last != row) {
                    drop(input.take());
                    input =
                        Some(device.upload(BufferView::from_slice(&x[row * k..(row + r) * k]))?);
                    uploaded += 4 * r * k;
                }
                if previous.is_none_or(|(_, last)| last != col) {
                    drop(weight.take());
                    let panel = if c == n {
                        w
                    } else {
                        packed.resize(k * c, 0f32);
                        tile.resize(self.rows * c * 4, 0u8);
                        for (dst, src) in packed.chunks_exact_mut(c).zip(w.chunks_exact(n)) {
                            dst.copy_from_slice(&src[col..col + c]);
                        }
                        &packed
                    };
                    weight = Some(device.upload(BufferView::from_slice(panel))?);
                    uploaded += 4 * k * c;
                }
                previous = Some((row, col));
                let y = product(op, r, k, c, |tile| {
                    device.compute(tile, &[input.as_ref().unwrap(), weight.as_ref().unwrap()])
                })?;
                let dst = &mut out[row * n * 4..(row + r) * n * 4];
                if c == n {
                    device.download(&y, dst)?;
                } else {
                    device.download(&y, &mut tile[..r * c * 4])?;
                    for (line, src) in dst.chunks_exact_mut(n * 4).zip(tile.chunks_exact(c * 4)) {
                        line[col * 4..(col + c) * 4].copy_from_slice(src);
                    }
                }
            }
        }
        Ok(uploaded)
    }
}
