//! Host-backed F32 matrix products. Keep K intact so tiles never need
//! cross-device accumulation or partial sums.
use crate::{Device, DeviceOp, Operand};
use tensor_engine_core::memory::{Space, hold};
use tensor_engine_core::{BufferView, DType, TensorDescriptor, TensorError};
use tensor_engine_ir::Node;

pub(super) struct Tiles {
    rows: usize,
    cols: usize,
    k: usize,
    n: usize,
    pub peak: usize,
    pub uploaded: usize,
}

// Rebuild the same operation with dense tile descriptors, including tails.
fn product<T>(
    op: &DeviceOp<'_>,
    rows: usize,
    k: usize,
    cols: usize,
    apply: impl FnOnce(&DeviceOp<'_>) -> T,
) -> T {
    let weight = TensorDescriptor::new(DType::Float32, [k, cols]);
    let output = TensorDescriptor::new(DType::Float32, [cols]);
    let operands = [
        Operand {
            descriptor: op.operands[0].descriptor,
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

impl Tiles {
    pub fn plan<D: Device>(device: &D, op: &DeviceOp<'_>, budget: usize) -> Option<Self> {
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
            || a.descriptor.dtype != DType::Float32
            || b.descriptor.dtype != DType::Float32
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
        // First minimize submissions, then repeated input traffic. Use the
        // capacity bound for columns, shrinking further for backend workspace.
        for rows in halves(m) {
            let Some(room) = (budget / 4).checked_sub(rows * k) else {
                continue;
            };
            let width = n.min(room / (k + rows));
            if width == 0 {
                continue;
            }
            for cols in halves(width) {
                let mut peak = 0;
                let fits = [rows, m % rows].into_iter().filter(|&r| r > 0).all(|r| {
                    [cols, n % cols].into_iter().filter(|&c| c > 0).all(|c| {
                        let bytes = 4 * (r * k + k * c + r * c);
                        product(op, r, k, c, |tile| device.workspace(tile)).is_some_and(|w| {
                            if w > budget - bytes {
                                return false;
                            }
                            peak = peak.max(bytes + w);
                            true
                        })
                    })
                });
                if !fits {
                    continue;
                }
                let panels = n.div_ceil(cols);
                let repeats = if rows == m { 1 } else { panels };
                let Some(uploaded) = (4 * m * k)
                    .checked_mul(repeats)
                    .and_then(|x| x.checked_add(4 * k * n))
                else {
                    continue;
                };
                let score = (m.div_ceil(rows) * panels, uploaded, panels);
                if best.as_ref().is_none_or(|(old, _)| score < *old) {
                    best = Some((
                        score,
                        Self {
                            rows,
                            cols,
                            k,
                            n,
                            peak,
                            uploaded,
                        },
                    ));
                }
                break;
            }
        }
        best.map(|(_, plan)| plan)
    }

    pub fn run<D: Device>(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        x: BufferView<'_>,
        w: BufferView<'_>,
        out: &mut [u8],
    ) -> Result<(), TensorError> {
        let (m, k, n) = (op.rows, self.k, self.n);
        let x = x.as_slice::<f32>()?;
        let w = w.as_slice::<f32>()?;
        let _allocation = hold(Space::Device, self.peak);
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
        let shared_x = if self.rows == m {
            Some(device.upload(BufferView::from_slice(x))?)
        } else {
            None
        };
        for col in (0..n).step_by(self.cols) {
            let c = self.cols.min(n - col);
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
            let weight = device.upload(BufferView::from_slice(panel))?;
            for row in (0..m).step_by(self.rows) {
                let r = self.rows.min(m - row);
                let part;
                let input = if let Some(all) = &shared_x {
                    all
                } else {
                    part = device.upload(BufferView::from_slice(&x[row * k..(row + r) * k]))?;
                    &part
                };
                let y = product(op, r, k, c, |tile| device.compute(tile, &[input, &weight]))?;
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
        Ok(())
    }
}
