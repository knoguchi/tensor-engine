//! Double-buffer the moving operand and output inside the original tile.
//! The outer strip stays resident. Each turn reuses both inner halves.
use super::{Device, driver_error, error, product::Shape};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DriverError, PinnedHostSlice};
use std::sync::Arc;
use tensor_engine_core::{BufferView, ErrorCode, TensorError};
use tensor_engine_runtime::MatmulTiles;

fn cuda(e: DriverError) -> TensorError {
    driver_error("tiled product pipeline", &e)
}

pub(super) struct Pipeline {
    up: Arc<CudaStream>,
    down: Arc<CudaStream>,
    host: [Option<PinnedHostSlice<f32>>; 5],
}

#[derive(Clone, Copy)]
struct Block {
    row: usize,
    col: usize,
    r: usize,
    c: usize,
    slot: usize,
    repeat: bool,
}

impl Pipeline {
    fn reserve(&mut self, index: usize, len: usize) -> Result<(), TensorError> {
        if self.host[index].as_ref().is_none_or(|p| p.len() < len) {
            // SAFETY: initialize the allocation before using any slice.
            let mut p = unsafe { self.up.context().alloc_pinned_with_flags::<f32>(len, 0) }
                .map_err(cuda)?;
            p.as_mut_slice().map_err(cuda)?.fill(0.);
            self.host[index] = Some(p);
        }
        Ok(())
    }
    fn stage(
        &mut self,
        index: usize,
        src: &[f32],
        stride: usize,
        col: usize,
        width: usize,
    ) -> Result<(), TensorError> {
        let dst = self.host[index]
            .as_mut()
            .unwrap()
            .as_mut_slice()
            .map_err(cuda)?;
        if stride == width {
            dst[..src.len()].copy_from_slice(src);
        } else {
            for (dst, line) in dst.chunks_exact_mut(width).zip(src.chunks_exact(stride)) {
                dst.copy_from_slice(&line[col..col + width]);
            }
        }
        Ok(())
    }
    fn send(&self, index: usize, len: usize, dst: &mut CudaSlice<f32>) -> Result<(), TensorError> {
        let src = self.host[index]
            .as_ref()
            .unwrap()
            .as_slice()
            .map_err(cuda)?;
        self.up
            .memcpy_htod(&src[..len], &mut dst.slice_mut(..len))
            .map_err(cuda)
    }
    fn receive(
        &mut self,
        b: Block,
        src: &CudaSlice<f32>,
        out: &mut [u8],
        n: usize,
    ) -> Result<(), TensorError> {
        let len = b.r * b.c;
        let dest = &mut out[b.row * n * 4..(b.row + b.r) * n * 4];
        if b.c == n {
            // SAFETY: the product wrote exactly len Float32 values.
            let bytes = unsafe { src.transmute::<u8>(len * 4) }.unwrap();
            self.down.memcpy_dtoh(&bytes, dest).map_err(cuda)?;
            return self.down.synchronize().map_err(cuda);
        }
        let dst = &mut self.host[3 + b.slot]
            .as_mut()
            .unwrap()
            .as_mut_slice()
            .map_err(cuda)?[..len];
        self.down
            .memcpy_dtoh(&src.slice(..len), dst)
            .map_err(cuda)?;
        self.down.synchronize().map_err(cuda)?;
        let bytes = BufferView::from_slice(dst).as_slice::<u8>()?;
        for (line, data) in dest
            .chunks_exact_mut(n * 4)
            .zip(bytes.chunks_exact(b.c * 4))
        {
            line[b.col * 4..(b.col + b.c) * 4].copy_from_slice(data);
        }
        Ok(())
    }

    fn run(
        &mut self,
        device: &Device,
        plan: &MatmulTiles,
        x: &[f32],
        w: &[f32],
        out: &mut [u8],
        by_row: bool,
    ) -> Result<usize, TensorError> {
        let (m, k, n) = plan.shape();
        let (rows, cols) = plan.tile();
        let (outer, inner, fixed, span) = if by_row {
            (m, n, rows, cols)
        } else {
            (n, m, cols, rows)
        };
        let stream = &device.stream;
        let halves = [span.div_ceil(2), span / 2];
        // Exactly fixed*k + span*k + fixed*span words. No device
        // allocation remains in the cache after this call.
        let alloc = |len| {
            // SAFETY: every input prefix is uploaded before compute, and
            // product overwrites the complete downloaded output prefix.
            unsafe { stream.alloc::<f32>(len) }.map_err(cuda)
        };
        let mut shared = alloc(fixed * k)?;
        let mut inputs = [alloc(halves[0] * k)?, alloc(halves[1] * k)?];
        let mut outputs = [alloc(halves[0] * fixed)?, alloc(halves[1] * fixed)?];
        if !by_row && fixed < n {
            self.reserve(0, fixed * k)?;
        }
        for (s, len) in halves.into_iter().enumerate() {
            self.reserve(1 + s, len * k)?;
            if cols < n {
                self.reserve(3 + s, len * fixed)?;
            }
        }
        // Allocations are stream ordered. Drain all outstanding work
        // before dropping any buffer, including on a failed submission.
        let result = (|| {
            self.up.join(stream).map_err(cuda)?;
            let mut uploaded = 0;
            for (pass, start) in (0..outer).step_by(fixed).enumerate() {
                let size = fixed.min(outer - start);
                // The fixed operand is transferred at the pass boundary.
                // Contiguous inputs already have a stable host address.
                if by_row || size == n {
                    let data = if by_row {
                        &x[start * k..(start + size) * k]
                    } else {
                        w
                    };
                    self.up
                        .memcpy_htod(data, &mut shared.slice_mut(..size * k))
                        .map_err(cuda)?;
                } else {
                    self.stage(0, w, n, start, size)?;
                    self.send(0, size * k, &mut shared)?;
                }
                uploaded += size * k * 4;
                let count = inner.div_ceil(span);
                let mut blocks = (0..count)
                    .flat_map(|j| {
                        let pos = if pass % 2 == 0 { j } else { count - 1 - j } * span;
                        let len = span.min(inner - pos);
                        let first = len.div_ceil(2);
                        [(0, pos, first), (1, pos + first, len - first)]
                            .into_iter()
                            .filter(|&(_, _, l)| l > 0)
                            .map(move |(slot, p, l)| {
                                let (row, col, r, c) = if by_row {
                                    (start, p, size, l)
                                } else {
                                    (p, start, l, size)
                                };
                                Block {
                                    row,
                                    col,
                                    r,
                                    c,
                                    slot,
                                    repeat: pass > 0 && j == 0,
                                }
                            })
                    })
                    .peekable();
                let stage = |pipe: &mut Self, b: Block| -> Result<(), TensorError> {
                    if b.repeat {
                        return Ok(());
                    }
                    if by_row {
                        pipe.stage(1 + b.slot, w, n, b.col, b.c)
                    } else {
                        pipe.stage(1 + b.slot, &x[b.row * k..(b.row + b.r) * k], k, 0, k)
                    }
                };
                let send = |pipe: &Self,
                            b: Block,
                            inputs: &mut [CudaSlice<f32>; 2]|
                 -> Result<usize, TensorError> {
                    if b.repeat {
                        return Ok(0);
                    }
                    let len = k * if by_row { b.c } else { b.r };
                    pipe.send(1 + b.slot, len, &mut inputs[b.slot])?;
                    Ok(len * 4)
                };
                let mut last: Option<Block> = None;
                while let Some(b) = blocks.next() {
                    let s = b.slot;
                    if last.is_none() {
                        stage(self, b)?;
                        uploaded += send(self, b, &mut inputs)?;
                    }
                    let next = blocks.peek().copied().filter(|v| v.slot != s);
                    if let Some(v) = next {
                        stage(self, v)?;
                    }
                    // This fence releases the pinned input. Queue both
                    // copy engines behind the previous compute only.
                    self.up.synchronize().map_err(cuda)?;
                    if last.is_some() {
                        self.down.join(stream).map_err(cuda)?;
                        if next.is_some() {
                            self.up.join(stream).map_err(cuda)?;
                        }
                    }
                    let (a, weight) = if by_row {
                        (&shared, &inputs[s])
                    } else {
                        (&inputs[s], &shared)
                    };
                    device.product(
                        a,
                        weight,
                        &mut outputs[s],
                        Shape {
                            rows: b.r as u32,
                            k: k as u32,
                            n: b.c as u32,
                            period: 0,
                        },
                    )?;
                    if let Some(v) = next {
                        uploaded += send(self, v, &mut inputs)?;
                    }
                    if let Some(prev) = last {
                        self.receive(prev, &outputs[prev.slot], out, n)?;
                    }
                    if next.is_none() {
                        // A one-element tail can cause adjacent uses of
                        // slot zero. Drain before restarting in that slot.
                        self.down.join(stream).map_err(cuda)?;
                        self.receive(b, &outputs[s], out, n)?;
                        last = None;
                    } else {
                        last = Some(b);
                    }
                }
            }
            Ok(uploaded)
        })();
        if result.is_err() {
            let _ = self.up.synchronize();
            let _ = stream.synchronize();
            let _ = self.down.synchronize();
        }
        result
    }
}

impl Device {
    pub(super) fn run_tiles(
        &mut self,
        plan: &MatmulTiles,
        x: &[f32],
        w: &[f32],
        out: &mut [u8],
    ) -> Result<Option<usize>, TensorError> {
        let (m, k, n) = plan.shape();
        let (r, c) = plan.tile();
        if x.len() != m * k || w.len() != k * n || out.len() != m * n * 4 {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "incorrect tiled matrix lengths",
            ));
        }
        let by_row = if c == n {
            false
        } else if r == m {
            true
        } else {
            plan.by_row()
        };
        if (if by_row { c } else { r }) < 2
            || [r, k, c].into_iter().any(|d| u32::try_from(d).is_err())
        {
            return Ok(None);
        }
        if self.tile_pipeline.is_none() {
            let ctx = CudaContext::new(self.stream.context().ordinal()).map_err(cuda)?;
            if ctx.cu_ctx() != self.stream.context().cu_ctx() {
                return Ok(None);
            }
            self.tile_pipeline = Some(Pipeline {
                up: ctx.new_stream().map_err(cuda)?,
                down: ctx.new_stream().map_err(cuda)?,
                host: Default::default(),
            });
        }
        let mut pipe = self.tile_pipeline.take().unwrap();
        let result = pipe.run(self, plan, x, w, out, by_row);
        if result.is_ok() {
            self.tile_pipeline = Some(pipe);
        }
        result.map(Some)
    }
}
