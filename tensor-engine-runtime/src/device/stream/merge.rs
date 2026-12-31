//! Join tile summaries in f64. Keep softmax numerators in caller storage.
use super::*;
use tensor_engine_core::{DType, MutableBufferView};
use tensor_engine_ir::{ReduceOp, TileMerge};

pub(super) struct Merge {
    kind: TileMerge,
    tmp: Vec<f64>,
    acc: Vec<f64>,
    max: f64,
    mass: f64,
    maxima: Vec<f64>,
    _held: tensor_engine_core::memory::Held,
}

fn read(bytes: &[u8]) -> f64 {
    if bytes.len() == 4 {
        f32::from_ne_bytes(bytes.try_into().unwrap()) as f64
    } else {
        f64::from_ne_bytes(bytes.try_into().unwrap())
    }
}

impl Merge {
    pub(super) fn new(
        kind: TileMerge,
        d: &TensorDescriptor,
        tiles: usize,
    ) -> Result<Self, TensorError> {
        let width = if d.dtype == DType::Float32 { 4 } else { 8 };
        let count = match kind {
            TileMerge::Append | TileMerge::Softmax => 0,
            _ => d.byte_size(1)? / width,
        };
        let soft = kind == TileMerge::Softmax;
        let tmp = vec![0.; if soft { 2 } else { (count * width).div_ceil(8) }];
        let maxima = Vec::with_capacity(if soft { tiles } else { 0 });
        let acc = vec![0.; count];
        let _held = hold(
            Space::Host,
            8 * (tmp.capacity() + maxima.capacity() + acc.capacity()),
        );
        Ok(Self {
            kind,
            tmp,
            acc,
            max: f64::NEG_INFINITY,
            mass: 0.,
            maxima,
            _held,
        })
    }

    pub(super) fn partial(&mut self, bytes: usize) -> MutableBufferView<'_> {
        debug_assert!(!matches!(self.kind, TileMerge::Append | TileMerge::Softmax));
        MutableBufferView::from_slice(&mut self.tmp).prefix(bytes)
    }

    pub(super) fn bind<'a>(
        &'a mut self,
        out: &'a mut TensorBatchOutput<'_>,
        descs: &mut std::slice::Iter<'_, TensorDescriptor>,
        range: std::ops::Range<usize>,
        units: usize,
        targets: &mut Vec<TensorBatchOutput<'a>>,
    ) -> Result<(), TensorError> {
        let d = descs.next().unwrap().clone();
        let target = |descriptor, data| TensorBatchOutput {
            descriptor,
            rows: 1,
            data,
        };
        // SAFETY: aligned initialized storage with an exclusive borrow.
        // All bit patterns are valid for f64, including paired f32 values.
        let tmp = unsafe {
            std::slice::from_raw_parts_mut(self.tmp.as_mut_ptr().cast::<u8>(), self.tmp.len() * 8)
        };
        match self.kind {
            TileMerge::Softmax | TileMerge::Append => {
                let stride = out.data.byte_len() / units;
                targets.push(target(
                    d,
                    out.data.subview(range.start * stride, range.len() * stride),
                ));
                if self.kind == TileMerge::Softmax {
                    for data in tmp.as_chunks_mut::<8>().0 {
                        let desc = descs.next().unwrap().clone();
                        let bytes = desc.byte_size(1)?;

                        targets.push(target(
                            desc,
                            MutableBufferView::from_slice(&mut data[..bytes]),
                        ));
                    }
                }
            }
            _ => {
                let bytes = d.byte_size(1)?;

                targets.push(target(d, MutableBufferView::from_slice(&mut tmp[..bytes])));
            }
        }
        Ok(())
    }

    pub(super) fn collect(&mut self, d: &TensorDescriptor, first: bool) -> Result<(), TensorError> {
        let width = if d.dtype == DType::Float32 { 4 } else { 8 };
        let data = BufferView::from_slice(&self.tmp).as_slice::<u8>()?;
        if self.kind == TileMerge::Softmax {
            let m = read(&data[..width]);
            let s = read(&data[8..8 + width]);
            let new_max = self.max.max(m);
            self.mass = self.mass * (self.max - new_max).exp() + s * (m - new_max).exp();
            self.max = new_max;
            self.maxima.push(m);
        } else {
            for (a, x) in self.acc.iter_mut().zip(data.chunks_exact(width)) {
                let x = read(x);
                *a = if first {
                    x
                } else {
                    match self.kind {
                        TileMerge::Sum => *a + x,
                        TileMerge::Reduce(ReduceOp::Max) => a.max(x),
                        TileMerge::Reduce(ReduceOp::Min) => a.min(x),
                        TileMerge::Reduce(ReduceOp::Prod) => *a * x,
                        _ => unreachable!(),
                    }
                };
            }
        }
        Ok(())
    }

    pub(super) fn finish(
        &self,
        out: &mut TensorBatchOutput<'_>,
        row: usize,
        width: usize,
    ) -> Result<(), TensorError> {
        if self.kind == TileMerge::Append {
            return Ok(());
        }
        let size = out.descriptor.byte_size(1)?;
        let mut dst = out.data.subview(row * size, size);
        macro_rules! write {
            ($t:ty) => {{
                // SAFETY: every softmax slice has been written successfully.
                // Reductions only write. Neither path stores uninitialized bytes.
                let data = unsafe { dst.as_uninit_slice::<$t>()? };
                if self.kind == TileMerge::Softmax {
                    for (chunk, &m) in data.chunks_mut(width).zip(&self.maxima) {
                        let scale = ((m - self.max).exp() / self.mass) as $t;
                        for v in chunk {
                            // SAFETY: the numerator tile is complete.
                            let x = unsafe { v.assume_init() };
                            v.write(x * scale);
                        }
                    }
                } else {
                    for (dst, &x) in data.iter_mut().zip(&self.acc) {
                        dst.write(x as $t);
                    }
                }
            }};
        }
        match out.descriptor.dtype {
            DType::Float32 => write!(f32),
            DType::Float64 => write!(f64),
            _ => unreachable!(),
        }
        Ok(())
    }
}
