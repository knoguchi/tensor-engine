//! Operators other than the two-operand matrix product of `matmul`.
//!
//! Each acts on every row of its operands. Shapes and dtypes must already
//! fit together, as graph resolution ensures: a mismatch panics.

use std::cmp::Ordering;
use std::mem::MaybeUninit;

use tensor_engine_core::{
    DType, Element, ErrorCode, Q8Block, TensorBatch, TensorBatchOutput, TensorError,
};

use crate::{Float, Matrix};

/// Calls a function generic over the element type of a floating-point dtype.
macro_rules! dispatch_float {
    ($dtype:expr, $function:ident($($argument:expr),*)) => {
        match $dtype {
            DType::Float32 => $function::<f32>($($argument),*),
            DType::Float64 => $function::<f64>($($argument),*),
            other => Err(unsupported(other)),
        }
    };
}

macro_rules! dispatch {
    ($dtype:expr, $function:ident($($argument:expr),*)) => {
        match $dtype {
            DType::UInt32 => $function::<u32>($($argument),*),
            DType::Int8 => $function::<i8>($($argument),*),
            other => dispatch_float!(other, $function($($argument),*)),
        }
    };
}

fn unsupported(dtype: DType) -> TensorError {
    TensorError::new(
        ErrorCode::UnsupportedDType,
        format!("operator does not support {dtype:?}"),
    )
}

/// The elements of an operand, row by row.
struct Rows<'a, T> {
    elements: &'a [T],
    len: usize,
    is_constant: bool,
}

impl<'a, T: Element> Rows<'a, T> {
    fn new(batch: &TensorBatch<'a>) -> Result<Self, TensorError> {
        batch.check("operand")?;
        Ok(Self {
            elements: batch.data.as_slice()?,
            len: count(&batch.descriptor.shape) / T::LEN,
            is_constant: batch.is_constant,
        })
    }

    fn row(&self, row: usize) -> &'a [T] {
        let row = if self.is_constant { 0 } else { row };
        &self.elements[row * self.len..][..self.len]
    }
}

/// Calls `write` with each row of the output. It must initialize all of it.
fn for_each_row<T: Element>(
    output: &mut TensorBatchOutput<'_>,
    mut write: impl FnMut(usize, &mut [MaybeUninit<T>]) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    output.check("output")?;
    let len = count(&output.descriptor.shape) / T::LEN;
    if len == 0 {
        return Ok(());
    }
    // SAFETY: every `write` in this module stores only initialized values.
    let elements = unsafe { output.data.as_uninit_slice::<T>()? };
    for (row, elements) in elements.chunks_exact_mut(len).enumerate() {
        write(row, elements)?;
    }
    Ok(())
}

/// The loops below rely on this to initialize the whole output.
fn assert_shape(output: &TensorBatchOutput<'_>, expected: &[usize]) {
    assert_eq!(output.descriptor.shape, expected, "output shape");
}

/// `shape` with another size for `axis`.
fn with_dim(shape: &[usize], axis: usize, dim: usize) -> Vec<usize> {
    let mut shape = shape.to_vec();
    shape[axis] = dim;
    shape
}

/// Saturates, because part of the shape of an empty tensor can have any size.
fn count(shape: &[usize]) -> usize {
    shape.iter().fold(1, |size, &dim| size.saturating_mul(dim))
}

/// Sizes before, of, and after an axis.
fn split(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    (
        count(&shape[..axis]),
        shape[axis],
        count(&shape[axis + 1..]),
    )
}

/// Element steps of a dense tensor along the axes of a broadcast result.
fn broadcast_strides(shape: &[usize], rank: usize) -> Vec<usize> {
    let mut strides = vec![0; rank];
    let mut stride = 1usize;
    for (axis, &dim) in shape.iter().enumerate().rev() {
        if dim != 1 {
            strides[axis + rank - shape.len()] = stride;
        }
        stride = stride.saturating_mul(dim);
    }
    strides
}

/// Visits all positions of `shape` in order, with the offsets that `N` sets
/// of strides give to each.
fn for_each_position<const N: usize>(
    shape: &[usize],
    strides: [&[usize]; N],
    mut visit: impl FnMut([usize; N]),
) {
    let mut position = vec![0; shape.len()];
    let mut offsets = [0; N];
    for _ in 0..count(shape) {
        visit(offsets);
        for axis in (0..shape.len()).rev() {
            position[axis] += 1;
            for (offset, strides) in offsets.iter_mut().zip(strides) {
                *offset += strides[axis];
            }
            if position[axis] < shape[axis] {
                break;
            }
            for (offset, strides) in offsets.iter_mut().zip(strides) {
                *offset -= strides[axis] * shape[axis];
            }
            position[axis] = 0;
        }
    }
}

/// Sets every element to `value`.
pub fn fill(value: f64, output: &mut TensorBatchOutput<'_>) -> Result<(), TensorError> {
    fn run<T: Float>(value: f64, output: &mut TensorBatchOutput<'_>) -> Result<(), TensorError> {
        for_each_row(output, |_, out| {
            out.fill(MaybeUninit::new(T::from_f64(value)));
            Ok(())
        })
    }
    dispatch_float!(output.descriptor.dtype, run(value, output))
}

/// Copies the elements. The shapes may differ, but not their sizes.
pub fn copy_all(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Element>(
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let input = Rows::<T>::new(input)?;
        for_each_row(output, |row, out| {
            copy(input.row(row), out);
            Ok(())
        })
    }
    match output.descriptor.dtype {
        DType::Q8_0 => run::<Q8Block>(input, output),
        other => dispatch!(other, run(input, output)),
    }
}

macro_rules! unary {
    ($($(#[$doc:meta])* $name:ident => $method:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(
            input: &TensorBatch<'_>,
            output: &mut TensorBatchOutput<'_>,
        ) -> Result<(), TensorError> {
            fn run<T: Float>(
                input: &TensorBatch<'_>,
                output: &mut TensorBatchOutput<'_>,
            ) -> Result<(), TensorError> {
                assert_shape(output, &input.descriptor.shape);
                let input = Rows::<T>::new(input)?;
                for_each_row(output, |row, out| {
                    for (y, &x) in out.iter_mut().zip(input.row(row)) {
                        y.write(x.$method());
                    }
                    Ok(())
                })
            }
            dispatch_float!(output.descriptor.dtype, run(input, output))
        }
    )*};
}

unary! {
    exp => exp;
    sqrt => sqrt;
    reciprocal => recip;
}

pub fn add(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        elementwise::<T>(lhs, rhs, output, |x, y| x + y)
    }
    dispatch_float!(output.descriptor.dtype, run(lhs, rhs, output))
}

pub fn mul(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        elementwise::<T>(lhs, rhs, output, |x, y| x * y)
    }
    dispatch_float!(output.descriptor.dtype, run(lhs, rhs, output))
}

fn elementwise<T: Float>(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
    apply: impl Fn(T, T) -> T + Copy,
) -> Result<(), TensorError> {
    // Two leading axes of size 1 make the last axis exist for any rank.
    let shape = [&[1, 1], output.descriptor.shape.as_slice()].concat();
    let lhs_strides = broadcast_strides(&lhs.descriptor.shape, shape.len());
    let rhs_strides = broadcast_strides(&rhs.descriptor.shape, shape.len());
    let last = shape.len() - 1;
    let len = shape[last];
    let lhs = Rows::<T>::new(lhs)?;
    let rhs = Rows::<T>::new(rhs)?;

    for_each_row(output, |row, out| {
        let (a, b) = (lhs.row(row), rhs.row(row));
        let mut lines = out.chunks_exact_mut(len);
        for_each_position(
            &shape[..last],
            [&lhs_strides[..last], &rhs_strides[..last]],
            |[i, j]| {
                let Some(line) = lines.next() else { return };
                // Separate loops, so that each vectorizes.
                match (lhs_strides[last] != 0, rhs_strides[last] != 0) {
                    (true, true) => {
                        for ((z, &x), &y) in line.iter_mut().zip(&a[i..i + len]).zip(&b[j..j + len])
                        {
                            z.write(apply(x, y));
                        }
                    }
                    (true, false) => {
                        for (z, &x) in line.iter_mut().zip(&a[i..i + len]) {
                            z.write(apply(x, b[j]));
                        }
                    }
                    (false, true) => {
                        for (z, &y) in line.iter_mut().zip(&b[j..j + len]) {
                            z.write(apply(a[i], y));
                        }
                    }
                    (false, false) => line.fill(MaybeUninit::new(apply(a[i], b[j]))),
                }
            },
        );
        Ok(())
    })
}

/// Sums along `axis`, which keeps size 1.
pub fn reduce_sum(
    input: &TensorBatch<'_>,
    axis: usize,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        input: &TensorBatch<'_>,
        axis: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        assert_shape(output, &with_dim(&input.descriptor.shape, axis, 1));
        let (_, len, inner) = split(&input.descriptor.shape, axis);
        let input = Rows::<T>::new(input)?;
        for_each_row(output, |row, out| {
            let input = input.row(row);
            for (outer, sums) in out.chunks_exact_mut(inner).enumerate() {
                let block = &input[outer * len * inner..][..len * inner];
                for (i, sum) in sums.iter_mut().enumerate() {
                    let mut total = T::default();
                    for &x in block.iter().skip(i).step_by(inner) {
                        total += x;
                    }
                    sum.write(total);
                }
            }
            Ok(())
        })
    }
    dispatch_float!(output.descriptor.dtype, run(input, axis, output))
}

/// RMS normalization along the last axis: `x / sqrt(mean(x * x) + epsilon) * weight`.
pub fn rms_norm(
    input: &TensorBatch<'_>,
    weight: &TensorBatch<'_>,
    epsilon: f64,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        input: &TensorBatch<'_>,
        weight: &TensorBatch<'_>,
        epsilon: f64,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        assert_shape(output, &input.descriptor.shape);
        let len = last_dim(&input.descriptor.shape);
        if weight.descriptor.shape != [len] {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "rms_norm needs a weight of the last axis' size",
            ));
        }
        let xs = Rows::<T>::new(input)?;
        let weight = Rows::<T>::new(weight)?.row(0);
        let epsilon = T::from_f64(epsilon);
        let count = T::from_f64(len as f64);
        for_each_row(output, |row, out| {
            if len == 0 {
                return Ok(());
            }
            for (xs, ys) in xs.row(row).chunks_exact(len).zip(out.chunks_exact_mut(len)) {
                let mut sum = T::default();
                for &x in xs {
                    sum += x * x;
                }
                let scale = T::from_f64(1.0) / (sum / count + epsilon).sqrt();
                for ((y, &x), &w) in ys.iter_mut().zip(xs).zip(weight) {
                    y.write(x * scale * w);
                }
            }
            Ok(())
        })
    }
    dispatch_float!(output.descriptor.dtype, run(input, weight, epsilon, output))
}

/// Rotary embedding of the adjacent pairs along the last axis, see `Node::Rope`.
pub fn rope(
    input: &TensorBatch<'_>,
    cos: &TensorBatch<'_>,
    sin: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        input: &TensorBatch<'_>,
        cos: &TensorBatch<'_>,
        sin: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        assert_shape(output, &input.descriptor.shape);
        let shape = &input.descriptor.shape;
        let head = last_dim(shape);
        let tokens = shape.len().checked_sub(2).map_or(1, |i| shape[i]);
        if shape.len() < 2 || head == 0 || head % 2 != 0 {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "rope needs pairs along the last axis",
            ));
        }
        let half = head / 2;
        let xs = Rows::<T>::new(input)?;
        let cos = Rows::<T>::new(cos)?.row(0);
        let sin = Rows::<T>::new(sin)?.row(0);
        for_each_row(output, |row, out| {
            for (p, (y, x)) in out
                .chunks_exact_mut(2)
                .zip(xs.row(row).chunks_exact(2))
                .enumerate()
            {
                let (i, t) = (p % half, (p / half) % tokens);
                let (c, s) = (cos[t * half + i], sin[t * half + i]);
                let (a, b) = (x[0], x[1]);
                y[0].write(a * c + b * (T::default() - s));
                y[1].write(b * c + a * s);
            }
            Ok(())
        })
    }
    dispatch_float!(output.descriptor.dtype, run(input, cos, sin, output))
}

/// Attention over blocks, see `Node::Attention`. The scores of a query are kept in
/// the order of the positions, so the softmax is over all blocks at once.
pub fn attention(
    query: &TensorBatch<'_>,
    mask: &TensorBatch<'_>,
    blocks: &[(TensorBatch<'_>, TensorBatch<'_>)],
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        query: &TensorBatch<'_>,
        mask: &TensorBatch<'_>,
        blocks: &[(TensorBatch<'_>, TensorBatch<'_>)],
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        assert_shape(output, &query.descriptor.shape);
        let shape = query.descriptor.shape.clone();
        if shape.len() != 4 || blocks.is_empty() {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "attention needs a query of rank 4 and at least one block",
            ));
        }
        let (groups, tokens, head) = (shape[1], shape[2], shape[3]);
        let lens: Vec<usize> = blocks
            .iter()
            .map(|(keys, _)| keys.descriptor.shape[1])
            .collect();
        let positions: usize = lens.iter().sum();
        let queries = Rows::<T>::new(query)?;
        let masks = Rows::<T>::new(mask)?;
        let keys = blocks
            .iter()
            .map(|(k, _)| Rows::<T>::new(k))
            .collect::<Result<Vec<_>, _>>()?;
        let values = blocks
            .iter()
            .map(|(_, v)| Rows::<T>::new(v))
            .collect::<Result<Vec<_>, _>>()?;
        let lines = shape[0] * groups * tokens;
        let mut scores = vec![T::default(); positions];
        for_each_row(output, |row, out| {
            let (q_row, mask_row) = (queries.row(row), masks.row(row));
            for line in 0..lines {
                let (h, t) = (line / (groups * tokens), line % tokens);
                let q = &q_row[line * head..][..head];
                let mut largest = T::from_f64(f64::NEG_INFINITY);
                let mut at = 0;
                for (b, &len) in lens.iter().enumerate() {
                    let k_row = keys[b].row(row);
                    for j in 0..len {
                        let key = &k_row[(h * len + j) * head..][..head];
                        let mut dot = T::default();
                        for (&x, &y) in q.iter().zip(key) {
                            dot += x * y;
                        }
                        let score = dot + mask_row[t * positions + at];
                        if score > largest {
                            largest = score;
                        }
                        scores[at] = score;
                        at += 1;
                    }
                }
                let mut sum = T::default();
                for score in scores.iter_mut() {
                    *score = (*score - largest).exp();
                    sum += *score;
                }
                let mut acc = vec![T::default(); head];
                let mut at = 0;
                for (b, &len) in lens.iter().enumerate() {
                    let v_row = values[b].row(row);
                    for j in 0..len {
                        let value = &v_row[(h * len + j) * head..][..head];
                        let weight = scores[at] / sum;
                        for (a, &x) in acc.iter_mut().zip(value) {
                            *a += weight * x;
                        }
                        at += 1;
                    }
                }
                for (y, a) in out[line * head..][..head].iter_mut().zip(acc) {
                    y.write(a);
                }
            }
            Ok(())
        })
    }
    dispatch_float!(output.descriptor.dtype, run(query, mask, blocks, output))
}

/// `silu(gate) * up`, elementwise.
pub fn silu_mul(
    gate: &TensorBatch<'_>,
    up: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        gate: &TensorBatch<'_>,
        up: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        assert_shape(output, &gate.descriptor.shape);
        if up.descriptor.shape != gate.descriptor.shape {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "silu_mul needs operands of one shape",
            ));
        }
        let (gates, ups) = (Rows::<T>::new(gate)?, Rows::<T>::new(up)?);
        for_each_row(output, |row, out| {
            for ((y, &g), &u) in out.iter_mut().zip(gates.row(row)).zip(ups.row(row)) {
                y.write(g / (T::from_f64(1.0) + (T::default() - g).exp()) * u);
            }
            Ok(())
        })
    }
    dispatch_float!(output.descriptor.dtype, run(gate, up, output))
}

/// Softmax along the last axis.
pub fn softmax(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        assert_shape(output, &input.descriptor.shape);
        let len = last_dim(&input.descriptor.shape);
        let input = Rows::<T>::new(input)?;
        for_each_row(output, |row, out| {
            for (xs, ys) in input
                .row(row)
                .chunks_exact(len)
                .zip(out.chunks_exact_mut(len))
            {
                // Subtracting the largest keeps `exp` from overflowing.
                let largest = xs.iter().fold(xs[0], |a, &b| if b > a { b } else { a });
                let mut sum = T::default();
                for (y, &x) in ys.iter_mut().zip(xs) {
                    let e = (x - largest).exp();
                    sum += e;
                    y.write(e);
                }
                for y in ys {
                    // SAFETY: the loop above initialized every element.
                    let e = unsafe { y.assume_init() };
                    y.write(e / sum);
                }
            }
            Ok(())
        })
    }
    dispatch_float!(output.descriptor.dtype, run(input, output))
}

fn last_dim(shape: &[usize]) -> usize {
    shape.last().copied().unwrap_or(1)
}

pub fn concat(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    axis: usize,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Element>(
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        axis: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let dim = lhs.descriptor.shape[axis] + rhs.descriptor.shape[axis];
        assert_shape(output, &with_dim(&lhs.descriptor.shape, axis, dim));
        assert_shape(output, &with_dim(&rhs.descriptor.shape, axis, dim));
        let (_, len, inner) = split(&lhs.descriptor.shape, axis);
        let lhs_len = len.saturating_mul(inner);
        let (_, len, _) = split(&rhs.descriptor.shape, axis);
        let rhs_len = len.saturating_mul(inner);
        let lhs = Rows::<T>::new(lhs)?;
        let rhs = Rows::<T>::new(rhs)?;
        for_each_row(output, |row, out| {
            let (a, b) = (lhs.row(row), rhs.row(row));
            for (outer, block) in out.chunks_exact_mut(lhs_len + rhs_len).enumerate() {
                let (left, right) = block.split_at_mut(lhs_len);
                copy(&a[outer * lhs_len..][..lhs_len], left);
                copy(&b[outer * rhs_len..][..rhs_len], right);
            }
            Ok(())
        })
    }
    dispatch!(output.descriptor.dtype, run(lhs, rhs, axis, output))
}

fn copy<T: Element>(from: &[T], to: &mut [MaybeUninit<T>]) {
    assert_eq!(from.len(), to.len());
    for (y, &x) in to.iter_mut().zip(from) {
        y.write(x);
    }
}

/// Copies positions `start..` of `axis`, as many as the output has.
pub fn slice(
    input: &TensorBatch<'_>,
    axis: usize,
    start: usize,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Element>(
        input: &TensorBatch<'_>,
        axis: usize,
        start: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let len = output.descriptor.shape[axis];
        assert_shape(output, &with_dim(&input.descriptor.shape, axis, len));
        let (_, stride, inner) = split(&input.descriptor.shape, axis);
        assert!(start + len <= stride);
        let len = len.saturating_mul(inner);
        let input = Rows::<T>::new(input)?;
        for_each_row(output, |row, out| {
            let input = input.row(row);
            for (outer, block) in out.chunks_exact_mut(len).enumerate() {
                copy(&input[(outer * stride + start) * inner..][..len], block);
            }
            Ok(())
        })
    }
    dispatch!(output.descriptor.dtype, run(input, axis, start, output))
}

/// Axis `i` of the output is axis `permutation[i]` of the input.
pub fn transpose(
    input: &TensorBatch<'_>,
    permutation: &[usize],
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Element>(
        input: &TensorBatch<'_>,
        permutation: &[usize],
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let shape = &input.descriptor.shape;
        let permuted: Vec<_> = permutation.iter().map(|&axis| shape[axis]).collect();
        assert_shape(output, &permuted);
        let input_strides = broadcast_strides(shape, shape.len());
        let strides: Vec<_> = permutation
            .iter()
            .map(|&axis| input_strides[axis])
            .collect();

        // Trailing axes that stay in place are copied as one block. The last
        // axis that moves is a loop of its own.
        let moved = permutation
            .iter()
            .enumerate()
            .rposition(|(axis, &from)| axis != from)
            .map_or(0, |last| last + 1);
        let block = count(&shape[moved..]);
        let outer = moved.saturating_sub(1);
        let (len, stride) = match moved {
            0 => (1, 0),
            _ => (permuted[outer], strides[outer]),
        };
        let input = Rows::<T>::new(input)?;
        for_each_row(output, |row, out| {
            let input = input.row(row);
            let mut parts = out.chunks_exact_mut(len * block);
            for_each_position(&permuted[..outer], [&strides[..outer]], |[offset]| {
                let Some(out) = parts.next() else { return };
                if block == 1 {
                    // Single elements, for which `copy` is slow.
                    let input = input[offset..].iter().step_by(stride.max(1));
                    for (y, &x) in out.iter_mut().zip(input) {
                        y.write(x);
                    }
                    return;
                }
                for (i, out) in out.chunks_exact_mut(block).enumerate() {
                    copy(&input[offset + i * stride..][..block], out);
                }
            });
            Ok(())
        })
    }
    dispatch!(output.descriptor.dtype, run(input, permutation, output))
}

/// Checks that every index is below `len`.
pub fn check_indices(indices: &TensorBatch<'_>, len: usize) -> Result<(), TensorError> {
    match indices
        .data
        .as_slice::<u32>()?
        .iter()
        .find(|&&index| index as usize >= len)
    {
        None => Ok(()),
        Some(index) => Err(TensorError::new(
            ErrorCode::IndexOutOfRange,
            format!("index {index} on an axis of size {len}"),
        )),
    }
}

/// Copies the positions of `axis` that `indices` selects.
pub fn gather(
    input: &TensorBatch<'_>,
    indices: &TensorBatch<'_>,
    axis: usize,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Element>(
        input: &TensorBatch<'_>,
        indices: &TensorBatch<'_>,
        axis: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let shape = &input.descriptor.shape;
        let selected = [
            &shape[..axis],
            &indices.descriptor.shape,
            &shape[axis + 1..],
        ];
        assert_shape(output, &selected.concat());
        // Matrices of blocks are stored column by column. Of those, only
        // whole matrices or columns can be selected.
        let (_, len, inner) = if T::LEN == 1 {
            split(shape, axis)
        } else if axis == shape.len() - 1 {
            (1, shape[axis], shape[axis - 1] / T::LEN)
        } else {
            assert!(axis < shape.len() - 2);
            let (outer, len, inner) = split(shape, axis);
            (outer, len, inner / T::LEN)
        };
        let input = Rows::<T>::new(input)?;
        let indices = Rows::<u32>::new(indices)?;
        for_each_row(output, |row, out| {
            let (input, indices) = (input.row(row), indices.row(row));
            let positions = out.chunks_exact_mut(inner).enumerate();
            for (position, block) in positions {
                let outer = position / indices.len();
                let index = indices[position % indices.len()] as usize;
                copy(&input[(outer * len + index) * inner..][..inner], block);
            }
            Ok(())
        })
    }
    check_indices(indices, input.descriptor.shape[axis])?;
    match output.descriptor.dtype {
        DType::Q8_0 => run::<Q8Block>(input, indices, axis, output),
        other => dispatch!(other, run(input, indices, axis, output)),
    }
}

/// The elements of an 8-bit tensor as `Float32`, row-major.
pub fn dequantize(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    assert_shape(output, &input.descriptor.shape);
    if input.descriptor.dtype == DType::Int8 {
        let input = Rows::<i8>::new(input)?;
        return for_each_row(output, |row, out| {
            for (y, &x) in out.iter_mut().zip(input.row(row)) {
                y.write(f32::from(x));
            }
            Ok(())
        });
    }
    let [.., n, m] = input.descriptor.shape[..] else {
        return Err(unsupported(input.descriptor.dtype));
    };
    let input = Rows::<Q8Block>::new(input)?;
    for_each_row(output, |row, out| {
        let matrices = input.row(row).chunks_exact(n / Q8Block::LEN * m);
        for (blocks, out) in matrices.zip(out.chunks_exact_mut(n * m)) {
            for (column, blocks) in blocks.chunks_exact(n / Q8Block::LEN).enumerate() {
                let elements = blocks.iter().flat_map(|block| {
                    let scale = block.scale();
                    block.values.iter().map(move |&x| scale * f32::from(x))
                });
                for (y, x) in out[column..].iter_mut().step_by(m).zip(elements) {
                    y.write(x);
                }
            }
        }
        Ok(())
    })
}

/// The largest elements along the last axis, as many as the output has.
pub fn top_k_values(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        top_k::<T, T>(input, output, |xs, index| xs[index as usize])
    }
    dispatch_float!(input.descriptor.dtype, run(input, output))
}

/// The positions that `top_k_values` takes its elements from.
pub fn top_k_indices(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        top_k::<T, u32>(input, output, |_, index| index)
    }
    dispatch_float!(input.descriptor.dtype, run(input, output))
}

fn top_k<T: Float, R: Element>(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
    result: impl Fn(&[T], u32) -> R,
) -> Result<(), TensorError> {
    let len = last_dim(&input.descriptor.shape);
    let k = last_dim(&output.descriptor.shape);
    let axis = input.descriptor.rank() - 1;
    assert_shape(output, &with_dim(&input.descriptor.shape, axis, k));
    let input = Rows::<T>::new(input)?;
    let mut order: Vec<u32> = Vec::new();
    for_each_row(output, |row, out| {
        for (xs, ys) in input
            .row(row)
            .chunks_exact(len)
            .zip(out.chunks_exact_mut(k))
        {
            // Largest first, then in order of position. NaN comes last.
            let compare = |&a: &u32, &b: &u32| {
                let (x, y) = (xs[a as usize], xs[b as usize]);
                y.partial_cmp(&x)
                    .unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
                    .then(a.cmp(&b))
            };
            if k == 1 {
                let first = (0..len as u32).reduce(|a, b| match compare(&a, &b) {
                    Ordering::Greater => b,
                    _ => a,
                });
                ys[0].write(result(xs, first.unwrap_or(0)));
                continue;
            }
            order.clear();
            order.try_reserve_exact(len).map_err(|error| {
                TensorError::new(
                    ErrorCode::ResourceExhausted,
                    format!("cannot allocate {len} top-k indices: {error}"),
                )
            })?;
            order.extend(0..len as u32);
            if k < len {
                order.select_nth_unstable_by(k, compare);
            }
            order[..k].sort_unstable_by(compare);
            for (y, &index) in ys.iter_mut().zip(&order) {
                y.write(result(xs, index));
            }
        }
        Ok(())
    })
}

/// Matrix product with broadcast leading dimensions. The operands have rank
/// 2 or more.
///
/// If `selection` is given, `rhs` has rank 3 and the right operand is
/// `gather(rhs, selection, 0)`. The matrices are then used in place instead
/// of being copied.
pub fn matmul_nd(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    selection: Option<&TensorBatch<'_>>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float, M: Matrix<T>>(
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        selection: Option<&TensorBatch<'_>>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let batch_rank = output.descriptor.rank() - 2;
        let (lhs_batch, lhs_matrix) = lhs.descriptor.shape.split_at(lhs.descriptor.rank() - 2);
        let (rhs_batch, rhs_matrix) = rhs.descriptor.shape.split_at(rhs.descriptor.rank() - 2);
        let rhs_batch = selection.map_or(rhs_batch, |indices| &indices.descriptor.shape);
        let (batch, result) = output.descriptor.shape.split_at(batch_rank);
        let batch = batch.to_vec();
        let (result_len, n, m) = (count(result), rhs_matrix[0], rhs_matrix[1]);
        assert_eq!(
            (lhs_matrix, result),
            (&[result[0], n][..], &[result[0], m][..])
        );
        if let Some(indices) = selection {
            assert_eq!(rhs.descriptor.rank(), 3);
            check_indices(indices, rhs.descriptor.shape[0])?;
        }
        let (lhs_len, rhs_len) = (count(lhs_matrix), count(rhs_matrix) / M::LEN);
        let lhs_strides = broadcast_strides(lhs_batch, batch_rank);
        let rhs_strides = broadcast_strides(rhs_batch, batch_rank);

        let lhs = Rows::<T>::new(lhs)?;
        let rhs = Rows::<M>::new(rhs)?;
        let selection = selection.map(Rows::<u32>::new).transpose()?;
        for_each_row(output, |row, out| {
            let (a, b) = (lhs.row(row), rhs.row(row));
            let selection = selection.as_ref().map(|indices| indices.row(row));
            let mut results = out.chunks_exact_mut(result_len);
            let mut outcome = Ok(());
            for_each_position(&batch, [&lhs_strides, &rhs_strides], |[i, j]| {
                let j = selection.map_or(j, |indices| indices[j] as usize);
                if let (Ok(()), Some(out)) = (&outcome, results.next()) {
                    let (a, b) = (&a[i * lhs_len..][..lhs_len], &b[j * rhs_len..][..rhs_len]);
                    outcome = M::multiply(a, b, out, n, m);
                }
            });
            outcome
        })
    }
    match (lhs.descriptor.dtype, rhs.descriptor.dtype) {
        (DType::Float32, DType::Float32) => run::<f32, f32>(lhs, rhs, selection, output),
        (DType::Float32, DType::Int8) => run::<f32, i8>(lhs, rhs, selection, output),
        (DType::Float32, DType::Q8_0) => run::<f32, Q8Block>(lhs, rhs, selection, output),
        (DType::Float64, DType::Float64) => run::<f64, f64>(lhs, rhs, selection, output),
        (_, other) => Err(unsupported(other)),
    }
}

/// Softmax-weighted sums over blocks, see `Node::SoftmaxWeightedSum`. Block
/// `i` is the pair `(scores, values)` of shapes `[n]` and `[n, c]`; the output
/// has shape `[c]`. Each block is reduced on its own, and the results are
/// combined with log-sum-exp.
pub fn softmax_weighted_sum(
    blocks: &[(TensorBatch<'_>, TensorBatch<'_>)],
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        blocks: &[(TensorBatch<'_>, TensorBatch<'_>)],
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let c = last_dim(&output.descriptor.shape);
        let inputs = blocks
            .iter()
            .map(|(scores, values)| {
                let n = scores.descriptor.shape.first().copied().unwrap_or(0);
                Ok((Rows::<T>::new(scores)?, Rows::<T>::new(values)?, n))
            })
            .collect::<Result<Vec<_>, TensorError>>()?;
        if inputs.iter().all(|(_, _, n)| *n == 0) {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "softmax_weighted_sum over no rows",
            ));
        }
        for_each_row(output, |row, out| {
            // Per block: the largest score, the sum of the exponentials, and the
            // weighted sums of the values.
            let mut parts: Vec<(T, T, Vec<T>)> = Vec::new();
            for (scores, values, n) in &inputs {
                if *n == 0 {
                    continue;
                }
                let xs = scores.row(row);
                let vs = values.row(row);
                let largest = xs.iter().fold(xs[0], |a, &b| if b > a { b } else { a });
                let mut sum = T::default();
                let mut weighted = vec![T::default(); c];
                for (i, &x) in xs.iter().enumerate() {
                    let e = (x - largest).exp();
                    sum += e;
                    for (acc, &v) in weighted.iter_mut().zip(&vs[i * c..(i + 1) * c]) {
                        *acc += e * v;
                    }
                }
                parts.push((largest, sum, weighted));
            }
            let big = parts
                .iter()
                .map(|part| part.0)
                .fold(parts[0].0, |a, b| if b > a { b } else { a });
            let mut total = T::default();
            let mut acc = vec![T::default(); c];
            for (largest, sum, weighted) in &parts {
                let w = (*largest - big).exp();
                total += w * *sum;
                for (a, &x) in acc.iter_mut().zip(weighted) {
                    *a += w * x;
                }
            }
            for (y, a) in out.iter_mut().zip(acc) {
                y.write(a / total);
            }
            Ok(())
        })
    }
    dispatch_float!(output.descriptor.dtype, run(blocks, output))
}
