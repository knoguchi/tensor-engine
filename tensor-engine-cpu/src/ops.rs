//! Operators other than the two-operand matrix product of `matmul`.
//!
//! Each acts on every row of its operands. Shapes and dtypes must already
//! fit together, as graph resolution ensures: a mismatch panics.

mod conv;
pub use conv::conv2d;
use std::mem::MaybeUninit;

use tensor_engine_core::memory::{Space, hold};
use tensor_engine_core::{
    BFloat16, DType, Element, Encoding, ErrorCode, Float16, Q8Block, TensorBatch,
    TensorBatchOutput, TensorError,
};

use crate::exp::Exp;
use crate::{Float, Matrix, int8};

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

macro_rules! dispatch_integer {
    ($dtype:expr, $function:ident($($argument:expr),*)) => {
        match $dtype {
            DType::Int8 => $function::<i8>($($argument),*),
            DType::Int16 => $function::<i16>($($argument),*),
            DType::Int32 => $function::<i32>($($argument),*),
            DType::Int64 => $function::<i64>($($argument),*),
            DType::UInt8 => $function::<u8>($($argument),*),
            DType::UInt16 => $function::<u16>($($argument),*),
            DType::UInt32 => $function::<u32>($($argument),*),
            DType::UInt64 => $function::<u64>($($argument),*),
            other => Err($crate::ops::unsupported(other)),
        }
    };
}
pub(super) use dispatch_integer;

macro_rules! dispatch {
    ($dtype:expr, $function:ident($($argument:expr),*)) => {
        match $dtype {
            dtype if dtype.is_float() => dispatch_float!(dtype, $function($($argument),*)),
            other => dispatch_integer!(other, $function($($argument),*)),
        }
    };
}

pub(super) fn unsupported(dtype: DType) -> TensorError {
    TensorError::new(
        ErrorCode::UnsupportedDType,
        format!("operator does not support {dtype:?}"),
    )
}

/// The elements of an operand, row by row.
pub(super) struct Rows<'a, T> {
    elements: &'a [T],
    len: usize,
    is_constant: bool,
}

impl<'a, T: Element> Rows<'a, T> {
    pub(super) fn new(batch: &TensorBatch<'a>) -> Result<Self, TensorError> {
        if batch.descriptor.encoding != T::ENCODING {
            return Err(unsupported(batch.descriptor.dtype));
        }
        batch.check("operand")?;
        Ok(Self {
            elements: batch.data.as_slice()?,
            len: count(&batch.descriptor.shape) / T::LEN,
            is_constant: batch.is_constant,
        })
    }

    pub(super) fn row(&self, row: usize) -> &'a [T] {
        let row = if self.is_constant { 0 } else { row };
        &self.elements[row * self.len..][..self.len]
    }
}

/// Calls `write` with each row of the output. It must initialize all of it.
pub(super) fn for_each_row<T: Element>(
    output: &mut TensorBatchOutput<'_>,
    mut write: impl FnMut(usize, &mut [MaybeUninit<T>]) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    if output.descriptor.encoding != T::ENCODING {
        return Err(unsupported(output.descriptor.dtype));
    }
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
pub(super) fn split(shape: &[usize], axis: usize) -> (usize, usize, usize) {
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
    match output.descriptor.encoding {
        Encoding::Float16 => run::<Float16>(input, output),
        Encoding::BFloat16 => run::<BFloat16>(input, output),
        Encoding::Q8_0 => run::<Q8Block>(input, output),
        _ => dispatch!(output.descriptor.dtype, run(input, output)),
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
    sqrt => sqrt;
    reciprocal => recip;
    abs => abs;
}

pub fn exp(input: &TensorBatch<'_>, output: &mut TensorBatchOutput<'_>) -> Result<(), TensorError> {
    fn run<T: Exp>(
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        assert_shape(output, &input.descriptor.shape);
        let input = Rows::<T>::new(input)?;
        for_each_row(output, |row, out| {
            T::exp_all(input.row(row), out);
            Ok(())
        })
    }
    dispatch_float!(output.descriptor.dtype, run(input, output))
}

macro_rules! binary {
    ($($(#[$doc:meta])* $name:ident => $apply:expr;)*) => {$(
        $(#[$doc])*
        pub fn $name(
            lhs: &TensorBatch<'_>,
            rhs: &TensorBatch<'_>,
            output: &mut TensorBatchOutput<'_>,
        ) -> Result<(), TensorError> {
            fn run<T: Float>(
                lhs: &TensorBatch<'_>,
                rhs: &TensorBatch<'_>,
                output: &mut TensorBatchOutput<'_>,
            ) -> Result<(), TensorError> {
                elementwise::<T>(lhs, rhs, output, $apply)
            }
            dispatch_float!(output.descriptor.dtype, run(lhs, rhs, output))
        }
    )*};
}

/// 1 or 0.
fn truth<T: Float>(condition: bool) -> T {
    T::from_f64(f64::from(u8::from(condition)))
}

pub fn add(
    a: &TensorBatch<'_>,
    b: &TensorBatch<'_>,
    out: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    dispatch!(out.descriptor.dtype, add_values(a, b, out))
}
pub fn mul(
    a: &TensorBatch<'_>,
    b: &TensorBatch<'_>,
    out: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    dispatch!(out.descriptor.dtype, mul_values(a, b, out))
}
fn add_values<T: crate::widen::Arithmetic>(
    a: &TensorBatch<'_>,
    b: &TensorBatch<'_>,
    out: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    elementwise(a, b, out, T::plus)
}
fn mul_values<T: crate::widen::Arithmetic>(
    a: &TensorBatch<'_>,
    b: &TensorBatch<'_>,
    out: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    elementwise(a, b, out, T::times)
}

binary! {
    /// Floating-point difference.
    sub => |x: T, y| x - y;
    /// The larger element. If one is NaN, the other one.
    max => |x: T, y| x.larger(y);
    /// The smaller element. If one is NaN, the other one.
    min => |x: T, y| x.smaller(y);
    /// 1 if the element on the left is less, and 0 otherwise.
    less => |x, y| truth(x < y);
    /// 1 if the elements are equal, and 0 otherwise.
    equal => |x, y| truth(x == y);
    /// The element on the left where the one on the right is not 0, and -0
    /// elsewhere.
    keep => |x, y| if y == T::default() { T::from_f64(-0.0) } else { x };
}

fn elementwise<T: Element>(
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

/// Adds eight interleaved partial sums, which the compiler can vectorize.
/// Rounding can differ from adding the elements in order.
fn sum_slice<T: Float>(elements: &[T]) -> T {
    let mut partial = [T::default(); 8];
    let (chunks, rest) = elements.as_chunks::<8>();
    for chunk in chunks {
        for (sum, &x) in partial.iter_mut().zip(chunk) {
            *sum += x;
        }
    }
    let [a, b, c, d, e, f, g, h] = partial;
    let mut total = (a + e) + (b + f) + (c + g) + (d + h);
    for &x in rest {
        total += x;
    }
    total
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
                if let [sum] = sums {
                    sum.write(sum_slice(block));
                    continue;
                }
                // Short lines are faster one sum at a time.
                if inner < 8 {
                    for (i, sum) in sums.iter_mut().enumerate() {
                        let mut total = T::default();
                        for &x in block.iter().skip(i).step_by(inner) {
                            total += x;
                        }
                        sum.write(total);
                    }
                    continue;
                }
                sums.fill(MaybeUninit::new(T::default()));
                for line in block.chunks_exact(inner) {
                    for (sum, &x) in sums.iter_mut().zip(line) {
                        // SAFETY: `fill` initialized every element.
                        let total = unsafe { sum.assume_init() };
                        sum.write(total + x);
                    }
                }
            }
            Ok(())
        })
    }
    if output.descriptor.dtype == DType::Float64 {
        run::<f64>(input, axis, output)
    } else {
        crate::widen::sum(input, axis, output)
    }
}

/// Combines the elements along `axis`. `identity` changes nothing.
fn reduce<T: Float>(
    input: &TensorBatch<'_>,
    axis: usize,
    output: &mut TensorBatchOutput<'_>,
    identity: T,
    combine: impl Fn(T, T) -> T + Copy,
) -> Result<(), TensorError> {
    assert_shape(output, &with_dim(&input.descriptor.shape, axis, 1));
    let (_, len, inner) = split(&input.descriptor.shape, axis);
    let input = Rows::<T>::new(input)?;
    let mut lines = vec![identity; inner];
    for_each_row(output, |row, out| {
        let input = input.row(row);
        for (outer, results) in out.chunks_exact_mut(inner).enumerate() {
            let block = &input[outer * len * inner..][..len * inner];
            if let [result] = results {
                // Independent lanes, so that the loop vectorizes.
                let mut lanes = [identity; 16];
                let (chunks, rest) = block.as_chunks::<16>();
                for chunk in chunks {
                    for (lane, &x) in lanes.iter_mut().zip(chunk) {
                        *lane = combine(*lane, x);
                    }
                }
                let all = lanes.iter().chain(rest);
                result.write(all.fold(identity, |a, &b| combine(a, b)));
                continue;
            }
            lines.fill(identity);
            for line in block.chunks_exact(inner) {
                for (result, &x) in lines.iter_mut().zip(line) {
                    *result = combine(*result, x);
                }
            }
            for (result, &x) in results.iter_mut().zip(&lines) {
                result.write(x);
            }
        }
        Ok(())
    })
}

/// For each element, combines those up to it along the last axis.
fn cumulative<T: Float>(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
    identity: T,
    combine: impl Fn(T, T) -> T + Copy,
) -> Result<(), TensorError> {
    assert_shape(output, &input.descriptor.shape);
    let len = last_dim(&input.descriptor.shape);
    let input = Rows::<T>::new(input)?;
    for_each_row(output, |row, out| {
        for (xs, ys) in (input.row(row).chunks_exact(len)).zip(out.chunks_exact_mut(len)) {
            let mut result = identity;
            for (y, &x) in ys.iter_mut().zip(xs) {
                result = combine(result, x);
                y.write(result);
            }
        }
        Ok(())
    })
}

macro_rules! along_axis {
    ($($(#[$doc:meta])* $name:ident($($axis:ident)?) => $function:ident, $identity:expr, $combine:expr;)*) => {$(
        $(#[$doc])*
        pub fn $name(
            input: &TensorBatch<'_>,
            $($axis: usize,)?
            output: &mut TensorBatchOutput<'_>,
        ) -> Result<(), TensorError> {
            fn run<T: Float>(
                input: &TensorBatch<'_>,
                $($axis: usize,)?
                output: &mut TensorBatchOutput<'_>,
            ) -> Result<(), TensorError> {
                $function::<T>(input, $($axis,)? output, T::from_f64($identity), $combine)
            }
            dispatch_float!(output.descriptor.dtype, run(input, $($axis,)? output))
        }
    )*};
}

along_axis! {
    /// The largest element along `axis`, or NaN if there is no number.
    reduce_max(axis) => reduce, f64::NAN, |x, y| x.larger(y);
    /// The smallest element along `axis`, or NaN if there is no number.
    reduce_min(axis) => reduce, f64::NAN, |x, y| x.smaller(y);
    /// The product of the elements along `axis`.
    reduce_prod(axis) => reduce, 1.0, |x, y| x * y;
    /// Sums of the elements up to each one along the last axis.
    cumulative_sum() => cumulative, 0.0, |x, y| x + y;
    /// The largest of the elements up to each one along the last axis.
    cumulative_max() => cumulative, f64::NAN, |x, y| x.larger(y);
    /// The smallest of the elements up to each one along the last axis.
    cumulative_min() => cumulative, f64::NAN, |x, y| x.smaller(y);
}

/// Softmax along the last axis.
pub fn softmax(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Exp>(
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        assert_shape(output, &input.descriptor.shape);
        let len = last_dim(&input.descriptor.shape);
        let input = Rows::<T>::new(input)?;
        for_each_row(output, |row, out| {
            T::softmax_all(input.row(row), out, len);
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
            if len == 1 {
                // One channel of an image. A call for every element is slow.
                for (y, &x) in out.iter_mut().zip(input[start..].iter().step_by(stride)) {
                    y.write(x);
                }
                return Ok(());
            }
            for (outer, block) in out.chunks_exact_mut(len).enumerate() {
                copy(&input[(outer * stride + start) * inner..][..len], block);
            }
            Ok(())
        })
    }
    dispatch!(output.descriptor.dtype, run(input, axis, start, output))
}

/// Axis `i` of the output is axis `permutation[i]` of the input.
/// Rows and columns that `transpose_matrix` moves at once.
const TILE: usize = 16;

/// Writes the element at `row + column * input_stride` to
/// `row * output_stride + column`.
fn transpose_matrix<T: Element>(
    input: &[T],
    input_stride: usize,
    out: &mut [MaybeUninit<T>],
    output_stride: usize,
    rows: usize,
    columns: usize,
) {
    // Lines this far apart compete for the same places in the cache, so a tile
    // is copied before it is used.
    let conflicts = (input_stride * size_of::<T>()).is_multiple_of(4096);
    for top in (0..rows).step_by(TILE) {
        let height = TILE.min(rows - top);
        for left in (0..columns).step_by(TILE) {
            let width = TILE.min(columns - left);
            let (from, to) = (top + left * input_stride, top * output_stride + left);
            if height < TILE || width < TILE {
                for i in 0..height {
                    let line = &mut out[to + i * output_stride..][..width];
                    for (j, y) in line.iter_mut().enumerate() {
                        y.write(input[from + i + j * input_stride]);
                    }
                }
                continue;
            }
            let tile: [&[T; TILE]; TILE] = std::array::from_fn(|j| {
                let line = &input[from + j * input_stride..];
                line.first_chunk().unwrap()
            });
            let copied;
            let tile = if conflicts {
                copied = tile.map(|line| *line);
                copied.each_ref()
            } else {
                tile
            };
            for i in 0..TILE {
                let line = &mut out[to + i * output_stride..][..TILE];
                for (y, column) in line.iter_mut().zip(&tile) {
                    y.write(column[i]);
                }
            }
        }
    }
}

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
        // Single elements of matrices that are not small move as matrices of the last axis of the output and
        // the axis whose elements are adjacent in the input.
        let adjacent =
            (0..outer).find(|&axis| strides[axis] == 1 && permuted[axis] >= TILE && len >= TILE);
        if let (1, Some(axis)) = (block, adjacent) {
            let output_strides = broadcast_strides(&permuted, permuted.len());
            let mut others = permuted[..outer].to_vec();
            let rows = std::mem::replace(&mut others[axis], 1);
            return for_each_row(output, |row, out| {
                let input = input.row(row);
                let steps = [&strides[..outer], &output_strides[..outer]];
                for_each_position(&others, steps, |[from, to]| {
                    let (input, out) = (&input[from..], &mut out[to..]);
                    transpose_matrix(input, stride, out, output_strides[axis], rows, len);
                });
                Ok(())
            });
        }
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
            let outputs = out.chunks_exact_mut(indices.len() * inner);
            for (input, out) in input.chunks_exact(len * inner).zip(outputs) {
                if inner == 1 {
                    // Single elements, for which `copy` is slow.
                    for (y, &index) in out.iter_mut().zip(indices) {
                        y.write(input[index as usize]);
                    }
                    continue;
                }
                for (block, &index) in out.chunks_exact_mut(inner).zip(indices) {
                    copy(&input[index as usize * inner..][..inner], block);
                }
            }
            Ok(())
        })
    }
    check_indices(indices, input.descriptor.shape[axis])?;
    match output.descriptor.encoding {
        Encoding::Q8_0 => run::<Q8Block>(input, indices, axis, output),
        _ => dispatch!(output.descriptor.dtype, run(input, indices, axis, output)),
    }
}

/// Copy the base once and apply slices in index order, including collisions.
pub fn scatter(
    input: &TensorBatch<'_>,
    indices: &TensorBatch<'_>,
    updates: &TensorBatch<'_>,
    axis: usize,
    add: bool,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    let shape = &input.descriptor.shape;
    assert_shape(output, shape);
    let (_, len, inner) = split(shape, axis);
    let [n] = indices.descriptor.shape[..] else {
        unreachable!()
    };
    assert_eq!(updates.descriptor.shape, with_dim(shape, axis, n));
    let input = Rows::<f32>::new(input)?;
    let ids = Rows::<u32>::new(indices)?;
    let updates = Rows::<f32>::new(updates)?;
    for_each_row::<f32>(output, |row, dst| {
        copy(input.row(row), dst);
        let blocks = dst.chunks_exact_mut(len * inner);
        for (block, src) in blocks.zip(updates.row(row).chunks_exact(n * inner)) {
            for (&index, values) in ids.row(row).iter().zip(src.chunks_exact(inner)) {
                if index as usize >= len {
                    continue;
                }
                let target = &mut block[index as usize * inner..][..inner];
                if add {
                    for (cell, &value) in target.iter_mut().zip(values) {
                        // SAFETY: the base copy initialized every cell before the first update.
                        let prior = unsafe { cell.assume_init() };
                        cell.write(prior + value);
                    }
                } else {
                    copy(values, target);
                }
            }
        }
        Ok(())
    })
}

/// A type that `convert` writes.
trait FromNumber<S> {
    fn from_number(number: S) -> Self;
}

macro_rules! impl_from_number {
    ($source:ident to $($target:ident)*, $number:ident => $convert:expr) => {$(
        impl FromNumber<$source> for $target {
            fn from_number($number: $source) -> Self {
                type Target = $target;
                $convert
            }
        }
    )*};
    (float $($source:ident)*) => {$(
        // `as` drops the fraction, takes the closest number, and makes NaN 0.
        impl_from_number!(
            $source to f32 f64 i8 i16 i32 i64 u8 u16 u32 u64, x => x as Target
        );
    )*};
    (integer $($source:ident)*) => {$(
        impl_from_number!($source to f32 f64, x => x as Target);
        // Between integers, `as` drops bits.
        impl_from_number!($source to i8 i16 i32 i64 u8 u16 u32 u64, x => {
            Target::try_from(x).unwrap_or(match i128::from(x) < 0 {
                true => Target::MIN,
                false => Target::MAX,
            })
        });
    )*};
}

impl_from_number!(float f32 f64);
impl_from_number!(integer i8 i16 i32 i64 u8 u16 u32 u64);

/// The elements as numbers of the type of the output. An integer type takes the
/// closest number that it has to the one without the fraction, and 0 for NaN.
pub fn convert(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn write<S: Element, T: Element + FromNumber<S>>(
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let input = Rows::<S>::new(input)?;
        for_each_row(output, |row, out| {
            for (y, &x) in out.iter_mut().zip(input.row(row)) {
                y.write(T::from_number(x));
            }
            Ok(())
        })
    }
    fn run<S: Element>(
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError>
    where
        f32: FromNumber<S>,
        f64: FromNumber<S>,
        i8: FromNumber<S>,
        i16: FromNumber<S>,
        i32: FromNumber<S>,
        i64: FromNumber<S>,
        u8: FromNumber<S>,
        u16: FromNumber<S>,
        u32: FromNumber<S>,
        u64: FromNumber<S>,
    {
        match output.descriptor.dtype {
            DType::Float32 => write::<S, f32>(input, output),
            DType::Float64 => write::<S, f64>(input, output),
            DType::Int8 => write::<S, i8>(input, output),
            DType::Int16 => write::<S, i16>(input, output),
            DType::Int32 => write::<S, i32>(input, output),
            DType::Int64 => write::<S, i64>(input, output),
            DType::UInt8 => write::<S, u8>(input, output),
            DType::UInt16 => write::<S, u16>(input, output),
            DType::UInt32 => write::<S, u32>(input, output),
            DType::UInt64 => write::<S, u64>(input, output),
            other => Err(unsupported(other)),
        }
    }
    assert_shape(output, &input.descriptor.shape);
    dispatch!(input.descriptor.dtype, run(input, output))
}

/// Expand half storage, Int8, or Q8_0 to row-major Float32.
pub fn dequantize(
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    assert_shape(output, &input.descriptor.shape);
    fn expand<T: Element + Into<f32>>(
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let input = Rows::<T>::new(input)?;
        for_each_row::<f32>(output, |row, out| {
            for (y, &x) in out.iter_mut().zip(input.row(row)) {
                y.write(x.into());
            }
            Ok(())
        })
    }
    match input.descriptor.encoding {
        Encoding::Float16 => return expand::<Float16>(input, output),
        Encoding::BFloat16 => return expand::<BFloat16>(input, output),
        Encoding::Plain if input.descriptor.dtype == DType::Int8 => {
            return expand::<i8>(input, output);
        }
        _ => {}
    }
    let [.., n, m] = input.descriptor.shape[..] else {
        return Err(unsupported(input.descriptor.dtype));
    };
    if input.descriptor.encoding != Encoding::Q8_0 {
        return Err(unsupported(input.descriptor.dtype));
    }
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

/// For each element of `input`, 1 if `set` has it, and 0 otherwise.
pub fn contains(
    set: &TensorBatch<'_>,
    input: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    let (set, input) = (Rows::<u32>::new(set)?, Rows::<u32>::new(input)?);
    for_each_row(output, |row, out| {
        for (x, y) in input.row(row).iter().zip(out) {
            y.write(u32::from(set.row(row).contains(x)));
        }
        Ok(())
    })
}

/// Elements that `top_k` skips at once.
const CHUNK: usize = 32;

/// The position of the first of the largest elements. NaN is the smallest.
fn position_of_largest<T: Float>(xs: &[T]) -> u32 {
    if xs.len() < 16 {
        let keys = (0..).zip(xs).map(|(position, x)| x.key(position));
        return keys.min().map_or(0, T::position);
    }
    let larger = |a: T, b: T| if b > a { b } else { a };
    let mut lanes = [T::from_f64(f64::NEG_INFINITY); 16];
    let (chunks, rest) = xs.as_chunks::<16>();
    for chunk in chunks {
        for (a, &b) in lanes.iter_mut().zip(chunk) {
            *a = larger(*a, b);
        }
    }
    let largest = lanes
        .iter()
        .chain(rest)
        .fold(lanes[0], |a, &b| larger(a, b));
    // Without a number, the first NaN.
    xs.iter().position(|&x| x == largest).unwrap_or(0) as u32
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
    let mut order: Vec<T::Key> = Vec::new();
    let mut held = hold(Space::Host, 0);
    for_each_row(output, |row, out| {
        for (xs, ys) in input
            .row(row)
            .chunks_exact(len)
            .zip(out.chunks_exact_mut(k))
        {
            if k == 1 {
                ys[0].write(result(xs, position_of_largest(xs)));
                continue;
            }
            order.clear();
            // Room for the results and as many candidates, and one chunk.
            let limit = k + k.max(CHUNK);
            let capacity = len.min(limit + CHUNK);
            order.try_reserve_exact(capacity).map_err(|error| {
                TensorError::new(
                    ErrorCode::ResourceExhausted,
                    format!("cannot allocate {capacity} top-k indices: {error}"),
                )
            })?;
            held.resize(order.capacity() * size_of::<T::Key>());
            // The smallest of k elements. Later ones must be larger.
            let mut least = None;
            for (chunk, first) in xs.chunks(CHUNK).zip((0..).step_by(CHUNK)) {
                if let Some(least) = least {
                    if !chunk.iter().fold(false, |any, &x| any | (x > least)) {
                        continue;
                    }
                    let larger = (first..).zip(chunk).filter(|&(_, &x)| x > least);
                    order.extend(larger.map(|(position, &x)| x.key(position)));
                } else {
                    order.extend((first..).zip(chunk).map(|(position, &x)| x.key(position)));
                }
                if order.len() > limit {
                    order.select_nth_unstable(k - 1);
                    order.truncate(k);
                    least = Some(xs[T::position(order[k - 1]) as usize]).filter(|x| !x.is_nan());
                }
            }
            if k < order.len() {
                order.select_nth_unstable(k);
            }
            order[..k].sort_unstable();
            for (y, &key) in ys.iter_mut().zip(&order) {
                y.write(result(xs, T::position(key)));
            }
        }
        Ok(())
    })
}

/// `Matrix::multiply`, or another product of the same types.
type Multiply<T, M, O> =
    fn(&[T], &[M], &mut [MaybeUninit<O>], usize, usize) -> Result<(), TensorError>;

pub(super) fn products<T: Element, M: Element, O: Element>(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    selection: Option<&TensorBatch<'_>>,
    output: &mut TensorBatchOutput<'_>,
    multiply: Multiply<T, M, O>,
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
                outcome = multiply(a, b, out, n, m);
            }
        });
        outcome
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
    if lhs.descriptor.encoding.is_half() || rhs.descriptor.encoding.is_half() {
        return crate::half::product(lhs, rhs, selection, output, None);
    }
    if !lhs.descriptor.dtype.is_float() {
        return crate::widen::nd(lhs, rhs, selection, output);
    }
    if rhs.descriptor.encoding == Encoding::Q8_0 {
        let multiply = <Q8Block as Matrix<f32>>::multiply;
        return products(lhs, rhs, selection, output, multiply);
    }
    match (lhs.descriptor.dtype, rhs.descriptor.dtype) {
        (DType::Float32, DType::Float32) => {
            products(lhs, rhs, selection, output, <f32 as Matrix<f32>>::multiply)
        }
        (DType::Float32, DType::Int8) => {
            products(lhs, rhs, selection, output, <i8 as Matrix<f32>>::multiply)
        }
        (DType::Float64, DType::Float64) => {
            products(lhs, rhs, selection, output, <f64 as Matrix<f64>>::multiply)
        }
        (_, other) => Err(unsupported(other)),
    }
}

/// `matmul_nd(lhs, dequantize(rhs))` for an `Int8` tensor, without storing the
/// `Float32` matrices. Unlike `matmul_nd(lhs, rhs)`, it does not round `lhs`.
/// `lhs` can also be a vector. `selection` is that of [matmul_nd].
pub fn matmul_converted(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    selection: Option<&TensorBatch<'_>>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    let types = [lhs, rhs].map(|operand| operand.descriptor.plain());
    if types != [Some(DType::Float32), Some(DType::Int8)] {
        return Err(unsupported(rhs.descriptor.dtype));
    }
    if lhs.descriptor.rank() != 1 {
        return products(lhs, rhs, selection, output, int8::multiply_converted);
    }
    // A vector is a matrix of one row.
    let mut lhs = lhs.clone();
    lhs.descriptor.shape.insert(0, 1);
    output.descriptor.shape.insert(0, 1);
    let result = products(&lhs, rhs, selection, output, int8::multiply_converted);
    output.descriptor.shape.remove(0);
    result
}

#[cfg(test)]
mod tests {
    use tensor_engine_core::{BufferView, MutableBufferView, TensorDescriptor};

    use super::*;

    #[test]
    fn transpose_and_gather_every_element() {
        const ROWS: usize = 2;
        let batch = |shape: &[usize], dtype| TensorDescriptor::new(dtype, shape);
        for shape in [
            [1, 16, 16],
            [3, 16, 40],
            [2, 33, 17],
            [17, 5, 50],
            [40, 1, 31],
            [4, 3, 2],
        ] {
            let size = count(&shape);
            let x: Vec<u32> = (0..(ROWS * size) as u32).collect();
            let input = TensorBatch {
                descriptor: batch(&shape, DType::UInt32),
                data: BufferView::from_slice(&x),
                rows: ROWS,
                is_constant: false,
            };
            for order in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let to = order.map(|axis| shape[axis]);
                let mut y = vec![u32::MAX; x.len()];
                let mut output = TensorBatchOutput {
                    descriptor: batch(&to, DType::UInt32),
                    data: MutableBufferView::from_slice(&mut y),
                    rows: ROWS,
                };
                transpose(&input, &order, &mut output).unwrap();
                for (i, &y) in y.iter().enumerate() {
                    let at = [i % size / (to[1] * to[2]), i / to[2] % to[1], i % to[2]];
                    let mut from = [0; 3];
                    (0..3).for_each(|axis| from[order[axis]] = at[axis]);
                    let expected = (from[0] * shape[1] + from[1]) * shape[2] + from[2];
                    assert_eq!(
                        y as usize,
                        i / size * size + expected,
                        "{shape:?} {order:?}"
                    );
                }
            }
            for axis in 0..3 {
                let indices: Vec<u32> = (0..5).map(|i| (i * 7 % shape[axis]) as u32).collect();
                let mut to = shape;
                to[axis] = indices.len();
                let mut y = vec![u32::MAX; ROWS * count(&to)];
                let indices_batch = TensorBatch {
                    descriptor: batch(&[indices.len()], DType::UInt32),
                    data: BufferView::from_slice(&indices),
                    rows: ROWS,
                    is_constant: true,
                };
                let mut output = TensorBatchOutput {
                    descriptor: batch(&to, DType::UInt32),
                    data: MutableBufferView::from_slice(&mut y),
                    rows: ROWS,
                };
                gather(&input, &indices_batch, axis, &mut output).unwrap();
                for (i, &y) in y.iter().enumerate() {
                    let row = i / count(&to);
                    let mut at = [
                        i % count(&to) / (to[1] * to[2]),
                        i / to[2] % to[1],
                        i % to[2],
                    ];
                    at[axis] = indices[at[axis]] as usize;
                    let expected = (at[0] * shape[1] + at[1]) * shape[2] + at[2];
                    assert_eq!(y as usize, row * size + expected, "{shape:?} along {axis}");
                }
            }
        }
    }

    /// Small integers, so that the order of the additions does not matter.
    #[test]
    fn sums_of_every_loop() {
        const ROWS: usize = 2;
        for outer in [1, 3] {
            for len in [0, 1, 7, 8, 9, 16, 23] {
                for inner in [1, 2, 7, 8, 9, 17] {
                    let size = outer * len * inner;
                    let x: Vec<f32> = (0..ROWS * size).map(|i| (i % 101) as f32 - 40.0).collect();
                    let mut expected = vec![0.0; ROWS * outer * inner];
                    for (i, x) in x.iter().enumerate() {
                        expected[i / (len * inner) * inner + i % inner] += x;
                    }
                    let mut y = vec![f32::NAN; expected.len()];
                    let input = TensorBatch {
                        descriptor: TensorDescriptor::new(DType::Float32, [outer, len, inner]),
                        data: BufferView::from_slice(&x),
                        rows: ROWS,
                        is_constant: false,
                    };
                    let mut output = TensorBatchOutput {
                        descriptor: TensorDescriptor::new(DType::Float32, [outer, 1, inner]),
                        data: MutableBufferView::from_slice(&mut y),
                        rows: ROWS,
                    };
                    reduce_sum(&input, 1, &mut output).unwrap();
                    assert_eq!(y, expected, "{outer} x {len} x {inner}");
                }
            }
        }
    }

    #[test]
    fn top_k_of_any_values() {
        let values: [fn(usize) -> f32; 7] = [
            |i| (i * 7919 % 1009) as f32,
            |_| 1.5,
            |i| i as f32,
            |i| -(i as f32),
            |i| [0.0, -0.0, f32::NEG_INFINITY, f32::NAN, -f32::NAN][i * 7 % 5],
            |i| if i % 90 == 80 { 3.0 } else { f32::NAN },
            |_| f32::NEG_INFINITY,
        ];
        for len in [1, 15, 16, 17, 33, 100, 1000] {
            for value in values {
                let x: Vec<f32> = (0..2 * len).map(value).collect();
                for k in [1, 2, 10, 40, 400, len].into_iter().filter(|&k| k <= len) {
                    let mut expected = Vec::new();
                    for line in x.chunks(len) {
                        let mut order: Vec<u32> = (0..len as u32).collect();
                        // A stable sort keeps equal elements in order.
                        order.sort_by(|&a, &b| {
                            let (x, y) = (line[a as usize], line[b as usize]);
                            (y.partial_cmp(&x)).unwrap_or(x.is_nan().cmp(&y.is_nan()))
                        });
                        expected.extend_from_slice(&order[..k]);
                    }
                    let wide: Vec<f64> = x.iter().copied().map(f64::from).collect();
                    for (dtype, data) in [
                        (DType::Float32, BufferView::from_slice(&x)),
                        (DType::Float64, BufferView::from_slice(&wide)),
                    ] {
                        let mut y = vec![u32::MAX; 2 * k];
                        let input = TensorBatch {
                            descriptor: TensorDescriptor::new(dtype, [2, len]),
                            data,
                            rows: 1,
                            is_constant: false,
                        };
                        let mut output = TensorBatchOutput {
                            descriptor: TensorDescriptor::new(DType::UInt32, [2, k]),
                            data: MutableBufferView::from_slice(&mut y),
                            rows: 1,
                        };
                        top_k_indices(&input, &mut output).unwrap();
                        assert_eq!(y, expected, "{k} of {len} {dtype:?}, from {:?}", x[0]);
                    }
                }
            }
        }
    }
}
