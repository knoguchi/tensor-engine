//! `exp` and `softmax` with loops that the compiler can vectorize.

use std::mem::MaybeUninit;

use crate::Float;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::vector::Simd;

/// Elements that a loop computes at once.
const LANES: usize = 16;
/// Lines of fewer elements are not worth a vector.
const SHORT: usize = LANES;
/// Elements whose sums are added to a total. Longer sums are less exact.
const BLOCK: usize = 4096;

/// `x.exp()` with an error of less than 1 unit in the last place, for
/// processors with fused multiplication and addition.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    // Adding this rounds to an integer, which the lowest bits then have.
    const ROUND: f32 = 12_582_912.0;
    // log(2) = HIGH - LOW. HIGH has few bits, so that n * HIGH is exact.
    const HIGH: f32 = 0.693_359_4;
    const LOW: f32 = 2.121_944_4e-4;
    /// 2^n for a normal result.
    #[inline(always)]
    fn power(n: i32) -> f32 {
        f32::from_bits((n.wrapping_add(127) as u32) << 23)
    }

    // The result for 89 is infinite. NaN stays.
    let x = if x > 89.0 { 89.0 } else { x };
    // The result is 0. Computing it would underflow, which is very slow.
    let is_zero = x < -104.0;
    let x = if is_zero { 0.0 } else { x };
    // x = n * log(2) + r, so exp(x) = 2^n * exp(r).
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = n.mul_add(LOW, n.mul_add(-HIGH, x));
    let p = 1.987_569_1e-4_f32;
    let p = p.mul_add(r, 1.398_2e-3);
    let p = p.mul_add(r, 8.333_452e-3);
    let p = p.mul_add(r, 4.166_579_6e-2);
    let p = p.mul_add(r, 1.666_666_5e-1);
    let p = p.mul_add(r, 0.5);
    let p = p.mul_add(r * r, r) + 1.0;
    // Two steps, because 2^n alone can be too large or small for a float.
    let n = shifted.to_bits().wrapping_sub(ROUND.to_bits()) as i32;
    let result = p * power(n >> 1) * power(n.wrapping_sub(n >> 1));
    if is_zero { 0.0 } else { result }
}

/// A last chunk of fewer elements, with -infinity for the others.
#[inline(always)]
fn padded<T: Float>(rest: &[T]) -> [T; LANES] {
    let mut chunk = [T::from_f64(f64::NEG_INFINITY); LANES];
    for (padded, &x) in chunk.iter_mut().zip(rest) {
        *padded = x;
    }
    chunk
}

/// Computes whole chunks, because the compiler does not vectorize the rest.
#[inline(always)]
fn exp_loop<T: Float>(xs: &[T], ys: &mut [MaybeUninit<T>], exp: impl Fn(T) -> T) {
    let (xs, xs_rest) = xs.as_chunks::<LANES>();
    let (ys, ys_rest) = ys.as_chunks_mut::<LANES>();
    for (xs, ys) in xs.iter().zip(ys) {
        for (y, &x) in ys.iter_mut().zip(xs) {
            y.write(exp(x));
        }
    }
    if !xs_rest.is_empty() {
        let mut results = padded(xs_rest);
        for x in &mut results {
            *x = exp(*x);
        }
        for (y, result) in ys_rest.iter_mut().zip(results) {
            y.write(result);
        }
    }
}

/// `softmax` of each `len` elements.
#[inline(always)]
fn softmax_loop<T: Float>(xs: &[T], ys: &mut [MaybeUninit<T>], len: usize, exp: impl Fn(T) -> T) {
    let larger = |a: T, b: T| if b > a { b } else { a };
    for (xs, ys) in xs.chunks_exact(len).zip(ys.chunks_exact_mut(len)) {
        let (xs, xs_rest) = xs.as_chunks::<LANES>();
        let (ys, ys_rest) = ys.as_chunks_mut::<LANES>();
        // Not `map`, which is compiled without the vector instructions.
        let mut last = padded(xs_rest);

        // Subtracting the largest keeps `exp` from overflowing.
        let mut lanes = last;
        for chunk in xs {
            for (a, &b) in lanes.iter_mut().zip(chunk) {
                *a = larger(*a, b);
            }
        }
        let largest = join(lanes, larger);

        // The padding adds 0.
        for x in &mut last {
            *x = exp(*x - largest);
        }
        let mut total = join(last, |a, b| a + b);
        for (xs, ys) in xs.chunks(BLOCK / LANES).zip(ys.chunks_mut(BLOCK / LANES)) {
            let mut sums = [T::default(); LANES];
            for (xs, ys) in xs.iter().zip(ys) {
                for ((&x, y), sum) in xs.iter().zip(ys).zip(&mut sums) {
                    *sum += *y.write(exp(x - largest));
                }
            }
            total += join(sums, |a, b| a + b);
        }

        for y in ys.as_flattened_mut() {
            // SAFETY: the loops above initialized all elements of whole chunks.
            let e = unsafe { y.assume_init() };
            y.write(e / total);
        }
        if !ys_rest.is_empty() {
            for e in &mut last {
                *e = *e / total;
            }
            for (y, result) in ys_rest.iter_mut().zip(last) {
                y.write(result);
            }
        }
    }
}

/// Joins the lanes in a tree, without waiting for each result.
#[inline(always)]
fn join<T: Float>(mut lanes: [T; LANES], f: impl Fn(T, T) -> T) -> T {
    let mut half = LANES / 2;
    while half > 0 {
        for i in 0..half {
            lanes[i] = f(lanes[i], lanes[i + half]);
        }
        half /= 2;
    }
    lanes[0]
}

/// `softmax` of lines that are too short for vectors.
#[inline(always)]
fn softmax_short<T: Float>(xs: &[T], ys: &mut [MaybeUninit<T>], len: usize, exp: impl Fn(T) -> T) {
    for (xs, ys) in xs.chunks_exact(len).zip(ys.chunks_exact_mut(len)) {
        let largest = xs.iter().fold(xs[0], |a, &b| if b > a { b } else { a });
        let mut total = T::default();
        for (y, &x) in ys.iter_mut().zip(xs) {
            total += *y.write(exp(x - largest));
        }
        for y in ys {
            // SAFETY: the loop above initialized every element.
            let e = unsafe { y.assume_init() };
            y.write(e / total);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn exp(xs: &[f32], ys: &mut [MaybeUninit<f32>]) {
        exp_loop(xs, ys, exp_f32);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn softmax(xs: &[f32], ys: &mut [MaybeUninit<f32>], len: usize) {
        softmax_loop(xs, ys, len, exp_f32);
    }
}

/// Element types with an exponential function.
pub(crate) trait Exp: Float {
    fn exp_all(xs: &[Self], ys: &mut [MaybeUninit<Self>]);
    /// `softmax` of each `len` elements, which are not 0.
    fn softmax_all(xs: &[Self], ys: &mut [MaybeUninit<Self>], len: usize);
}

impl Exp for f32 {
    fn exp_all(xs: &[f32], ys: &mut [MaybeUninit<f32>]) {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if Simd::best().is_some() {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: every `Simd` of this architecture has AVX2 and FMA.
            unsafe {
                avx2::exp(xs, ys);
            }
            #[cfg(target_arch = "aarch64")]
            exp_loop(xs, ys, exp_f32);
            return;
        }
        exp_loop(xs, ys, f32::exp);
    }

    fn softmax_all(xs: &[f32], ys: &mut [MaybeUninit<f32>], len: usize) {
        if len < SHORT {
            return softmax_short(xs, ys, len, f32::exp);
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if Simd::best().is_some() {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: every `Simd` of this architecture has AVX2 and FMA.
            unsafe {
                avx2::softmax(xs, ys, len);
            }
            #[cfg(target_arch = "aarch64")]
            softmax_loop(xs, ys, len, exp_f32);
            return;
        }
        softmax_loop(xs, ys, len, f32::exp);
    }
}

impl Exp for f64 {
    fn exp_all(xs: &[f64], ys: &mut [MaybeUninit<f64>]) {
        exp_loop(xs, ys, f64::exp);
    }

    fn softmax_all(xs: &[f64], ys: &mut [MaybeUninit<f64>], len: usize) {
        if len < SHORT {
            return softmax_short(xs, ys, len, f64::exp);
        }
        softmax_loop(xs, ys, len, f64::exp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(len: usize, write: impl FnOnce(&mut [MaybeUninit<f32>])) -> Vec<f32> {
        let mut ys = vec![MaybeUninit::new(f32::NAN); len];
        write(&mut ys);
        // SAFETY: initialized above.
        ys.iter().map(|y| unsafe { y.assume_init() }).collect()
    }

    #[test]
    fn exp_is_exact_for_any_number() {
        // Every sign and exponent, with some fractions.
        let xs: Vec<f32> = (0..=u32::MAX).step_by(4099).map(f32::from_bits).collect();
        let special = [0.0, -0.0, 88.72283, 88.72284, -87.33655, -103.97, -103.98];
        let xs = [&xs[..], &special].concat();
        let ys = collect(xs.len(), |ys| f32::exp_all(&xs, ys));
        for (&x, y) in xs.iter().zip(ys) {
            let exact = f64::from(x).exp();
            let rounded = exact as f32;
            let same = if x.is_nan() {
                y.is_nan()
            } else {
                rounded == y || (f64::from(y) - exact).abs() <= 1.2e-7 * exact + 1.5e-45
            };
            assert!(same, "exp({x:e}) = {y:e}, not {rounded:e}");
        }
        assert_eq!(collect(1, |y| f32::exp_all(&[0.0], y)), [1.0]);
        assert_eq!(
            collect(1, |y| f32::exp_all(&[88.72284], y)),
            [f32::INFINITY]
        );
    }

    #[test]
    fn softmax_of_any_length_is_exact() {
        for len in [1, 2, 15, 16, 17, 100, 4095, 4096, 4097, 300_001] {
            let xs: Vec<f32> = (0..2 * len)
                .map(|i| (i * 7919 % 1000) as f32 / 100.0 - 5.0)
                .collect();
            let ys = collect(xs.len(), |ys| f32::softmax_all(&xs, ys, len));
            for (xs, ys) in xs.chunks(len).zip(ys.chunks(len)) {
                let sum: f64 = xs.iter().map(|&x| f64::from(x).exp()).sum();
                for (&x, &y) in xs.iter().zip(ys) {
                    let exact = f64::from(x).exp() / sum;
                    assert!(
                        (f64::from(y) - exact).abs() <= 2e-6 * exact,
                        "{len}: {exact} {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn softmax_of_special_values() {
        for position in [0, 5, 20] {
            let mut xs = vec![f32::NEG_INFINITY; 21];
            assert!(
                collect(21, |ys| f32::softmax_all(&xs, ys, 21))
                    .iter()
                    .all(|y| y.is_nan())
            );
            xs[position] = 1e30;
            let ys = collect(21, |ys| f32::softmax_all(&xs, ys, 21));
            assert!((0..21).all(|i| ys[i] == f32::from(u8::from(i == position))));
            xs[position] = f32::NAN;
            assert!(
                collect(21, |ys| f32::softmax_all(&xs, ys, 21))
                    .iter()
                    .all(|y| y.is_nan())
            );
        }
    }
}
