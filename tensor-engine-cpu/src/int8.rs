//! Products of `Float32` rows and `Int8` matrices.
//!
//! The matrix is row-major. A result row is the sum of the rows of the
//! matrix, each times an element of the left operand. Several rows of the
//! matrix are added at a time, so that the sums stay in registers for longer.

use std::mem::MaybeUninit;

/// Rows of the matrix that are added at a time.
const TILE: usize = 8;
/// Columns that are computed at a time. Their sums fit into the L1 cache.
const COLUMNS: usize = 4096;

/// Dense `[_, n] × [n, m]`. Initializes all of `out`. `m` must not be 0.
pub(crate) fn multiply(a: &[f32], b: &[i8], out: &mut [MaybeUninit<f32>], n: usize, m: usize) {
    #[cfg(target_arch = "x86_64")]
    if avx2::is_available() {
        // SAFETY: the CPU has the instructions.
        let add = |x: &[f32], b: &[i8], sums: &mut [f32]| unsafe { avx2::add(x, b, m, sums) };
        return multiply_with(add, a, b, out, n, m);
    }
    let add = |x: &[f32], b: &[i8], sums: &mut [f32]| portable_add(x, b, m, sums);
    multiply_with(add, a, b, out, n, m);
}

/// `add` adds up to `TILE` rows to the sums, each times an element of its
/// first argument. The rows start `m` elements apart.
fn multiply_with(
    add: impl Fn(&[f32], &[i8], &mut [f32]),
    a: &[f32],
    b: &[i8],
    out: &mut [MaybeUninit<f32>],
    n: usize,
    m: usize,
) {
    let rows = out.len() / m;
    assert!(out.len() == rows * m && a.len() == rows * n && b.len() == n * m);
    out.fill(MaybeUninit::new(0.0));
    // SAFETY: every element was just initialized, and `MaybeUninit<f32>` has
    // the layout of `f32`.
    let out = unsafe { &mut *(std::ptr::from_mut(out) as *mut [f32]) };
    for start in (0..m).step_by(COLUMNS) {
        let end = m.min(start + COLUMNS);
        for p in (0..n).step_by(TILE) {
            let tile = TILE.min(n - p);
            for (row, out) in out.chunks_exact_mut(m).enumerate() {
                let x = &a[row * n + p..][..tile];
                add(x, &b[p * m + start..], &mut out[start..end]);
            }
        }
    }
}

fn portable_add(x: &[f32], b: &[i8], m: usize, sums: &mut [f32]) {
    for (&x, b) in x.iter().zip(b.chunks(m)) {
        for (sum, &y) in sums.iter_mut().zip(b) {
            *sum += x * f32::from(y);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::TILE;

    const LANES: usize = 8;

    pub(super) fn is_available() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn add(x: &[f32], b: &[i8], m: usize, sums: &mut [f32]) {
        match x.len() {
            TILE => add_rows::<TILE>(x, b, m, sums),
            _ => {
                for (x, b) in x.iter().zip(b.chunks(m)) {
                    add_rows::<1>(std::slice::from_ref(x), b, m, sums);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn add_rows<const ROWS: usize>(x: &[f32], b: &[i8], m: usize, sums: &mut [f32]) {
        let len = sums.len();
        assert!(x.len() == ROWS && len <= m && b.len() >= (ROWS - 1) * m + len);
        let vectors = len / LANES;
        let factors: [__m256; ROWS] = std::array::from_fn(|row| _mm256_set1_ps(x[row]));
        for vector in 0..vectors {
            let start = vector * LANES;
            // SAFETY: `start + LANES <= len`, which is the length of `sums`.
            let mut sum = unsafe { _mm256_loadu_ps(sums.as_ptr().add(start)) };
            for (row, &factor) in factors.iter().enumerate() {
                // SAFETY: `row < ROWS` and `start + LANES <= len`, so these
                // eight elements are within `b`, as asserted.
                let values = unsafe { b.as_ptr().add(row * m + start) };
                if start.is_multiple_of(64) {
                    // The rows that are added next. A large matrix comes from
                    // memory, and the processor alone does not fetch it early
                    // enough.
                    // SAFETY: a prefetch accepts any address. Newer versions
                    // of Rust declare it safe.
                    #[allow(unused_unsafe)]
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(values.wrapping_add(ROWS * m));
                    }
                }
                // SAFETY: see above.
                let values = unsafe { _mm_loadl_epi64(values.cast()) };
                let values = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(values));
                sum = _mm256_fmadd_ps(factor, values, sum);
            }
            // SAFETY: as for the load.
            unsafe { _mm256_storeu_ps(sums.as_mut_ptr().add(start), sum) };
        }
        for (column, sum) in sums.iter_mut().enumerate().skip(vectors * LANES) {
            for (row, &x) in x.iter().enumerate() {
                *sum = x.mul_add(f32::from(b[row * m + column]), *sum);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(kernel: impl Fn(&mut [MaybeUninit<f32>]), len: usize) -> Vec<f32> {
        let mut out = Box::new_uninit_slice(len);
        kernel(&mut out);
        // SAFETY: kernels initialize all of `out`. Miri checks this claim.
        unsafe { out.assume_init() }.into_vec()
    }

    #[test]
    fn kernels_give_exact_sums_of_small_integers() {
        for rows in [1, 3] {
            for [n, m] in [[1, 1], [7, 5], [8, 8], [9, 17], [17, 70], [0, 3]] {
                let a: Vec<f32> = (0..rows * n).map(|i| (i % 7) as f32 - 3.0).collect();
                let b: Vec<i8> = (0..n * m).map(|i| (i * 37 % 256) as u8 as i8).collect();
                let expected: Vec<f32> = (0..rows * m)
                    .map(|i| {
                        let products =
                            (0..n).map(|p| a[i / m * n + p] * f32::from(b[p * m + i % m]));
                        products.sum()
                    })
                    .collect();
                let len = rows * m;
                assert_eq!(run(|out| multiply(&a, &b, out, n, m), len), expected);
                let add = |x: &[f32], b: &[i8], sums: &mut [f32]| portable_add(x, b, m, sums);
                let portable = |out: &mut _| multiply_with(add, &a, &b, out, n, m);
                assert_eq!(run(portable, len), expected);
            }
        }
    }

    #[test]
    fn results_do_not_depend_on_the_number_of_rows() {
        let (rows, n, m) = if cfg!(miri) {
            (3, 9, 11)
        } else {
            (30, 100, COLUMNS + 13)
        };
        let a: Vec<f32> = (0..rows * n).map(|i| (i as f32 * 0.7).sin()).collect();
        let b: Vec<i8> = (0..n * m).map(|i| (i * 37 % 251) as u8 as i8).collect();
        let single: Vec<f32> = (a.chunks_exact(n))
            .flat_map(|a| run(|out| multiply(a, &b, out, n, m), m))
            .collect();
        assert_eq!(run(|out| multiply(&a, &b, out, n, m), rows * m), single);
    }
}
