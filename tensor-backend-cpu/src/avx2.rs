//! Matrix multiplication with AVX2 and FMA.
//!
//! Many rows are multiplied in tiles of `TILE_ROWS` rows and two vectors of
//! columns, which stay in registers for the whole sum. `b` is first copied
//! into panels as wide as a tile, so that a tile reads it in order. For a few
//! rows the copy does not pay off, and rows of `b` are added up instead.

use std::arch::x86_64::*;
use std::mem::MaybeUninit;

const TILE_ROWS: usize = 6;
/// The number of rows from which on copying `b` pays off.
const MIN_PACKED_ROWS: usize = 12;
/// Rows of `b` that are added to the output at once.
const GROUP: usize = 8;
/// The copied part of `b` should fit into the L2 cache.
const MAX_PACKED_BYTES: usize = 1 << 20;

pub(crate) fn is_available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

macro_rules! kernel {
    (
        $name:ident, $t:ty, $lanes:literal,
        $zero:ident, $splat:ident, $load:ident, $store:ident, $mul_add:ident
    ) => {
        pub(crate) mod $name {
            use super::*;

            const LANES: usize = $lanes;
            const WIDTH: usize = 2 * LANES;
            type Panel = [$t; WIDTH];

            /// Dense `[_, n] × [n, m]`. Initializes all of `out`.
            #[target_feature(enable = "avx2,fma")]
            pub(crate) fn multiply(
                a: &[$t],
                b: &[$t],
                out: &mut [MaybeUninit<$t>],
                n: usize,
                m: usize,
            ) {
                let rows = out.len() / m;
                assert!(out.len() == rows * m && a.len() == rows * n && b.len() == n * m);
                if n == 0 {
                    out.fill(MaybeUninit::new(0.0));
                    return;
                }

                let mut packed: Vec<Panel> = Vec::new();
                let max_panels = (MAX_PACKED_BYTES / (n * size_of::<Panel>())).max(1);
                let panels = m.div_ceil(WIDTH).min(max_panels);
                // Without memory for the copy, the result is only slower.
                if rows < MIN_PACKED_ROWS || packed.try_reserve_exact(n * panels).is_err() {
                    for (a, out) in a.chunks_exact(n).zip(out.chunks_exact_mut(m)) {
                        multiply_row(a, b, out);
                    }
                    return;
                }

                for first in (0..m).step_by(panels * WIDTH) {
                    let end = m.min(first + panels * WIDTH);
                    pack(b, m, first, end, &mut packed);
                    let mut row = 0;
                    while row < rows {
                        let tile_rows = TILE_ROWS.min(rows - row);
                        let a = &a[row * n..][..tile_rows * n];
                        let out = &mut out[row * m..][..tile_rows * m];
                        for (panel, column) in
                            packed.chunks_exact(n).zip((first..end).step_by(WIDTH))
                        {
                            match tile_rows {
                                1 => multiply_tile::<1>(a, panel, out, m, column),
                                2 => multiply_tile::<2>(a, panel, out, m, column),
                                3 => multiply_tile::<3>(a, panel, out, m, column),
                                4 => multiply_tile::<4>(a, panel, out, m, column),
                                5 => multiply_tile::<5>(a, panel, out, m, column),
                                _ => multiply_tile::<TILE_ROWS>(a, panel, out, m, column),
                            }
                        }
                        row += tile_rows;
                    }
                }
            }

            /// Copies the columns `first..end` of `b`, filled up with zeros.
            #[target_feature(enable = "avx2,fma")]
            fn pack(b: &[$t], m: usize, first: usize, end: usize, packed: &mut Vec<Panel>) {
                packed.clear();
                for column in (first..end).step_by(WIDTH) {
                    let width = WIDTH.min(end - column);
                    packed.extend(b.chunks_exact(m).map(|row| {
                        let mut panel = [0.0; WIDTH];
                        panel[..width].copy_from_slice(&row[column..column + width]);
                        panel
                    }));
                }
            }

            /// Computes `ROWS` rows of `out`, from `column` on as many columns
            /// as a panel has or as are left.
            #[target_feature(enable = "avx2,fma")]
            fn multiply_tile<const ROWS: usize>(
                a: &[$t],
                panel: &[Panel],
                out: &mut [MaybeUninit<$t>],
                m: usize,
                column: usize,
            ) {
                let n = panel.len();
                assert!(a.len() == ROWS * n && out.len() == ROWS * m && column < m);
                let mut sums = [[$zero(); 2]; ROWS];
                for (p, b) in panel.iter().enumerate() {
                    // SAFETY: `b` has two vectors of elements.
                    let b = unsafe { [$load(b.as_ptr()), $load(b.as_ptr().add(LANES))] };
                    for (i, sum) in sums.iter_mut().enumerate() {
                        // SAFETY: `i < ROWS` and `p < n`, and `a` has `ROWS * n`
                        // elements.
                        let x = $splat(unsafe { *a.get_unchecked(i * n + p) });
                        sum[0] = $mul_add(x, b[0], sum[0]);
                        sum[1] = $mul_add(x, b[1], sum[1]);
                    }
                }
                for (sum, out) in sums.iter().zip(out.chunks_exact_mut(m)) {
                    let out = &mut out[column..];
                    if out.len() >= WIDTH {
                        let to = out.as_mut_ptr().cast::<$t>();
                        // SAFETY: `out` has at least two vectors of elements.
                        unsafe {
                            $store(to, sum[0]);
                            $store(to.add(LANES), sum[1]);
                        }
                    } else {
                        let mut elements = [0.0; WIDTH];
                        // SAFETY: `elements` has two vectors of elements.
                        unsafe {
                            $store(elements.as_mut_ptr(), sum[0]);
                            $store(elements.as_mut_ptr().add(LANES), sum[1]);
                        }
                        for (to, from) in out.iter_mut().zip(elements) {
                            to.write(from);
                        }
                    }
                }
            }

            /// `[n] × [n, m]`, where `n` is not 0. Reads `b` in memory order.
            #[target_feature(enable = "avx2,fma")]
            fn multiply_row(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) {
                let m = out.len();
                let groups = a.chunks_exact(GROUP);
                let rest = groups.remainder();
                let mut is_first = true;
                for (a, b) in groups.zip(b.chunks_exact(GROUP * m)) {
                    // SAFETY: only the first call may find `out` uninitialized.
                    unsafe { add_rows::<GROUP>(a, b, out, is_first) };
                    is_first = false;
                }
                let done = a.len() - rest.len();
                for (a, b) in rest.chunks_exact(1).zip(b[done * m..].chunks_exact(m)) {
                    // SAFETY: as above.
                    unsafe { add_rows::<1>(a, b, out, is_first) };
                    is_first = false;
                }
            }

            /// Adds the rows of `b`, multiplied by the elements of `a`, to `out`,
            /// or replaces `out` by their sum.
            ///
            /// # Safety
            ///
            /// Unless `replace` is set, `out` must be initialized.
            #[target_feature(enable = "avx2,fma")]
            unsafe fn add_rows<const ROWS: usize>(
                a: &[$t],
                b: &[$t],
                out: &mut [MaybeUninit<$t>],
                replace: bool,
            ) {
                let m = out.len();
                assert!(a.len() == ROWS && b.len() == ROWS * m);
                let mut factors = [$zero(); ROWS];
                for (factor, &x) in factors.iter_mut().zip(a) {
                    *factor = $splat(x);
                }
                let vectors_end = m - m % LANES;
                for j in (0..vectors_end).step_by(LANES) {
                    let to = out[j..].as_mut_ptr().cast::<$t>();
                    // SAFETY: `j + LANES <= m`, which is the length of `out` and
                    // of each row of `b`. The caller initialized `out` if it is
                    // read.
                    unsafe {
                        let mut sum = if replace { $zero() } else { $load(to) };
                        for (i, &factor) in factors.iter().enumerate() {
                            sum = $mul_add(factor, $load(b.as_ptr().add(i * m + j)), sum);
                        }
                        $store(to, sum);
                    }
                }
                for j in vectors_end..m {
                    let start = if replace {
                        0.0
                    } else {
                        // SAFETY: the caller initialized `out`.
                        unsafe { out[j].assume_init() }
                    };
                    let sum = (a.iter().enumerate())
                        .fold(start, |sum, (i, &x)| x.mul_add(b[i * m + j], sum));
                    out[j].write(sum);
                }
            }
        }
    };
}

kernel!(
    float32,
    f32,
    8,
    _mm256_setzero_ps,
    _mm256_set1_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_fmadd_ps
);
kernel!(
    float64,
    f64,
    4,
    _mm256_setzero_pd,
    _mm256_set1_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_fmadd_pd
);
