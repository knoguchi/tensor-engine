//! Matrix multiplication with vector instructions: AVX-512, AVX2 with FMA, or
//! NEON.
//!
//! Many rows are multiplied in tiles of several rows and two vectors of
//! columns, which stay in registers for the whole sum. `b` is first copied
//! into panels as wide as a tile, so that a tile reads it in order. For a few
//! rows the copy does not pay off, and rows of `b` are added up instead. A copy
//! of all of `b` can be kept and used for several products.
//!
//! Every product is fused with its addition, in the same order, so that all
//! instructions give the same result to the last bit.

use std::any::Any;
use std::mem::MaybeUninit;

use tensor_engine_core::memory::{Space, hold};

/// Rows of the largest tile that is used for the last rows.
const MAX_REST_ROWS: usize = 6;
/// The number of rows from which on copying `b` pays off.
pub(crate) const MIN_PACKED_ROWS: usize = 12;
/// Rows of `b` that are added to the output at once.
const GROUP: usize = 8;
/// The copied part of `b` should fit into the L2 cache.
const MAX_PACKED_BYTES: usize = 1 << 20;

/// All panels of a matrix. The type of a panel depends on the kernel.
pub(crate) type Panels = dyn Any + Send + Sync;

/// Instructions for vectors of floating-point numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Simd {
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Simd {
    /// The fastest one last.
    const ALL: &[Simd] = &[
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2,
        #[cfg(target_arch = "x86_64")]
        Simd::Avx512,
        #[cfg(target_arch = "aarch64")]
        Simd::Neon,
    ];

    fn is_available(self) -> bool {
        match self {
            #[cfg(target_arch = "x86_64")]
            Simd::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            #[cfg(target_arch = "x86_64")]
            Simd::Avx512 => Simd::Avx2.is_available() && is_x86_feature_detected!("avx512f"),
            #[cfg(target_arch = "aarch64")]
            Simd::Neon => {
                #[cfg(test)]
                if crate::arm64::mask_neon() {
                    return false;
                }
                std::arch::is_aarch64_feature_detected!("neon")
            }
        }
    }

    /// All that this processor can run, the fastest one last.
    pub(crate) fn available() -> impl DoubleEndedIterator<Item = Simd> {
        (Simd::ALL.iter().copied()).filter(|simd| simd.is_available())
    }

    pub(crate) fn best() -> Option<Simd> {
        Simd::available().next_back()
    }
}

/// Adds the last columns in `add_rows`, which are fewer than a vector has.
macro_rules! scalar_rest {
    ($t:ty, $features:literal) => {
        /// # Safety
        ///
        /// Unless `replace` is set, `out` must be initialized.
        #[target_feature(enable = $features)]
        unsafe fn add_rest<const ROWS: usize>(
            a: &[$t],
            b: &[$t],
            m: usize,
            out: &mut [MaybeUninit<$t>],
            replace: bool,
        ) {
            for (j, out) in out.iter_mut().enumerate() {
                let start = if replace {
                    0.0
                } else {
                    // SAFETY: the caller initialized `out`.
                    unsafe { out.assume_init() }
                };
                let sum =
                    (a.iter().enumerate()).fold(start, |sum, (i, &x)| x.mul_add(b[i * m + j], sum));
                out.write(sum);
            }
        }
    };
}

macro_rules! kernel {
    (
        $name:ident, $t:ty, $features:literal, lanes: $lanes:literal,
        tile_rows: $tile_rows:literal, align: $align:literal, rest: { $($rest:tt)* },
        $zero:ident, $splat:ident, $load:ident, $store:ident, $mul_add:ident
    ) => {
        pub(crate) mod $name {
            use super::*;

            const LANES: usize = $lanes;
            const WIDTH: usize = 2 * LANES;
            const TILE_ROWS: usize = $tile_rows;
            /// Aligned, so that no vector crosses a cache line.
            #[derive(Clone, Copy)]
            #[repr(C, align($align))]
            struct Panel([$t; WIDTH]);

            $($rest)*

            /// Copies all of `b`, an `[n, m]` matrix, into panels. Returns `None`
            /// without memory for them.
            #[target_feature(enable = $features)]
            pub(crate) fn pack_all(b: &[$t], n: usize, m: usize) -> Option<(Box<Panels>, usize)> {
                assert!(b.len() == n * m);
                let mut packed: Vec<Panel> = Vec::new();
                packed.try_reserve_exact(n * m.div_ceil(WIDTH)).ok()?;
                pack(b, m, 0, m, &mut packed);
                let bytes=packed.capacity()*size_of::<Panel>();
                Some((Box::new(packed),bytes))
            }

            /// Dense `[_, n] × [n, m]`. Initializes all of `out`. `all` is the
            /// result of `pack_all` for `b`, if there is one.
            #[target_feature(enable = $features)]
            pub(crate) fn multiply(
                a: &[$t],
                b: &[$t],
                all: Option<&Panels>,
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

                let all = all.map(|all| {
                    let all = all.downcast_ref::<Vec<Panel>>();
                    let all = all.expect("panels of another kernel");
                    assert!(all.len() == n * m.div_ceil(WIDTH));
                    all
                });
                let mut part: Vec<Panel> = Vec::new();
                let max_panels = (MAX_PACKED_BYTES / (n * size_of::<Panel>())).max(1);
                let panels = m.div_ceil(WIDTH).min(max_panels);
                // Without memory for the copy, the result is only slower.
                if rows < MIN_PACKED_ROWS
                    || all.is_none() && part.try_reserve_exact(n * panels).is_err()
                {
                    for (a, out) in a.chunks_exact(n).zip(out.chunks_exact_mut(m)) {
                        multiply_row(a, b, out);
                    }
                    return;
                }

                let _held = hold(Space::Host, part.capacity() * size_of::<Panel>());
                for first in (0..m).step_by(panels * WIDTH) {
                    let end = m.min(first + panels * WIDTH);
                    let packed = match all {
                        Some(all) => {
                            &all[first / WIDTH * n..][..(end - first).div_ceil(WIDTH) * n]
                        }
                        None => {
                            pack(b, m, first, end, &mut part);
                            &part
                        }
                    };
                    let mut row = 0;
                    while row < rows {
                        let tile_rows = match rows - row {
                            TILE_ROWS.. => TILE_ROWS,
                            rest => rest.min(MAX_REST_ROWS),
                        };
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
                                6 => multiply_tile::<6>(a, panel, out, m, column),
                                _ => multiply_tile::<TILE_ROWS>(a, panel, out, m, column),
                            }
                        }
                        row += tile_rows;
                    }
                }
            }

            /// Copies the columns `first..end` of `b`, filled up with zeros.
            #[target_feature(enable = $features)]
            fn pack(b: &[$t], m: usize, first: usize, end: usize, packed: &mut Vec<Panel>) {
                packed.clear();
                for column in (first..end).step_by(WIDTH) {
                    let width = WIDTH.min(end - column);
                    packed.extend(b.chunks_exact(m).map(|row| {
                        let mut panel = Panel([0.0; WIDTH]);
                        panel.0[..width].copy_from_slice(&row[column..column + width]);
                        panel
                    }));
                }
            }

            /// Computes `ROWS` rows of `out`, from `column` on as many columns
            /// as a panel has or as are left.
            #[target_feature(enable = $features)]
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
                    let b = unsafe { [$load(b.0.as_ptr()), $load(b.0.as_ptr().add(LANES))] };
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
            #[target_feature(enable = $features)]
            fn multiply_row(a: &[$t], b: &[$t], out: &mut [MaybeUninit<$t>]) {
                let m = out.len();
                let groups = a.chunks_exact(GROUP);
                let rest = groups.remainder();
                let mut is_first = true;
                for (a, b) in groups.zip(b.chunks_exact(GROUP * m)) {
                    // SAFETY: only the first call may find `out` uninitialized.
                    unsafe { add_rows::<GROUP>(a, b, m, out, is_first) };
                    is_first = false;
                }
                let done = a.len() - rest.len();
                for (a, b) in rest.chunks_exact(1).zip(b[done * m..].chunks_exact(m)) {
                    // SAFETY: as above.
                    unsafe { add_rows::<1>(a, b, m, out, is_first) };
                    is_first = false;
                }
            }

            /// Adds the rows of `b`, multiplied by the elements of `a`, to `out`,
            /// or replaces `out` by their sum. The rows start `m` elements
            /// apart.
            ///
            /// # Safety
            ///
            /// Unless `replace` is set, `out` must be initialized.
            #[target_feature(enable = $features)]
            pub(crate) unsafe fn add_rows<const ROWS: usize>(
                a: &[$t],
                b: &[$t],
                m: usize,
                out: &mut [MaybeUninit<$t>],
                replace: bool,
            ) {
                let len = out.len();
                assert!(a.len() == ROWS && len <= m && b.len() >= (ROWS - 1) * m + len);
                let mut factors = [$zero(); ROWS];
                for (factor, &x) in factors.iter_mut().zip(a) {
                    *factor = $splat(x);
                }
                let vectors_end = len - len % LANES;
                for j in (0..vectors_end).step_by(LANES) {
                    let to = out[j..].as_mut_ptr().cast::<$t>();
                    // SAFETY: `j + LANES <= len`, which is the length of `out`,
                    // and each row of `b` has as many elements. The caller
                    // initialized `out` if it is read.
                    unsafe {
                        let mut sum = if replace { $zero() } else { $load(to) };
                        for (i, &factor) in factors.iter().enumerate() {
                            sum = $mul_add(factor, $load(b.as_ptr().add(i * m + j)), sum);
                        }
                        $store(to, sum);
                    }
                }
                if vectors_end < len {
                    // SAFETY: the caller initialized `out` if it is read.
                    unsafe {
                        add_rest::<ROWS>(
                            a,
                            &b[vectors_end..],
                            m,
                            &mut out[vectors_end..],
                            replace,
                        )
                    };
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use std::arch::x86_64::*;

    use super::*;

    kernel!(
        float32, f32, "avx2,fma", lanes: 8,
        tile_rows: 6, align: 64, rest: { scalar_rest!(f32, "avx2,fma"); },
        _mm256_setzero_ps, _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_fmadd_ps
    );
    kernel!(
        float64, f64, "avx2,fma", lanes: 4,
        tile_rows: 6, align: 64, rest: { scalar_rest!(f64, "avx2,fma"); },
        _mm256_setzero_pd, _mm256_set1_pd, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_fmadd_pd
    );
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512 {
    use std::arch::x86_64::*;

    use super::*;

    kernel!(
        float32, f32, "avx2,fma,avx512f", lanes: 16,
        tile_rows: 12, align: 64, rest: { use super::super::avx2::float32::add_rows as add_rest; },
        _mm512_setzero_ps, _mm512_set1_ps, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_fmadd_ps
    );
    kernel!(
        float64, f64, "avx2,fma,avx512f", lanes: 8,
        tile_rows: 12, align: 64, rest: { use super::super::avx2::float64::add_rows as add_rest; },
        _mm512_setzero_pd, _mm512_set1_pd, _mm512_loadu_pd, _mm512_storeu_pd, _mm512_fmadd_pd
    );
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use std::arch::aarch64::*;

    use super::*;

    macro_rules! instructions {
        ($zero:ident, $mul_add:ident, $t:ty, $splat:ident, $fused:ident) => {
            #[target_feature(enable = "neon")]
            #[inline]
            fn $zero() -> $t {
                $splat(0.0)
            }

            #[target_feature(enable = "neon")]
            #[inline]
            fn $mul_add(x: $t, y: $t, sum: $t) -> $t {
                #[cfg(test)]
                crate::arm64::neon();
                $fused(sum, x, y)
            }
        };
    }
    instructions!(zero_f32, mul_add_f32, float32x4_t, vdupq_n_f32, vfmaq_f32);
    instructions!(zero_f64, mul_add_f64, float64x2_t, vdupq_n_f64, vfmaq_f64);

    kernel!(
        float32, f32, "neon", lanes: 4,
        tile_rows: 12, align: 32, rest: { scalar_rest!(f32, "neon"); },
        zero_f32, vdupq_n_f32, vld1q_f32, vst1q_f32, mul_add_f32
    );
    kernel!(
        float64, f64, "neon", lanes: 2,
        tile_rows: 12, align: 32, rest: { scalar_rest!(f64, "neon"); },
        zero_f64, vdupq_n_f64, vld1q_f64, vst1q_f64, mul_add_f64
    );
}
