//! Products of `Float32` rows and `Q8_0` matrices.
//!
//! The columns of the matrix are contiguous, so every result is the dot
//! product of a row and a column that is read in order. Nothing is rounded
//! except the sums: the elements `scale * value` are used as they are.

use std::mem::MaybeUninit;

use tensor_engine_core::{Element, Q8Block};

/// Rows whose products with a column are computed together, so that the
/// column is converted once for all of them.
const TILE_ROWS: usize = 4;
/// Columns that are read at the same time. Memory delivers two streams faster
/// than one.
const TILE_COLUMNS: usize = 2;
/// Rows that go over the whole matrix at once. They should fit into the L2
/// cache.
const MAX_GROUP_BYTES: usize = 1 << 19;

/// Dense `[_, n] × [n, m]`. Initializes all of `out`. `m` must not be 0.
pub(crate) fn multiply(a: &[f32], b: &[Q8Block], out: &mut [MaybeUninit<f32>], n: usize, m: usize) {
    #[cfg(target_arch = "x86_64")]
    if avx2::is_available() {
        // SAFETY: the CPU has the instructions.
        let dot = |a: &[f32], columns: &[Q8Block], sums: &mut Sums| unsafe {
            let blocks = b.len() / m;
            let rows = a.len() / n;
            if columns.len() > blocks {
                match rows {
                    1 => avx2::dot::<1, 2>(a, columns, sums),
                    2 => avx2::dot::<2, 2>(a, columns, sums),
                    3 => avx2::dot::<3, 2>(a, columns, sums),
                    _ => avx2::dot::<TILE_ROWS, 2>(a, columns, sums),
                }
            } else {
                match rows {
                    1 => avx2::dot::<1, 1>(a, columns, sums),
                    2 => avx2::dot::<2, 1>(a, columns, sums),
                    3 => avx2::dot::<3, 1>(a, columns, sums),
                    _ => avx2::dot::<TILE_ROWS, 1>(a, columns, sums),
                }
            }
        };
        return multiply_with(dot, a, b, out, n, m);
    }
    multiply_with(portable_dot(n), a, b, out, n, m);
}

/// Dot products by column and row.
type Sums = [[f32; TILE_ROWS]; TILE_COLUMNS];

/// `dot` receives up to `TILE_ROWS` rows and `TILE_COLUMNS` columns.
fn multiply_with(
    dot: impl Fn(&[f32], &[Q8Block], &mut Sums),
    a: &[f32],
    b: &[Q8Block],
    out: &mut [MaybeUninit<f32>],
    n: usize,
    m: usize,
) {
    let rows = out.len() / m;
    let blocks = n / Q8Block::LEN;
    assert!(n == blocks * Q8Block::LEN && b.len() == blocks * m);
    assert!(out.len() == rows * m && a.len() == rows * n);
    if n == 0 {
        out.fill(MaybeUninit::new(0.0));
        return;
    }
    let tiles = (MAX_GROUP_BYTES / (n * size_of::<f32>() * TILE_ROWS)).max(1);
    let group = tiles * TILE_ROWS;
    for (a, out) in a.chunks(group * n).zip(out.chunks_mut(group * m)) {
        for (tile, columns) in b.chunks(TILE_COLUMNS * blocks).enumerate() {
            let first = tile * TILE_COLUMNS;
            for (a, out) in a.chunks(TILE_ROWS * n).zip(out.chunks_mut(TILE_ROWS * m)) {
                let mut sums = [[0.0; TILE_ROWS]; TILE_COLUMNS];
                dot(a, columns, &mut sums);
                for (row, out) in out.chunks_exact_mut(m).enumerate() {
                    for (out, sums) in out[first..].iter_mut().zip(&sums) {
                        out.write(sums[row]);
                    }
                }
            }
        }
    }
}

fn portable_dot(n: usize) -> impl Fn(&[f32], &[Q8Block], &mut Sums) {
    move |a, columns, sums| {
        for (column, sums) in columns.chunks_exact(n / Q8Block::LEN).zip(sums) {
            for (a, sum) in a.chunks_exact(n).zip(sums) {
                *sum = portable_dot_one(a, column);
            }
        }
    }
}

fn portable_dot_one(a: &[f32], column: &[Q8Block]) -> f32 {
    // Eight sums, which compile to vector instructions.
    let mut total = [0.0; 8];
    for (a, block) in a.as_chunks::<{ Q8Block::LEN }>().0.iter().zip(column) {
        let mut part = [0.0; 8];
        for (a, values) in (a.as_chunks::<8>().0.iter()).zip(block.values.as_chunks::<8>().0) {
            for ((part, &x), &y) in part.iter_mut().zip(a).zip(values) {
                *part += x * f32::from(y);
            }
        }
        let scale = block.scale();
        for (total, part) in total.iter_mut().zip(part) {
            *total += scale * part;
        }
    }
    total.iter().sum()
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use tensor_engine_core::{Element, Q8Block};

    use super::Sums;

    const LANES: usize = 8;
    /// How far ahead the matrix is fetched. A large one comes from memory, and
    /// the processor alone does not fetch it early enough.
    const PREFETCH_BYTES: usize = 4096;

    pub(super) fn is_available() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }

    /// The dot products of `ROWS` rows and `COLUMNS` columns. Every one is
    /// computed in the same way, whatever `ROWS` and `COLUMNS` are.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn dot<const ROWS: usize, const COLUMNS: usize>(
        a: &[f32],
        columns: &[Q8Block],
        sums: &mut Sums,
    ) {
        let blocks = columns.len() / COLUMNS;
        let n = blocks * Q8Block::LEN;
        assert!(a.len() == ROWS * n && columns.len() == COLUMNS * blocks);
        // Blocks alternate between two totals, so that an addition does not
        // wait for the one before.
        let mut totals = [[[_mm256_setzero_ps(); 2]; ROWS]; COLUMNS];
        for i in 0..blocks {
            for (column, totals) in totals.iter_mut().enumerate() {
                // SAFETY: `column < COLUMNS` and `i < blocks`.
                let block = unsafe { columns.get_unchecked(column * blocks + i) };
                let ahead = std::ptr::from_ref(block).cast::<i8>();
                // SAFETY: a prefetch accepts any address. Newer versions of
                // Rust declare it safe.
                #[allow(unused_unsafe)]
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(PREFETCH_BYTES));
                }
                let half = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(block.scale)));
                let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(half));
                let mut parts = [_mm256_setzero_ps(); ROWS];
                for vector in 0..Q8Block::LEN / LANES {
                    // SAFETY: `values` has `Q8Block::LEN` elements, and eight
                    // are read from `vector * LANES` on.
                    let values = unsafe {
                        _mm_loadl_epi64(block.values.as_ptr().add(vector * LANES).cast())
                    };
                    let values = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(values));
                    for (row, part) in parts.iter_mut().enumerate() {
                        let start = row * n + i * Q8Block::LEN + vector * LANES;
                        // SAFETY: `row < ROWS` and `i < blocks`, so eight
                        // elements from `start` on are within `ROWS * n`.
                        let x = unsafe { _mm256_loadu_ps(a.as_ptr().add(start)) };
                        *part = _mm256_fmadd_ps(x, values, *part);
                    }
                }
                for (total, part) in totals.iter_mut().zip(parts) {
                    total[i % 2] = _mm256_fmadd_ps(scale, part, total[i % 2]);
                }
            }
        }
        for (sums, totals) in sums.iter_mut().zip(totals) {
            for (sum, total) in sums.iter_mut().zip(totals) {
                let mut elements = [0.0; LANES];
                let total = _mm256_add_ps(total[0], total[1]);
                // SAFETY: `elements` has eight elements.
                unsafe { _mm256_storeu_ps(elements.as_mut_ptr(), total) };
                *sum = elements.iter().sum();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scales that are powers of two and small integers make sums exact.
    fn matrix(blocks: usize) -> Vec<Q8Block> {
        (0..blocks)
            .map(|i| Q8Block {
                scale: [0x3800u16, 0x3c00, 0xc000][i % 3].to_le_bytes(),
                values: std::array::from_fn(|k| ((i * 37 + k * 11) % 256) as u8 as i8),
            })
            .collect()
    }

    fn run(kernel: impl Fn(&mut [MaybeUninit<f32>]), len: usize) -> Vec<f32> {
        let mut out = Box::new_uninit_slice(len);
        kernel(&mut out);
        // SAFETY: kernels initialize all of `out`. Miri checks this claim.
        unsafe { out.assume_init() }.into_vec()
    }

    #[test]
    fn kernels_multiply_the_dequantized_elements() {
        for rows in [1, 2, 3, 4, 5, 9] {
            for [blocks, m] in [[1, 1], [2, 3], [3, 5]] {
                let n = blocks * Q8Block::LEN;
                let a: Vec<f32> = (0..rows * n).map(|i| (i % 7) as f32 - 3.0).collect();
                let b = matrix(blocks * m);
                let mut expected = vec![0.0; rows * m];
                for (i, sum) in expected.iter_mut().enumerate() {
                    for p in 0..n {
                        let block = &b[i % m * blocks + p / Q8Block::LEN];
                        let element = block.scale() * f32::from(block.values[p % Q8Block::LEN]);
                        *sum += a[i / m * n + p] * element;
                    }
                }
                let len = rows * m;
                assert_eq!(run(|out| multiply(&a, &b, out, n, m), len), expected);
                let portable = |out: &mut _| multiply_with(portable_dot(n), &a, &b, out, n, m);
                assert_eq!(run(portable, len), expected);
            }
        }
        assert_eq!(run(|out| multiply(&[], &[], out, 0, 3), 6), [0.0; 6]);
    }

    /// Rows are grouped, which must not change a result, even by rounding.
    #[test]
    fn results_do_not_depend_on_the_number_of_rows() {
        let (rows, blocks, m) = if cfg!(miri) { (5, 2, 2) } else { (600, 9, 7) };
        let n = blocks * Q8Block::LEN;
        let a: Vec<f32> = (0..rows * n).map(|i| (i as f32 * 0.7).sin()).collect();
        let mut b = matrix(blocks * m);
        for (i, block) in b.iter_mut().enumerate() {
            block.scale = (0x2c00 + i as u16 * 13).to_le_bytes();
        }
        let single: Vec<f32> = (a.chunks_exact(n))
            .flat_map(|a| run(|out| multiply(a, &b, out, n, m), m))
            .collect();
        assert_eq!(run(|out| multiply(&a, &b, out, n, m), rows * m), single);
    }
}
