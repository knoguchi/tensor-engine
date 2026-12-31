//! Products of `Float32` rows and `Int8` matrices, which are row-major.

use std::mem::MaybeUninit;

use tensor_engine_core::TensorError;

use crate::bytes::{
    ACROSS, Block, Cpu, Full, LEN, PART_BYTES, Panel, TILE, WIDTH, reserve, zeroed,
};
use crate::kernel;

/// From this number of rows on, rearranging the matrix pays off.
const MIN_PACKED_ROWS: usize = if cfg!(miri) { 6 } else { 28 };

/// Dense `[_, n] × [n, m]`. Initializes all of `out`. `m` must not be 0.
pub(crate) fn multiply(
    a: &[f32],
    b: &[i8],
    out: &mut [MaybeUninit<f32>],
    n: usize,
    m: usize,
) -> Result<(), TensorError> {
    multiply_with(Cpu::best(), a, b, out, n, m)
}

/// How many columns are converted at once. They stay in the L2 cache.
const CONVERTED: usize = if cfg!(miri) { 16 } else { 256 };

/// Dense `[_, n] × [n, m]` with the elements of `b` as `Float32`. Nothing is
/// rounded to 8 bits. Initializes all of `out`. `m` must not be 0.
pub(crate) fn multiply_converted(
    a: &[f32],
    b: &[i8],
    out: &mut [MaybeUninit<f32>],
    n: usize,
    m: usize,
) -> Result<(), TensorError> {
    let rows = out.len() / m;
    assert!(out.len() == rows * m && a.len() == rows * n && b.len() == n * m);
    let width = CONVERTED.min(m);
    let mut part = reserve::<f32>(n * width)?;
    let mut product = reserve::<f32>(rows * width)?;
    for first in (0..m).step_by(width) {
        let columns = width.min(m - first);
        part.clear();
        for row in b.chunks_exact(m) {
            part.extend(row[first..][..columns].iter().map(|&x| f32::from(x)));
        }
        product.clear();
        let result = &mut product.spare_capacity_mut()[..rows * columns];
        kernel(a, &part, result, n, columns);
        for (out, result) in out.chunks_exact_mut(m).zip(result.chunks_exact(columns)) {
            out[first..][..columns].copy_from_slice(result);
        }
    }
    Ok(())
}

fn multiply_with(
    cpu: Cpu,
    a: &[f32],
    b: &[i8],
    out: &mut [MaybeUninit<f32>],
    n: usize,
    m: usize,
) -> Result<(), TensorError> {
    let rows = out.len() / m;
    assert!(out.len() == rows * m && a.len() == rows * n && b.len() == n * m);
    let out = zeroed(out);
    if n == 0 {
        return Ok(());
    }
    let blocks = n.div_ceil(LEN);
    let tiles = (PART_BYTES / (TILE * blocks * size_of::<Block>())).max(1);
    let part = tiles * TILE;
    for (a, out) in a.chunks(part * n).zip(out.chunks_mut(part * m)) {
        let a = cpu.round(a, n)?;
        if a.len() / blocks < MIN_PACKED_ROWS {
            few_rows(cpu, &a, b, out, blocks, m);
        } else {
            many_rows(cpu, &a, b, out, blocks, m)?;
        }
    }
    Ok(())
}

fn few_rows(cpu: Cpu, a: &[Block], b: &[i8], out: &mut [f32], blocks: usize, m: usize) {
    for start in (0..m).step_by(ACROSS) {
        let end = m.min(start + ACROSS);
        for (a, out) in a.chunks_exact(blocks).zip(out.chunks_exact_mut(m)) {
            for (a, b) in a.iter().zip(b.chunks(LEN * m)) {
                cpu.add_rows(a, &b[start..], m, &mut out[start..end]);
            }
        }
    }
}

fn many_rows(
    cpu: Cpu,
    a: &[Block],
    b: &[i8],
    out: &mut [f32],
    blocks: usize,
    m: usize,
) -> Result<(), TensorError> {
    let mut panel = reserve(blocks)?;
    for first in (0..m).step_by(WIDTH) {
        let columns = WIDTH.min(m - first);
        panel.clear();
        panel.extend(b.chunks(LEN * m).map(|b| Panel::from_columns(b, m, first)));
        for (a, out) in a.chunks(TILE * blocks).zip(out.chunks_mut(TILE * m)) {
            let sums = cpu.multiply_panel(Full::Panel, &panel, a);
            for (out, sums) in out.chunks_exact_mut(m).zip(&sums) {
                out[first..][..columns].copy_from_slice(&sums[..columns]);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(cpu: Cpu, a: &[f32], b: &[i8], n: usize, m: usize, rows: usize) -> Vec<f32> {
        let mut out = Box::new_uninit_slice(rows * m);
        multiply_with(cpu, a, b, &mut out, n, m).unwrap();
        // SAFETY: `multiply_with` initializes all of `out`. Miri checks this
        // claim.
        unsafe { out.assume_init() }.into_vec()
    }

    /// Integers of which every block has a -127 or 127, so that they are not
    /// rounded. The largest sums of two products are included.
    fn integers(rows: usize, n: usize) -> Vec<f32> {
        let element = |i: usize| match i % n % LEN {
            0..4 => -127.0,
            _ if i / n % 2 == 1 => (i * 31 % 255) as f32 - 127.0,
            _ => 127.0,
        };
        (0..rows * n).map(element).collect()
    }

    #[test]
    fn integers_are_multiplied_exactly() {
        let sizes = if cfg!(miri) {
            &[[1, 1], [35, 18]][..]
        } else {
            &[[1, 1], [4, 16], [32, 32], [35, 18], [64, 33], [100, 70]]
        };
        for &[n, m] in sizes {
            let b: Vec<i8> = (0..n * m)
                .map(|i| {
                    if i / m % LEN < 8 {
                        -128
                    } else {
                        (i * 37 % 256) as u8 as i8
                    }
                })
                .collect();
            for rows in [1, 2, 6, 7, 29, 36] {
                if cfg!(miri) && rows > 7 {
                    continue;
                }
                let a = integers(rows, n);
                let expected: Vec<f32> = (0..rows * m)
                    .map(|i| {
                        (0..n)
                            .map(|p| a[i / m * n + p] * f32::from(b[p * m + i % m]))
                            .sum()
                    })
                    .collect();
                for cpu in Cpu::available() {
                    let result = run(cpu, &a, &b, n, m, rows);
                    assert_eq!(result, expected, "{cpu:?} {rows} {n} {m}");
                }
            }
        }
        assert_eq!(run(Cpu::best(), &[], &[], 0, 3, 2), [0.0; 6]);
    }

    /// The same product as the one with the converted matrix, to the last bit.
    #[test]
    fn converted_matrices_are_multiplied_like_float32() {
        let sizes = if cfg!(miri) {
            &[[1, 1], [3, 18]][..]
        } else {
            &[[1, 1], [33, 17], [64, 256], [70, 257], [40, 700]]
        };
        for &[n, m] in sizes {
            let b: Vec<i8> = (0..n * m).map(|i| (i * 37 % 256) as u8 as i8).collect();
            let converted: Vec<f32> = b.iter().map(|&x| f32::from(x)).collect();
            for rows in [1, 2, 13] {
                let a: Vec<f32> = (0..rows * n).map(|i| (i as f32 * 0.7).sin()).collect();
                let mut results = [(); 2].map(|()| Box::new_uninit_slice(rows * m));
                multiply_converted(&a, &b, &mut results[0], n, m).unwrap();
                kernel(&a, &converted, &mut results[1], n, m);
                // SAFETY: both initialize all of the output. Miri checks this.
                let [result, expected] = results.map(|out| unsafe { out.assume_init() });
                assert_eq!(result, expected, "{rows} {n} {m}");
            }
        }
        let mut out = Box::new_uninit_slice(6);
        multiply_converted(&[], &[], &mut out, 0, 3).unwrap();
        // SAFETY: as above.
        assert_eq!(*unsafe { out.assume_init() }, [0.0; 6]);
    }

    #[test]
    fn wide_matrices_are_multiplied_in_parts() {
        let (n, m) = if cfg!(miri) {
            (3, 40)
        } else {
            (40, ACROSS + 45)
        };
        let rows = MIN_PACKED_ROWS;
        let a = integers(rows, n);
        let b: Vec<i8> = (0..n * m).map(|i| (i * 37 % 251) as u8 as i8).collect();
        for cpu in Cpu::available() {
            let all = run(cpu, &a, &b, n, m, rows);
            assert!(run(cpu, &a[..n], &b, n, m, 1) == all[..m], "{cpu:?}");
        }
    }

    /// The number of rows decides how the product is computed, which must not
    /// change a result, even by rounding.
    #[test]
    fn results_do_not_depend_on_the_number_of_rows() {
        let (rows, n, m) = if cfg!(miri) {
            (7, 35, 18)
        } else {
            (200, 1100, 45)
        };
        let mut a: Vec<f32> = (0..rows * n).map(|i| (i as f32 * 0.7).sin()).collect();
        a[n + 3] = f32::NAN;
        let b: Vec<i8> = (0..n * m).map(|i| (i * 37 % 251) as u8 as i8).collect();
        // NaN is the same whatever its bits are.
        let bits = |x: Vec<f32>| -> Vec<_> {
            (x.into_iter().map(|x| (!x.is_nan()).then_some(x.to_bits()))).collect()
        };
        let mut results = vec![];
        for cpu in Cpu::available() {
            let single: Vec<f32> = (a.chunks_exact(n))
                .flat_map(|a| run(cpu, a, &b, n, m, 1))
                .collect();
            assert!(single[m..2 * m].iter().all(|x| x.is_nan()));
            let single = bits(single);
            assert!(bits(run(cpu, &a, &b, n, m, rows)) == single, "{cpu:?}");
            results.push(single);
        }
        // Nor does it matter which vector instructions there are.
        assert!(results[1..].windows(2).all(|pair| pair[0] == pair[1]));
    }
}
