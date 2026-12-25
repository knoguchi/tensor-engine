//! Products of `Float32` rows and `Q8_0` matrices, whose columns are
//! contiguous.

use std::mem::MaybeUninit;

use tensor_engine_core::{Q8Block, TensorError};

use crate::bytes::{
    Block, COLUMNS, Cpu, Full, LEN, PART_BYTES, Panel, TILE, WIDTH, reserve, zeroed,
};

/// From this number of rows on, rearranging them pays off.
const MIN_PACKED_ROWS: usize = if cfg!(miri) { 6 } else { 40 };

/// Dense `[_, n] × [n, m]`. Initializes all of `out`. `m` must not be 0.
pub(crate) fn multiply(
    a: &[f32],
    b: &[Q8Block],
    out: &mut [MaybeUninit<f32>],
    n: usize,
    m: usize,
) -> Result<(), TensorError> {
    multiply_with(Cpu::best(), a, b, out, n, m)
}

fn multiply_with(
    cpu: Cpu,
    a: &[f32],
    b: &[Q8Block],
    out: &mut [MaybeUninit<f32>],
    n: usize,
    m: usize,
) -> Result<(), TensorError> {
    let rows = out.len() / m;
    let blocks = n / LEN;
    assert!(n == blocks * LEN && b.len() == blocks * m);
    assert!(out.len() == rows * m && a.len() == rows * n);
    let out = zeroed(out);
    if n == 0 {
        return Ok(());
    }
    let panels = (PART_BYTES / (blocks * size_of::<Panel>())).max(1);
    let part = panels * WIDTH;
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

fn few_rows(cpu: Cpu, a: &[Block], b: &[Q8Block], out: &mut [f32], blocks: usize, m: usize) {
    for (tile, columns) in b.chunks(COLUMNS * blocks).enumerate() {
        for (a, out) in a.chunks_exact(blocks).zip(out.chunks_exact_mut(m)) {
            let sums = cpu.dot(a, columns);
            for (out, sum) in out[tile * COLUMNS..].iter_mut().zip(sums) {
                *out = sum;
            }
        }
    }
}

fn many_rows(
    cpu: Cpu,
    a: &[Block],
    b: &[Q8Block],
    out: &mut [f32],
    blocks: usize,
    m: usize,
) -> Result<(), TensorError> {
    let mut panels = reserve(a.len().div_ceil(WIDTH * blocks) * blocks)?;
    for a in a.chunks(WIDTH * blocks) {
        panels.extend((0..blocks).map(|i| {
            let mut panel = Panel::ZERO;
            for (w, a) in a.chunks_exact(blocks).enumerate() {
                panel.set(w, &a[i]);
            }
            panel
        }));
    }
    let mut columns = reserve(TILE * blocks)?;
    for (tile, b) in b.chunks(TILE * blocks).enumerate() {
        columns.clear();
        columns.extend(b.iter().map(Block::from_q8));
        for (panel, out) in panels.chunks_exact(blocks).zip(out.chunks_mut(WIDTH * m)) {
            let sums = cpu.multiply_panel(Full::Blocks, panel, &columns);
            for (w, out) in out.chunks_exact_mut(m).enumerate() {
                for (out, sums) in out[tile * TILE..].iter_mut().zip(&sums) {
                    *out = sums[w];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(cpu: Cpu, a: &[f32], b: &[Q8Block], n: usize, m: usize, rows: usize) -> Vec<f32> {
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

    /// Scales that are powers of two make sums exact.
    fn matrix(blocks: usize) -> Vec<Q8Block> {
        (0..blocks)
            .map(|i| Q8Block {
                scale: [0x3800u16, 0x3c00, 0xc000][i % 3].to_le_bytes(),
                values: std::array::from_fn(|k| match k {
                    0..8 => -128,
                    _ => ((i * 37 + k * 11) % 256) as u8 as i8,
                }),
            })
            .collect()
    }

    #[test]
    fn integers_are_multiplied_exactly() {
        for [blocks, m] in [[1, 1], [2, 3], [3, 5], [2, 13]] {
            let n = blocks * LEN;
            let b = matrix(blocks * m);
            for rows in [1, 2, 6, 17, 41, 48] {
                if cfg!(miri) && blocks * m * rows > 60 {
                    continue;
                }
                let a = integers(rows, n);
                let element = |p: usize, column: usize| {
                    let block = &b[column * blocks + p / LEN];
                    block.scale() * f32::from(block.values[p % LEN])
                };
                let expected: Vec<f32> = (0..rows * m)
                    .map(|i| (0..n).map(|p| a[i / m * n + p] * element(p, i % m)).sum())
                    .collect();
                for cpu in Cpu::available() {
                    let result = run(cpu, &a, &b, n, m, rows);
                    assert_eq!(result, expected, "{cpu:?} {rows} {n} {m}");
                }
            }
        }
        assert_eq!(run(Cpu::best(), &[], &[], 0, 3, 2), [0.0; 6]);
    }

    /// The number of rows decides how the product is computed, which must not
    /// change a result, even by rounding.
    #[test]
    fn results_do_not_depend_on_the_number_of_rows() {
        let (rows, blocks, m) = if cfg!(miri) { (7, 2, 5) } else { (500, 9, 7) };
        let n = blocks * LEN;
        let mut a: Vec<f32> = (0..rows * n).map(|i| (i as f32 * 0.7).sin()).collect();
        a[n + 3] = f32::INFINITY;
        let mut b = matrix(blocks * m);
        for (i, block) in b.iter_mut().enumerate() {
            block.scale = (0x2c00 + i as u16 * 13).to_le_bytes();
        }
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
