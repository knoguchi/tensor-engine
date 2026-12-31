//! Test-only feature masking and execution probes for the single-threaded CPU backend.
//! Masks can remove capabilities, never enable unsupported instructions.
use std::cell::Cell;

use tensor_engine_core::{
    BufferView, Element, MutableBufferView, Q8Block, TensorBatch, TensorBatchOutput,
    TensorDescriptor,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Native,
    NoDotProd,
    Portable,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Hits {
    portable: bool,
    neon: bool,
    neon_dot: bool,
}

thread_local! {
    static MODE: Cell<Mode> = const { Cell::new(Mode::Native) };
    static HITS: Cell<Hits> = Cell::default();
}

pub(super) fn mask_neon() -> bool {
    MODE.get() == Mode::Portable
}
pub(super) fn mask_dotprod() -> bool {
    MODE.get() != Mode::Native
}

pub(super) fn portable() {
    HITS.set(Hits {
        portable: true,
        ..HITS.get()
    });
}
pub(super) fn neon() {
    HITS.set(Hits {
        neon: true,
        ..HITS.get()
    });
}
pub(super) fn neon_dot() {
    HITS.set(Hits {
        neon_dot: true,
        ..HITS.get()
    });
}

fn check<T: Element + Default + PartialEq + std::fmt::Debug, W: Element>(
    label: &str,
    a: &[T],
    b: &[W],
    k: usize,
    n: usize,
    expected: &[T],
    hits: Hits,
) {
    let rows = a.len() / k;
    let mut result = vec![T::default(); rows * n];
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(T::DTYPE, [k]),
        data: BufferView::from_slice(a),
        rows,
        is_constant: false,
    };
    let rhs = TensorBatch {
        descriptor: TensorDescriptor::encoded(W::DTYPE, W::ENCODING, [k, n]),
        data: BufferView::from_slice(b),
        rows,
        is_constant: true,
    };
    let mut output = TensorBatchOutput {
        descriptor: TensorDescriptor::new(T::DTYPE, [n]),
        data: MutableBufferView::from_slice(&mut result),
        rows,
    };
    HITS.set(Hits::default());
    crate::matmul(&lhs, &rhs, &mut output).unwrap();
    let observed = HITS.take();
    let mode = MODE.get();
    assert_eq!(observed, hits, "{mode:?} {label} rows={rows}");
    assert_eq!(result, expected, "{mode:?} {label} rows={rows}");
    println!(
        "{mode:?} {label} rows={rows} k={k} n={n} {observed:?} exact={}",
        result.len()
    );
}

// Every activation block reaches 127, so quantization is exact. Signed
// products fit in 24 bits, and all Q8 scales are powers of two.
#[test]
#[cfg_attr(miri, ignore)]
fn matmul_dispatch() {
    let dot = std::arch::is_aarch64_feature_detected!("dotprod");
    let simd = std::arch::is_aarch64_feature_detected!("neon");
    println!("arm64 neon={simd} dotprod={dot}");
    for mode in [Mode::Native, Mode::NoDotProd, Mode::Portable] {
        MODE.set(mode);
        let neon = simd && mode != Mode::Portable;
        let neon_dot = simd && dot && mode == Mode::Native;
        let floats = Hits {
            neon,
            portable: !neon,
            ..Hits::default()
        };
        // 17 columns exercise both full dot products and portable tails.
        // 43 rows select the packed panel path for both byte formats.
        for rows in [1, 43] {
            let bytes = Hits {
                neon_dot,
                portable: !neon_dot || rows == 1,
                ..Hits::default()
            };
            let n = 17;
            for k in [64, 65] {
                let x = |r: usize, i: usize| {
                    if i.is_multiple_of(32) {
                        127
                    } else {
                        ((r * 31 + i * 13) % 255) as i32 - 127
                    }
                };
                let w = |i: usize, c: usize| ((i * 7 + c * 61) % 256) as i32 - 128;
                let a: Vec<_> = (0..rows * k).map(|i| x(i / k, i % k) as f32).collect();
                let b: Vec<_> = (0..k * n).map(|i| w(i / n, i % n) as i8).collect();
                let reference = |q8: bool| {
                    (0..rows * n)
                        .map(|j| {
                            let sum: i32 = (0..k)
                                .map(|i| {
                                    let scale = if q8 && i >= 32 { -1 } else { 2 };
                                    scale * x(j / n, i) * w(i, j % n)
                                })
                                .sum();
                            sum as f32 * 0.5
                        })
                        .collect::<Vec<_>>()
                };
                let expected = reference(false);
                check("Int8", &a, &b, k, n, &expected, bytes);
                if k == 64 {
                    let q: Vec<_> = (0..n * 2)
                        .map(|i| Q8Block {
                            scale: if i.is_multiple_of(2) {
                                0x3c00u16
                            } else {
                                0xb800u16
                            }
                            .to_le_bytes(),
                            values: std::array::from_fn(|j| w((i % 2) * 32 + j, i / 2) as i8),
                        })
                        .collect();
                    check("Q8_0", &a, &q, k, n, &reference(true), bytes);
                } else {
                    let bf: Vec<_> = b.iter().copied().map(f32::from).collect();
                    check("Float32", &a, &bf, k, n, &expected, floats);
                    let widen = |v: &[f32]| v.iter().copied().map(f64::from).collect::<Vec<_>>();
                    check(
                        "Float64",
                        &widen(&a),
                        &widen(&bf),
                        k,
                        n,
                        &widen(&expected),
                        floats,
                    );
                }
            }
        }
    }
    MODE.set(Mode::Native);
}
