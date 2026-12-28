//! Direct product validation and numerical accuracy.

use std::fmt::Debug;
use std::mem::MaybeUninit;

use tensor_engine_core::{
    BufferView, DType, Element, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_cpu::{PackedMatrix, matmul, matmul_packed};

trait TestFloat: Element + PartialEq + Debug {
    /// Precision in bits; the unit roundoff is `2^-PRECISION`.
    const PRECISION: u32;
    fn from_int(value: i64) -> Self;
    fn to_int(self) -> i128;
    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
}

macro_rules! test_float {
    ($t:ty) => {
        impl TestFloat for $t {
            const PRECISION: u32 = <$t>::MANTISSA_DIGITS;
            fn from_int(value: i64) -> Self {
                value as $t
            }
            fn to_int(self) -> i128 {
                assert_eq!(self.fract(), 0.0);
                self as i128
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn from_f64(value: f64) -> Self {
                value as $t
            }
        }
    };
}
test_float!(f32);
test_float!(f64);

fn batch<'a, T: Element>(
    shape: &[usize],
    data: &'a [T],
    rows: usize,
    is_constant: bool,
) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(T::DTYPE, shape),
        data: BufferView::from_slice(data),
        rows,
        is_constant,
    }
}

/// Runs `matmul` into uninitialized memory of exactly `len` elements.
fn run<T: Element>(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    shape: &[usize],
    len: usize,
) -> Result<Vec<T>, TensorError> {
    let mut out: Box<[MaybeUninit<T>]> = Box::new_uninit_slice(len);
    matmul(
        lhs,
        rhs,
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(T::DTYPE, shape),
            data: MutableBufferView::from_uninit_slice(&mut out),
            rows: lhs.rows,
        },
    )?;
    // SAFETY: `matmul` initializes the whole output on success. Miri checks
    // this claim when the values are read.
    Ok(unsafe { out.assume_init() }.into_vec())
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Integers that use the full precision of `T`, so sums must round.
    fn ints<T: TestFloat>(&mut self, len: usize) -> Vec<i64> {
        let shift = 64 - T::PRECISION;
        (0..len)
            .map(|_| {
                let magnitude = (self.next() >> shift) as i64;
                if self.next() & 1 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect()
    }
}

/// Compares against exact integer arithmetic using the bound in
/// the CPU execution guide.
fn check_against_exact<T: TestFloat>(rng: &mut Rng, lhs_rank: usize, dims: [usize; 4]) {
    let [rows, k, n, m] = dims;
    let k = if lhs_rank == 1 { 1 } else { k };
    let (lhs_shape, out_shape) = match lhs_rank {
        1 => (vec![n], vec![m]),
        _ => (vec![k, n], vec![k, m]),
    };
    for (lhs_constant, rhs_constant) in [(false, true), (false, false), (true, false), (true, true)]
    {
        let a = rng.ints::<T>(k * n * if lhs_constant { 1 } else { rows });
        let b = rng.ints::<T>(n * m * if rhs_constant { 1 } else { rows });
        let a_float: Vec<T> = a.iter().map(|&x| T::from_int(x)).collect();
        let b_float: Vec<T> = b.iter().map(|&x| T::from_int(x)).collect();

        let out: Vec<T> = run(
            &batch(&lhs_shape, &a_float, rows, lhs_constant),
            &batch(&[n, m], &b_float, rows, rhs_constant),
            &out_shape,
            rows * k * m,
        )
        .unwrap();

        for row in 0..rows {
            let a_start = if lhs_constant { 0 } else { row * k * n };
            let b_start = if rhs_constant { 0 } else { row * n * m };
            for i in 0..k {
                for j in 0..m {
                    let terms = (0..n)
                        .map(|p| a[a_start + i * n + p] as i128 * b[b_start + p * m + j] as i128);
                    let exact: i128 = terms.clone().sum();
                    let magnitude: i128 = terms.map(i128::abs).sum();
                    let computed = out[(row * k + i) * m + j].to_int();
                    // |computed - exact| <= n*u / (1 - n*u) * magnitude
                    let n = n as i128;
                    let inverse_u = 1i128 << T::PRECISION;
                    assert!(
                        (computed - exact).abs() * (inverse_u - n) <= n * magnitude,
                        "row {row}, element [{i}, {j}] of {dims:?}: {computed} vs {exact}"
                    );
                }
            }
        }
    }
}

fn exact_cases<T: TestFloat>() {
    let mut rng = Rng(42);
    let sizes: &[[usize; 4]] = if cfg!(miri) {
        &[[1, 1, 1, 1], [3, 2, 5, 4]]
    } else {
        &[
            [1, 1, 1, 1],
            [1, 3, 4, 5],
            [2, 1, 7, 1],
            [3, 2, 5, 4],
            [17, 3, 33, 19],
            [64, 2, 100, 31],
        ]
    };
    for &dims in sizes {
        check_against_exact::<T>(&mut rng, 1, dims);
        check_against_exact::<T>(&mut rng, 2, dims);
    }
}

#[test]
fn matches_exact_arithmetic_within_bound() {
    exact_cases::<f32>();
    exact_cases::<f64>();
}

#[test]
fn known_values() {
    let features = [1.0f32, 2.0, 3.0, 4.0];
    let weights = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let out: Vec<f32> = run(
        &batch(&[2], &features, 2, false),
        &batch(&[2, 3], &weights, 2, true),
        &[3],
        6,
    )
    .unwrap();
    assert_eq!(out, [9.0, 12.0, 15.0, 19.0, 26.0, 33.0]);
}

fn special_values<T: TestFloat>() {
    let float = T::from_f64;
    let multiply = |a: [f64; 2], b: [f64; 2]| {
        let out: Vec<T> = run(
            &batch(&[2], &a.map(float), 1, false),
            &batch(&[2, 1], &b.map(float), 1, true),
            &[1],
            1,
        )
        .unwrap();
        out[0].to_f64()
    };
    let inf = f64::INFINITY;
    assert!(multiply([f64::NAN, 1.0], [1.0, 1.0]).is_nan());
    assert!(multiply([0.0, 1.0], [f64::NAN, 1.0]).is_nan());
    assert!(multiply([0.0, 1.0], [inf, 1.0]).is_nan());
    assert!(multiply([inf, 1.0], [1.0, -inf]).is_nan());
    assert_eq!(multiply([inf, 1.0], [2.0, 1.0]), inf);
    let max = if T::DTYPE == DType::Float32 {
        f32::MAX as f64
    } else {
        f64::MAX
    };
    assert_eq!(multiply([max, 0.0], [2.0, 0.0]), inf);
}

#[test]
fn nan_infinity_and_overflow_propagate() {
    special_values::<f32>();
    special_values::<f64>();
}

fn empty_cases<T: TestFloat>() {
    let none: &[T] = &[];
    let one = [T::from_int(1); 6];

    // n == 0: every element is +0.0.
    for constant in [false, true] {
        let out: Vec<T> = run(
            &batch(&[2, 0], none, 3, false),
            &batch(&[0, 4], none, 3, constant),
            &[2, 4],
            24,
        )
        .unwrap();
        assert!(out.iter().all(|x| x.to_f64().to_bits() == 0));
    }
    // k == 0, m == 0, and no rows: empty results.
    let k0 = run::<T>(
        &batch(&[0, 2], none, 3, false),
        &batch(&[2, 3], &one, 3, true),
        &[0, 3],
        0,
    );
    let m0 = run::<T>(
        &batch(&[2], &one, 3, false),
        &batch(&[2, 0], none, 3, true),
        &[0],
        0,
    );
    let no_rows = run::<T>(
        &batch(&[2], none, 0, false),
        &batch(&[2, 3], &one, 0, true),
        &[3],
        0,
    );
    for result in [k0, m0, no_rows] {
        assert_eq!(result.unwrap(), []);
    }
}

#[test]
fn zero_dimensions_and_zero_rows() {
    empty_cases::<f32>();
    empty_cases::<f64>();
}

/// Runs an invalid call and checks both the code and that the output was not
/// touched.
fn expect_error(
    code: ErrorCode,
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    out_descriptor: TensorDescriptor,
    out_rows: usize,
    out_len: usize,
) {
    let mut out = vec![7.0f64; out_len];
    let error = matmul(
        lhs,
        rhs,
        &mut TensorBatchOutput {
            descriptor: out_descriptor,
            data: MutableBufferView::from_slice(&mut out),
            rows: out_rows,
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), code, "{error}");
    assert!(out.iter().all(|&x| x == 7.0));
}

#[test]
fn errors_are_reported_before_writing() {
    let data = [1.0f64; 12];
    let single = [1.0f32; 12];
    let f64_out = |shape: &[usize]| TensorDescriptor::new(DType::Float64, shape);
    // A valid call: 2 rows of [2] × constant [2, 3].
    let lhs = batch(&[2], &data[..4], 2, false);
    let rhs = batch(&[2, 3], &data[..6], 2, true);

    let rhs_f32 = batch(&[2, 3], &single[..6], 2, true);
    expect_error(
        ErrorCode::DTypeMismatch,
        &lhs,
        &rhs_f32,
        f64_out(&[3]),
        2,
        6,
    );

    for (lhs_shape, rhs_shape) in [
        (&[][..], &[2, 3][..]),
        (&[2], &[2]),
        (&[2, 2], &[2]),
        (&[1, 2, 2], &[2, 3]),
        (&[2], &[1, 2, 3]),
    ] {
        let lhs = batch(lhs_shape, &data, 2, false);
        let rhs = batch(rhs_shape, &data, 2, true);
        expect_error(ErrorCode::UnsupportedRank, &lhs, &rhs, f64_out(&[3]), 2, 6);
    }

    let wrong_n = batch(&[3, 2], &data[..6], 2, true);
    expect_error(
        ErrorCode::ShapeMismatch,
        &lhs,
        &wrong_n,
        f64_out(&[2]),
        2,
        4,
    );

    expect_error(
        ErrorCode::OutputMismatch,
        &lhs,
        &rhs,
        f64_out(&[1, 3]),
        2,
        6,
    );
    let f32_out = TensorDescriptor::new(DType::Float32, [3]);
    expect_error(ErrorCode::OutputMismatch, &lhs, &rhs, f32_out, 2, 6);

    expect_error(ErrorCode::RowCountMismatch, &lhs, &rhs, f64_out(&[3]), 3, 9);
    let rhs_rows = batch(&[2, 3], &data[..6], 1, true);
    expect_error(
        ErrorCode::RowCountMismatch,
        &lhs,
        &rhs_rows,
        f64_out(&[3]),
        2,
        6,
    );

    let huge = usize::MAX;
    let huge_lhs = batch(&[huge, 2], &data, 2, false);
    expect_error(
        ErrorCode::SizeOverflow,
        &huge_lhs,
        &rhs,
        f64_out(&[huge, 3]),
        2,
        6,
    );

    let short = batch(&[2], &data[..3], 2, false);
    expect_error(ErrorCode::InvalidBuffer, &short, &rhs, f64_out(&[3]), 2, 6);
    let long = batch(&[2, 3], &data, 2, true);
    expect_error(ErrorCode::InvalidBuffer, &lhs, &long, f64_out(&[3]), 2, 6);
    expect_error(ErrorCode::InvalidBuffer, &lhs, &rhs, f64_out(&[3]), 2, 5);
}

#[test]
fn null_and_misaligned_buffers_are_rejected() {
    let data = [1.0f64; 6];
    let rhs = batch(&[2, 3], &data, 1, true);

    // SAFETY: a null pointer is allowed and reported as an error.
    let null = unsafe { BufferView::from_raw_parts(std::ptr::null(), 16) };
    let bytes = [0u64; 3];
    // SAFETY: bytes 1..17 are within `bytes`, initialized, and unmodified.
    let misaligned = unsafe { BufferView::from_raw_parts(bytes.as_ptr().cast::<u8>().add(1), 16) };
    for view in [null, misaligned] {
        let lhs = TensorBatch {
            data: view,
            ..batch(&[2], &data[..2], 1, false)
        };
        expect_error(
            ErrorCode::InvalidBuffer,
            &lhs,
            &rhs,
            TensorDescriptor::new(DType::Float64, [3]),
            1,
            3,
        );
    }

    let lhs = batch(&[2], &data[..2], 1, false);
    let mut memory = [0u64; 4];
    // SAFETY: a null pointer is allowed and reported as an error.
    let null = unsafe { MutableBufferView::from_raw_parts(std::ptr::null_mut(), 24) };
    // SAFETY: bytes 1..25 are within `memory` and used only by this view.
    let misaligned =
        unsafe { MutableBufferView::from_raw_parts(memory.as_mut_ptr().cast::<u8>().add(1), 24) };
    for view in [null, misaligned] {
        let mut output = TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float64, [3]),
            data: view,
            rows: 1,
        };
        let error = matmul(&lhs, &rhs, &mut output).unwrap_err();
        assert_eq!(error.code(), ErrorCode::InvalidBuffer);
    }
    assert_eq!(memory, [0; 4]);
}

#[test]
fn first_error_by_code_wins() {
    let single = [1.0f32; 1];
    let double = [1.0f64; 1];
    // Wrong dtype, rank, output, row count, and buffer length at once.
    let lhs = batch(&[], &single, 5, false);
    let rhs = batch(&[2, 3], &double, 4, false);
    let out = || TensorDescriptor::new(DType::Float64, [9]);
    expect_error(ErrorCode::DTypeMismatch, &lhs, &rhs, out(), 3, 1);
    let lhs = batch(&[], &double, 5, false);
    expect_error(ErrorCode::UnsupportedRank, &lhs, &rhs, out(), 3, 1);
    let lhs = batch(&[4], &double, 5, false);
    expect_error(ErrorCode::ShapeMismatch, &lhs, &rhs, out(), 3, 1);
    let lhs = batch(&[2], &double, 5, false);
    expect_error(ErrorCode::OutputMismatch, &lhs, &rhs, out(), 3, 1);
}

#[test]
fn concurrent_calls_share_inputs() {
    let features = [1.0f32, 2.0];
    let weights = [3.0f32, 4.0];
    let lhs = batch(&[2], &features, 1, false);
    let rhs = batch(&[2, 1], &weights, 1, true);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                assert_eq!(run::<f32>(&lhs, &rhs, &[1], 1).unwrap(), [11.0]);
            });
        }
    });
}

/// A kept copy gives the same bits, for left vectors and matrices, and for
/// fewer rows than the copy is used for.
#[test]
fn packed_matrix_gives_the_same_bits() {
    fn check<T: TestFloat + PartialEq + std::fmt::Debug>() {
        let (n, m) = (9, 35);
        let values = |len: usize| -> Vec<T> {
            (0..len)
                .map(|i| T::from_f64((i as f64 * 0.7).sin()))
                .collect()
        };
        let b = values(n * m);
        for (k, rows) in [(None, 5), (None, 40), (Some(3), 2), (Some(3), 7)] {
            let len = k.unwrap_or(1) * rows;
            let a = values(len * n);
            let shape = |last| k.into_iter().chain([last]).collect::<Vec<usize>>();
            let lhs = batch(&shape(n), &a, rows, false);
            let rhs = batch(&[n, m], &b, rows, true);
            let packed = PackedMatrix::new(&rhs);
            // Processors without vector instructions have no copy.
            let Some(packed) = packed else { return };
            let mut out = vec![T::from_f64(f64::NAN); len * m];
            let output = &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(T::DTYPE, shape(m)),
                data: MutableBufferView::from_slice(&mut out),
                rows,
            };
            matmul_packed(&lhs, &rhs, &packed, output).unwrap();
            assert_eq!(out, run::<T>(&lhs, &rhs, &shape(m), len * m).unwrap());
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn packed_matrix_must_match_the_operand() {
    let data = [1.0f32; 12];
    let Some(packed) = PackedMatrix::new(&batch(&[2, 3], &data[..6], 1, true)) else {
        return;
    };
    let lhs = batch(&[3], &data[..3], 1, false);
    let mut out = [0.0f32; 2];
    let output = &mut TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, [2]),
        data: MutableBufferView::from_slice(&mut out),
        rows: 1,
    };
    let other = batch(&[3, 2], &data[..6], 1, true);
    let error = matmul_packed(&lhs, &other, &packed, output).unwrap_err();
    assert_eq!(error.code(), ErrorCode::InputMismatch);

    assert!(PackedMatrix::new(&batch(&[6], &data[..6], 1, true)).is_none());
    assert!(PackedMatrix::new(&batch(&[2, 3], &data[..6], 1, false)).is_none());
    assert!(PackedMatrix::new(&batch(&[2, 3], &data, 1, true)).is_none());
    assert!(PackedMatrix::new(&batch(&[2, 0], &data[..0], 1, true)).is_none());
    assert!(PackedMatrix::new(&batch(&[2, 3], &[1i8; 6], 1, true)).is_none());
}
