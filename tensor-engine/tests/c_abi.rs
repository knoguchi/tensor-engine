//! Calls the C ABI from Rust, so that Miri can check it.

use std::ffi::{CStr, c_void};
use std::mem::MaybeUninit;
use std::ptr::{null, null_mut};

use tensor_engine::{
    TE_ABI_VERSION, te_abi_version, te_batch, te_batch_output, te_descriptor, te_error, te_matmul,
    te_matmul_resolve, te_matmul_result,
};

const FLOAT32: u32 = 1;
const FLOAT64: u32 = 2;
/// Encodings.
const PLAIN: u32 = 0;
const Q8_0: u32 = 1;

fn descriptor(dtype: u32, shape: &[u64]) -> te_descriptor {
    encoded(dtype, PLAIN, shape)
}

fn encoded(dtype: u32, encoding: u32, shape: &[u64]) -> te_descriptor {
    te_descriptor {
        dtype,
        encoding,
        rank: shape.len() as u32,
        shape: if shape.is_empty() {
            null()
        } else {
            shape.as_ptr()
        },
    }
}

fn batch<T>(dtype: u32, shape: &[u64], data: &[T], rows: u64, is_constant: u8) -> te_batch {
    te_batch {
        descriptor: descriptor(dtype, shape),
        data: data.as_ptr().cast(),
        byte_len: size_of_val(data) as u64,
        rows,
        is_constant,
        cache_key: std::ptr::null(),
    }
}

fn output<T>(dtype: u32, shape: &[u64], data: &mut [T], rows: u64) -> te_batch_output {
    te_batch_output {
        descriptor: descriptor(dtype, shape),
        data: data.as_mut_ptr().cast::<c_void>(),
        byte_len: size_of_val(data) as u64,
        rows,
    }
}

fn call(lhs: *const te_batch, rhs: *const te_batch, out: *const te_batch_output) -> (i32, String) {
    let mut error = MaybeUninit::<te_error>::uninit();
    // SAFETY: the tests pass pointers that are null or valid.
    let code = unsafe { te_matmul(lhs, rhs, out, error.as_mut_ptr()) };
    // SAFETY: the message is always set when `error` is not null.
    let error = unsafe { error.assume_init() };
    // SAFETY: the message is always terminated.
    let message = unsafe { CStr::from_ptr(error.message.as_ptr()) };
    (code, message.to_str().unwrap().to_owned())
}

fn resolve(
    lhs: *const te_descriptor,
    rhs: *const te_descriptor,
    rows: u64,
) -> Result<te_matmul_result, i32> {
    let unwritten = te_matmul_result {
        dtype: 77,
        rank: 77,
        shape: [77; 2],
        byte_len: 77,
    };
    let mut result = unwritten;
    let mut error = MaybeUninit::<te_error>::uninit();
    // SAFETY: the tests pass pointers that are null or valid.
    let code = unsafe { te_matmul_resolve(lhs, rhs, rows, &mut result, error.as_mut_ptr()) };
    // SAFETY: the message is always set when `error` is not null.
    let error = unsafe { error.assume_init() };
    assert_eq!(code == 0, error.message[0] == 0);
    if code == 0 {
        Ok(result)
    } else {
        assert_eq!(result, unwritten);
        Err(code)
    }
}

#[test]
fn resolve_gives_the_output_type_and_size() {
    for (dtype, size) in [(FLOAT32, 4), (FLOAT64, 8)] {
        let vector = descriptor(dtype, &[2]);
        let stack = descriptor(dtype, &[5, 2]);
        let matrix = descriptor(dtype, &[2, 3]);
        let expected = |rank, shape, byte_len| {
            Ok(te_matmul_result {
                dtype,
                rank,
                shape,
                byte_len,
            })
        };
        assert_eq!(resolve(&vector, &matrix, 7), expected(1, [3, 0], 21 * size));
        assert_eq!(resolve(&stack, &matrix, 7), expected(2, [5, 3], 105 * size));
        assert_eq!(resolve(&vector, &matrix, 0), expected(1, [3, 0], 0));
    }
}

#[test]
fn resolve_errors_have_the_specified_codes() {
    let vector = descriptor(FLOAT32, &[2]);
    let matrix = descriptor(FLOAT32, &[2, 3]);
    let mut null_shape = vector;
    null_shape.shape = null();
    for (code, lhs) in [
        (1, descriptor(99, &[2])),
        (2, descriptor(FLOAT64, &[2])),
        (3, descriptor(FLOAT32, &[])),
        (4, descriptor(FLOAT32, &[4])),
        (8, null_shape),
    ] {
        assert_eq!(resolve(&lhs, &matrix, 1), Err(code));
    }
    assert_eq!(resolve(&vector, &matrix, u64::MAX), Err(7));
    assert_eq!(resolve(null(), &matrix, 1), Err(8));
    assert_eq!(resolve(&vector, null(), 1), Err(8));
    // SAFETY: the inputs are valid, and `result` and `error` may be null.
    let code = unsafe { te_matmul_resolve(&vector, &matrix, 1, null_mut(), null_mut()) };
    assert_eq!(code, 8);
}

#[test]
fn version_matches() {
    assert_eq!(te_abi_version(), TE_ABI_VERSION);
}

/// The blocks are bytes, which need not be aligned.
#[test]
fn multiplies_by_blocks_of_8_bit_numbers() {
    // An unused byte, the scale 0.5, and the numbers -16 to 15.
    let mut bytes = vec![0u8, 0x00, 0x38];
    bytes.extend((-16i8..16).map(|x| x as u8));
    let ones = [1.0f32; 32];
    let mut out = [0.0f32; 1];
    let mut weights = batch(FLOAT32, &[32, 1], &bytes[1..], 1, 1);
    weights.descriptor.encoding = Q8_0;
    let result = call(
        &batch(FLOAT32, &[32], &ones, 1, 0),
        &weights,
        &output(FLOAT32, &[1], &mut out, 1),
    );
    assert_eq!(result, (0, String::new()));
    assert_eq!(out, [-8.0]);

    let vector = descriptor(FLOAT32, &[33]);
    assert_eq!(
        resolve(&vector, &encoded(FLOAT32, Q8_0, &[33, 1]), 1),
        Err(4)
    );
    let vector = descriptor(FLOAT64, &[32]);
    let weights = encoded(FLOAT32, Q8_0, &[32, 1]);
    assert_eq!(resolve(&vector, &weights, 1), Err(1));
    // The encoding is of floats, and only for the right operand.
    let vector = descriptor(FLOAT32, &[32]);
    assert_eq!(
        resolve(&vector, &encoded(FLOAT64, Q8_0, &[32, 1]), 1),
        Err(1)
    );
    assert_eq!(resolve(&weights, &weights, 1), Err(1));
    assert_eq!(
        resolve(&vector, &encoded(FLOAT32, u32::MAX, &[32, 1]), 1),
        Err(1)
    );
}

#[test]
fn multiplies_both_dtypes_into_uninitialized_memory() {
    macro_rules! check {
        ($t:ty, $dtype:expr) => {
            let features: [$t; 4] = [1.0, 2.0, 3.0, 4.0];
            let weights: [$t; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
            let mut out = [MaybeUninit::<$t>::uninit(); 6];
            let result = call(
                &batch($dtype, &[2], &features, 2, 0),
                &batch($dtype, &[2, 3], &weights, 2, 1),
                &output($dtype, &[3], &mut out, 2),
            );
            assert_eq!(result, (0, String::new()));
            // SAFETY: the call succeeded, so the output is initialized.
            let out = out.map(|x| unsafe { x.assume_init() });
            assert_eq!(out, [9.0, 12.0, 15.0, 19.0, 26.0, 33.0]);
        };
    }
    check!(f32, FLOAT32);
    check!(f64, FLOAT64);
}

#[test]
fn null_data_is_allowed_only_when_empty() {
    let mut lhs = batch::<f32>(FLOAT32, &[2], &[], 0, 0);
    let weights = [1.0f32; 2];
    let rhs = batch(FLOAT32, &[2, 1], &weights, 0, 1);
    let mut out = output::<f32>(FLOAT32, &[1], &mut [], 0);
    lhs.data = null();
    out.data = null_mut();
    assert_eq!(call(&lhs, &rhs, &out).0, 0);

    lhs.byte_len = 8;
    lhs.rows = 1;
    let rhs = batch(FLOAT32, &[2, 1], &weights, 1, 1);
    let mut value = [7.0f32];
    let out = output(FLOAT32, &[1], &mut value, 1);
    assert_eq!(call(&lhs, &rhs, &out).0, 8);
    assert_eq!(value, [7.0]);
}

#[test]
fn errors_have_the_specified_codes_and_leave_the_output_unwritten() {
    let data = [1.0f64; 6];
    let mut value = [7.0f64; 3];
    let lhs = batch(FLOAT64, &[2], &data[..2], 1, 0);
    let rhs = batch(FLOAT64, &[2, 3], &data, 1, 1);
    let out = output(FLOAT64, &[3], &mut value, 1);

    let unknown_dtype = batch(99, &[2], &data[..2], 1, 0);
    let float32 = batch(FLOAT32, &[4], &data[..2], 1, 0);
    let scalar = batch(FLOAT64, &[], &data[..1], 1, 0);
    let wrong_n = batch(FLOAT64, &[3], &data[..3], 1, 0);
    let two_rows = batch(FLOAT64, &[2], &data[..4], 2, 0);
    let huge = batch(FLOAT64, &[u64::MAX / 2, 2], &data, 1, 0);
    let short = batch(FLOAT64, &[2], &data[..1], 1, 0);
    let mut null_shape = lhs;
    null_shape.descriptor.shape = null();

    for (code, lhs) in [
        (1, &unknown_dtype),
        (2, &float32),
        (3, &scalar),
        (4, &wrong_n),
        (6, &two_rows),
        (8, &short),
        (8, &null_shape),
    ] {
        let (actual, message) = call(lhs, &rhs, &out);
        assert_eq!(actual, code, "{message}");
        assert!(!message.is_empty());
    }
    let mut other_shape = out;
    let wrong = [1, 3];
    other_shape.descriptor = descriptor(FLOAT64, &wrong);
    assert_eq!(call(&lhs, &rhs, &other_shape).0, 5);
    let huge_shape = [u64::MAX / 2, 3];
    other_shape.descriptor = descriptor(FLOAT64, &huge_shape);
    assert_eq!(call(&huge, &rhs, &other_shape).0, 7);

    assert_eq!(call(null(), &rhs, &out).0, 8);
    assert_eq!(call(&lhs, null(), &out).0, 8);
    assert_eq!(call(&lhs, &rhs, null()).0, 8);

    // SAFETY: all pointers are valid, and `error` may be null.
    let code = unsafe { te_matmul(&short, &rhs, &out, null_mut()) };
    assert_eq!(code, 8);
    assert_eq!(value, [7.0; 3]);
}

#[test]
fn cache_key_is_allowed_only_for_constants() {
    let uuid = [7u8; 16];
    let ones = [1.0f32; 32];
    let weights = [1.0f32; 32];
    let mut out = [0.0f32; 1];
    let mut lhs = batch(FLOAT32, &[32], &ones, 1, 0);
    let mut rhs = batch(FLOAT32, &[32, 1], &weights, 1, 1);
    rhs.cache_key = uuid.as_ptr();
    assert_eq!(
        call(&lhs, &rhs, &output(FLOAT32, &[1], &mut out, 1)),
        (0, String::new())
    );
    assert_eq!(out, [32.0]);

    lhs.cache_key = uuid.as_ptr();
    let (code, message) = call(
        &lhs,
        &batch(FLOAT32, &[32, 1], &weights, 1, 1),
        &output(FLOAT32, &[1], &mut out, 1),
    );
    assert_ne!(code, 0);
    assert!(message.contains("not a constant"), "{message}");
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
#[ignore = "requires Metal and process-wide device selection"]
fn metal_keyed_product_survives_failed_selection() {
    use tensor_engine::{te_device_constant_bytes, te_forget_constant, te_gpu_set_device};
    let key = [42u8; 16];
    // SAFETY: the error pointer may be null.
    let select = |index| unsafe { te_gpu_set_device(index, null_mut()) };
    assert_eq!(select(0), 0);
    let product = || {
        let mut out = [0.0f32; 2];
        let lhs = batch(FLOAT32, &[2], &[1.0f32, 2.0], 1, 0);
        let mut rhs = batch(FLOAT32, &[2, 2], &[1.0f32, 2.0, 3.0, 4.0], 1, 1);
        rhs.cache_key = key.as_ptr();
        assert_eq!(
            call(&lhs, &rhs, &output(FLOAT32, &[2], &mut out, 1)),
            (0, String::new())
        );
        assert_eq!(out, [7., 10.]);
        assert_eq!(te_device_constant_bytes(), 16);
    };
    product();
    assert_ne!(select(1), 0);
    assert_eq!(te_device_constant_bytes(), 16);
    std::thread::scope(|s| {
        s.spawn(product);
    });
    // SAFETY: the key has 16 bytes and the error pointer may be null.
    assert_eq!(unsafe { te_forget_constant(key.as_ptr(), null_mut()) }, 0);
    assert_eq!(te_device_constant_bytes(), 0);
    let lhs = batch(FLOAT64, &[1], &[2.0f64], 1, 0);
    let mut rhs = batch(FLOAT64, &[1, 1], &[3.0f64], 1, 1);
    rhs.cache_key = key.as_ptr();
    let mut out = [0.0f64; 1];
    assert_eq!(
        call(&lhs, &rhs, &output(FLOAT64, &[1], &mut out, 1)),
        (0, String::new())
    );
    assert_eq!(out, [6.]);
    assert_eq!(te_device_constant_bytes(), 0);
    assert_eq!(select(-1), 0);
}

#[test]
fn products_with_half_storage_return_plain_floats() {
    // [1, -2] times [1, 2] in native binary16 and bfloat16 words.
    for (encoding, one, two) in [(2, 0x3c00u16, 0x4000u16), (3, 0x3f80, 0x4000)] {
        let x = [one, two | 0x8000];
        let w = [one, two];
        let mut a = batch(FLOAT32, &[2], &x, 1, 0);
        let mut b = batch(FLOAT32, &[2, 1], &w, 1, 1);
        a.descriptor.encoding = encoding;
        b.descriptor.encoding = encoding;
        let result = resolve(&a.descriptor, &b.descriptor, 1).unwrap();
        assert_eq!((result.dtype, result.byte_len), (FLOAT32, 4));
        let mut y = [0f32];
        assert_eq!(
            call(&a, &b, &output(FLOAT32, &[1], &mut y, 1)),
            (0, String::new())
        );
        assert_eq!(y, [-3.0]);
        assert_eq!(
            resolve(&a.descriptor, &encoded(FLOAT64, encoding, &[2, 1]), 1),
            Err(1)
        );
    }
}
