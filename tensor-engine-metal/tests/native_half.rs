#![cfg(target_os = "macos")]
use tensor_engine_core::{
    BFloat16, BufferView, Element, Encoding, ErrorCode, Float16, MutableBufferView,
    native_half::{Accumulation, HalfOp},
};
use tensor_engine_metal::Device;
use tensor_engine_runtime::Device as Backend;

fn check<T: Element + Default + Copy + From<f32> + Into<f32> + PartialEq + std::fmt::Debug>(
    gpu: &mut Device,
    op: HalfOp,
    lhs: &[T],
    rhs: &[T],
) {
    let expected = tensor_engine_cpu::native_half::compute(op, lhs, rhs).unwrap();
    let a = Backend::upload(gpu, BufferView::from_slice(lhs)).unwrap();
    let b = Backend::upload(gpu, BufferView::from_slice(rhs)).unwrap();
    let before = gpu.dispatch_count();
    let out = gpu.native_half(op, T::ENCODING, &a, &b).unwrap();
    assert_eq!(gpu.dispatch_count(), before + 1);
    let mut got = vec![T::default(); expected.len()];
    gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut got))
        .unwrap();
    for (i, (&v, e)) in got.iter().zip(expected).enumerate() {
        if e.into().is_nan() {
            assert!(v.into().is_nan());
        } else {
            assert_eq!(v, e, "{:?} {op:?} at {i}", T::ENCODING);
        }
    }
}

fn compare<T: Element + Default + Copy + From<f32> + Into<f32> + PartialEq + std::fmt::Debug>(
    eps: f32,
) {
    let mut gpu = Device::new().unwrap();
    let data = |n: usize| {
        (0..n)
            .map(|i| T::from(((i * 37 % 103) as f32 - 51.) / 29.))
            .collect::<Vec<_>>()
    };
    let a = data(17 * 33);
    let b = data(33 * 13);
    for op in [HalfOp::Add, HalfOp::Sub, HalfOp::Mul] {
        check(&mut gpu, op, &a[1..b.len() + 1], &b);
        check(
            &mut gpu,
            op,
            &[f32::INFINITY, f32::NAN, 65504.].map(T::from),
            &[0., 1., 2.].map(T::from),
        );
    }
    for accumulation in [Accumulation::Native, Accumulation::Float32] {
        check(
            &mut gpu,
            HalfOp::MatMul {
                m: 17,
                k: 33,
                n: 13,
                accumulation,
            },
            &a,
            &b,
        );
        check(
            &mut gpu,
            HalfOp::MatMul {
                m: 1,
                k: 3,
                n: 1,
                accumulation,
            },
            &[4096., 1., -4096.].map(T::from),
            &[T::from(1.); 3],
        );
        check(
            &mut gpu,
            HalfOp::MatMul {
                m: 1,
                k: 2,
                n: 1,
                accumulation,
            },
            &[-1., 1. + eps].map(T::from),
            &[1., 1. - eps].map(T::from),
        );
    }
}

#[test]
fn fp16() {
    compare::<Float16>(1. / 1024.);
}

#[test]
fn bf16() {
    compare::<BFloat16>(1. / 128.);
}

#[test]
fn subnormals() {
    let mut gpu = Device::new().unwrap();
    check(
        &mut gpu,
        HalfOp::Mul,
        &[Float16(1), Float16(0x400)],
        &[Float16::from(1.), Float16::from(0.5)],
    );
    // Apple GPUs may flush subnormal BF16 operands or results to zero.
    let lhs = [BFloat16(1), BFloat16(0x80), BFloat16(0x80)];
    let rhs = [1., 0.5, 1.].map(BFloat16::from);
    let a = Backend::upload(&mut gpu, BufferView::from_slice(&lhs)).unwrap();
    let b = Backend::upload(&mut gpu, BufferView::from_slice(&rhs)).unwrap();
    let out = gpu
        .native_half(HalfOp::Mul, Encoding::BFloat16, &a, &b)
        .unwrap();
    let mut got = [BFloat16(0); 3];
    gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut got))
        .unwrap();
    eprintln!("bf16 subnormal probe: {got:?}");
    assert!(matches!(got[0].0, 0 | 1));
    assert!(matches!(got[1].0, 0 | 0x40));
    assert_eq!(got[2].0, 0x80);
}

#[test]
fn reject_malformed_operands_and_foreign_queue() {
    let mut gpu = Device::new().unwrap();
    let mut other = Device::new().unwrap();
    let a = Backend::upload(&mut gpu, BufferView::from_slice(&[Float16(0); 3])).unwrap();
    let short = Backend::upload(&mut gpu, BufferView::from_slice(&[0u8; 5])).unwrap();
    let foreign = Backend::upload(&mut other, BufferView::from_slice(&[Float16(0); 3])).unwrap();
    let before = gpu.dispatch_count();
    for (op, dtype, rhs, code) in [
        (
            HalfOp::Add,
            Encoding::Plain,
            &a,
            ErrorCode::UnsupportedDType,
        ),
        (
            HalfOp::Sub,
            Encoding::Float16,
            &short,
            ErrorCode::InvalidBuffer,
        ),
        (
            HalfOp::Mul,
            Encoding::Float16,
            &foreign,
            ErrorCode::InvalidBuffer,
        ),
        (
            HalfOp::MatMul {
                m: 1,
                k: 2,
                n: 1,
                accumulation: Accumulation::Native,
            },
            Encoding::Float16,
            &a,
            ErrorCode::InvalidBuffer,
        ),
    ] {
        assert_eq!(
            gpu.native_half(op, dtype, &a, rhs).err().unwrap().code(),
            code
        );
    }
    assert_eq!(gpu.dispatch_count(), before);
}
