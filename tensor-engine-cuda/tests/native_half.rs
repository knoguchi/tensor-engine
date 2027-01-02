//! Direct resident arithmetic, including edge tiles and multiple launches.
#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BFloat16, BufferView, Element, Encoding, ErrorCode, Float16, MutableBufferView,
    native_half::{Accumulation, HalfOp},
};
use tensor_engine_cuda::Device;
use tensor_engine_runtime::Device as Backend;

fn check<T: Element + Copy + From<f32> + Into<f32>>(
    gpu: &mut Device,
    limit: f32,
    ulp: f32,
    tiny: f32,
) {
    let pack = |x: &[f32]| x.iter().copied().map(T::from).collect::<Vec<_>>();
    let a = pack(&[
        1.,
        1. + ulp,
        limit,
        -limit,
        -0.,
        f32::INFINITY,
        f32::NAN,
        tiny,
    ]);
    let b = pack(&[ulp / 2., ulp / 2., limit, 2., 1., 0., 2., 1.]);
    let lhs = Backend::upload(gpu, BufferView::from_slice(&a)).unwrap();
    let rhs = Backend::upload(gpu, BufferView::from_slice(&b)).unwrap();
    for op in [HalfOp::Add, HalfOp::Sub, HalfOp::Mul] {
        let out = gpu.native_half(op, T::ENCODING, &lhs, &rhs).unwrap();
        let mut actual = vec![T::from(0.); a.len()];
        gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut actual))
            .unwrap();
        for (value, expected) in actual
            .into_iter()
            .zip(tensor_engine_cpu::native_half::compute(op, &a, &b).unwrap())
        {
            let (x, y): (f32, f32) = (value.into(), expected.into());
            assert!(
                x.is_nan() && y.is_nan() || x.to_bits() == y.to_bits(),
                "{op:?} {x} {y}"
            );
        }
    }
    // The dot product must round before accumulation even in wide mode.
    let a = pack(&[-1. - 2. * ulp, 1. + ulp, 0., limit, limit, -limit]);
    let b = pack(&[1., 1. + ulp, 1.]);
    let x = Backend::upload(gpu, BufferView::from_slice(&a)).unwrap();
    let y = Backend::upload(gpu, BufferView::from_slice(&b)).unwrap();
    for accumulation in [Accumulation::Native, Accumulation::Float32] {
        let op = HalfOp::MatMul {
            m: 2,
            k: 3,
            n: 1,
            accumulation,
        };
        let out = gpu.native_half(op, T::ENCODING, &x, &y).unwrap();
        let doubled = gpu
            .native_half(HalfOp::Add, T::ENCODING, &out, &out)
            .unwrap();
        let mut result = [T::from(1.); 2];
        gpu.download_output(&doubled, &mut MutableBufferView::from_slice(&mut result))
            .unwrap();
        assert_eq!(result[0].into(), 0.);
        assert!(result[1].into().is_infinite());
    }
}

#[test]
#[ignore = "requires SM80 or newer"]
fn rounding_and_chained_products() {
    let mut gpu = Device::new().unwrap();
    check::<Float16>(&mut gpu, 65504., 1. / 1024., f32::from(Float16(1)));
    check::<BFloat16>(
        &mut gpu,
        f32::from_bits(0x7f7f0000),
        1. / 128.,
        f32::from(BFloat16(1)),
    );
}

#[test]
#[ignore = "requires CUDA"]
fn reject_invalid_buffers() {
    let mut gpu = Device::new().unwrap();
    let mut other = Device::new().unwrap();
    let a = Backend::upload(&mut gpu, BufferView::from_slice(&[0u16; 5])).unwrap();
    let b = Backend::upload(&mut gpu, BufferView::from_slice(&[0u8; 9])).unwrap();
    let c = Backend::upload(&mut other, BufferView::from_slice(&[0u16; 5])).unwrap();
    for rhs in [&b, &c] {
        assert_eq!(
            gpu.native_half(HalfOp::Mul, Encoding::Float16, &a, rhs)
                .err()
                .unwrap()
                .code(),
            ErrorCode::InvalidBuffer
        );
        assert_eq!(gpu.last_kernel(), None);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn tall_product_crosses_grid_limit() {
    let mut gpu = Device::new().unwrap();
    let m = 65535 * 16 + 3;
    let a = vec![Float16::from(3.); m];
    let x = Backend::upload(&mut gpu, BufferView::from_slice(&a)).unwrap();
    let y = Backend::upload(&mut gpu, BufferView::from_slice(&[Float16::from(2.)])).unwrap();
    let op = HalfOp::MatMul {
        m,
        k: 1,
        n: 1,
        accumulation: Accumulation::Float32,
    };
    let out = gpu.native_half(op, Encoding::Float16, &x, &y).unwrap();
    let mut result = vec![Float16::default(); m];
    gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut result))
        .unwrap();
    assert!(result.into_iter().all(|x| f32::from(x) == 6.));
}
