use tensor_engine_core::{
    BFloat16, Element, Float16,
    native_half::{Accumulation, HalfOp},
};
use tensor_engine_cpu::native_half::compute;

fn check<T: Element + From<f32> + Into<f32>>(large: f32, ulp: f32) {
    let run = |op, a: &[f32], b: &[f32]| {
        let pack = |x: &[f32]| x.iter().copied().map(T::from).collect::<Vec<_>>();
        compute(op, &pack(a), &pack(b))
            .unwrap()
            .into_iter()
            .map(Into::<f32>::into)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        run(HalfOp::Add, &[1., 1. + ulp], &[ulp / 2.; 2]),
        [1., 1. + 2. * ulp]
    );
    assert_eq!(run(HalfOp::Sub, &[-1., 3.], &[2., 2.]), [-3., 1.]);
    let special = run(HalfOp::Mul, &[-0., f32::INFINITY, 2.], &[1., 0., 3.]);
    assert_eq!(special[0].to_bits(), (-0f32).to_bits());
    assert!(special[1].is_nan());
    assert_eq!(special[2], 6.);

    for accumulation in [Accumulation::Float32, Accumulation::Native] {
        let matmul = |m, k, n| HalfOp::MatMul {
            m,
            k,
            n,
            accumulation,
        };
        let expected = if accumulation == Accumulation::Native {
            0.
        } else {
            1.
        };
        assert_eq!(
            run(matmul(1, 3, 1), &[large, 1., -large], &[1.; 3]),
            [expected]
        );
        // The exact product leaves a residual of ulp² after cancellation.
        // Both modes must round that product before the addition.
        assert_eq!(
            run(
                matmul(1, 2, 1),
                &[-1. - 2. * ulp, 1. + ulp],
                &[1., 1. + ulp]
            ),
            [0.]
        );
        assert_eq!(
            run(
                matmul(2, 2, 3),
                &[1., 2., 3., 4.],
                &[1., 2., 3., 4., 5., 6.]
            ),
            [9., 12., 15., 19., 26., 33.]
        );
        assert_eq!(run(matmul(1, 2, 1), &[1., ulp / 2.], &[1., 1.]), [1.]);
    }
}

#[test]
fn half_rounding_and_accumulation() {
    check::<Float16>(2048., 1. / 1024.);
    check::<BFloat16>(256., 1. / 128.);
    assert!(compute(HalfOp::Add, &[1f32], &[2.]).is_err());
    let overflow = compute(HalfOp::Mul, &[Float16::from(65504.)], &[Float16::from(2.)]).unwrap();
    assert_eq!(f32::from(overflow[0]), f32::INFINITY);
}
