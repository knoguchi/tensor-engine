use tensor_engine_core::sparse::{Coo, Duplicates};
use tensor_engine_cpu::sparse::matmul;

#[test]
fn matches_rectangular_dense_products() {
    let sparse = Coo::new(3, 4, &[2, 0, 0, 2], &[1, 3, 0, 1], &[4., 2., -1., -1.])
        .unwrap()
        .to_csr(Duplicates::Sum)
        .unwrap();
    for width in [1, 3, 17] {
        let rhs: Vec<f32> = (0..4 * width).map(|i| i as f32 / 11.).collect();
        let mut expected = vec![];
        for row in [[-1f32, 0., 0., 2.], [0.; 4], [0., 3., 0., 0.]] {
            for col in 0..width {
                expected.push((0..4).fold(0., |sum, k| row[k].mul_add(rhs[k * width + col], sum)));
            }
        }
        assert_eq!(matmul(&sparse, &rhs, width).unwrap(), expected);
    }
    assert!(matmul(&sparse, &[], 0).is_err());
    assert!(matmul(&sparse, &[0.; 5], 1).is_err());
}

#[test]
fn only_stored_entries_multiply_non_finite_values() {
    let empty = Coo::new(2, 1, &[], &[], &[])
        .unwrap()
        .to_csr(Duplicates::Reject)
        .unwrap();
    assert_eq!(matmul(&empty, &[f32::NAN], 1).unwrap(), [0., 0.]);
    let explicit = Coo::new(2, 1, &[1], &[0], &[0.])
        .unwrap()
        .to_csr(Duplicates::Reject)
        .unwrap();
    let out = matmul(&explicit, &[f32::INFINITY], 1).unwrap();
    assert_eq!(out[0], 0.);
    assert!(out[1].is_nan());
}
