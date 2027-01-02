use tensor_engine_core::{
    ErrorCode,
    sparse::{
        Coo, Csr,
        Duplicates::{Reject, Sum},
        product_len,
    },
};

#[test]
fn canonical_rows_keep_explicit_zeros_and_sum_in_input_order() {
    let rows = [3, 1, 1, 3, 1, 1];
    let cols = [2, 2, 0, 2, 2, 2];
    let values = [4., 1e20, 7., -4., -1e20, 1.];
    let coo = Coo::new(5, 3, &rows, &cols, &values).unwrap();
    assert_eq!(coo.storage_bytes(), 72);
    assert_eq!(coo.row_indices(), rows);
    assert_eq!(coo.col_indices(), cols);
    assert_eq!(coo.values(), values);
    assert!(coo.to_csr(Reject).is_err());
    let csr = coo.to_csr(Sum).unwrap();
    assert_eq!(csr.offsets(), [0, 0, 2, 2, 3, 3]);
    assert_eq!(csr.indices(), [0, 2, 2]);
    assert_eq!(csr.values(), [7., 1., 0.]);
    assert_eq!(csr.storage_bytes(), 48);
    let from_rows = |policy| {
        Csr::new(
            5,
            3,
            &[0, 0, 4, 4, 6, 6],
            &[2, 0, 2, 2, 2, 2],
            &[1e20, 7., -1e20, 1., 4., -4.],
            policy,
        )
    };
    assert!(from_rows(Reject).is_err());
    assert_eq!(from_rows(Sum).unwrap(), csr);
    assert_eq!(
        Coo::new(5, 3, &[1, 1, 3], csr.indices(), csr.values())
            .unwrap()
            .to_csr(Reject)
            .unwrap(),
        csr
    );
}

#[test]
fn reject_invalid_shapes_coordinates_lengths_and_offsets() {
    assert!(Coo::new(0, 1, &[], &[], &[]).is_err());
    assert!(Csr::new(1, 0, &[0, 0], &[], &[], Sum).is_err());
    assert!(Coo::new(1, 1, &[1], &[0], &[1.]).is_err());
    assert!(Coo::new(1, 1, &[0], &[1], &[1.]).is_err());
    assert!(Coo::new(1, 1, &[0], &[], &[1.]).is_err());
    assert!(Coo::new(1, 1, &[], &[0], &[1.]).is_err());
    assert!(Csr::new(1, 1, &[0, 1], &[u32::MAX], &[1.], Sum).is_err());
    assert!(Csr::new(1, 1, &[0, 1], &[], &[1.], Sum).is_err());
    for offsets in [&[][..], &[0, 1], &[1, 1, 1], &[0, 2, 1], &[0, 0, 0]] {
        assert!(Csr::new(2, 1, offsets, &[0], &[1.], Sum).is_err());
    }
}

#[test]
fn validate_product_before_allocating_dense_buffers() {
    let csr = Coo::new(3, 2, &[], &[], &[])
        .unwrap()
        .to_csr(Reject)
        .unwrap();
    assert_eq!(csr.offsets(), [0; 4]);
    assert_eq!(csr.product_len(8, 4).unwrap(), 12);
    assert!(csr.product_len(0, 0).is_err());
    assert!(csr.product_len(7, 4).is_err());
    assert!(csr.product_len(9, 4).is_err());
    let max = u32::MAX as usize;
    assert_eq!(
        product_len(1, max, 0, max).unwrap_err().code(),
        ErrorCode::SizeOverflow
    );
    assert_eq!(
        product_len(max, 1, max, max).unwrap_err().code(),
        ErrorCode::SizeOverflow
    );
    #[cfg(target_pointer_width = "64")]
    assert!(product_len(1, 1, max + 1, max + 1).is_err());
}
