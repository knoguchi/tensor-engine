use tensor_engine_core::{
    Encoding, ErrorCode,
    native_half::{Accumulation, HalfOp},
};

fn product(m: usize, k: usize, n: usize) -> HalfOp {
    HalfOp::MatMul {
        m,
        k,
        n,
        accumulation: Accumulation::Float32,
    }
}

#[test]
fn exact_nonempty_operand_bytes() {
    for format in [Encoding::Float16, Encoding::BFloat16] {
        for op in [HalfOp::Add, HalfOp::Sub, HalfOp::Mul] {
            assert_eq!(op.output_len(format, 6, 6).unwrap(), 3);
            for (left, right) in [(0, 0), (2, 4), (3, 3), (4, 3)] {
                assert!(op.output_len(format, left, right).is_err());
            }
        }
        let op = product(2, 3, 4);
        assert_eq!(op.output_len(format, 12, 24).unwrap(), 8);
        assert!(op.output_len(format, 12, 22).is_err());
        assert!(op.output_len(format, 14, 24).is_err());
        assert!(product(1, 0, 1).output_len(format, 0, 0).is_err());
    }
    assert_eq!(
        HalfOp::Add
            .output_len(Encoding::Plain, 4, 4)
            .unwrap_err()
            .code(),
        ErrorCode::UnsupportedDType
    );
}

#[test]
fn check_index_bounds_without_allocating() {
    for op in [
        product(usize::MAX, 2, 1),
        product(1, 65536, 65536),
        product(65536, 1, 65536),
    ] {
        assert_eq!(
            op.output_len(Encoding::Float16, 131072, 131072)
                .unwrap_err()
                .code(),
            ErrorCode::SizeOverflow
        );
    }
    #[cfg(target_pointer_width = "64")]
    {
        let bytes = 2 * u32::MAX as usize;
        assert_eq!(
            HalfOp::Add
                .output_len(Encoding::Float16, bytes, bytes)
                .unwrap(),
            u32::MAX as usize
        );
        assert!(
            HalfOp::Add
                .output_len(Encoding::Float16, bytes + 2, bytes + 2)
                .is_err()
        );
    }
}
