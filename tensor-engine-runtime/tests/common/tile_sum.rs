//! Both the full-buffer and the bounded-host entry points use the same
//! partial representation. Two lanes exercise striding and sign extension.
use tensor_engine_core::{
    BufferView, Element, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device, DeviceSession};

fn cases<T: Element + Default + std::fmt::Debug + PartialEq>(
    dev: &mut impl Device,
    first: [T; 2],
    next: [T; 2],
    last: [T; 2],
    expected: [T; 2],
    native: bool,
) {
    let dtype = T::DTYPE;
    let ir: Graph = format!("(graph (per_row x {dtype:?}) (output (reduce_sum x 0)))")
        .parse()
        .unwrap();
    let mut x = vec![T::default(); 2 * 1031];
    x[..2].copy_from_slice(&first);
    x[2..4].copy_from_slice(&next);
    x[2060..].copy_from_slice(&last);
    let desc = TensorDescriptor::new(dtype, [1031, 2]);
    let g = ir.resolve(std::slice::from_ref(&desc)).unwrap();
    let input = TensorBatch {
        rows: 1,
        is_constant: false,
        descriptor: desc,
        data: BufferView::from_slice(&x),
    };
    let mut s = DeviceSession::new(dev);
    for budget in [128, 512, 2048] {
        let mut data = [T::default(); 2];
        let mut out = [TensorBatchOutput {
            rows: 1,
            descriptor: g.output_descriptors()[0].clone(),
            data: MutableBufferView::from_slice(&mut data),
        }];
        let stats = s
            .execute_streaming(&g, std::slice::from_ref(&input), &[], &mut out, budget)
            .unwrap();
        assert!(stats.tiles > 1 && stats.peak_bytes <= budget);
        assert_eq!(stats.peak_bytes > 0, native, "{dtype:?}");
        assert_eq!(data, expected, "{dtype:?} budget={budget}");
    }
}
pub fn check(dev: &mut impl Device, native: bool, double: bool) {
    macro_rules! signed {
        ($t:ty) => {{
            let (m, l) = (<$t>::MAX, <$t>::MIN);
            cases(dev, [m, l], [7, -7], [-m, m], [7, -8], native);
            cases(dev, [m, l], [m, l], [0, 0], [m, l], native);
        }};
    }
    macro_rules! unsigned {
        ($t:ty) => {{
            let m = <$t>::MAX;
            cases(dev, [m, 1], [m, 2], [1, 3], [m, 6], native);
        }};
    }
    signed!(i8);
    signed!(i16);
    signed!(i32);
    signed!(i64);
    unsigned!(u8);
    unsigned!(u16);
    unsigned!(u32);
    unsigned!(u64);
    cases(
        dev,
        [16777216f32, f32::MAX],
        [1., f32::MAX],
        [-16777216., -f32::MAX],
        [1., f32::MAX],
        native,
    );
    cases(
        dev,
        [16777216f64, 1.],
        [1., 2.],
        [-16777216., -1.],
        [1., 2.],
        double,
    );
}
