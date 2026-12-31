//! Same expectations on all three backends. Check placement to catch silent fallback.
use tensor_engine_core::{
    BufferView, Element, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device, DeviceSession, execute};

fn case<T: Element + Default + std::fmt::Debug + PartialEq, D: Device>(
    gpu: &mut D,
    native: bool,
    body: &str,
    a: &[T],
    b: &[T],
    expected: &[T],
) {
    let dtype = T::DTYPE;
    let product = body == "(matmul a b)";
    let text = format!("(graph (per_row a {dtype:?}) (shared b {dtype:?}) (output {body}))");
    let ir: Graph = text.parse().unwrap();
    let types = [
        TensorDescriptor::new(dtype, [a.len()]),
        TensorDescriptor::new(
            dtype,
            if product {
                vec![a.len(), 1]
            } else {
                vec![b.len()]
            },
        ),
    ];
    let g = ir.resolve(&types).unwrap();
    let inputs = [
        TensorBatch {
            descriptor: types[0].clone(),
            is_constant: false,
            rows: 1,
            data: BufferView::from_slice(a),
        },
        TensorBatch {
            descriptor: types[1].clone(),
            is_constant: true,
            rows: 1,
            data: BufferView::from_slice(b),
        },
    ];
    let desc = &g.output_descriptors()[0];
    assert_eq!(desc.dtype, dtype);
    let mut session = DeviceSession::new(gpu);
    session.set_profiling(true);
    for device in [false, true] {
        let mut v = vec![T::default(); expected.len()];
        let mut out = [TensorBatchOutput {
            descriptor: desc.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(&mut v),
        }];
        if device {
            session
                .execute(&g, &inputs, &[], &mut out, 1 << 24)
                .unwrap();
            assert_eq!(
                session.profile().last().unwrap().on_device,
                native,
                "{text}"
            );
        } else {
            execute(&g, &inputs, &mut out).unwrap();
        }
        assert_eq!(v, expected, "{text} device={device}");
    }
}

pub fn check(gpu: &mut impl Device, double: bool) {
    macro_rules! unsigned {
        ($t:ty) => {{
            let m = <$t>::MAX;
            case(gpu, true, "(add a b)", &[m, 1, 3], &[2], &[m, 3, 5]);
            case(gpu, true, "(mul a b)", &[m, 2, 0], &[m, 3, m], &[m, 6, 0]);
            case(gpu, true, "(reduce_sum a 0)", &[m, 1, 1], &[0], &[m]);
            case(gpu, true, "(matmul a b)", &[m, m, m], &[m, m, m], &[m]);
            case(
                gpu,
                true,
                "(matmul a b)",
                &[1, 2, 3],
                &[4, 5, 6],
                &[32 as $t],
            );
        }};
    }
    macro_rules! signed {
        ($t:ty) => {{
            let (m, l) = (<$t>::MAX, <$t>::MIN);
            case(
                gpu,
                true,
                "(add a b)",
                &[m, l, 1],
                &[1, -1, -3],
                &[m, l, -2],
            );
            case(gpu, true, "(mul a b)", &[l, m, m], &[-1, 2, -2], &[m, m, l]);
            case(gpu, true, "(reduce_sum a 0)", &[m, m, l], &[0], &[m - 1]);
            case(gpu, true, "(reduce_sum a 0)", &[l, l, 1], &[0], &[l]);
            case(
                gpu,
                true,
                "(matmul a b)",
                &[m, m, m, m, m, m, 1],
                &[m, m, m, -m, -m, -m, -7],
                &[-7],
            );
            case(gpu, true, "(matmul a b)", &[l, l], &[l, l], &[m]);
            case(gpu, true, "(matmul a b)", &[l, l], &[m, m], &[l]);
        }};
    }
    unsigned!(u8);
    unsigned!(u16);
    unsigned!(u32);
    unsigned!(u64);
    signed!(i8);
    signed!(i16);
    signed!(i32);
    signed!(i64);
    case(
        gpu,
        true,
        "(add a b)",
        &[f32::MAX, 1.],
        &[f32::MAX, 2.],
        &[f32::INFINITY, 3.],
    );
    case(
        gpu,
        true,
        "(matmul a b)",
        &[1f32, 2., 3.],
        &[4., 5., 6.],
        &[32.],
    );
    case(
        gpu,
        double,
        "(mul a b)",
        &[f64::MAX],
        &[2.],
        &[f64::INFINITY],
    );
    case(
        gpu,
        double,
        "(matmul a b)",
        &[1f64, 2., 3.],
        &[4., 5., 6.],
        &[32.],
    );
    for len in [3, 65, 513, 8193] {
        let mut v = vec![0f32; len];
        v[0] = 16777216.;
        v[1] = 1.;
        v[len - 1] = -16777216.;
        case(gpu, true, "(reduce_sum a 0)", &v, &[0.], &[1.]);
    }
    case(
        gpu,
        true,
        "(reduce_sum a 0)",
        &[f32::MAX, f32::MAX, -f32::MAX],
        &[0.],
        &[f32::MAX],
    );
    case(gpu, true, "(mul a b)", &[f32::MAX], &[2.], &[f32::INFINITY]);
    case(
        gpu,
        double,
        "(add a b)",
        &[f64::MAX],
        &[f64::MAX],
        &[f64::INFINITY],
    );
    case(
        gpu,
        double,
        "(reduce_sum a 0)",
        &[1f64, 2., 3.],
        &[0.],
        &[6.],
    );
}
