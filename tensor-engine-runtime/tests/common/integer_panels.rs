//! One fixture for CPU-only CI and real CUDA and Metal sessions.
use tensor_engine_core::{
    BufferView, Element, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device, DeviceSession};

fn check<T: Element + Default + std::fmt::Debug + PartialEq, D: Device>(
    dev: &mut D,
    native: bool,
    left: [T; 7],
    weights: [[T; 5]; 7],
    expected: [T; 5],
) {
    let (m, k, n) = (2, 259, 5);
    let mut x = vec![T::default(); m * k];
    let mut w = vec![T::default(); k * n];
    for (j, p) in [0, 1, 2, 133, 256, 257, 258].into_iter().enumerate() {
        x[p] = left[j];
        w[p * n..(p + 1) * n].copy_from_slice(&weights[j]);
    }
    let ty = T::DTYPE;
    let ir: Graph = format!("(graph (per_row x {ty:?}) (shared w {ty:?}) (output (matmul x w)))")
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(ty, [k]),
        TensorDescriptor::new(ty, [k, n]),
    ];
    let g = ir.resolve(&types).unwrap();
    let inputs = [
        TensorBatch {
            descriptor: types[0].clone(),
            is_constant: false,
            rows: m,
            data: BufferView::from_slice(&x),
        },
        TensorBatch {
            descriptor: types[1].clone(),
            is_constant: true,
            rows: m,
            data: BufferView::from_slice(&w),
        },
    ];
    let reference = [expected, [T::default(); 5]].concat();
    let mut data = vec![T::default(); m * n];
    let mut run = |depth: usize, budget: usize| {
        data.fill(T::default());
        let mut y = TensorBatchOutput {
            descriptor: g.output_descriptors()[0].clone(),
            rows: m,
            data: MutableBufferView::from_slice(&mut data),
        };
        if budget == 0 {
            if let Some(d) = std::num::NonZeroUsize::new(depth) {
                tensor_engine_cpu::matmul_integer_tiled(&inputs[0], &inputs[1], &mut y, d).unwrap();
            } else {
                tensor_engine_cpu::matmul(&inputs[0], &inputs[1], &mut y).unwrap();
            }
        } else {
            let mut s = DeviceSession::new(dev);
            s.set_k_tiling(depth != 0);
            if budget == 384 {
                let stats = s
                    .execute_streaming(&g, &inputs, &[], &mut [y], budget)
                    .unwrap();
                assert_eq!(stats.downloaded_bytes, m * n * 24);
                assert!(stats.peak_bytes <= budget);
                assert_eq!(data, reference);
                return;
            }
            s.execute(&g, &inputs, &[], &mut [y], budget).unwrap();
            let r = s.resources();
            assert!(r.peak_bytes <= budget);
            if budget == 16 {
                assert_eq!(r.uploaded_bytes, 0);
            } else {
                assert!(r.uploaded_bytes > 0);
                assert_eq!(
                    r.downloaded_bytes,
                    m * n * if depth == 0 { ty.width() } else { 24 }
                );
            }
        }
        assert_eq!(data, reference, "{ty:?} depth={depth} budget={budget}");
    };
    for depth in [0, 1, 3, 17, 258, 259] {
        run(depth, 0);
    }
    if native {
        run(0, 1 << 20);
        for budget in [16, 128, 384, 512] {
            run(1, budget);
        }
    }
}

pub fn all(dev: &mut impl Device, native: bool) {
    macro_rules! signed {
        ($t:ty) => {{
            let (h, l) = (<$t>::MAX, <$t>::MIN);
            // The first three products exceed i128 for Int64, in both
            // directions. The final three cancel them exactly.
            let a = [h, -h, h, l, 0];
            let b = [-h, h, h, l, 0];
            check(
                dev,
                native,
                [h, h, h, 1, h, h, h],
                [a, a, a, [7, -7, 0, 0, l], b, b, b],
                [7, -7, h, l, l],
            );
            check(
                dev,
                native,
                [l, l, 0, 0, 0, 0, 0],
                [[l, h, 1, -1, 0]; 7],
                [h, l, l, h, 0],
            );
        }};
    }
    macro_rules! unsigned {
        ($t:ty) => {{
            let h = <$t>::MAX;
            let a = [h, 1, 0, 0, 0];
            check(
                dev,
                native,
                [h, h, h, 1, h, h, h],
                [a, a, a, [0, 0, 7, h, 0], a, a, a],
                [h, h, 7, h, 0],
            );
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
}
