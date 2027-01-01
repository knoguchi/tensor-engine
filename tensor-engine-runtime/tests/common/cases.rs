//! Shared CPU and accelerator operator fixtures.
use tensor_engine_core::{
    BufferView, DType, Element, Encoding, Q8Block, TensorBatch, TensorDescriptor,
};
use tensor_engine_ir::Graph;
pub const ROWS: usize = 2;
pub fn input<'a, T: Element>(data: &'a [T], shape: &[usize], shared: bool) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::encoded(T::DTYPE, T::ENCODING, shape),
        rows: ROWS,
        is_constant: shared,
        data: BufferView::from_slice(data),
    }
}

pub fn graph(expr: &str, inputs: &[TensorBatch<'_>]) -> (Graph, Vec<TensorDescriptor>) {
    let mut source = String::from("(graph");
    let mut types = vec![];
    for (name, x) in ["x", "y", "z"].into_iter().zip(inputs) {
        let kind = if x.is_constant { "shared" } else { "per_row" };
        let ty = if x.descriptor.encoding == Encoding::Q8_0 {
            "Q8_0".to_owned()
        } else {
            format!("{:?}", x.descriptor.dtype)
        };
        source.push_str(&format!(" ({kind} {name} {ty})"));
        types.push(x.descriptor.clone());
    }
    source.push_str(&format!(" (output {expr}))"));
    let graph: Graph = source.parse().unwrap();
    (graph, types)
}
pub fn matrix(mut check: impl FnMut(&str, &[TensorBatch<'_>])) {
    macro_rules! plain {
        ($t:ty) => {{
            let values: Vec<$t> = (0..18).map(|i| (1 + (i * 7) % 5) as $t).collect();
            let x = || input(&values, &[3, 3], false);
            for body in [
                "(slice x 1 1 2)",
                "(reshape x 9)",
                "(transpose x 1 0)",
                "(concat x x 1)",
                "(add x x)",
                "(mul x x)",
                "(reduce_sum x 0)",
                "(matmul x x)",
            ] {
                check(body, &[x()]);
            }
            for target in DType::ALL {
                check(&format!("(convert x {target:?})"), &[x()]);
            }
            check(
                "(gather x y 0)",
                &[x(), input(&[2u32, 0, 1, 1], &[2], false)],
            );
            if <$t>::DTYPE.is_float() {
                for body in [
                    "(max x x)",
                    "(min x x)",
                    "(less x x)",
                    "(equal x x)",
                    "(keep x x)",
                    "(exp x)",
                    "(sqrt x)",
                    "(reciprocal x)",
                    "(abs x)",
                    "(reduce_max x 0)",
                    "(reduce_min x 0)",
                    "(reduce_prod x 0)",
                    "(cumulative_sum x)",
                    "(cumulative_max x)",
                    "(cumulative_min x)",
                    "(softmax x)",
                    "(top_k_values x 2)",
                    "(top_k_indices x 2)",
                ] {
                    check(body, &[x()]);
                }
            }
        }};
    }
    plain!(f32);
    plain!(f64);
    plain!(i8);
    plain!(u8);
    plain!(i16);
    plain!(u16);
    plain!(i32);
    plain!(u32);
    plain!(i64);
    plain!(u64);
    // The first shape beyond both single-block paths.
    for body in ["(top_k_values x 65)", "(top_k_indices x 65)"] {
        let line: Vec<_> = (0..4098).map(|i| (i % 97) as f32).collect();
        check(body, &[input(&line, &[2049], false)]);
        let doubles: Vec<_> = line.iter().copied().map(f64::from).collect();
        check(body, &[input(&doubles, &[2049], false)]);
    }
    for shared in [false, true] {
        let set = [0u32, 2, 2, u32::MAX, 1, 4];
        check(
            "(contains x y)",
            &[
                input(&set[..if shared { 3 } else { 6 }], &[3], shared),
                input(&[2u32, 3, u32::MAX, 0], &[2], false),
            ],
        );
    }
    let w: Vec<_> = (0..12)
        .map(|i| Q8Block {
            scale: (0x3800u16 + i * 32).to_le_bytes(),
            values: std::array::from_fn(|j| j as i8 - 13),
        })
        .collect();
    let weights = || input(&w, &[2, 64, 3], true);
    check("(dequantize x)", &[weights()]);
    for axis in [0, 2] {
        check(
            &format!("(gather x y {axis})"),
            &[weights(), input(&[1u32, 0, 0, 1], &[2], false)],
        );
    }
    check("(dequantize x)", &[input(&[-1i8, 3, 5, 0], &[2], false)]);
    let a = || input(&[1f32; 128], &[64], false);
    check("(matmul x y)", &[a(), input(&w[..6], &[64, 3], true)]);
    check("(matmul x y)", &[a(), input(&[-3i8; 192], &[64, 3], true)]);
}
