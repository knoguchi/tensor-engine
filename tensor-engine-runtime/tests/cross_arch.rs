//! Emit the same CPU operator corpus on each host for ci/cross_arch.py.
#[path = "common/cases.rs"]
mod cases;

use cases::{ROWS, input};
use std::fmt::Write;
use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput};
use tensor_engine_ir::operator_name;
use tensor_engine_runtime::execute;

fn hex(report: &mut String, data: BufferView<'_>) {
    for byte in data.as_slice::<u8>().unwrap() {
        write!(report, "{byte:02x}").unwrap();
    }
}

fn record(report: &mut String, expr: &str, inputs: &[TensorBatch<'_>]) {
    // The planner generates sum_partial. It has no public text syntax.
    let partial = expr == "(sum_partial x)";
    let (graph, types) = cases::graph(if partial { "(reduce_sum x 0)" } else { expr }, inputs);
    let graph = if partial {
        graph.resolve(&types).unwrap().reduction_tiles().unwrap().1
    } else {
        graph
    };
    let g = graph.resolve(&types).unwrap();
    let op = operator_name(graph.node(graph.outputs()[0]));
    let desc = &g.output_descriptors()[0];
    let bytes = desc.byte_size(ROWS).unwrap();
    let mut buf = vec![0u64; bytes.div_ceil(8)];
    execute(
        &g,
        inputs,
        &mut [TensorBatchOutput {
            descriptor: desc.clone(),
            rows: ROWS,
            data: MutableBufferView::from_slice(&mut buf).prefix(bytes),
        }],
    )
    .unwrap_or_else(|e| panic!("{expr} {types:?}: {e}"));

    write!(report, "{op}\t{expr}\t{ROWS}").unwrap();
    for x in inputs {
        let d = &x.descriptor;
        write!(
            report,
            "|{:?}:{:?}:{:?}:{}:",
            d.dtype, d.encoding, d.shape, x.is_constant
        )
        .unwrap();
        hex(report, x.data);
    }
    write!(
        report,
        "\t{:?}\t{:?}\t{:?}\t",
        desc.dtype, desc.encoding, desc.shape
    )
    .unwrap();
    hex(report, BufferView::from_slice(&buf).subview(0, bytes));
    report.push('\n');
}

#[test]
fn cpu_operators() {
    let mut report = String::new();
    let mut check = |expr: &str, inputs: &[TensorBatch<'_>]| record(&mut report, expr, inputs);
    cases::matrix(&mut check);
    for name in ["scatter", "scatter_add"] {
        check(
            &format!("({name} x y z 0)"),
            &[
                input(&[2f32, 16777216., 4., 5.], &[4], true),
                input(&[1u32, 4, 1, u32::MAX, 3, 1, 0, 1, 2, 3, 2, 0], &[6], false),
                input(&[1f32, 99., -16777216., 99., 7., 3.], &[6], true),
            ],
        );
    }
    let pixels = (0..ROWS * 2 * 5 * 7)
        .map(|i| (i % 17) as f32 / 13.)
        .collect::<Vec<_>>();
    check(
        "(conv2d x y 1 0 0 2 2 1 1 2 2)",
        &[
            input(&pixels, &[2, 5, 7], false),
            input(
                &[1f32, -2., 0.5, 3., -1., 0., 4., 0.25],
                &[2, 1, 2, 2],
                true,
            ),
        ],
    );

    macro_rules! boundaries {
        ($t:ty) => {{
            let (lo, hi) = (<$t>::MIN, <$t>::MAX);
            let data = [hi, hi, lo, lo, 1, 2, hi, lo];
            for expr in [
                "(add x x)",
                "(mul x x)",
                "(matmul x x)",
                "(reduce_sum x 1)",
                "(sum_partial x)",
            ] {
                check(expr, &[input(&data, &[2, 2], false)]);
            }
        }};
    }
    boundaries!(i8);
    boundaries!(u8);
    boundaries!(i16);
    boundaries!(u16);
    boundaries!(i32);
    boundaries!(u32);
    boundaries!(i64);
    boundaries!(u64);

    macro_rules! floats {
        ($t:ty) => {{
            let data: [$t; 12] = [
                <$t>::NAN,
                <$t>::INFINITY,
                <$t>::NEG_INFINITY,
                0.,
                -0.,
                -1.,
                1.,
                0.25,
                -0.5,
                1.75,
                3.,
                2.,
            ];
            let x = || input(&data, &[2, 3], false);
            check(&format!("(scalar {:?} 0.25)", x().descriptor.dtype), &[]);
            for op in [
                "abs",
                "exp",
                "sqrt",
                "reciprocal",
                "softmax",
                "cumulative_sum",
                "cumulative_min",
                "cumulative_max",
            ] {
                check(&format!("({op} x)"), &[x()]);
            }
            for op in ["reduce_sum", "reduce_min", "reduce_max", "reduce_prod"] {
                check(&format!("({op} x 1)"), &[x()]);
            }
            for op in ["add", "sub", "mul", "max", "min", "less", "equal", "keep"] {
                check(
                    &format!("({op} x y)"),
                    &[x(), input(&[1 as $t, 0 as $t, -1.0 as $t], &[3], true)],
                );
            }
            for target in DType::ALL {
                check(&format!("(convert x {target:?})"), &[x()]);
            }
            for op in ["top_k_values", "top_k_indices"] {
                check(&format!("({op} x 2)"), &[x()]);
            }
            // Non-dyadic operands, vector lanes and a column remainder.
            let values = |n| {
                (0..n)
                    .map(|i| ((i * 13 % 37) as $t - 18.) / 19.)
                    .collect::<Vec<_>>()
            };
            check(
                "(matmul x y)",
                &[
                    input(&values(ROWS * 43 * 65), &[43, 65], false),
                    input(&values(65 * 17), &[65, 17], true),
                ],
            );
        }};
    }
    floats!(f32);
    floats!(f64);
    if let Some(path) = std::env::var_os("TE_CPU_REPORT") {
        std::fs::write(path, report).unwrap();
    }
}
