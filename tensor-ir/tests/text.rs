use tensor_core::{DType, ErrorCode};
use tensor_ir::{Cardinality, Graph, ShapeConstraint};

const EVERY_OPERATOR: &str = "\
tensor-graph 1
input Float32 per_row unknown
input Float32 shared fixed 2 3
input UInt32 per_row fixed 2
input Float64 shared fixed
scalar Float32 0.1
scalar Float64 -inf
scalar Float32 1e-6
matmul 0 1
exp 1
sqrt 8
reciprocal 9
add 10 4
mul 11 11
reduce_sum 12 1
softmax 12
concat 13 14 1
slice 15 1 1 3
reshape 16 =0 _ 1
transpose 17 2 0 1
gather 1 2 0
top_k_values 19 2
top_k_indices 19 1
output 18 21 7 18
";

#[test]
fn text_round_trips() {
    let graph: Graph = EVERY_OPERATOR.parse().unwrap();
    assert_eq!(graph.to_string(), EVERY_OPERATOR);
    assert_eq!(graph.inputs().len(), 4);
    let scalar = graph.value_type(graph.inputs()[3]);
    assert_eq!(scalar.dtype, DType::Float64);
    assert_eq!(scalar.shape, ShapeConstraint::Fixed(vec![]));
    assert_eq!(graph.cardinality(graph.inputs()[1]), Cardinality::Shared);
    assert_eq!(graph.outputs().len(), 4);
}

#[test]
fn comments_and_blank_lines_are_ignored() {
    let text = "\r\n# a model\n tensor-graph 1 # version\r\n\n\
                input Float32\tper_row unknown # x\r\n  exp 0\noutput 1\n\n# end\n";
    let graph: Graph = text.parse().unwrap();
    assert_eq!(
        graph.to_string(),
        "tensor-graph 1\ninput Float32 per_row unknown\nexp 0\noutput 1\n"
    );
}

#[test]
fn errors_name_the_line() {
    use ErrorCode::*;
    let input = "input Float32 per_row fixed 2 3";
    for (line, code) in [
        ("what 0", InvalidGraph),
        ("exp", InvalidGraph),
        ("exp 0 0", InvalidGraph),
        ("exp 1", InvalidGraph),
        ("exp -1", InvalidGraph),
        ("exp 99999999999999999999999", InvalidGraph),
        ("scalar Float32 x", InvalidGraph),
        ("scalar Float16 1", UnsupportedDType),
        ("scalar UInt32 1", UnsupportedDType),
        ("input Float32 some unknown", InvalidGraph),
        ("input Float32 shared", InvalidGraph),
        ("input Float32 shared unknown 2", InvalidGraph),
        (
            "input Float32 shared fixed 1 1 1 1 1 1 1 1 1",
            UnsupportedRank,
        ),
        ("reshape 0 ?", InvalidGraph),
        ("reshape 0 5", ShapeMismatch),
        ("reshape 0 6 1 1 1 1 1 1 1 1", UnsupportedRank),
        ("matmul 0 0", ShapeMismatch),
        ("output 1", InvalidGraph),
        ("output 0\nexp 0", InvalidGraph),
    ] {
        let text = format!("tensor-graph 1\n{input}\n{line}\noutput 1");
        let error = text.parse::<Graph>().unwrap_err();
        assert_eq!(error.code(), code, "{line}: {error}");
        // Outputs are checked when the graph is complete.
        if line != "output 1" {
            let start = if line.contains('\n') {
                "line 4: "
            } else {
                "line 3: "
            };
            assert!(error.message().starts_with(start), "{line}: {error}");
        }
    }
    for text in [
        "",
        "tensor-graph 2\noutput 0",
        "tensor-graph 1",
        "tensor-graph 1\ninput Float32 per_row unknown\noutput",
        "tensor-graph 1\ninput Float32 per_row unknown\noutput 0",
    ] {
        let error = text.parse::<Graph>().unwrap_err();
        assert_eq!(error.code(), InvalidGraph, "{text}");
    }
}
