use tensor_engine_core::{DType, ErrorCode, TensorDescriptor, TensorError};
use tensor_engine_ir::{Cardinality, Graph, Limit, Loop, Program, ShapeConstraint, Source, Start};

const EVERY_OPERATOR: &str = "\
(graph
  (per_row t0 Float32)
  (shared t1 Float32 (2 3))
  (per_row t2 UInt32 (2))
  (shared t3 Float64 ())
  (let* ((t4 (scalar Float32 0.1))
         (t5 (scalar Float64 -inf))
         (t6 (scalar Float32 1e-6))
         (t7 (matmul t0 t1))
         (t8 (exp t1))
         (t9 (sqrt t8))
         (t10 (reciprocal t9))
         (t11 (add t10 t4))
         (t12 (mul t11 t11))
         (t13 (reduce_sum t12 1))
         (t14 (softmax t12))
         (t15 (concat t13 t14 1))
         (t16 (slice t15 1 1 3))
         (t17 (reshape t16 (size 0) _ 1))
         (t18 (transpose t17 2 0 1))
         (t19 (gather t1 t2 0))
         (t20 (top_k_values t19 2))
         (t21 (top_k_indices t19 1)))
    (output t18 t21 t7 t18)))
";

fn error(text: &str) -> TensorError {
    text.parse::<Graph>().unwrap_err()
}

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
fn operators_nest_and_names_are_reused() {
    let text = "\r\n; a classifier\n(graph (shared weights Float32 (3 2)) ; two classes\r\n\
                \t(shared bias Float32(2))(per_row features Float32)\n\
                (let* ((scores (add (matmul features weights) bias)))\n\
                (output (softmax scores) (top_k_indices scores 1)))) ; end\n";
    let graph: Graph = text.parse().unwrap();
    let expected = "\
(graph
  (shared t0 Float32 (3 2))
  (shared t1 Float32 (2))
  (per_row t2 Float32)
  (let* ((t3 (matmul t2 t0))
         (t4 (add t3 t1))
         (t5 (softmax t4))
         (t6 (top_k_indices t4 1)))
    (output t5 t6)))
";
    assert_eq!(graph.to_string(), expected);
    let without_let = "(graph (per_row x Float32) (output (exp x)))";
    assert!(without_let.parse::<Graph>().is_ok());
}

/// A number takes the dtype of the other operand.
#[test]
fn numbers_are_operands_of_add_and_mul() {
    let text = "(graph (per_row x Float64) (output (add (mul -2 x) 2.5)))";
    let expected = "\
(graph
  (per_row t0 Float64)
  (let* ((t1 (scalar Float64 -2.0))
         (t2 (mul t1 t0))
         (t3 (scalar Float64 2.5))
         (t4 (add t2 t3)))
    (output t4)))
";
    assert_eq!(text.parse::<Graph>().unwrap().to_string(), expected);
}

#[test]
fn errors_name_the_line() {
    use ErrorCode::*;
    for (value, code) in [
        ("(what x)", InvalidGraph),
        ("()", InvalidGraph),
        ("y", InvalidGraph),
        ("2", InvalidGraph),
        ("(exp)", InvalidGraph),
        ("(exp x x)", InvalidGraph),
        ("(exp y)", InvalidGraph),
        ("(exp 1)", InvalidGraph),
        ("(add 1 2)", InvalidGraph),
        ("(add x)", InvalidGraph),
        ("(add i 1)", UnsupportedDType),
        ("(slice x 0 0 -1)", InvalidGraph),
        ("(slice x 0 0 99999999999999999999999)", InvalidGraph),
        ("(scalar Float32 x)", InvalidGraph),
        ("(scalar Float16 1)", UnsupportedDType),
        ("(scalar UInt32 1)", UnsupportedDType),
        ("(reshape x ?)", InvalidGraph),
        ("(reshape x (axis 0))", InvalidGraph),
        ("(reshape x 5)", ShapeMismatch),
        ("(reshape x 6 1 1 1 1 1 1 1 1)", UnsupportedRank),
        ("(matmul\nx x)", ShapeMismatch),
    ] {
        let text = format!(
            "(graph (per_row x Float32 (2 3)) (per_row i UInt32)\n(let* ((z\n{value}\n))\n(output z)))"
        );
        let error = error(&text);
        assert_eq!(error.code(), code, "{value}: {error}");
        assert!(error.message().starts_with("line 3: "), "{value}: {error}");
    }
    let nested = |depth| {
        let (open, close) = ("(exp ".repeat(depth), ")".repeat(depth));
        format!("(graph (per_row x Float32) (output {open}x{close}))")
    };
    assert!(nested(100).parse::<Graph>().is_ok());
    assert_eq!(error(&nested(101)).code(), InvalidGraph);
    assert_eq!(error(&nested(1_000_000)).code(), InvalidGraph);
}

#[test]
fn structure_is_checked() {
    for text in [
        "",
        "graph",
        "tensor-graph 1\ninput Float32 per_row unknown\nexp 0\noutput 1",
        "(graph)",
        "(graph (output))",
        "(graph (input x Float32) (output (exp x)))",
        "(graph (per_row x) (output (exp x)))",
        "(graph (per_row x Float32) (output x))",
        "(graph (per_row x Float32) (output (exp x))",
        "(graph (per_row x Float32) (output (exp x))))",
        "(graph (per_row x Float32) (output (exp x)) (output (exp x)))",
        "(graph (per_row x Float32) (let* ((y (exp x)))))",
        "(graph (per_row x Float32) (let* ((y (exp y))) (output y)))",
        "(graph (per_row x Float32) (let* ((x (exp x))) (output x)))",
        "(graph (per_row x Float32) (let* ((2 (exp x))) (output 2)))",
        "(graph (per_row x Float32) (let* ((inf (exp x))) (output inf)))",
        "(graph (per_row ( Float32) (output (exp x)))",
    ] {
        let error = error(text);
        // A missing dtype is reported as an unknown one.
        let expected = if text.contains("(per_row x) ") {
            ErrorCode::UnsupportedDType
        } else {
            ErrorCode::InvalidGraph
        };
        assert_eq!(error.code(), expected, "{text}: {error}");
    }
    let error = error("(graph (shared x Float32 (1 1 1 1 1 1 1 1 1)) (output (exp x)))");
    assert_eq!(error.code(), ErrorCode::UnsupportedRank);
}

#[test]
fn slices_depend_on_the_sizes_of_inputs() {
    let text = "\
(graph
  (per_row t0 Float32)
  (per_row t1 UInt32)
  (let* ((t2 (slice t0 0 (sub (size t1 0) 1) (add (size t0 1) 2)))
         (t3 (contains t1 t1)))
    (output t2 t3)))
";
    let graph: Graph = text.parse().unwrap();
    assert_eq!(graph.to_string(), text);
    let resolve = |rows, len| {
        let x = TensorDescriptor::new(DType::Float32, [rows, 3]);
        let indices = TensorDescriptor::new(DType::UInt32, [len]);
        let resolved = graph.resolve(&[x, indices]);
        resolved.map(|resolved| resolved.output_descriptors()[0].shape.clone())
    };
    assert_eq!(resolve(9, 5).unwrap(), [5, 3]);
    assert_eq!(resolve(9, 6).unwrap_err().code(), ErrorCode::ShapeMismatch);
    assert_eq!(resolve(9, 0).unwrap_err().code(), ErrorCode::ShapeMismatch);

    for value in [
        "(slice x 0 (size y 0) 1)",
        "(slice x 0 (size (exp x) 0) 1)",
        "(slice x 0 (mul 1 1) 1)",
        "(slice x 0 (add 1) 1)",
    ] {
        let text = format!("(graph (per_row x Float32) (let* ((y (exp x))) (output {value})))");
        assert_eq!(error(&text).code(), ErrorCode::InvalidGraph, "{value}");
    }
}

#[test]
fn a_loop_describes_its_steps() {
    let text = "(graph (per_row n UInt32) (shared w Float32) (per_row x Float32)
      (loop n ((a x) (b x))
        (let* ((c (matmul a w))) (next c a) (until (contains n n)) (collect c (exp b)))))";
    let program: Program = text.parse().unwrap();
    assert_eq!(program.input_count(), 2);
    assert_eq!(program.graph.inputs().len(), 5);
    assert_eq!(program.graph.outputs().len(), 3);
    let expected = Loop {
        limit: Limit::Input(0),
        states: vec![Start::Input(1), Start::Input(1)],
        next: vec![Source::Output(1), Source::Input(2)],
        until: Some(0),
        collect: vec![1, 2],
        collect_every: std::num::NonZeroU32::MIN,
        collect_last: false,
    };
    assert_eq!(program.repeat, Some(expected));
    assert_eq!(error(text).code(), ErrorCode::InvalidGraph);

    let plain: Program = "(graph (per_row x Float32) (output (exp x)))"
        .parse()
        .unwrap();
    assert_eq!((plain.repeat, plain.graph.outputs().len()), (None, 1));

    for body in [
        "loop x ((a x)) (next a) (collect (exp a))",
        "loop -1 ((a x)) (next a) (collect (exp a))",
        "loop 1 ((a w)) (next a) (collect (exp a))",
        "loop 1 ((a (exp x))) (next a) (collect (exp a))",
        "loop 1 ((a x) (b a)) (next a b) (collect (exp a))",
        "loop 1 ((x x)) (next x) (collect (exp x))",
        "loop 1 ((a x)) (next) (collect (exp a))",
        "loop 1 ((a x)) (next i) (collect (exp a))",
        "loop 1 ((a x)) (next w) (collect (exp a))",
        "loop 1 ((a x)) (next a) (collect)",
        "loop 1 ((a x)) (next a) (collect (every 0) (exp a))",
        "loop 1 ((a x)) (next a) (collect (every -1) (exp a))",
        "loop 1 ((a x)) (next a) (collect (every 4294967296) (exp a))",
        "loop 1 ((a x)) (next a) (collect (every 8))",
        "loop 1 ((a x)) (next a) (collect a)",
        "loop 1 ((a x)) (next a)",
        "loop 1 ((a x)) (next a) (until (exp a)) (collect (exp a))",
        "loop 1 ((a x)) (let* ((y (exp a))) (next y)) (collect y)",
        "loop 1 ((a (zeros Float32))) (next a) (collect (exp a))",
        "loop 1 ((a (zeros Float32 (-1)))) (next a) (collect (exp a))",
        "loop 1 ((a (zeros UInt32 (1)))) (next x) (collect (exp x))",
        "loop 1 ((a x)) (next (zeros Float32 (1))) (collect (exp a))",
        "loop 1 ((zeros x)) (next zeros) (collect (zeros Float32 (1)))",
    ] {
        let text =
            format!("(graph (per_row x Float32) (shared w Float32) (per_row i UInt32) ({body}))");
        let error = text.parse::<Program>().unwrap_err();
        assert_eq!(error.code(), ErrorCode::InvalidGraph, "{body}: {error}");
    }
}

#[test]
fn a_state_can_start_with_zeros() {
    let parse = |start: &str| {
        let text = format!(
            "(graph (per_row x Float32)
               (loop 2 ((a {start}) (b x)) (next (concat a b 0) b) (collect (exp b))))"
        );
        text.parse::<Program>()
    };
    let program = parse("(zeros Float32 (0 2))").unwrap();
    assert_eq!(program.input_count(), 1);
    assert_eq!(program.graph.inputs().len(), 3);
    let zeros = TensorDescriptor::new(DType::Float32, [0, 2]);
    assert_eq!(
        program.repeat.unwrap().states,
        vec![Start::Zeros(zeros), Start::Input(0)]
    );

    for (start, code) in [
        ("(zeros Q8_0 (32 32))", ErrorCode::UnsupportedDType),
        (
            "(zeros Float32 (1 1 1 1 1 1 1 1 1))",
            ErrorCode::UnsupportedRank,
        ),
        (
            "(zeros Float32 (18446744073709551615 2))",
            ErrorCode::SizeOverflow,
        ),
    ] {
        assert_eq!(parse(start).unwrap_err().code(), code, "{start}");
    }
}
