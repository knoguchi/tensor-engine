//! The element types that each operator accepts, as documented.

use tensor_engine_ir::Graph;

/// The columns of the table. The other integers are like `UInt8`.
const TYPES: [&str; 8] = [
    "Float32", "Float64", "UInt32", "Int8", "UInt8", "Q8_0", "Float16", "BFloat16",
];
const LIKE_UINT8: [&str; 5] = ["Int16", "Int32", "Int64", "UInt16", "UInt64"];

/// Expressions of `x`, which has the type of the column.
const OPERATORS: &[(&str, &[&str])] = &[
    (
        "`slice`, `reshape`, `transpose`, `concat`",
        &[
            "(slice x 0 0 1)",
            "(reshape x _)",
            "(transpose x 1 0)",
            "(concat x x 0)",
        ],
    ),
    ("`gather`", &["(gather x i 0)"]),
    (
        "`convert`, from and to",
        &[
            "(convert x Float32)",
            "(convert x Float64)",
            "(convert x UInt32)",
            "(convert x Int8)",
            "(convert x UInt8)",
            "(convert x Int16)",
            "(convert x Int32)",
            "(convert x Int64)",
            "(convert x UInt16)",
            "(convert x UInt64)",
            "(to_uint32 x)",
        ],
    ),
    ("`dequantize`", &["(dequantize x)"]),
    (
        "`add`, `mul`, `reduce_sum`",
        &["(add x x)", "(mul x x)", "(reduce_sum x 0)"],
    ),
    (
        "Other arithmetic, comparisons, reductions, cumulative operators, `softmax`, `top_k`",
        &[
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
            "(top_k_values x 1)",
            "(top_k_indices x 1)",
        ],
    ),
    (
        "`scatter`, `scatter_add` data and updates",
        &[
            "(scatter x i f 0)",
            "(scatter f i x 0)",
            "(scatter_add x i f 0)",
            "(scatter_add f i x 0)",
        ],
    ),
    ("`conv2d`", &["(conv2d x x)"]),
    ("Same-storage `matmul`", &["(matmul x x)"]),
    ("`matmul`, `Float32` on the left", &["(matmul f x)"]),
    ("`matmul`, `Float64` on the left", &["(matmul d x)"]),
    (
        "`contains` and indices of `gather`, `scatter`, `scatter_add`",
        &[
            "(contains x x)",
            "(gather f x 0)",
            "(scatter f x f 0)",
            "(scatter_add f x f 0)",
        ],
    ),
];

fn accepts(expression: &str, dtype: &str) -> bool {
    let graph = format!(
        "(graph (per_row x {dtype}) (per_row f Float32) (per_row d Float64) (per_row i UInt32)
            (output {expression}))"
    );
    graph.parse::<Graph>().is_ok()
}

/// Operators in one row of the table must agree, so that nobody has to remember
/// exceptions.
#[test]
fn the_documented_types_are_accepted() {
    let mut table = format!(
        "| Operators | {} |\n",
        TYPES.map(|t| format!("`{t}`")).join(" | ")
    );
    table += &format!("| --- |{}\n", " :---: |".repeat(TYPES.len()));
    for (name, expressions) in OPERATORS {
        let cells = TYPES.map(|dtype| {
            let accepted = accepts(expressions[0], dtype);
            for expression in *expressions {
                assert_eq!(
                    accepts(expression, dtype),
                    accepted,
                    "{expression} of {dtype}"
                );
            }
            if dtype == "UInt8" {
                for expression in *expressions {
                    for other in LIKE_UINT8 {
                        assert_eq!(
                            accepts(expression, other),
                            accepted,
                            "{expression} of {other}"
                        );
                    }
                }
            }
            if accepted { "yes" } else { "" }
        });
        table += &format!("| {name} | {} |\n", cells.join(" | "));
    }
    let guide = include_str!("../docs/graph-language.md");
    assert!(
        guide.contains(&table),
        "docs/graph-language.md needs this table:\n{table}"
    );
}

#[test]
fn conversions_have_one_form() {
    let printed = |body: &str| {
        let text = format!("(graph (per_row x Int8) (output {body}))");
        text.parse::<Graph>().unwrap().to_string()
    };
    assert_eq!(printed("(convert x Float32)"), printed("(dequantize x)"));
    assert_eq!(printed("(convert x UInt32)"), printed("(to_uint32 x)"));
    let text = printed("(convert x UInt8)");
    assert!(text.contains("convert"), "{text}");
    assert_eq!(text.parse::<Graph>().unwrap().to_string(), text);
}

#[test]
fn blocks_are_not_converted_one_by_one() {
    assert!(!accepts("(convert f Q8_0)", "Float32"));
}

#[test]
fn half_storage_is_explicit_and_round_trips() {
    for t in ["Float16", "BFloat16"] {
        let text = format!(
            "(graph (per_row x {t}) (shared w Float32) (output (matmul x w) (dequantize x)))"
        );
        let printed = text.parse::<Graph>().unwrap().to_string();
        assert!(printed.contains(t));
        assert_eq!(printed.parse::<Graph>().unwrap().to_string(), printed);
        assert!(!accepts("(matmul x d)", t));
        assert!(!accepts("(add x f)", t));
    }
}
