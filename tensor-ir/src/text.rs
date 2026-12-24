//! Text form of a graph, defined in `docs/TENSOR_IR_SPEC.md`, section 7.

use std::fmt;
use std::str::{FromStr, SplitWhitespace};

use tensor_core::{DType, ErrorCode, TensorError};

use crate::{
    BinaryOp, Cardinality, Dim, Graph, GraphBuilder, MAX_RANK, Node, ShapeConstraint, TensorType,
    UnaryOp, ValueId,
};

const HEADER: &str = "tensor-graph 1";

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{HEADER}")?;
        for (id, node) in self.nodes() {
            write!(f, "{}", name(node))?;
            for operand in node.operands() {
                write!(f, " {}", operand.index())?;
            }
            match node {
                Node::Input { .. } => {
                    let ty = self.value_type(id);
                    let cardinality = match self.cardinality(id) {
                        Cardinality::PerRow => "per_row",
                        Cardinality::Shared => "shared",
                    };
                    write!(f, " {:?} {cardinality}", ty.dtype)?;
                    match &ty.shape {
                        ShapeConstraint::Unknown => write!(f, " unknown")?,
                        ShapeConstraint::Fixed(shape) => {
                            write!(f, " fixed")?;
                            write_all(f, shape)?;
                        }
                    }
                }
                // `{:?}` gives the digits that identify the value.
                Node::Scalar { dtype, value } => write!(f, " {dtype:?} {value:?}")?,
                Node::ReduceSum { axis, .. }
                | Node::Concat { axis, .. }
                | Node::Gather { axis, .. } => write!(f, " {axis}")?,
                Node::Slice {
                    axis, start, len, ..
                } => write!(f, " {axis} {start} {len}")?,
                Node::Reshape { dims, .. } => {
                    for dim in dims {
                        match dim {
                            Dim::Fixed(size) => write!(f, " {size}")?,
                            Dim::Same(axis) => write!(f, " ={axis}")?,
                            Dim::Infer => write!(f, " _")?,
                        }
                    }
                }
                Node::Transpose { permutation, .. } => write_all(f, permutation)?,
                Node::TopKValues { k, .. } | Node::TopKIndices { k, .. } => write!(f, " {k}")?,
                Node::MatMul { .. }
                | Node::Unary { .. }
                | Node::Binary { .. }
                | Node::Softmax { .. }
                | Node::Dequantize { .. } => {}
            }
            writeln!(f)?;
        }
        write!(f, "output")?;
        for output in self.outputs() {
            write!(f, " {}", output.index())?;
        }
        writeln!(f)
    }
}

fn write_all(f: &mut fmt::Formatter<'_>, values: &[usize]) -> fmt::Result {
    values.iter().try_for_each(|value| write!(f, " {value}"))
}

fn name(node: &Node) -> &'static str {
    match node {
        Node::Input { .. } => "input",
        Node::Scalar { .. } => "scalar",
        Node::MatMul { .. } => "matmul",
        Node::Unary { op, .. } => match op {
            UnaryOp::Exp => "exp",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Reciprocal => "reciprocal",
        },
        Node::Binary { op, .. } => match op {
            BinaryOp::Add => "add",
            BinaryOp::Mul => "mul",
        },
        Node::ReduceSum { .. } => "reduce_sum",
        Node::Softmax { .. } => "softmax",
        Node::Concat { .. } => "concat",
        Node::Slice { .. } => "slice",
        Node::Reshape { .. } => "reshape",
        Node::Transpose { .. } => "transpose",
        Node::Gather { .. } => "gather",
        Node::Dequantize { .. } => "dequantize",
        Node::TopKValues { .. } => "top_k_values",
        Node::TopKIndices { .. } => "top_k_indices",
    }
}

impl FromStr for Graph {
    type Err = TensorError;

    /// Checks the graph like [`GraphBuilder`] does. Errors name the line.
    fn from_str(text: &str) -> Result<Self, TensorError> {
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(index, line)| (index + 1, line.split('#').next().unwrap_or("").trim()))
            .filter(|(_, line)| !line.is_empty());
        if lines.next().map(|(_, line)| line) != Some(HEADER) {
            return Err(invalid(format!("graph does not start with \"{HEADER}\"")));
        }

        let mut builder = GraphBuilder::new();
        let mut outputs = None;
        for (number, line) in lines {
            if outputs.is_some() {
                return Err(invalid(format!("line {number}: nothing may follow output")));
            }
            outputs = parse_line(&mut builder, line).map_err(|error| {
                TensorError::new(error.code(), format!("line {number}: {}", error.message()))
            })?;
        }
        builder.finish(outputs.ok_or_else(|| invalid("graph has no output".to_owned()))?)
    }
}

/// Adds a value to the graph, or returns the outputs.
fn parse_line(builder: &mut GraphBuilder, line: &str) -> Result<Option<Vec<ValueId>>, TensorError> {
    let mut words = Words(line.split_whitespace());
    let name = words.next()?;
    let node = match name {
        "output" => return words.rest(Words::value).map(Some),
        "input" => {
            let dtype = words.dtype()?;
            let cardinality = match words.next()? {
                "per_row" => Cardinality::PerRow,
                "shared" => Cardinality::Shared,
                other => return Err(invalid(format!("unknown cardinality {other}"))),
            };
            let shape = match words.next()? {
                "unknown" => ShapeConstraint::Unknown,
                "fixed" => ShapeConstraint::Fixed(words.rest(Words::number)?),
                other => return Err(invalid(format!("unknown shape {other}"))),
            };
            words.end()?;
            if let ShapeConstraint::Fixed(shape) = &shape
                && shape.len() > MAX_RANK
            {
                return Err(TensorError::new(
                    ErrorCode::UnsupportedRank,
                    format!("rank {} is above {MAX_RANK}", shape.len()),
                ));
            }
            builder.input(TensorType { dtype, shape }, cardinality);
            return Ok(None);
        }
        "scalar" => Node::Scalar {
            dtype: words.dtype()?,
            value: words.number()?,
        },
        "matmul" => Node::MatMul {
            lhs: words.value()?,
            rhs: words.value()?,
        },
        "exp" | "sqrt" | "reciprocal" => Node::Unary {
            op: match name {
                "exp" => UnaryOp::Exp,
                "sqrt" => UnaryOp::Sqrt,
                _ => UnaryOp::Reciprocal,
            },
            input: words.value()?,
        },
        "add" | "mul" => Node::Binary {
            op: match name {
                "add" => BinaryOp::Add,
                _ => BinaryOp::Mul,
            },
            lhs: words.value()?,
            rhs: words.value()?,
        },
        "reduce_sum" => Node::ReduceSum {
            input: words.value()?,
            axis: words.number()?,
        },
        "softmax" => Node::Softmax {
            input: words.value()?,
        },
        "concat" => Node::Concat {
            lhs: words.value()?,
            rhs: words.value()?,
            axis: words.number()?,
        },
        "slice" => Node::Slice {
            input: words.value()?,
            axis: words.number()?,
            start: words.number()?,
            len: words.number()?,
        },
        "reshape" => Node::Reshape {
            input: words.value()?,
            dims: words.rest(Words::dim)?,
        },
        "transpose" => Node::Transpose {
            input: words.value()?,
            permutation: words.rest(Words::number)?,
        },
        "gather" => Node::Gather {
            input: words.value()?,
            indices: words.value()?,
            axis: words.number()?,
        },
        "dequantize" => Node::Dequantize {
            input: words.value()?,
        },
        "top_k_values" => Node::TopKValues {
            input: words.value()?,
            k: words.number()?,
        },
        "top_k_indices" => Node::TopKIndices {
            input: words.value()?,
            k: words.number()?,
        },
        other => return Err(invalid(format!("unknown operator {other}"))),
    };
    words.end()?;
    builder.operator(node)?;
    Ok(None)
}

struct Words<'a>(SplitWhitespace<'a>);

impl<'a> Words<'a> {
    fn next(&mut self) -> Result<&'a str, TensorError> {
        self.0
            .next()
            .ok_or_else(|| invalid("line is too short".to_owned()))
    }

    fn end(&mut self) -> Result<(), TensorError> {
        match self.0.next() {
            None => Ok(()),
            Some(word) => Err(invalid(format!("unexpected {word}"))),
        }
    }

    fn rest<T>(
        &mut self,
        parse: impl Fn(&mut Self) -> Result<T, TensorError>,
    ) -> Result<Vec<T>, TensorError> {
        let mut values = Vec::new();
        while self.0.clone().next().is_some() {
            values.push(parse(self)?);
        }
        Ok(values)
    }

    fn number<T: FromStr>(&mut self) -> Result<T, TensorError> {
        let word = self.next()?;
        parse_number(word)
    }

    fn value(&mut self) -> Result<ValueId, TensorError> {
        self.number().map(ValueId::new)
    }

    fn dtype(&mut self) -> Result<DType, TensorError> {
        match self.next()? {
            "Float32" => Ok(DType::Float32),
            "Float64" => Ok(DType::Float64),
            "UInt32" => Ok(DType::UInt32),
            "Q8_0" => Ok(DType::Q8_0),
            "Int8" => Ok(DType::Int8),
            other => Err(TensorError::new(
                ErrorCode::UnsupportedDType,
                format!("unknown dtype {other}"),
            )),
        }
    }

    fn dim(&mut self) -> Result<Dim, TensorError> {
        let word = self.next()?;
        match word.strip_prefix('=') {
            Some(axis) => parse_number(axis).map(Dim::Same),
            None if word == "_" => Ok(Dim::Infer),
            None => parse_number(word).map(Dim::Fixed),
        }
    }
}

fn parse_number<T: FromStr>(word: &str) -> Result<T, TensorError> {
    word.parse()
        .map_err(|_| invalid(format!("{word} is not a valid number")))
}

fn invalid(message: String) -> TensorError {
    TensorError::new(ErrorCode::InvalidGraph, message)
}
