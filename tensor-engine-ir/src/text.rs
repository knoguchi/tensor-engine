//! Parsing and formatting graphs as S-expressions.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use tensor_engine_core::{DType, ErrorCode, TensorError};

use crate::{
    BinaryOp, Cardinality, Dim, Graph, GraphBuilder, MAX_RANK, Node, ShapeConstraint, TensorType,
    UnaryOp, ValueId,
};

/// How deep expressions can be nested. Reading is recursive, so this bounds
/// the stack that untrusted text can use.
const MAX_DEPTH: usize = 100;

/// Every operator gets a name, `t` and a number. Inputs come first.
impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (inputs, operators): (Vec<_>, Vec<_>) = self
            .nodes()
            .partition(|(_, node)| matches!(node, Node::Input { .. }));
        let mut numbers = vec![0; inputs.len() + operators.len()];
        for (number, (id, _)) in inputs.iter().chain(&operators).enumerate() {
            numbers[id.index()] = number;
        }
        let number = |id: ValueId| numbers[id.index()];

        write!(f, "(graph")?;
        for &(id, _) in &inputs {
            let ty = self.value_type(id);
            let cardinality = match self.cardinality(id) {
                Cardinality::PerRow => "per_row",
                Cardinality::Shared => "shared",
            };
            write!(f, "\n  ({cardinality} t{} {:?}", number(id), ty.dtype)?;
            if let ShapeConstraint::Fixed(shape) = &ty.shape {
                let sizes: Vec<String> = shape.iter().map(usize::to_string).collect();
                write!(f, " ({})", sizes.join(" "))?;
            }
            write!(f, ")")?;
        }
        for (index, &(id, node)) in operators.iter().enumerate() {
            let start = if index == 0 { "  (let* (" } else { "         " };
            write!(f, "\n{start}(t{} ({}", number(id), name(node))?;
            for operand in node.operands() {
                write!(f, " t{}", number(operand))?;
            }
            write_parameters(f, node)?;
            write!(f, "))")?;
        }
        write!(f, ")\n    (output")?;
        for &output in self.outputs() {
            write!(f, " t{}", number(output))?;
        }
        writeln!(f, ")))")
    }
}

fn write_parameters(f: &mut fmt::Formatter<'_>, node: &Node) -> fmt::Result {
    match node {
        // `{:?}` gives the digits that identify the value.
        Node::Scalar { dtype, value } => write!(f, " {dtype:?} {value:?}"),
        Node::RmsNorm { epsilon, .. } => write!(f, " {epsilon:?}"),
        Node::ReduceSum { axis, .. } | Node::Concat { axis, .. } | Node::Gather { axis, .. } => {
            write!(f, " {axis}")
        }
        Node::Slice {
            axis, start, len, ..
        } => write!(f, " {axis} {start} {len}"),
        Node::Reshape { dims, .. } => dims.iter().try_for_each(|dim| match dim {
            Dim::Fixed(size) => write!(f, " {size}"),
            Dim::Same(axis) => write!(f, " (size {axis})"),
            Dim::Infer => write!(f, " _"),
        }),
        Node::Transpose { permutation, .. } => {
            permutation.iter().try_for_each(|axis| write!(f, " {axis}"))
        }
        Node::TopKValues { k, .. } | Node::TopKIndices { k, .. } => write!(f, " {k}"),
        Node::Input { .. }
        | Node::MatMul { .. }
        | Node::Unary { .. }
        | Node::Binary { .. }
        | Node::Softmax { .. }
        | Node::SiluMul { .. }
        | Node::Rope { .. }
        | Node::Attention { .. }
        | Node::SoftmaxWeightedSum { .. }
        | Node::Dequantize { .. } => Ok(()),
    }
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
        Node::RmsNorm { .. } => "rms_norm",
        Node::SiluMul { .. } => "silu_mul",
        Node::Rope { .. } => "rope",
        Node::Attention { .. } => "attention",
        Node::Concat { .. } => "concat",
        Node::Slice { .. } => "slice",
        Node::Reshape { .. } => "reshape",
        Node::Transpose { .. } => "transpose",
        Node::Gather { .. } => "gather",
        Node::Dequantize { .. } => "dequantize",
        Node::TopKValues { .. } => "top_k_values",
        Node::TopKIndices { .. } => "top_k_indices",
        Node::SoftmaxWeightedSum { .. } => "softmax_weighted_sum",
    }
}

impl FromStr for Graph {
    type Err = TensorError;

    /// Checks the graph like [`GraphBuilder`] does. Errors name the line.
    fn from_str(text: &str) -> Result<Self, TensorError> {
        let mut parser = Parser {
            tokens: tokens(text),
            position: 0,
            line: 1,
            builder: GraphBuilder::new(),
            names: HashMap::new(),
        };
        let outputs = parser.graph().map_err(|error| {
            let message = format!("line {}: {}", parser.line, error.message());
            TensorError::new(error.code(), message)
        })?;
        parser.builder.finish(outputs)
    }
}

struct Token<'a> {
    text: &'a str,
    line: usize,
}

/// Parentheses and the words between them. A comment goes from `;` to the end
/// of the line.
fn tokens(text: &str) -> Vec<Token<'_>> {
    let mut tokens = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let mut rest = line.split(';').next().unwrap_or("").trim_start();
        while !rest.is_empty() {
            let is_end = |c: char| c.is_whitespace() || c == '(' || c == ')';
            let len = match rest.find(is_end) {
                Some(0) => 1,
                Some(end) => end,
                None => rest.len(),
            };
            let (text, after) = rest.split_at(len);
            tokens.push(Token {
                text,
                line: index + 1,
            });
            rest = after.trim_start();
        }
    }
    tokens
}

struct Parser<'a> {
    tokens: Vec<Token<'a>>,
    position: usize,
    /// The line that an error is reported for.
    line: usize,
    builder: GraphBuilder,
    names: HashMap<&'a str, ValueId>,
}

/// A number becomes a constant when the other operand gives its dtype.
enum Operand {
    Value(ValueId),
    Number(f64),
}

impl<'a> Parser<'a> {
    fn graph(&mut self) -> Result<Vec<ValueId>, TensorError> {
        self.expect("(")?;
        self.expect("graph")?;
        let outputs = loop {
            self.expect("(")?;
            match self.next()? {
                "shared" => self.input(Cardinality::Shared)?,
                "per_row" => self.input(Cardinality::PerRow)?,
                "let*" => {
                    self.expect("(")?;
                    while !self.skip(")") {
                        self.expect("(")?;
                        let name = self.next()?;
                        let value = self.value(0)?;
                        self.define(name, value)?;
                        self.expect(")")?;
                    }
                    self.expect("(")?;
                    self.expect("output")?;
                    let outputs = self.outputs()?;
                    self.expect(")")?;
                    break outputs;
                }
                "output" => break self.outputs()?,
                other => {
                    let message =
                        format!("expected shared, per_row, let*, or output instead of {other}");
                    return Err(invalid(message));
                }
            }
        };
        self.expect(")")?;
        match self.tokens.get(self.position) {
            None => Ok(outputs),
            Some(token) => {
                self.line = token.line;
                Err(invalid(format!("{} after the graph", token.text)))
            }
        }
    }

    fn outputs(&mut self) -> Result<Vec<ValueId>, TensorError> {
        self.rest(|parser| parser.value(0))
    }

    fn input(&mut self, cardinality: Cardinality) -> Result<(), TensorError> {
        let name = self.next()?;
        let dtype = self.dtype()?;
        let shape = if self.skip("(") {
            ShapeConstraint::Fixed(self.rest(Self::number)?)
        } else {
            ShapeConstraint::Unknown
        };
        self.expect(")")?;
        if let ShapeConstraint::Fixed(shape) = &shape
            && shape.len() > MAX_RANK
        {
            return Err(TensorError::new(
                ErrorCode::UnsupportedRank,
                format!("rank {} is above {MAX_RANK}", shape.len()),
            ));
        }
        let value = self.builder.input(TensorType { dtype, shape }, cardinality);
        self.define(name, value)
    }

    fn define(&mut self, name: &'a str, value: ValueId) -> Result<(), TensorError> {
        if !name.starts_with(|c: char| c.is_alphabetic() || c == '_') || name.parse::<f64>().is_ok()
        {
            return Err(invalid(format!("{name} is not a valid name")));
        }
        match self.names.insert(name, value) {
            None => Ok(()),
            Some(_) => Err(invalid(format!("{name} is defined twice"))),
        }
    }

    fn value(&mut self, depth: usize) -> Result<ValueId, TensorError> {
        match self.operand(depth)? {
            Operand::Value(value) => Ok(value),
            Operand::Number(number) => Err(invalid(format!(
                "{number} has no type, write (scalar Float32 {number})"
            ))),
        }
    }

    /// A name, an operator in parentheses, or a number.
    fn operand(&mut self, depth: usize) -> Result<Operand, TensorError> {
        let word = self.next()?;
        if word == "(" {
            return self.operator(depth).map(Operand::Value);
        }
        if let Some(&value) = self.names.get(word) {
            return Ok(Operand::Value(value));
        }
        match word.parse() {
            Ok(number) => Ok(Operand::Number(number)),
            Err(_) if word == ")" => Err(invalid("an operand is missing".to_owned())),
            Err(_) => Err(invalid(format!("{word} is not defined"))),
        }
    }

    /// Reads what follows the opening parenthesis.
    fn operator(&mut self, depth: usize) -> Result<ValueId, TensorError> {
        if depth == MAX_DEPTH {
            let message = format!("more than {MAX_DEPTH} nested operators");
            return Err(invalid(message));
        }
        let depth = depth + 1;
        let name = self.next()?;
        let line = self.line;
        let node = match name {
            "scalar" => Node::Scalar {
                dtype: self.dtype()?,
                value: self.number()?,
            },
            "matmul" => Node::MatMul {
                lhs: self.value(depth)?,
                rhs: self.value(depth)?,
            },
            "exp" | "sqrt" | "reciprocal" => Node::Unary {
                op: match name {
                    "exp" => UnaryOp::Exp,
                    "sqrt" => UnaryOp::Sqrt,
                    _ => UnaryOp::Reciprocal,
                },
                input: self.value(depth)?,
            },
            "add" | "mul" => {
                let operands = (self.operand(depth)?, self.operand(depth)?);
                let (lhs, rhs) = match operands {
                    (Operand::Value(lhs), Operand::Value(rhs)) => (lhs, rhs),
                    (Operand::Value(lhs), Operand::Number(rhs)) => (lhs, self.constant(rhs, lhs)?),
                    (Operand::Number(lhs), Operand::Value(rhs)) => (self.constant(lhs, rhs)?, rhs),
                    (Operand::Number(_), Operand::Number(_)) => {
                        return Err(invalid(format!("both operands of {name} are numbers")));
                    }
                };
                let op = match name {
                    "add" => BinaryOp::Add,
                    _ => BinaryOp::Mul,
                };
                Node::Binary { op, lhs, rhs }
            }
            "reduce_sum" => Node::ReduceSum {
                input: self.value(depth)?,
                axis: self.number()?,
            },
            "softmax" => Node::Softmax {
                input: self.value(depth)?,
            },
            "rms_norm" => Node::RmsNorm {
                input: self.value(depth)?,
                weight: self.value(depth)?,
                epsilon: self.number()?,
            },
            "rope" => Node::Rope {
                input: self.value(depth)?,
                cos: self.value(depth)?,
                sin: self.value(depth)?,
            },
            "silu_mul" => Node::SiluMul {
                gate: self.value(depth)?,
                up: self.value(depth)?,
            },
            "concat" => Node::Concat {
                lhs: self.value(depth)?,
                rhs: self.value(depth)?,
                axis: self.number()?,
            },
            "slice" => Node::Slice {
                input: self.value(depth)?,
                axis: self.number()?,
                start: self.number()?,
                len: self.number()?,
            },
            "reshape" => {
                let input = self.value(depth)?;
                let dims = self.rest(Self::dim)?;
                return self.build(Node::Reshape { input, dims }, line);
            }
            "transpose" => {
                let input = self.value(depth)?;
                let permutation = self.rest(Self::number)?;
                return self.build(Node::Transpose { input, permutation }, line);
            }
            "gather" => Node::Gather {
                input: self.value(depth)?,
                indices: self.value(depth)?,
                axis: self.number()?,
            },
            "dequantize" => Node::Dequantize {
                input: self.value(depth)?,
            },
            "top_k_values" => Node::TopKValues {
                input: self.value(depth)?,
                k: self.number()?,
            },
            "top_k_indices" => Node::TopKIndices {
                input: self.value(depth)?,
                k: self.number()?,
            },
            "softmax_weighted_sum" => {
                // Pairs of scores and values, one pair per block.
                let flat = self.rest(|parser| parser.value(depth))?;
                if flat.is_empty() || flat.len() % 2 != 0 {
                    return Err(invalid(
                        "softmax_weighted_sum takes pairs of scores and values".to_string(),
                    ));
                }
                let blocks = flat
                    .chunks_exact(2)
                    .map(|pair| (pair[0], pair[1]))
                    .collect();
                return self.build(Node::SoftmaxWeightedSum { blocks }, line);
            }
            "attention" => {
                // The query and the mask, then pairs of keys and values, one pair per block.
                let query = self.value(depth)?;
                let mask = self.value(depth)?;
                let flat = self.rest(|parser| parser.value(depth))?;
                if flat.is_empty() || flat.len() % 2 != 0 {
                    return Err(invalid(
                        "attention takes pairs of keys and values".to_string(),
                    ));
                }
                let blocks = flat
                    .chunks_exact(2)
                    .map(|pair| (pair[0], pair[1]))
                    .collect();
                return self.build(
                    Node::Attention {
                        query,
                        mask,
                        blocks,
                    },
                    line,
                );
            }
            other => return Err(invalid(format!("unknown operator {other}"))),
        };
        self.expect(")")?;
        self.build(node, line)
    }

    /// Errors of the operator belong to the line with its name.
    fn build(&mut self, node: Node, line: usize) -> Result<ValueId, TensorError> {
        self.line = line;
        self.builder.operator(node)
    }

    /// A constant of the dtype of `other`.
    fn constant(&mut self, value: f64, other: ValueId) -> Result<ValueId, TensorError> {
        let dtype = self.builder.dtype(other)?;
        self.builder.scalar(dtype, value)
    }

    fn dim(&mut self) -> Result<Dim, TensorError> {
        if self.skip("(") {
            self.expect("size")?;
            let axis = self.number()?;
            self.expect(")")?;
            Ok(Dim::Same(axis))
        } else if self.skip("_") {
            Ok(Dim::Infer)
        } else {
            self.number().map(Dim::Fixed)
        }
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

    fn number<T: FromStr>(&mut self) -> Result<T, TensorError> {
        let word = self.next()?;
        word.parse()
            .map_err(|_| invalid(format!("{word} is not a valid number")))
    }

    /// Everything up to the closing parenthesis.
    fn rest<T>(
        &mut self,
        mut parse: impl FnMut(&mut Self) -> Result<T, TensorError>,
    ) -> Result<Vec<T>, TensorError> {
        let mut values = Vec::new();
        while !self.skip(")") {
            values.push(parse(self)?);
        }
        Ok(values)
    }

    fn next(&mut self) -> Result<&'a str, TensorError> {
        let token = self
            .tokens
            .get(self.position)
            .ok_or_else(|| invalid("the text ends too early".to_owned()))?;
        self.position += 1;
        self.line = token.line;
        Ok(token.text)
    }

    /// Reads the next word if it is this one.
    fn skip(&mut self, word: &str) -> bool {
        let is_next = (self.tokens.get(self.position)).is_some_and(|token| token.text == word);
        if is_next {
            self.position += 1;
        }
        is_next
    }

    fn expect(&mut self, word: &str) -> Result<(), TensorError> {
        match self.next()? {
            next if next == word => Ok(()),
            next => Err(invalid(format!("expected {word} instead of {next}"))),
        }
    }
}

fn invalid(message: String) -> TensorError {
    TensorError::new(ErrorCode::InvalidGraph, message)
}
