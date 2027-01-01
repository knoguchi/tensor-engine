//! Parsing and formatting graphs as S-expressions.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use tensor_engine_core::{DType, Encoding, ErrorCode, TensorDescriptor, TensorError};

use crate::{
    BinaryOp, Cardinality, Conv2d, CumulativeOp, Dim, Extent, Graph, GraphBuilder, Limit, Loop,
    MAX_RANK, Node, Program, ReduceOp, ShapeConstraint, Source, Start, TensorType, UnaryOp,
    ValueId,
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
            write!(f, "\n  ({cardinality} t{} ", number(id))?;
            // The name of an encoding implies the type of the elements.
            match ty.encoding {
                Encoding::Plain => write!(f, "{:?}", ty.dtype)?,
                encoding => write!(f, "{encoding:?}")?,
            }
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
            write_parameters(f, node, &number)?;
            write!(f, "))")?;
        }
        write!(f, ")\n    (output")?;
        for &output in self.outputs() {
            write!(f, " t{}", number(output))?;
        }
        writeln!(f, ")))")
    }
}

fn write_extent(
    f: &mut fmt::Formatter<'_>,
    extent: &Extent,
    number: &impl Fn(ValueId) -> usize,
) -> fmt::Result {
    let (name, a, b) = match extent {
        Extent::Fixed(value) => return write!(f, " {value}"),
        Extent::Size { input, axis } => return write!(f, " (size t{} {axis})", number(*input)),
        Extent::Add(a, b) => ("add", a, b),
        Extent::Sub(a, b) => ("sub", a, b),
    };
    write!(f, " ({name}")?;
    write_extent(f, a, number)?;
    write_extent(f, b, number)?;
    write!(f, ")")
}

fn write_parameters(
    f: &mut fmt::Formatter<'_>,
    node: &Node,
    number: &impl Fn(ValueId) -> usize,
) -> fmt::Result {
    match node {
        // `{:?}` gives the digits that identify the value.
        Node::Scalar { dtype, value } => write!(f, " {dtype:?} {value:?}"),
        Node::ReduceSum { axis, .. }
        | Node::Reduce { axis, .. }
        | Node::Concat { axis, .. }
        | Node::Scatter { axis, .. }
        | Node::Gather { axis, .. } => write!(f, " {axis}"),
        Node::Slice {
            axis, start, len, ..
        } => {
            write!(f, " {axis}")?;
            write_extent(f, start, number)?;
            write_extent(f, len, number)
        }
        Node::Reshape { dims, .. } => dims.iter().try_for_each(|dim| match dim {
            Dim::Fixed(size) => write!(f, " {size}"),
            Dim::Same(axis) => write!(f, " (size {axis})"),
            Dim::Infer => write!(f, " _"),
        }),
        Node::Transpose { permutation, .. } => {
            permutation.iter().try_for_each(|axis| write!(f, " {axis}"))
        }
        Node::Conv2d { params, .. } => {
            if *params != Conv2d::default() {
                for value in params
                    .padding
                    .into_iter()
                    .chain(params.stride)
                    .chain(params.dilation)
                    .chain([params.groups])
                {
                    write!(f, " {value}")?;
                }
            }
            Ok(())
        }
        Node::TopKValues { k, .. } | Node::TopKIndices { k, .. } => write!(f, " {k}"),
        Node::Input { .. }
        | Node::MatMul { .. }
        | Node::Unary { .. }
        | Node::Binary { .. }
        | Node::SumPartial { .. }
        | Node::Softmax { .. }
        | Node::Cumulative { .. }
        | Node::Contains { .. }
        | Node::Dequantize { .. } => Ok(()),
        Node::Convert { dtype, .. } => write!(f, " {dtype:?}"),
    }
}

/// Operator spelling used in the graph language.
pub fn name(node: &Node) -> &'static str {
    match node {
        Node::Input { .. } => "input",
        Node::Scalar { .. } => "scalar",
        Node::MatMul { .. } => "matmul",
        Node::Conv2d { .. } => "conv2d",
        Node::Unary { op, .. } => match op {
            UnaryOp::Exp => "exp",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Reciprocal => "reciprocal",
            UnaryOp::Abs => "abs",
        },
        Node::Binary { op, .. } => match op {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Max => "max",
            BinaryOp::Min => "min",
            BinaryOp::Less => "less",
            BinaryOp::Equal => "equal",
            BinaryOp::Keep => "keep",
        },
        Node::SumPartial { .. } => "sum_partial",
        Node::ReduceSum { .. } => "reduce_sum",
        Node::Reduce { op, .. } => match op {
            ReduceOp::Max => "reduce_max",
            ReduceOp::Min => "reduce_min",
            ReduceOp::Prod => "reduce_prod",
        },
        Node::Cumulative { op, .. } => match op {
            CumulativeOp::Sum => "cumulative_sum",
            CumulativeOp::Max => "cumulative_max",
            CumulativeOp::Min => "cumulative_min",
        },
        Node::Softmax { .. } => "softmax",
        Node::Concat { .. } => "concat",
        Node::Slice { .. } => "slice",
        Node::Reshape { .. } => "reshape",
        Node::Transpose { .. } => "transpose",
        Node::Scatter { add: false, .. } => "scatter",
        Node::Scatter { add: true, .. } => "scatter_add",
        Node::Gather { .. } => "gather",
        Node::Dequantize { .. } => "dequantize",
        Node::Convert { .. } => "convert",
        Node::TopKValues { .. } => "top_k_values",
        Node::TopKIndices { .. } => "top_k_indices",
        Node::Contains { .. } => "contains",
    }
}

impl FromStr for Graph {
    type Err = TensorError;

    /// Checks the graph like [`GraphBuilder`] does. Errors name the line.
    ///
    /// Read a text with a loop as a [`Program`].
    fn from_str(text: &str) -> Result<Self, TensorError> {
        let program: Program = text.parse()?;
        match program.repeat {
            None => Ok(program.graph),
            Some(_) => Err(invalid("the graph has a loop".to_owned())),
        }
    }
}

impl FromStr for Program {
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
        let (outputs, repeat) = parser.graph().map_err(|error| {
            let message = format!("line {}: {}", parser.line, error.message());
            TensorError::new(error.code(), message)
        })?;
        Ok(Program {
            graph: parser.builder.finish(outputs)?,
            repeat,
        })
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
    /// Reads the outputs, or a loop and the outputs of a step.
    fn graph(&mut self) -> Result<(Vec<ValueId>, Option<Loop>), TensorError> {
        self.expect("(")?;
        self.expect("graph")?;
        let result = loop {
            self.expect("(")?;
            match self.next()? {
                "shared" => self.input(Cardinality::Shared)?,
                "per_row" => self.input(Cardinality::PerRow)?,
                "let*" => {
                    self.bindings()?;
                    self.expect("(")?;
                    self.expect("output")?;
                    let outputs = self.outputs()?;
                    self.expect(")")?;
                    break (outputs, None);
                }
                "output" => break (self.outputs()?, None),
                "loop" => {
                    let (outputs, repeat) = self.repeat()?;
                    break (outputs, Some(repeat));
                }
                other => {
                    let message = format!(
                        "expected shared, per_row, let*, loop, or output instead of {other}"
                    );
                    return Err(invalid(message));
                }
            }
        };
        self.expect(")")?;
        match self.tokens.get(self.position) {
            None => Ok(result),
            Some(token) => {
                self.line = token.line;
                Err(invalid(format!("{} after the graph", token.text)))
            }
        }
    }

    fn bindings(&mut self) -> Result<(), TensorError> {
        self.expect("(")?;
        while !self.skip(")") {
            self.expect("(")?;
            let name = self.next()?;
            let value = self.value(0)?;
            self.define(name, value)?;
            self.expect(")")?;
        }
        Ok(())
    }

    /// Reads a loop after its name, and the closing parenthesis.
    fn repeat(&mut self) -> Result<(Vec<ValueId>, Loop), TensorError> {
        let word = self.next()?;
        let limit = match (self.names.get(word), word.parse()) {
            (Some(&id), _) => {
                if self.builder.dtype(id)? != DType::UInt32 {
                    return Err(invalid(format!("the limit {word} is not UInt32")));
                }
                Limit::Input(self.per_row(id, "the limit")?)
            }
            (None, Ok(number)) => Limit::Fixed(number),
            (None, Err(_)) => return Err(invalid(format!("{word} is not a limit"))),
        };

        self.expect("(")?;
        let mut states = Vec::new();
        while !self.skip(")") {
            self.expect("(")?;
            let name = self.next()?;
            let (element, start) = self.start()?;
            self.expect(")")?;
            states.push((name, element, start));
        }
        // Declared together, so that no state starts with another one.
        for &(name, (dtype, encoding), _) in &states {
            let state = TensorType {
                dtype,
                encoding,
                shape: ShapeConstraint::Unknown,
            };
            let state = self.builder.input(state, Cardinality::PerRow);
            self.define(name, state)?;
        }

        self.expect("(")?;
        let has_bindings = self.skip("let*");
        if has_bindings {
            self.bindings()?;
            self.expect("(")?;
        }
        self.expect("next")?;
        let next = self.outputs()?;
        let line = self.line;
        let types = next.iter().map(|&id| self.builder.element(id));
        let types = types.collect::<Result<Vec<_>, _>>()?;
        if !types
            .iter()
            .eq(states.iter().map(|(_, element, _)| element))
        {
            return Err(invalid(format!(
                "the next values are {types:?}, which does not match the states"
            )));
        }
        self.expect("(")?;
        let mut until = None;
        if self.skip("until") {
            let value = self.value(0)?;
            if self.builder.dtype(value)? != DType::UInt32 {
                return Err(invalid("the value of until is not UInt32".to_owned()));
            }
            until = Some(value);
            self.expect(")")?;
            self.expect("(")?;
        }
        self.expect("collect")?;
        // The parenthesized option leaves a value named "every" unambiguous.
        let (collect_every, collect_last) = if matches!(
            self.tokens.get(self.position..self.position + 2),
            Some([open, name]) if open.text == "(" && name.text == "every"
        ) {
            self.expect("(")?;
            self.expect("every")?;
            let stride = self.number::<std::num::NonZeroU32>()?;
            let last = self.skip("last");
            self.expect(")")?;
            (stride, last)
        } else {
            (std::num::NonZeroU32::MIN, false)
        };
        let collect = self.outputs()?;
        if collect.is_empty() {
            return Err(invalid("the loop collects nothing".to_owned()));
        }
        if has_bindings {
            self.expect(")")?;
        }
        self.expect(")")?;

        // A value is computed once, also if several clauses use it.
        let mut outputs = Vec::new();
        let mut output = |id: ValueId| match outputs.iter().position(|&other| other == id) {
            Some(position) => position,
            None => {
                outputs.push(id);
                outputs.len() - 1
            }
        };
        let until = until.map(&mut output);
        let collect = collect.into_iter().map(&mut output).collect();
        self.line = line;
        let next = (next.into_iter())
            .map(|id| match self.builder.is_input(id) {
                true => self.per_row(id, "the next value").map(Source::Input),
                false => Ok(Source::Output(output(id))),
            })
            .collect::<Result<_, _>>()?;
        let states = states.into_iter().map(|(_, _, start)| start).collect();
        let repeat = Loop {
            limit,
            states,
            next,
            until,
            collect,
            collect_every,
            collect_last,
        };
        Ok((outputs, repeat))
    }

    /// The first value of a state: an input, or zeros of a given shape.
    fn start(&mut self) -> Result<((DType, Encoding), Start), TensorError> {
        let is_zeros = matches!(
            self.tokens.get(self.position..self.position + 2),
            Some([open, name]) if open.text == "(" && name.text == "zeros"
        );
        if !is_zeros {
            let first = self.value(0)?;
            let input = self.per_row(first, "the first value of a state")?;
            return Ok((self.builder.element(first)?, Start::Input(input)));
        }
        self.expect("(")?;
        self.expect("zeros")?;
        let dtype = self.dtype()?;
        self.expect("(")?;
        let zeros = TensorDescriptor::new(dtype, self.dimensions()?);
        zeros.byte_size(1)?;
        self.expect(")")?;
        Ok(((dtype, Encoding::Plain), Start::Zeros(zeros)))
    }

    /// The position of an input among those that are not shared.
    fn per_row(&self, id: ValueId, what: &str) -> Result<usize, TensorError> {
        let position = self.builder.per_row_inputs().position(|other| other == id);
        position.ok_or_else(|| invalid(format!("{what} is not a per_row input")))
    }

    /// A number, the size of an axis of an input, or a sum or difference.
    fn extent(&mut self, depth: usize) -> Result<Extent, TensorError> {
        if !self.skip("(") {
            return self.number().map(Extent::Fixed);
        }
        if depth == MAX_DEPTH {
            return Err(invalid(format!("more than {MAX_DEPTH} nested sizes")));
        }
        let extent = match self.next()? {
            "size" => {
                let name = self.next()?;
                let input = match self.names.get(name) {
                    Some(&id) if self.builder.is_input(id) => id,
                    _ => return Err(invalid(format!("{name} is not an input"))),
                };
                let axis = self.number()?;
                Extent::Size { input, axis }
            }
            name @ ("add" | "sub") => {
                let a = Box::new(self.extent(depth + 1)?);
                let b = Box::new(self.extent(depth + 1)?);
                match name {
                    "add" => Extent::Add(a, b),
                    _ => Extent::Sub(a, b),
                }
            }
            other => return Err(invalid(format!("expected size, add or sub, not {other}"))),
        };
        self.expect(")")?;
        Ok(extent)
    }

    fn outputs(&mut self) -> Result<Vec<ValueId>, TensorError> {
        self.rest(|parser| parser.value(0))
    }

    fn input(&mut self, cardinality: Cardinality) -> Result<(), TensorError> {
        let name = self.next()?;
        let (dtype, encoding) = if self.skip("Float16") {
            (DType::Float32, Encoding::Float16)
        } else if self.skip("BFloat16") {
            (DType::Float32, Encoding::BFloat16)
        } else if self.skip("Q8_0") {
            (DType::Float32, Encoding::Q8_0)
        } else {
            (self.dtype()?, Encoding::Plain)
        };
        let shape = if self.skip("(") {
            ShapeConstraint::Fixed(self.dimensions()?)
        } else {
            ShapeConstraint::Unknown
        };
        self.expect(")")?;
        let ty = TensorType {
            dtype,
            encoding,
            shape,
        };
        let value = self.builder.input(ty, cardinality);
        self.define(name, value)
    }

    /// A shape after its opening parenthesis.
    fn dimensions(&mut self) -> Result<Vec<usize>, TensorError> {
        let shape: Vec<usize> = self.rest(Self::number)?;
        if shape.len() > MAX_RANK {
            return Err(TensorError::new(
                ErrorCode::UnsupportedRank,
                format!("rank {} is above {MAX_RANK}", shape.len()),
            ));
        }
        Ok(shape)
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
            "conv2d" => {
                let input = self.value(depth)?;
                let filter = self.value(depth)?;
                if self.skip(")") {
                    return self.build(
                        Node::Conv2d {
                            input,
                            filter,
                            params: Conv2d::default(),
                        },
                        line,
                    );
                }
                let params = Conv2d {
                    padding: [
                        self.number()?,
                        self.number()?,
                        self.number()?,
                        self.number()?,
                    ],
                    stride: [self.number()?, self.number()?],
                    dilation: [self.number()?, self.number()?],
                    groups: self.number()?,
                };
                Node::Conv2d {
                    input,
                    filter,
                    params,
                }
            }
            "matmul" => Node::MatMul {
                lhs: self.value(depth)?,
                rhs: self.value(depth)?,
            },
            "exp" | "sqrt" | "reciprocal" | "abs" => Node::Unary {
                op: match name {
                    "exp" => UnaryOp::Exp,
                    "sqrt" => UnaryOp::Sqrt,
                    "abs" => UnaryOp::Abs,
                    _ => UnaryOp::Reciprocal,
                },
                input: self.value(depth)?,
            },
            "add" | "sub" | "mul" | "max" | "min" | "less" | "equal" | "keep" => {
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
                    "sub" => BinaryOp::Sub,
                    "mul" => BinaryOp::Mul,
                    "max" => BinaryOp::Max,
                    "min" => BinaryOp::Min,
                    "less" => BinaryOp::Less,
                    "equal" => BinaryOp::Equal,
                    _ => BinaryOp::Keep,
                };
                Node::Binary { op, lhs, rhs }
            }
            "reduce_sum" => Node::ReduceSum {
                input: self.value(depth)?,
                axis: self.number()?,
            },
            "reduce_max" | "reduce_min" | "reduce_prod" => Node::Reduce {
                op: match name {
                    "reduce_max" => ReduceOp::Max,
                    "reduce_min" => ReduceOp::Min,
                    _ => ReduceOp::Prod,
                },
                input: self.value(depth)?,
                axis: self.number()?,
            },
            "cumulative_sum" | "cumulative_max" | "cumulative_min" => Node::Cumulative {
                op: match name {
                    "cumulative_sum" => CumulativeOp::Sum,
                    "cumulative_max" => CumulativeOp::Max,
                    _ => CumulativeOp::Min,
                },
                input: self.value(depth)?,
            },
            "softmax" => Node::Softmax {
                input: self.value(depth)?,
            },
            "concat" => Node::Concat {
                lhs: self.value(depth)?,
                rhs: self.value(depth)?,
                axis: self.number()?,
            },
            "contains" => Node::Contains {
                set: self.value(depth)?,
                input: self.value(depth)?,
            },
            "slice" => Node::Slice {
                input: self.value(depth)?,
                axis: self.number()?,
                start: self.extent(depth)?,
                len: self.extent(depth)?,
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
            "scatter" | "scatter_add" => Node::Scatter {
                input: self.value(depth)?,
                indices: self.value(depth)?,
                updates: self.value(depth)?,
                axis: self.number()?,
                add: name == "scatter_add",
            },
            "gather" => Node::Gather {
                input: self.value(depth)?,
                indices: self.value(depth)?,
                axis: self.number()?,
            },
            "convert" => Node::Convert {
                input: self.value(depth)?,
                dtype: self.dtype()?,
            },
            "to_uint32" => Node::Convert {
                input: self.value(depth)?,
                dtype: DType::UInt32,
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
        let word = self.next()?;
        let dtype = DType::ALL
            .into_iter()
            .find(|dtype| format!("{dtype:?}") == word);
        dtype.ok_or_else(|| {
            TensorError::new(ErrorCode::UnsupportedDType, format!("unknown dtype {word}"))
        })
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
