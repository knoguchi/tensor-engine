//! Selects a kernel for graph operations on tensors of any layout, for every
//! device. `dense::Kernel` covers the layouts that need no index arithmetic,
//! and is tried first.
mod view;
use crate::{DeviceOp, Operand};
use tensor_engine_core::{DType, Encoding, TensorDescriptor};
use tensor_engine_ir::{BinaryOp, CumulativeOp, Extent, Node, ReduceOp, UnaryOp};
pub use view::{ViewMap, ViewReduction};

/// The most axes of a [Strided].
pub const AXES: usize = 8;
/// A code of [Strided::op] that copies one word at the selected precision.
pub const COPY: u32 = 5;
/// Like [COPY], for 8, 16 and 64 bits at any precision.
pub const COPY_8: u32 = 14;
pub const COPY_16: u32 = 15;
pub const COPY_64: u32 = 16;
/// The largest k for the small-k kernel, independent of the line length.
pub const MAX_K: usize = 64;
/// The longest line sorted within a single threadgroup for larger k.
pub const MAX_SORTED: usize = 2048;

/// The code of [Strided::op] that copies elements of a type.
fn copy_code(dtype: DType) -> u32 {
    match dtype.width() {
        1 => COPY_8,
        2 => COPY_16,
        8 => COPY_64,
        _ => COPY,
    }
}

/// The code of [Strided::op] that converts elements: 256, and in hexadecimal
/// digits the number of the type of the operand and that of the result.
pub fn convert_code(from: DType, to: DType) -> Option<u32> {
    let number = |dtype| match dtype {
        DType::Float32 => Some(0),
        DType::UInt32 => Some(1),
        DType::Int8 => Some(2),
        DType::UInt8 => Some(3),
        DType::Float64 => Some(4),
        DType::Int16 => Some(5),
        DType::Int32 => Some(6),
        DType::Int64 => Some(7),
        DType::UInt16 => Some(8),
        DType::UInt64 => Some(9),
        _ => None,
    };
    Some(256 + 16 * number(from)? + number(to)?)
}

/// The code of an elementwise operation in the kernels.
pub fn unary_code(op: UnaryOp) -> Option<u8> {
    match op {
        UnaryOp::Exp => Some(2),
        UnaryOp::Sqrt => Some(3),
        UnaryOp::Reciprocal => Some(4),
        UnaryOp::Abs => Some(12),
        _ => None,
    }
}

/// Like [unary_code].
pub fn binary_code(op: BinaryOp) -> Option<u8> {
    match op {
        BinaryOp::Add => Some(0),
        BinaryOp::Mul => Some(1),
        BinaryOp::Max => Some(7),
        BinaryOp::Min => Some(8),
        BinaryOp::Less => Some(9),
        BinaryOp::Equal => Some(10),
        BinaryOp::Keep => Some(11),
        _ => None,
    }
}

/// Consecutive values of the left operand that are rounded with one scale.
const GROUP: u32 = 32;

/// Where the elements of both operands and the output are. The layout is that
/// of `Strided` in the kernels. `op` is a code of [unary_code] or
/// [binary_code], [COPY], [COPY_8] and the like, or a code of [convert_code].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Strided {
    pub a_start: u64,
    pub b_start: u64,
    pub out_start: u64,
    pub count: u32,
    pub axes: u32,
    pub op: u32,
    pub dims: [u32; AXES],
    pub a: [u32; AXES],
    pub b: [u32; AXES],
    pub out: [u32; AXES],
}

/// GPU argument shared by CUDA and Metal. Space op 0/1 maps add/mul,
/// 2 reduces k terms with stride m, 3 multiplies rows × k by k × m.
/// Codes 4 and 5 initialize and extend a packed 192-bit product.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Wide {
    pub space: Strided,
    pub dtype: u32,
    pub rows: u32,
    pub k: u32,
    pub m: u32,
}

/// Three 64-bit limbs hold the exact sum even for a full address space
/// of UInt64 products. GPU kernels use the same representation as WSum.
pub const INTEGER_ACC_BYTES: usize = 24;

impl Wide {
    /// Direct integer product with a shared right matrix. A shared left
    /// matrix repeats after its stored rows, with no batch offsets.
    pub fn direct(dtype: DType, stored_rows: u32, k: u32, m: u32) -> Self {
        Self {
            space: Strided {
                op: 3,
                ..Default::default()
            },
            dtype: dtype as u32,
            rows: stored_rows,
            k,
            m,
        }
    }

    /// Validate the packed input geometry and the optional live accumulator.
    pub fn panel(
        op: &DeviceOp<'_>,
        [a, b]: [usize; 2],
        previous: Option<usize>,
    ) -> Option<(Call, usize)> {
        let [x, w] = op.operands else { return None };
        let [k, n] = *w.descriptor.shape.as_slice() else {
            return None;
        };
        let ty = x.descriptor.plain()?;
        let count = op.rows.checked_mul(n)?;
        let bytes = count.checked_mul(INTEGER_ACC_BYTES)?;
        if !matches!(op.node, Node::MatMul { .. })
            || ty.is_float()
            || x.descriptor.shape != [k]
            || op.output.shape != [n]
            || w.descriptor.plain() != Some(ty)
            || op.output.plain() != Some(ty)
            || x.is_constant
            || !w.is_constant
            || x.offset != 0
            || w.offset != 0
            || x.is_converted
            || w.is_converted
            || k == 0
            || count == 0
            || a != x.descriptor.byte_size(op.rows).ok()?
            || b != w.descriptor.byte_size(1).ok()?
            || previous.is_some_and(|len| len != bytes)
            || a.max(b).max(bytes) > u32::MAX as usize
        {
            return None;
        }
        Some((
            Call::Wide(Self {
                space: Strided {
                    op: if previous.is_some() { 5 } else { 4 },
                    ..Default::default()
                },
                dtype: ty as u32,
                rows: op.rows as u32,
                k: k as u32,
                m: n as u32,
            }),
            bytes,
        ))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Call {
    /// Direct convolution. ABI shared by CUDA and Metal, see conv2d below.
    Conv2d([u32; 20]),
    /// Total, axis length, inner span, index count, three operand row strides,
    /// accumulation flag and output row length. Shared operands have stride zero.
    Scatter([u32; 9]),
    /// Stored elements repeat when a shared tensor supplies multiple rows.
    HalfDecode {
        count: u32,
        encoding: u32,
    },
    /// Matrix strides are in elements. Zero denotes a plain Float32 operand.
    HalfMatMul {
        batch: Strided,
        rows: u32,
        k: u32,
        m: u32,
        lhs: u32,
        rhs: u32,
    },
    Wide(Wide),
    Contains {
        len: u32,
        queries: u32,
        set_step: u32,
        query_step: u32,
    },
    DequantizeQ8 {
        n: u32,
        m: u32,
        stored: u32,
    },
    SumPartial {
        dtype: u32,
        len: u32,
        inner: u32,
    },
    /// One launch, or two for `concat`.
    Map(Strided, Option<Strided>),
    MatMul {
        batch: Strided,
        rows: u32,
        k: u32,
        m: u32,
        /// The matrix on the right is `Int8`. Its elements are converted.
        bytes: bool,
    },
    /// A product with the `Int8` matrices of a bank that the indices select.
    /// The elements of the matrices are converted.
    SelectedMatMul {
        /// The second operand is the indices.
        batch: Strided,
        rows: u32,
        k: u32,
        m: u32,
        matrices: u32,
        /// Where the bank starts, in elements.
        bank: u64,
    },
    Gather {
        outer: u32,
        len: u32,
        inner: u32,
        selected: u32,
        input_step: u32,
        index_step: u32,
        /// The bytes of an element.
        width: u32,
    },
    ReduceSum {
        len: u32,
        inner: u32,
    },
    /// `op` is 0 for the largest element, 1 for the smallest, and 2 for the
    /// product.
    Reduce {
        op: u32,
        len: u32,
        inner: u32,
    },
    /// `op` is as for `Reduce`, or 3 for sums.
    Cumulative {
        op: u32,
        lines: u32,
        len: u32,
    },
    Softmax {
        lines: u32,
        len: u32,
    },
    /// All elements of short lines in the order of `top_k`, of which the first
    /// `k` are results.
    Sort {
        lines: u32,
        len: u32,
        k: u32,
        indices: bool,
    },
    LargeTopK(LargeTopK),
    TopK {
        lines: u32,
        len: u32,
        k: u32,
        indices: bool,
    },
    /// A product with 8-bit weights.
    Bytes(Bytes),
}

#[derive(Clone, Copy, Debug)]
pub struct Bytes {
    /// Rows of the left operand that are stored, and of the output.
    pub stored: u32,
    pub rows: u32,
    pub k: u32,
    pub m: u32,
    /// Matrices to select from, or 0 for a single one.
    pub matrices: u32,
    /// Consecutive output rows that use the same row of the left operand.
    pub repeat: u32,
    pub period: u32,
    pub is_q8: bool,
}

impl Bytes {
    pub fn groups(&self) -> u32 {
        self.k.div_ceil(GROUP)
    }

    pub fn quantized_bytes(&self) -> usize {
        self.stored as usize * self.k as usize
    }

    pub fn scales(&self) -> usize {
        self.stored as usize * self.groups() as usize
    }
}

/// Element steps of a dense tensor along the axes of `rank` broadcast axes.
fn steps(shape: &[usize], rank: usize) -> Vec<usize> {
    let mut steps = vec![0; rank];
    let mut step = 1;
    for (axis, &dim) in shape.iter().enumerate().rev() {
        if dim != 1 {
            steps[axis + rank - shape.len()] = step;
        }
        step *= dim;
    }
    steps
}

/// The step from one row of the batch to the next.
fn row_step(operand: &Operand<'_>) -> usize {
    if operand.is_constant {
        0
    } else {
        operand.descriptor.shape.iter().product()
    }
}

/// The steps between the matrices of an operand along the rows of the batch and
/// `rank` broadcast axes.
fn of_matrices(operand: &Operand<'_>, shape: &[usize], rank: usize) -> Vec<usize> {
    let (outer, matrix) = shape.split_at(shape.len() - 2);
    let size = matrix[0] * matrix[1];
    let mut all = vec![row_step(operand)];
    all.extend(steps(outer, rank).iter().map(|step| step * size));
    all
}

struct Space {
    dims: Vec<usize>,
    /// Of both operands and the output.
    steps: [Vec<usize>; 3],
    starts: [usize; 3],
}

impl Space {
    /// Merges axes that are contiguous in every tensor.
    fn build(self, op: u32) -> Option<Strided> {
        let mut axes: Vec<(usize, [usize; 3])> = Vec::new();
        for (axis, &dim) in self.dims.iter().enumerate() {
            if dim == 1 {
                continue;
            }
            let steps = [0, 1, 2].map(|i| self.steps[i][axis]);
            match axes.last_mut() {
                Some((outer, outer_steps)) if (0..3).all(|i| outer_steps[i] == steps[i] * dim) => {
                    *outer *= dim;
                    *outer_steps = steps;
                }
                _ => axes.push((dim, steps)),
            }
        }
        if axes.len() > AXES {
            return None;
        }
        let mut result = Strided {
            a_start: self.starts[0] as u64,
            b_start: self.starts[1] as u64,
            out_start: self.starts[2] as u64,
            count: self.dims.iter().product::<usize>().try_into().ok()?,
            axes: axes.len() as u32,
            op,
            ..Default::default()
        };
        for (axis, (dim, steps)) in axes.into_iter().enumerate() {
            result.dims[axis] = dim.try_into().ok()?;
            result.a[axis] = steps[0].try_into().ok()?;
            result.b[axis] = steps[1].try_into().ok()?;
            result.out[axis] = steps[2].try_into().ok()?;
        }
        Some(result)
    }
}

/// The start of an operand in elements, if it is aligned to them.
fn start(operand: &Operand<'_>) -> Option<usize> {
    let bytes = operand.descriptor.block().1;
    operand
        .offset
        .is_multiple_of(bytes)
        .then_some(operand.offset / bytes)
}

fn with_rows(rows: usize, shape: &[usize]) -> Vec<usize> {
    [&[rows], shape].concat()
}

fn split(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    (
        shape[..axis].iter().product(),
        shape[axis],
        shape[axis + 1..].iter().product(),
    )
}

/// Merge sorted tiles, retaining only the first k indices of each run.
#[derive(Clone, Copy, Debug)]
pub struct LargeTopK {
    lines: u32,
    len: u32,
    k: u32,
    indices: bool,
}

/// One launch of the tiled top-k kernel.
pub struct TopKPass {
    pub blocks: u32,
    pub final_pass: bool,
    pub args: [u32; 8],
}

impl LargeTopK {
    // Each line stores at most len indices. The number of runs only decreases.
    fn stride(self) -> u32 {
        self.len.min(self.len.div_ceil(256).saturating_mul(self.k))
    }

    /// Size of each of the two alternating index buffers.
    pub fn buffer_bytes(self) -> usize {
        self.lines as usize * self.stride() as usize * 4
    }

    /// Threadgroup count and shader arguments. The first pass sorts 256
    /// elements locally. Subsequent passes merge pairs of runs of width w.
    /// The last pass gathers values or indices straight into the output.
    pub fn passes(self) -> impl Iterator<Item = TopKPass> {
        std::iter::successors(Some(128u64), move |&w| {
            (2 * w < self.len as u64).then_some(2 * w)
        })
        .map(move |w| {
            let runs = (self.len as u64).div_ceil(2 * w) as u32;
            let cap = (2 * w).min(self.k as u64) as u32;
            let groups = cap.div_ceil(256);
            TopKPass {
                blocks: self.lines * runs * groups,
                final_pass: runs == 1,
                args: [
                    self.len,
                    self.k,
                    self.indices.into(),
                    self.stride(),
                    w as u32,
                    runs,
                    groups,
                    cap,
                ],
            }
        })
    }
}

/// Both kernels index spatial coordinates in u32 and buffer addresses in
/// size_t. Check the largest *padded* coordinate, even for tiny outputs.
fn conv2d(op: &DeviceOp<'_>, p: &tensor_engine_core::Conv2d) -> Option<Call> {
    let [x, w] = op.operands else { return None };
    if op.output.plain() != Some(DType::Float32)
        || op.operands.iter().any(|v| {
            v.offset != 0 || v.is_converted || v.descriptor.plain() != Some(DType::Float32)
        })
    {
        return None;
    }
    let input = &x.descriptor.shape;
    let filter = &w.descriptor.shape;
    if p.output_shape(input, filter).ok()? != op.output.shape {
        return None;
    }
    let &[ref images @ .., c, h, width] = input.as_slice() else {
        return None;
    };
    let &[o, _, kh, kw] = filter.as_slice() else {
        return None;
    };
    let &[.., oh, ow] = op.output.shape.as_slice() else {
        return None;
    };
    for (axis, (out, k)) in [(oh, kh), (ow, kw)].into_iter().enumerate() {
        let last = (out - 1)
            .checked_mul(p.stride[axis])?
            .checked_add((k - 1).checked_mul(p.dilation[axis])?)?;
        u32::try_from(last).ok()?;
    }
    let fields = [
        elements(op.output, op.rows),
        images.first().copied().unwrap_or(1),
        c,
        h,
        width,
        o,
        kh,
        kw,
        oh,
        ow,
        p.padding[0],
        p.padding[2],
        p.stride[0],
        p.stride[1],
        p.dilation[0],
        p.dilation[1],
        p.groups,
        row_step(x),
        row_step(w),
        0,
    ];
    let mut args = [0; 20];
    for (to, v) in args.iter_mut().zip(fields) {
        *to = v.try_into().ok()?;
    }
    Some(Call::Conv2d(args))
}

impl Call {
    /// None if the CPU has to compute the operation.
    pub fn select(op: &DeviceOp<'_>) -> Option<Self> {
        Self::select_precision(op, false)
    }

    /// Select for a backend with both floating precisions. Dispatch using
    /// the operand type for reductions and top-k, including index outputs.
    pub fn select_with_float64(op: &DeviceOp<'_>) -> Option<Self> {
        Self::select_precision(op, true)
    }

    fn select_precision(op: &DeviceOp<'_>, supports_double: bool) -> Option<Self> {
        // A double kernel reads and writes whole doubles, except for
        // explicit conversions and the UInt32 index lanes.
        if op.output.dtype == DType::Float64
            || op
                .operands
                .iter()
                .any(|a| a.descriptor.dtype == DType::Float64)
        {
            // Moving the bits needs only a 64-bit integer lane on Metal.
            let copy = matches!(
                op.node,
                Node::Gather { .. }
                    | Node::Transpose { .. }
                    | Node::Slice { .. }
                    | Node::Concat { .. }
            ) || (matches!(op.node, Node::Convert { .. })
                && op.operands[0].descriptor.dtype == op.output.dtype);
            if !supports_double && !copy {
                return None;
            }
            let valid = match (op.node, op.operands) {
                (Node::Convert { .. }, [_]) => true,
                (Node::TopKIndices { .. }, [a]) => {
                    a.descriptor.dtype == DType::Float64 && op.output.dtype == DType::UInt32
                }
                (Node::Gather { .. }, [a, i]) => {
                    a.descriptor.dtype == DType::Float64
                        && i.descriptor.dtype == DType::UInt32
                        && op.output.dtype == DType::Float64
                }
                _ => {
                    op.output.dtype == DType::Float64
                        && op
                            .operands
                            .iter()
                            .all(|a| a.descriptor.dtype == DType::Float64)
                }
            };
            if !valid {
                return None;
            }
        }
        // Every index in the kernels has 32 bits.
        u32::try_from(op.output.byte_size(op.rows).ok()?)
            .ok()
            .filter(|&bytes| bytes > 0)?;
        for operand in op.operands {
            operand
                .descriptor
                .byte_size(if operand.is_constant { 1 } else { op.rows })
                .ok()?;
            u32::try_from(elements(operand.descriptor, op.rows)).ok()?;
        }
        let half = op.operands.iter().any(|a| a.descriptor.encoding.is_half());
        if half {
            if op.output.plain() != Some(DType::Float32)
                || op.operands.iter().any(|a| {
                    let d = a.descriptor;
                    a.offset != 0
                        || a.is_converted
                        || d.dtype != DType::Float32
                        || !(d.encoding.is_half() || d.encoding == Encoding::Plain)
                        || !matches!(d.byte_size(op.rows), Ok(1..=4_294_967_295))
                })
            {
                return None;
            }
            match (op.node, op.operands) {
                (Node::Dequantize { .. }, [a]) if a.descriptor.shape == op.output.shape => {
                    return Some(Self::HalfDecode {
                        count: elements(a.descriptor, if a.is_constant { 1 } else { op.rows })
                            as u32,
                        encoding: a.descriptor.encoding as u32,
                    });
                }
                (Node::MatMul { .. }, [_, _]) => {}
                _ => return None,
            }
        }
        let shape = &op.output.shape;
        let rank = shape.len();
        let dtype = |i: usize| op.operands[i].descriptor.dtype;
        let plain = |i: usize| op.operands[i].descriptor.plain();
        let is_q8 = |i: usize| op.operands[i].descriptor.encoding == Encoding::Q8_0;
        let whole = |i: usize| op.operands[i].offset == 0;
        // Along the rows of the batch, then the axes of the output.
        let batched = |operand: &Operand<'_>| {
            [
                &[row_step(operand)][..],
                &steps(&operand.descriptor.shape, rank),
            ]
            .concat()
        };
        let out_steps = |shape: &[usize]| {
            let size = shape.iter().product();
            [&[size][..], &steps(shape, shape.len())].concat()
        };
        let map = |code, a: Vec<usize>, a_start, b: Option<(Vec<usize>, usize)>| {
            let (b, b_start) = b.unwrap_or((vec![0; rank + 1], 0));
            Space {
                dims: with_rows(op.rows, shape),
                steps: [a, b, out_steps(shape)],
                starts: [a_start, b_start, 0],
            }
            .build(code)
            .map(|space| Call::Map(space, None))
        };

        let integer = !op.output.dtype.is_float()
            && op.output.plain().is_some()
            && op
                .operands
                .iter()
                .all(|x| x.descriptor.plain() == Some(op.output.dtype) && !x.is_converted);
        let wide = |space, rows, k, m| {
            Self::Wide(Wide {
                space,
                dtype: op.output.dtype as u32,
                rows,
                k,
                m,
            })
        };
        match (op.node, op.operands) {
            (Node::SumPartial { .. }, [a])
                if whole(0) && !a.is_converted && (!a.is_constant || op.rows == 1) =>
            {
                let ty = plain(0)?;
                let (&len, tail) = a.descriptor.shape.split_first()?;
                if len == 0
                    || op.output.plain() != Some(DType::UInt64)
                    || op.output.shape.split_first() != Some((&2, tail))
                {
                    return None;
                }
                Some(Self::SumPartial {
                    dtype: ty as u32,
                    len: len as u32,
                    inner: tail.iter().product::<usize>() as u32,
                })
            }
            (Node::Binary { op: code, .. }, [a, b])
                if integer && matches!(code, BinaryOp::Add | BinaryOp::Mul) =>
            {
                let Call::Map(space, None) = map(
                    binary_code(*code)?.into(),
                    batched(a),
                    start(a)?,
                    Some((batched(b), start(b)?)),
                )?
                else {
                    return None;
                };
                Some(wide(space, 0, 0, 0))
            }
            (Node::ReduceSum { axis, .. }, [a])
                if integer && whole(0) && (!a.is_constant || op.rows == 1) =>
            {
                let (_, len, inner) = split(&a.descriptor.shape, *axis);
                if len == 0 {
                    return None;
                }
                Some(wide(
                    Strided {
                        op: 2,
                        ..Default::default()
                    },
                    0,
                    len as u32,
                    inner as u32,
                ))
            }
            (Node::MatMul { .. }, [_, bank, _]) if bank.is_converted => {
                Self::selected_converted(op)
            }
            (Node::MatMul { .. }, [_, _, _]) => Self::selected(op),
            (Node::MatMul { .. }, [lhs, rhs]) => {
                if (!integer && !dtype(0).is_float()) || dtype(0) != op.output.dtype {
                    return None;
                }
                let (a, b) = (&lhs.descriptor.shape, &rhs.descriptor.shape);
                if !integer && (is_q8(1) || dtype(1) == DType::Int8) && !rhs.is_converted {
                    if a.len() > 2 || b.len() != 2 || !rhs.is_constant || !whole(0) || !whole(1) {
                        return None;
                    }
                    let per_row = if a.len() == 2 { a[0] } else { 1 };
                    let rows = op.rows * per_row;
                    return Bytes {
                        stored: if lhs.is_constant { per_row } else { rows } as u32,
                        rows: rows as u32,
                        k: b[0] as u32,
                        m: b[1] as u32,
                        matrices: 0,
                        repeat: 1,
                        period: if lhs.is_constant { per_row as u32 } else { 0 },
                        is_q8: is_q8(1),
                    }
                    .checked();
                }
                // A vector is a matrix of one row.
                let row = [1, a.last().copied().unwrap_or(0)];
                let a = if a.len() == 1 { &row[..] } else { &a[..] };
                let bytes = rhs.is_converted && dtype(1) == DType::Int8;
                if (dtype(1) != dtype(0) && !bytes) || a.len() < 2 || b.len() < 2 || b.contains(&0)
                {
                    return None;
                }
                // The rows of a batch are rows of one matrix, if all of them
                // use the same matrix on the right.
                let mut a = a.to_vec();
                let mut batches = op.rows;
                if (bytes || half)
                    && a.len() == 2
                    && b.len() == 2
                    && rhs.is_constant
                    && !lhs.is_constant
                {
                    a[0] *= batches;
                    batches = 1;
                }
                let a = &a[..];
                let batch = &shape[..rank.saturating_sub(2)];
                let [rows, k] = a[a.len() - 2..] else {
                    return None;
                };
                let m = b[b.len() - 1];
                let batch = Space {
                    dims: with_rows(batches, batch),
                    steps: [
                        of_matrices(lhs, a, batch.len()),
                        of_matrices(rhs, b, batch.len()),
                        vec![0; batch.len() + 1],
                    ],
                    starts: [start(lhs)?, start(rhs)?, 0],
                }
                .build(0)?;
                if integer {
                    return Some(wide(
                        Strided { op: 3, ..batch },
                        rows as u32,
                        k as u32,
                        m as u32,
                    ));
                }
                if half {
                    return Some(Self::HalfMatMul {
                        batch,
                        rows: rows as u32,
                        k: k as u32,
                        m: m as u32,
                        lhs: lhs.descriptor.encoding as u32,
                        rhs: rhs.descriptor.encoding as u32,
                    });
                }
                Some(Self::MatMul {
                    batch,
                    rows: rows as u32,
                    k: k as u32,
                    m: m as u32,
                    bytes,
                })
            }
            (Node::Binary { op: code, .. }, [a, b]) if op.output.dtype.is_float() => {
                let b = Some((batched(b), start(b)?));
                map(binary_code(*code)?.into(), batched(a), start(a)?, b)
            }
            (Node::Unary { op: code, .. }, [a]) if op.output.dtype.is_float() => {
                map(unary_code(*code)?.into(), batched(a), start(a)?, None)
            }
            (Node::Scatter { axis, add, .. }, [x, ids, updates])
                if op.output.plain() == Some(DType::Float32)
                    && x.descriptor == op.output
                    && plain(1) == Some(DType::UInt32)
                    && plain(2) == Some(DType::Float32)
                    && op.operands.iter().all(|v| v.offset == 0 && !v.is_converted) =>
            {
                let &[n] = ids.descriptor.shape.as_slice() else {
                    return None;
                };
                let len = *shape.get(*axis)?;
                if n == 0
                    || updates.descriptor.shape.len() != rank
                    || !shape.iter().enumerate().all(|(i, &d)| {
                        updates.descriptor.shape[i] == if i == *axis { n } else { d }
                    })
                {
                    return None;
                }
                // select_precision already checked all element counts fit u32.
                Some(Self::Scatter([
                    elements(op.output, op.rows) as u32,
                    len as u32,
                    shape[axis + 1..].iter().product::<usize>() as u32,
                    n as u32,
                    row_step(x) as u32,
                    row_step(ids) as u32,
                    row_step(updates) as u32,
                    u32::from(*add),
                    elements(op.output, 1) as u32,
                ]))
            }
            (Node::Conv2d { params, .. }, _) => conv2d(op, params),
            (Node::Contains { .. }, [set, input]) if whole(0) && whole(1) => Some(Self::Contains {
                len: elements(set.descriptor, 1) as u32,
                queries: elements(input.descriptor, 1) as u32,
                set_step: row_step(set) as u32,
                query_step: row_step(input) as u32,
            }),
            (Node::Dequantize { .. }, [a]) if is_q8(0) && whole(0) => {
                let &[.., n, m] = a.descriptor.shape.as_slice() else {
                    return None;
                };
                Some(Self::DequantizeQ8 {
                    n: n as u32,
                    m: m as u32,
                    stored: elements(a.descriptor, if a.is_constant { 1 } else { op.rows }) as u32,
                })
            }
            (Node::Convert { .. } | Node::Dequantize { .. }, [a]) => {
                let code = if plain(0)? == DType::Float64 && op.output.dtype == DType::Float64 {
                    COPY_64
                } else {
                    convert_code(plain(0)?, op.output.dtype)?
                };
                map(code, batched(a), start(a)?, None)
            }
            (Node::Transpose { permutation, .. }, [a]) => {
                let from = steps(&a.descriptor.shape, rank);
                let mut a_steps = vec![row_step(a)];
                a_steps.extend(permutation.iter().map(|&axis| from[axis]));
                map(copy_code(dtype(0)), a_steps, start(a)?, None)
            }
            (
                Node::Slice {
                    axis,
                    start: Extent::Fixed(first),
                    ..
                },
                [a],
            ) => {
                let (_, _, inner) = split(&a.descriptor.shape, *axis);
                map(
                    copy_code(dtype(0)),
                    batched(a),
                    start(a)? + first * inner,
                    None,
                )
            }
            (Node::Concat { axis, .. }, [a, b]) => {
                let copy = copy_code(dtype(0));
                let (_, _, inner) = split(shape, *axis);
                let out = out_steps(shape);
                let part = |operand: &Operand<'_>, position: usize| {
                    Space {
                        dims: with_rows(op.rows, &operand.descriptor.shape),
                        steps: [batched(operand), vec![0; rank + 1], out.clone()],
                        starts: [start(operand)?, 0, position * inner],
                    }
                    .build(copy)
                };
                Some(Self::Map(
                    part(a, 0)?,
                    Some(part(b, a.descriptor.shape[*axis])?),
                ))
            }
            (Node::Gather { axis, .. }, [input, indices]) if whole(0) && whole(1) => {
                let shape = &input.descriptor.shape;
                let (outer, len, inner) = split(shape, *axis);
                // Q8_0 stores consecutive columns, each made of whole
                // 34-byte blocks. Select matrices or columns in byte units.
                let (outer, inner, input_step, width) = if is_q8(0) {
                    let (block_len, block_bytes) = input.descriptor.block();
                    let bytes =
                        |values: usize| u32::try_from(values / block_len * block_bytes).ok();
                    let (outer, inner) = if *axis + 1 == shape.len() {
                        let n = shape[*axis - 1];
                        (outer / n, n)
                    } else {
                        (outer, inner)
                    };
                    (outer, bytes(inner)?, bytes(row_step(input))?, 1)
                } else {
                    (
                        outer,
                        inner as u32,
                        row_step(input) as u32,
                        plain(0)?.width() as u32,
                    )
                };
                Some(Self::Gather {
                    outer: outer as u32,
                    len: len as u32,
                    inner,
                    selected: indices.descriptor.shape.iter().product::<usize>() as u32,
                    input_step,
                    index_step: row_step(indices) as u32,
                    width,
                })
            }
            (Node::ReduceSum { axis, .. }, [a]) if Self::is_dense(op, a) => {
                let (_, len, inner) = split(&a.descriptor.shape, *axis);
                Some(Self::ReduceSum {
                    len: len as u32,
                    inner: inner as u32,
                })
            }
            (Node::Reduce { op: code, axis, .. }, [a]) if Self::is_dense(op, a) => {
                let (_, len, inner) = split(&a.descriptor.shape, *axis);
                Some(Self::Reduce {
                    op: match code {
                        ReduceOp::Max => 0,
                        ReduceOp::Min => 1,
                        ReduceOp::Prod => 2,
                        _ => return None,
                    },
                    len: len as u32,
                    inner: inner as u32,
                })
            }
            (Node::Cumulative { op: code, .. }, [a]) if Self::is_dense(op, a) => {
                let len = *a.descriptor.shape.last()?;
                Some(Self::Cumulative {
                    op: match code {
                        CumulativeOp::Max => 0,
                        CumulativeOp::Min => 1,
                        CumulativeOp::Sum => 3,
                        _ => return None,
                    },
                    lines: (op.rows * a.descriptor.shape.iter().product::<usize>() / len) as u32,
                    len: len as u32,
                })
            }
            (Node::Softmax { .. }, [a]) if Self::is_dense(op, a) => {
                let len = *a.descriptor.shape.last()?;
                Some(Self::Softmax {
                    lines: (op.rows * a.descriptor.shape.iter().product::<usize>() / len) as u32,
                    len: len as u32,
                })
            }
            (Node::TopKValues { .. } | Node::TopKIndices { .. }, [a]) if Self::is_dense(op, a) => {
                let (len, k) = (*a.descriptor.shape.last()?, *shape.last()?);
                let lines = (op.rows * shape.iter().product::<usize>() / k) as u32;
                let indices = matches!(op.node, Node::TopKIndices { .. });
                let (len, k) = (len as u32, k as u32);
                if k as usize <= MAX_K {
                    Some(Self::TopK {
                        lines,
                        len,
                        k,
                        indices,
                    })
                } else if len as usize <= MAX_SORTED {
                    Some(Self::Sort {
                        lines,
                        len,
                        k,
                        indices,
                    })
                } else {
                    Some(Self::LargeTopK(LargeTopK {
                        lines,
                        len,
                        k,
                        indices,
                    }))
                }
            }
            _ => None,
        }
    }

    /// Whether every row is stored, from the start of the buffer.
    fn is_dense(op: &DeviceOp<'_>, operand: &Operand<'_>) -> bool {
        operand.offset == 0
            && operand.descriptor.plain().is_some_and(DType::is_float)
            && (!operand.is_constant || op.rows == 1)
    }

    /// The matrices of any number of axes, each selected by an index.
    fn selected_converted(op: &DeviceOp<'_>) -> Option<Self> {
        let [x, bank, ids] = op.operands else {
            return None;
        };
        let types = [x, bank, ids].map(|operand| operand.descriptor.plain());
        let &[matrices, k, m] = bank.descriptor.shape.as_slice() else {
            return None;
        };
        if types != [DType::Float32, DType::Int8, DType::UInt32].map(Some)
            || !bank.is_constant
            || [matrices, k].contains(&0)
        {
            return None;
        }
        // A vector is a matrix of one row.
        let x_shape = match x.descriptor.shape[..] {
            [k] => vec![1, k],
            ref shape => shape.to_vec(),
        };
        let rows = *x_shape.get(x_shape.len().checked_sub(2)?)?;
        let outer = &op.output.shape[..op.output.rank().saturating_sub(2)];
        let mut positions = vec![row_step(ids)];
        positions.extend(steps(&ids.descriptor.shape, outer.len()));
        let batch = Space {
            dims: with_rows(op.rows, outer),
            steps: [
                of_matrices(x, &x_shape, outer.len()),
                positions,
                vec![0; outer.len() + 1],
            ],
            starts: [start(x)?, start(ids)?, 0],
        }
        .build(0)?;
        Some(Self::SelectedMatMul {
            batch,
            rows: rows as u32,
            k: k as u32,
            m: m as u32,
            matrices: matrices as u32,
            bank: start(bank)? as u64,
        })
    }

    /// A row of the left operand for each token, or for each choice.
    fn selected(op: &DeviceOp<'_>) -> Option<Self> {
        let [x, bank, ids] = op.operands else {
            return None;
        };
        let is_q8 = bank.descriptor.encoding == Encoding::Q8_0;
        if x.descriptor.dtype != DType::Float32
            || !(is_q8 || bank.descriptor.dtype == DType::Int8)
            || op.rows != 1
            || !bank.is_constant
            || op.operands.iter().any(|operand| operand.offset != 0)
        {
            return None;
        }
        let (&[tokens, choices], &[matrices, k, m]) = (
            ids.descriptor.shape.as_slice(),
            bank.descriptor.shape.as_slice(),
        ) else {
            return None;
        };
        let repeat = if x.descriptor.shape == [tokens, 1, 1, k] {
            choices
        } else if x.descriptor.shape == [tokens, choices, 1, k] {
            1
        } else {
            return None;
        };
        if op.output.shape != [tokens, choices, 1, m] || matrices == 0 {
            return None;
        }
        let rows = tokens * choices;
        Bytes {
            stored: (rows / repeat) as u32,
            rows: rows as u32,
            k: k as u32,
            m: m as u32,
            matrices: matrices as u32,
            repeat: repeat as u32,
            period: 0,
            is_q8,
        }
        .checked()
    }

    /// Bytes that a device needs in addition to the output.
    pub fn workspace(&self) -> usize {
        match self {
            Self::LargeTopK(plan) => 2 * plan.buffer_bytes(),
            // `quantized` is allocated in words.
            Self::Bytes(call) => call.quantized_bytes().next_multiple_of(4) + 4 * call.scales() + 4,
            Self::Gather { .. } | Self::SelectedMatMul { .. } => 4,
            _ => 0,
        }
    }
}

impl Bytes {
    fn checked(self) -> Option<Call> {
        let fits = self.k > 0 && self.m > 0 && u32::try_from(self.quantized_bytes()).is_ok();
        fits.then_some(Call::Bytes(self))
    }
}

/// Elements of `descriptor` in `rows` rows.
pub fn elements(descriptor: &TensorDescriptor, rows: usize) -> usize {
    descriptor.shape.iter().product::<usize>() * rows
}
