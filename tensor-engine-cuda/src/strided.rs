//! Graph operations on tensors of any layout. `dense::Kernel` covers the
//! layouts that need no index arithmetic, and is tried first.
use super::graph::GraphBuffer;
use super::{Device, GROUP, driver_error, error};
use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys::{self, cublasOperation_t::CUBLAS_OP_N};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig,
    PushKernelArg,
};
use std::sync::Arc;
use tensor_engine_core::{DType, ErrorCode, TensorDescriptor, TensorError};
use tensor_engine_ir::{BinaryOp, Extent, Node, UnaryOp};
use tensor_engine_runtime::{DeviceOp, Operand};

const AXES: usize = 8;
/// Limit of the second axis of a grid.
const MAX_GRID: u32 = 65535;
const COPY: u32 = 5;
const DEQUANTIZE: u32 = 6;
/// The kernels keep the results of a line in shared memory.
const MAX_K: usize = 64;
/// Blocks that share the lines of `top_k`, if there are fewer lines.
const TOP_PARTS: u32 = 256;
/// The least elements of a line for each of those blocks.
const PART_LEN: u32 = 4096;
/// Elements of `Device::partial_keys`.
pub(super) const PARTIAL_KEYS: usize = TOP_PARTS as usize * MAX_K;

pub(super) struct Functions {
    map: CudaFunction,
    matmul: CudaFunction,
    matmul_8: CudaFunction,
    gemv_8: CudaFunction,
    tiled_matmul_8: CudaFunction,
    gather_32: CudaFunction,
    gather_8: CudaFunction,
    reduce_sum: CudaFunction,
    warp_reduce_sum: CudaFunction,
    block_reduce_sum: CudaFunction,
    softmax: CudaFunction,
    warp_softmax: CudaFunction,
    softmax_parts: CudaFunction,
    softmax_join: CudaFunction,
    top_k: CudaFunction,
    top_k_join: CudaFunction,
    top_k_ranks: CudaFunction,
    top_1: CudaFunction,
    rows_i8: CudaFunction,
    rows_q8: CudaFunction,
}

impl Functions {
    pub fn load(module: &Arc<CudaModule>) -> Result<Self, TensorError> {
        let function = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| driver_error("find a kernel", &e))
        };
        Ok(Self {
            map: function("strided_map")?,
            matmul: function("strided_matmul")?,
            matmul_8: function("strided_matmul_8")?,
            gemv_8: function("strided_gemv_8")?,
            tiled_matmul_8: function("tiled_matmul_8")?,
            gather_32: function("gather_32")?,
            gather_8: function("gather_8")?,
            reduce_sum: function("reduce_sum")?,
            warp_reduce_sum: function("warp_reduce_sum")?,
            block_reduce_sum: function("block_reduce_sum")?,
            softmax: function("softmax")?,
            warp_softmax: function("warp_softmax")?,
            softmax_parts: function("softmax_parts")?,
            softmax_join: function("softmax_join")?,
            top_k: function("top_k")?,
            top_k_join: function("top_k_join")?,
            top_k_ranks: function("top_k_ranks")?,
            top_1: function("top_1")?,
            rows_i8: function("rows_i8")?,
            rows_q8: function("rows_q8")?,
        })
    }
}

/// `Strided` of the kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Strided {
    a_start: u64,
    b_start: u64,
    out_start: u64,
    count: u32,
    axes: u32,
    op: u32,
    dims: [u32; AXES],
    a: [u32; AXES],
    b: [u32; AXES],
    out: [u32; AXES],
}

// SAFETY: plain integers, with the layout of the C struct.
unsafe impl DeviceRepr for Strided {}

#[derive(Clone, Copy, Debug)]
pub(super) enum Call {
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
    Gather {
        outer: u32,
        len: u32,
        inner: u32,
        selected: u32,
        input_step: u32,
        index_step: u32,
        bytes: bool,
    },
    ReduceSum {
        len: u32,
        inner: u32,
    },
    Softmax {
        lines: u32,
        len: u32,
    },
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
pub(super) struct Bytes {
    /// Rows of the left operand that are stored, and of the output.
    stored: u32,
    rows: u32,
    k: u32,
    m: u32,
    /// Matrices to select from, or 0 for a single one.
    matrices: u32,
    /// Consecutive output rows that use the same row of the left operand.
    repeat: u32,
    period: u32,
    is_q8: bool,
}

impl Bytes {
    fn groups(&self) -> u32 {
        self.k.div_ceil(GROUP as u32)
    }

    fn quantized_bytes(&self) -> usize {
        self.stored as usize * self.k as usize
    }

    fn scales(&self) -> usize {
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
    let bytes = operand.descriptor.dtype.block().1;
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

impl Call {
    /// None if the CPU has to compute the operation.
    pub fn select(op: &DeviceOp<'_>) -> Option<Self> {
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
        let shape = &op.output.shape;
        let rank = shape.len();
        let dtype = |i: usize| op.operands[i].descriptor.dtype;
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
        let words = |dtype| matches!(dtype, DType::Float32 | DType::UInt32);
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

        match (op.node, op.operands) {
            (Node::MatMul { .. }, [_, _, _]) => Self::selected(op),
            (Node::MatMul { .. }, [lhs, rhs]) => {
                if dtype(0) != DType::Float32 {
                    return None;
                }
                let (a, b) = (&lhs.descriptor.shape, &rhs.descriptor.shape);
                if let DType::Int8 | DType::Q8_0 = dtype(1)
                    && !rhs.is_converted
                {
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
                        is_q8: dtype(1) == DType::Q8_0,
                    }
                    .checked();
                }
                // A vector is a matrix of one row.
                let row = [1, a.last().copied().unwrap_or(0)];
                let a = if a.len() == 1 { &row[..] } else { &a[..] };
                let bytes = rhs.is_converted && dtype(1) == DType::Int8;
                if (dtype(1) != DType::Float32 && !bytes)
                    || a.len() < 2
                    || b.len() < 2
                    || b.contains(&0)
                {
                    return None;
                }
                // The rows of a batch are rows of one matrix, if all of them
                // use the same matrix on the right.
                let mut a = a.to_vec();
                let mut batches = op.rows;
                if bytes && a.len() == 2 && b.len() == 2 && rhs.is_constant && !lhs.is_constant {
                    a[0] *= batches;
                    batches = 1;
                }
                let a = &a[..];
                let batch = &shape[..rank.saturating_sub(2)];
                let [rows, k] = a[a.len() - 2..] else {
                    return None;
                };
                let m = b[b.len() - 1];
                let of_matrices = |operand: &Operand<'_>, shape: &[usize]| {
                    let (outer, matrix) = shape.split_at(shape.len() - 2);
                    let size = matrix[0] * matrix[1];
                    let mut all = vec![row_step(operand)];
                    all.extend(steps(outer, batch.len()).iter().map(|step| step * size));
                    all
                };
                let batch = Space {
                    dims: with_rows(batches, batch),
                    steps: [
                        of_matrices(lhs, a),
                        of_matrices(rhs, b),
                        vec![0; batch.len() + 1],
                    ],
                    starts: [start(lhs)?, start(rhs)?, 0],
                }
                .build(0)?;
                Some(Self::MatMul {
                    batch,
                    rows: rows as u32,
                    k: k as u32,
                    m: m as u32,
                    bytes,
                })
            }
            (Node::Binary { op: code, .. }, [a, b]) if op.output.dtype == DType::Float32 => {
                let code = match code {
                    BinaryOp::Add => 0,
                    BinaryOp::Mul => 1,
                    _ => return None,
                };
                map(code, batched(a), start(a)?, Some((batched(b), start(b)?)))
            }
            (Node::Unary { op: code, .. }, [a]) if op.output.dtype == DType::Float32 => {
                let code = match code {
                    UnaryOp::Exp => 2,
                    UnaryOp::Sqrt => 3,
                    UnaryOp::Reciprocal => 4,
                    _ => return None,
                };
                map(code, batched(a), start(a)?, None)
            }
            (Node::Dequantize { .. }, [a]) if dtype(0) == DType::Int8 => {
                map(DEQUANTIZE, batched(a), start(a)?, None)
            }
            (Node::Transpose { permutation, .. }, [a]) if words(dtype(0)) => {
                let from = steps(&a.descriptor.shape, rank);
                let mut a_steps = vec![row_step(a)];
                a_steps.extend(permutation.iter().map(|&axis| from[axis]));
                map(COPY, a_steps, start(a)?, None)
            }
            (
                Node::Slice {
                    axis,
                    start: Extent::Fixed(first),
                    ..
                },
                [a],
            ) if words(dtype(0)) => {
                let (_, _, inner) = split(&a.descriptor.shape, *axis);
                map(COPY, batched(a), start(a)? + first * inner, None)
            }
            (Node::Concat { axis, .. }, [a, b]) if words(dtype(0)) => {
                let (_, _, inner) = split(shape, *axis);
                let out = out_steps(shape);
                let part = |operand: &Operand<'_>, position: usize| {
                    Space {
                        dims: with_rows(op.rows, &operand.descriptor.shape),
                        steps: [batched(operand), vec![0; rank + 1], out.clone()],
                        starts: [start(operand)?, 0, position * inner],
                    }
                    .build(COPY)
                };
                Some(Self::Map(
                    part(a, 0)?,
                    Some(part(b, a.descriptor.shape[*axis])?),
                ))
            }
            (Node::Gather { axis, .. }, [input, indices])
                if (words(dtype(0)) || dtype(0) == DType::Int8) && whole(0) && whole(1) =>
            {
                let (outer, len, inner) = split(&input.descriptor.shape, *axis);
                Some(Self::Gather {
                    outer: outer as u32,
                    len: len as u32,
                    inner: inner as u32,
                    selected: indices.descriptor.shape.iter().product::<usize>() as u32,
                    input_step: row_step(input) as u32,
                    index_step: row_step(indices) as u32,
                    bytes: dtype(0) == DType::Int8,
                })
            }
            (Node::ReduceSum { axis, .. }, [a]) if Self::is_dense(op, a) => {
                let (_, len, inner) = split(&a.descriptor.shape, *axis);
                Some(Self::ReduceSum {
                    len: len as u32,
                    inner: inner as u32,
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
                (k <= MAX_K).then_some(Self::TopK {
                    lines: (op.rows * shape.iter().product::<usize>() / k) as u32,
                    len: len as u32,
                    k: k as u32,
                    indices: matches!(op.node, Node::TopKIndices { .. }),
                })
            }
            _ => None,
        }
    }

    /// Whether every row is stored, from the start of the buffer.
    fn is_dense(op: &DeviceOp<'_>, operand: &Operand<'_>) -> bool {
        operand.offset == 0
            && operand.descriptor.dtype == DType::Float32
            && (!operand.is_constant || op.rows == 1)
    }

    /// A row of the left operand for each token, or for each choice.
    fn selected(op: &DeviceOp<'_>) -> Option<Self> {
        let [x, bank, ids] = op.operands else {
            return None;
        };
        if x.descriptor.dtype != DType::Float32
            || !matches!(bank.descriptor.dtype, DType::Int8 | DType::Q8_0)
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
            is_q8: bank.descriptor.dtype == DType::Q8_0,
        }
        .checked()
    }

    /// Bytes that `Device::strided` allocates in addition to the output.
    pub fn workspace(&self) -> usize {
        match self {
            // `quantized` is allocated in words.
            Self::Bytes(call) => call.quantized_bytes().next_multiple_of(4) + 4 * call.scales() + 4,
            Self::Gather { .. } => 4,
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

/// Blocks that share the lines of `softmax`, if there are fewer lines.
const SOFTMAX_PARTS: u32 = 256;
/// Elements of `Device::partial_sums`.
pub(super) const MAX_PARTS: u32 = 1024;

/// What computes each result of `reduce_sum`.
#[derive(Clone, Copy)]
pub(super) enum Adders {
    /// Adds in order.
    Thread,
    Warp,
    /// Each block adds a part. If there are several, another launch adds those.
    Blocks(u32),
}

impl Adders {
    /// The fastest for `count` sums of `len` elements, as measured.
    pub fn select(count: u32, len: u32) -> Self {
        if len < 32 {
            Self::Thread
        } else if len <= 256 || count >= MAX_PARTS {
            Self::Warp
        } else {
            Self::Blocks((MAX_PARTS / count.max(1)).min(len.div_ceil(2048)))
        }
    }
}

/// The products of a `Call::MatMul` as calls of cuBLAS.
struct Products {
    /// Starts of the operands and of the output of each call.
    calls: Vec<[u64; 3]>,
    /// Matrices of each call, and the elements from one to the next.
    count: i32,
    steps: [i64; 3],
    rows: i32,
    k: i32,
    m: i32,
}

impl Products {
    /// None if `strided_matmul` is faster, as measured, or a size does not fit
    /// cuBLAS.
    fn new(batch: &Strided, rows: u32, k: u32, m: u32) -> Option<Self> {
        let mut axes: Vec<_> = (0..batch.axes as usize)
            .map(|axis| (batch.dims[axis], batch.a[axis], batch.b[axis]))
            .collect();
        // Matrices next to each other that are multiplied by the same matrix
        // are one matrix.
        let mut all_rows = rows;
        if let Some(&(dim, a, 0)) = axes.last()
            && u64::from(a) == u64::from(rows) * u64::from(k)
        {
            all_rows = rows.checked_mul(dim)?;
            axes.pop();
        }
        let size = u64::from(all_rows) * u64::from(m);
        let (count, a, b) = axes.pop().unwrap_or((1, 0, 0));
        let outer: u64 = axes.iter().map(|&(dim, ..)| u64::from(dim)).product();
        // A call takes about as long as `strided_matmul` for 2^24 products of
        // elements, and cuBLAS is slow for many small matrices.
        let work = size.saturating_mul(k.into());
        let is_single = outer == 1 && count == 1;
        let is_small = work < 1 << 16 && k < 128;
        if (outer > 1 && work.saturating_mul(count.into()) < 1 << 24) || (is_small && !is_single) {
            return None;
        }
        let calls = (0..outer)
            .map(|call| {
                let mut starts = [batch.a_start, batch.b_start, call * u64::from(count) * size];
                let mut rest = call;
                for &(dim, a, b) in axes.iter().rev() {
                    let position = rest % u64::from(dim);
                    rest /= u64::from(dim);
                    starts[0] += position * u64::from(a);
                    starts[1] += position * u64::from(b);
                }
                starts
            })
            .collect();
        Some(Self {
            calls,
            count: count.try_into().ok()?,
            steps: [a.into(), b.into(), size.try_into().ok()?],
            rows: all_rows.try_into().ok()?,
            k: k.try_into().ok().filter(|&k| k > 0)?,
            m: m.try_into().ok()?,
        })
    }

    /// # Safety
    ///
    /// The products are inside of the buffers, which are on the stream of `blas`.
    unsafe fn run(
        &self,
        blas: &CudaBlas,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), TensorError> {
        let stream = out.stream().clone();
        let (a, _a) = a.device_ptr(&stream);
        let (b, _b) = b.device_ptr(&stream);
        let (out, _out) = out.device_ptr_mut(&stream);
        let Self { rows, k, m, .. } = *self;
        for &[a_start, b_start, out_start] in &self.calls {
            // SAFETY: guaranteed by the caller. Row-major A B = Y is
            // column-major Bᵀ Aᵀ = Yᵀ in the same bytes.
            unsafe {
                sys::cublasSgemmStridedBatched(
                    *blas.handle(),
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    m,
                    rows,
                    k,
                    &1.0,
                    (b + 4 * b_start) as *const f32,
                    m,
                    self.steps[1],
                    (a + 4 * a_start) as *const f32,
                    k,
                    self.steps[0],
                    &0.0,
                    (out + 4 * out_start) as *mut f32,
                    m,
                    self.steps[2],
                    self.count,
                )
                .result()
            }
            .map_err(|e| error(ErrorCode::Internal, format!("cuBLAS SGEMM: {e:?}")))?;
        }
        Ok(())
    }
}

fn threads(count: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (count.div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

pub(super) fn blocks(count: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (count, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Elements of `descriptor` in `rows` rows.
fn elements(descriptor: &TensorDescriptor, rows: usize) -> usize {
    descriptor.shape.iter().product::<usize>() * rows
}

impl Device {
    /// Sum contiguous F32 values shaped [outer, len, inner] into [outer, inner].
    pub(super) fn launch_reduce_sum(
        &mut self,
        input: &GraphBuffer,
        out: &mut GraphBuffer,
        count: u32,
        len: u32,
        inner: u32,
        adders: Adders,
    ) -> Result<(), TensorError> {
        if inner == 0
            || !count.is_multiple_of(inner)
            || u64::from(count) * u64::from(len) > (input.byte_len() / 4) as u64
            || count as usize > out.byte_len() / 4
            || !input.is_on(self)
            || !out.is_on(self)
        {
            return Err(error(ErrorCode::InvalidBuffer, "invalid CUDA sum buffers"));
        }
        let stream = self.kernel_stream().clone();
        let failed = |e| driver_error("reduce sum", &e);
        let parts = match adders {
            Adders::Blocks(parts) => parts,
            adders => {
                let (kernel, config) = match adders {
                    Adders::Warp => (&self.strided.warp_reduce_sum, blocks(count.div_ceil(8))),
                    _ => (&self.strided.reduce_sum, threads(count)),
                };
                let mut launch = stream.launch_builder(kernel);
                launch
                    .arg(input.values())
                    .arg(out.values_mut())
                    .arg(&count)
                    .arg(&len)
                    .arg(&inner);
                // SAFETY: each thread or warp writes one output and reads len
                // elements at stride inner within the checked, same-stream input.
                unsafe { launch.launch(config) }.map_err(failed)?;
                return Ok(());
            }
        };
        let kernel = &self.strided.block_reduce_sum;
        let mut launch = stream.launch_builder(kernel);
        launch.arg(input.values());
        if parts == 1 {
            launch.arg(out.values_mut());
        } else {
            launch.arg(&mut self.partial_sums);
        }
        launch.arg(&len).arg(&inner).arg(&parts);
        // SAFETY: the blocks read the `len` elements of each result, at stride
        // `inner` within the checked, same-stream input, and write
        // `count * parts` sums, at most `MAX_PARTS` if there are several parts.
        unsafe { launch.launch(blocks(count * parts)) }.map_err(failed)?;
        if parts > 1 {
            let mut launch = stream.launch_builder(kernel);
            launch
                .arg(&self.partial_sums)
                .arg(out.values_mut())
                .arg(&parts)
                .arg(&1u32)
                .arg(&1u32);
            // SAFETY: the launch above wrote the parts, on the same stream.
            unsafe { launch.launch(blocks(count)) }.map_err(failed)?;
        }
        Ok(())
    }

    /// Queues an operation that `Call::select` has accepted.
    pub(super) fn strided(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let call = Call::select(op)
            .ok_or_else(|| error(ErrorCode::InvalidGraph, "unsupported CUDA graph operation"))?;
        if inputs.len() != op.operands.len() {
            return Err(error(
                ErrorCode::InputMismatch,
                "wrong device operand count",
            ));
        }
        for (buffer, operand) in inputs.iter().zip(op.operands) {
            let rows = if operand.is_constant { 1 } else { op.rows };
            if buffer.byte_len() < operand.offset + operand.descriptor.byte_size(rows)? {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "device operand is too short",
                ));
            }
        }
        let mut out = self.graph_output(op)?;
        self.strided_into(call, op, inputs, &mut out)?;
        Ok(out)
    }

    pub(super) fn strided_into(
        &mut self,
        call: Call,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
        out: &mut GraphBuffer,
    ) -> Result<(), TensorError> {
        let stream = self.kernel_stream().clone();
        let count = elements(op.output, op.rows) as u32;
        let functions = &self.strided;
        let launched = |result: Result<_, _>| {
            result
                .map(|_: Option<_>| ())
                .map_err(|e| driver_error("launch a graph operation", &e))
        };
        match call {
            Call::Map(first, second) => {
                let last = inputs[inputs.len() - 1];
                for (index, space) in [Some(first), second].into_iter().enumerate() {
                    let Some(space) = space.filter(|space| space.count > 0) else {
                        continue;
                    };
                    let mut launch = stream.launch_builder(&functions.map);
                    launch
                        .arg(inputs[index].values())
                        .arg(last.values())
                        .arg(out.values_mut())
                        .arg(&space);
                    // SAFETY: the space covers the operands, whose sizes are
                    // checked above, and every output element once.
                    launched(unsafe { launch.launch(threads(space.count)) })?;
                }
            }
            Call::MatMul {
                batch,
                rows,
                k,
                m,
                bytes,
            } => {
                let blocks = (m.div_ceil(32), rows.div_ceil(64), batch.count);
                let in_blocks = |grid_dim| LaunchConfig {
                    grid_dim,
                    block_dim: (32, 8, 1),
                    shared_mem_bytes: 0,
                };
                if bytes && rows == 1 && batch.count <= MAX_GRID {
                    let mut launch = stream.launch_builder(&functions.gemv_8);
                    launch
                        .arg(inputs[0].values())
                        .arg(inputs[1].values())
                        .arg(out.values_mut())
                        .arg(&batch)
                        .arg(&k)
                        .arg(&m);
                    // SAFETY: as below. A block for 32 columns of each matrix.
                    launched(unsafe { launch.launch(in_blocks((blocks.0, blocks.2, 1))) })?;
                    return Ok(());
                }
                if !bytes
                    && let Some(blas) = &self.blas
                    && let Some(products) = Products::new(&batch, rows, k, m)
                {
                    // SAFETY: the space covers the operands, whose sizes are
                    // checked above, and the output, a separate allocation.
                    return unsafe {
                        products.run(
                            blas,
                            inputs[0].values(),
                            inputs[1].values(),
                            out.values_mut(),
                        )
                    };
                }
                let is_tiled = bytes && blocks.1 <= MAX_GRID && blocks.2 <= MAX_GRID;
                let (function, config) = match bytes {
                    true if is_tiled => (&functions.tiled_matmul_8, in_blocks(blocks)),
                    true => (&functions.matmul_8, threads(count)),
                    false => (&functions.matmul, threads(count)),
                };
                let mut launch = stream.launch_builder(function);
                launch
                    .arg(inputs[0].values())
                    .arg(inputs[1].values())
                    .arg(out.values_mut())
                    .arg(&batch)
                    .arg(&rows)
                    .arg(&k)
                    .arg(&m);
                // SAFETY: as above, for the matrices of the space.
                launched(unsafe { launch.launch(config) })?;
            }
            Call::Gather {
                outer,
                len,
                inner,
                selected,
                input_step,
                index_step,
                bytes,
            } => {
                let function = if bytes {
                    &functions.gather_8
                } else {
                    &functions.gather_32
                };
                self.check_status = true;
                let mut launch = stream.launch_builder(function);
                launch
                    .arg(inputs[0].values())
                    .arg(inputs[1].values())
                    .arg(out.values_mut())
                    .arg(&mut self.status)
                    .arg(&count)
                    .arg(&outer)
                    .arg(&len)
                    .arg(&inner)
                    .arg(&selected)
                    .arg(&input_step)
                    .arg(&index_step);
                // SAFETY: as above, and the kernel checks every index.
                launched(unsafe { launch.launch(threads(count)) })?;
            }
            Call::ReduceSum { len, inner } => {
                // Adjacent threads read adjacent elements, which wins for wide steps.
                let adders = if inner > 2048 {
                    Adders::Thread
                } else {
                    Adders::select(count, len)
                };
                self.launch_reduce_sum(inputs[0], out, count, len, inner, adders)?;
            }
            Call::Softmax { lines, len } => {
                let (x, out) = (inputs[0].values(), out.values_mut());
                // As measured. 64 lines keep the device busy with a block each.
                let parts = if lines < 64 && len >= 8192 {
                    (SOFTMAX_PARTS / lines).min(len / 1024)
                } else {
                    1
                };
                if len <= 512 {
                    let mut launch = stream.launch_builder(&functions.warp_softmax);
                    launch.arg(x).arg(out).arg(&lines).arg(&len);
                    // SAFETY: as above, with a warp for each stored line.
                    launched(unsafe { launch.launch(blocks(lines.div_ceil(8))) })?;
                } else if parts == 1 {
                    let mut launch = stream.launch_builder(&functions.softmax);
                    launch.arg(x).arg(out).arg(&len);
                    // SAFETY: one block of 256 threads for each stored line.
                    launched(unsafe { launch.launch(blocks(lines)) })?;
                } else {
                    let mut launch = stream.launch_builder(&functions.softmax_parts);
                    launch
                        .arg(x)
                        .arg(&mut self.partial_sums)
                        .arg(&len)
                        .arg(&parts);
                    // SAFETY: as above. Two values of at most `SOFTMAX_PARTS`
                    // blocks fit in `partial_sums`.
                    launched(unsafe { launch.launch(blocks(lines * parts)) })?;
                    let mut launch = stream.launch_builder(&functions.softmax_join);
                    launch
                        .arg(x)
                        .arg(out)
                        .arg(&self.partial_sums)
                        .arg(&len)
                        .arg(&parts);
                    // SAFETY: the launch above wrote the values, on the same stream.
                    launched(unsafe { launch.launch(blocks(lines * parts)) })?;
                }
            }
            Call::TopK {
                lines,
                len,
                k,
                indices,
            } => {
                let indices = u32::from(indices);
                let (x, out) = (inputs[0].values(), out.values_mut());
                if k == 1 && len <= PART_LEN {
                    let mut launch = stream.launch_builder(&functions.top_1);
                    launch.arg(x).arg(out).arg(&lines).arg(&len).arg(&indices);
                    // SAFETY: as above, with a warp for each line.
                    return launched(unsafe { launch.launch(blocks(lines.div_ceil(8))) });
                }
                if k > 1 && len <= 128 {
                    let mut launch = stream.launch_builder(&functions.top_k_ranks);
                    launch
                        .arg(x)
                        .arg(out)
                        .arg(&lines)
                        .arg(&len)
                        .arg(&k)
                        .arg(&indices);
                    // SAFETY: as above, with a thread for each element.
                    return launched(unsafe { launch.launch(threads(lines * len)) });
                }
                let parts = (TOP_PARTS / lines).min(len / PART_LEN).max(1);
                let mut launch = stream.launch_builder(&functions.top_k);
                launch
                    .arg(x)
                    .arg(&mut *out)
                    .arg(&mut self.partial_keys)
                    .arg(&len)
                    .arg(&k)
                    .arg(&parts)
                    .arg(&indices);
                // SAFETY: as above, and k is at most the length of a part. The
                // keys of at most `TOP_PARTS` parts fit in `partial_keys`.
                launched(unsafe { launch.launch(blocks(lines * parts)) })?;
                if parts > 1 {
                    let mut launch = stream.launch_builder(&functions.top_k_join);
                    launch
                        .arg(x)
                        .arg(out)
                        .arg(&self.partial_keys)
                        .arg(&len)
                        .arg(&k)
                        .arg(&parts)
                        .arg(&indices);
                    // SAFETY: the launch above wrote the keys, on the same stream.
                    launched(unsafe { launch.launch(blocks(lines)) })?;
                }
            }
            Call::Bytes(call) => {
                let quantized = GraphBuffer::uninit(&self.stream, call.quantized_bytes())?;
                // SAFETY: `quantize` writes every scale before it is read.
                let scales: CudaSlice<f32> = unsafe { self.stream.alloc(call.scales()) }
                    .map_err(|e| driver_error("allocate scales", &e))?;
                let groups = call.groups();
                let mut launch = stream.launch_builder(&self.quantize);
                launch
                    .arg(inputs[0].values())
                    .arg(quantized.values())
                    .arg(&scales)
                    .arg(&call.stored)
                    .arg(&call.k)
                    .arg(&groups);
                // SAFETY: a thread for each group of the stored rows.
                launched(unsafe { launch.launch(threads(call.scales() as u32)) })?;

                if !call.is_q8
                    && call.matrices == 0
                    && let Some(grid) = super::int8_mma_grid(call.rows, call.k, call.m)
                {
                    let mut launch = stream.launch_builder(&self.kernel_i8_mma);
                    launch
                        .arg(quantized.values())
                        .arg(&scales)
                        .arg(inputs[1].values())
                        .arg(out.values_mut())
                        .arg(&call.rows)
                        .arg(&call.k)
                        .arg(&call.m)
                        .arg(&groups)
                        .arg(&call.period);
                    // SAFETY: a single dense bank, whole aligned buffers,
                    // and the same complete quantization groups as Device::matmul.
                    launched(unsafe { launch.launch(grid) })?;
                    self.graph_kernel = Some("Int8_MMA");
                    return Ok(());
                }

                self.check_status |= call.matrices != 0;
                let indices = inputs[inputs.len() - 1];
                let function = if call.is_q8 {
                    &functions.rows_q8
                } else {
                    &functions.rows_i8
                };
                for first in (0..call.rows).step_by(MAX_GRID as usize) {
                    let mut launch = stream.launch_builder(function);
                    launch
                        .arg(quantized.values())
                        .arg(&scales)
                        .arg(inputs[1].values())
                        .arg(indices.values())
                        .arg(out.values_mut())
                        .arg(&mut self.status)
                        .arg(&call.k)
                        .arg(&call.m)
                        .arg(&groups)
                        .arg(&call.matrices)
                        .arg(&call.repeat)
                        .arg(&call.period)
                        .arg(&first);
                    let config = LaunchConfig {
                        grid_dim: (call.m.div_ceil(32), MAX_GRID.min(call.rows - first), 1),
                        block_dim: (32, 8, 1),
                        shared_mem_bytes: 0,
                    };
                    // SAFETY: a block for 32 columns of each output row. The
                    // kernel reads indices only to select, and checks them.
                    launched(unsafe { launch.launch(config) })?;
                }
            }
        }
        Ok(())
    }
}
