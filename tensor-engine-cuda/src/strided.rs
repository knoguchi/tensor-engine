//! Launches the kernels that `strided::Call` selects.
use super::graph::GraphBuffer;
use super::{Device, driver_error, error};
use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys::{
    self,
    cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig,
    PushKernelArg,
};
use std::sync::Arc;
use tensor_engine_core::{DType, ErrorCode, TensorError};
use tensor_engine_runtime::DeviceOp;
use tensor_engine_runtime::strided::{Call, MAX_K, Strided, elements};

/// Limit of the second axis of a grid.
const MAX_GRID: u32 = 65535;
/// Blocks that share the lines of `top_k`, if there are fewer lines.
const TOP_PARTS: u32 = 256;
/// The least elements of a line for each of those blocks.
const PART_LEN: u32 = 4096;
/// Elements of `Device::partial_keys`.
pub(super) const PARTIAL_KEYS: usize = TOP_PARTS as usize * MAX_K;

pub(super) struct Functions {
    strided_map_f64: CudaFunction,
    strided_matmul_f64: CudaFunction,
    gather_64: CudaFunction,
    reduce_in_blocks_f64: CudaFunction,
    softmax_f64: CudaFunction,
    cumulative_f64: CudaFunction,
    top_k_f64: CudaFunction,
    sum_partial: CudaFunction,
    contains: CudaFunction,
    scatter: CudaFunction,
    conv2d: CudaFunction,
    dequantize_q8: CudaFunction,
    decode_half: CudaFunction,
    matmul_half: CudaFunction,
    wide: CudaFunction,
    pub(super) resident_update: CudaFunction,
    map: CudaFunction,
    #[cfg(not(te_rocm))]
    view_reduce: CudaFunction,
    matmul: CudaFunction,
    transposed: CudaFunction,
    matmul_8: CudaFunction,
    gemv_8: CudaFunction,
    tiled_matmul_8: CudaFunction,
    gather_32: CudaFunction,
    gather_16: CudaFunction,
    gather_8: CudaFunction,
    ordered_group_sum: CudaFunction,
    reduce_sum: CudaFunction,
    warp_reduce_sum: CudaFunction,
    join_reduce_sum: CudaFunction,
    block_reduce_sum: CudaFunction,
    reduce_in_threads: CudaFunction,
    reduce_in_blocks: CudaFunction,
    cumulative: CudaFunction,
    large_top_k: CudaFunction,
    sort_lines: CudaFunction,
    softmax: CudaFunction,
    warp_softmax: CudaFunction,
    softmax_parts: CudaFunction,
    softmax_join: CudaFunction,
    top_k: CudaFunction,
    top_k_join: CudaFunction,
    top_k_ranks: CudaFunction,
    top_1: CudaFunction,
    mma_add: CudaFunction,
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
            strided_map_f64: function("strided_map_f64")?,
            strided_matmul_f64: function("strided_matmul_f64")?,
            gather_64: function("gather_64")?,
            reduce_in_blocks_f64: function("reduce_in_blocks_f64")?,
            softmax_f64: function("softmax_f64")?,
            cumulative_f64: function("cumulative_f64")?,
            top_k_f64: function("top_k_f64")?,
            sum_partial: function("sum_partial")?,
            contains: function("set_contains")?,
            scatter: function("scatter_f32")?,
            conv2d: function("conv2d_f32")?,
            dequantize_q8: function("dequantize_q8")?,
            decode_half: function("decode_half_storage")?,
            matmul_half: function("matmul_half_storage")?,
            wide: function("wide_arithmetic")?,
            resident_update: function("resident_update")?,
            map: function("strided_map")?,
            #[cfg(not(te_rocm))]
            view_reduce: function("strided_view_reduce")?,
            matmul: function("strided_matmul")?,
            transposed: function("transposed_f32")?,
            matmul_8: function("strided_matmul_8")?,
            gemv_8: function("strided_gemv_8")?,
            tiled_matmul_8: function("tiled_matmul_8")?,
            gather_32: function("gather_32")?,
            gather_16: function("gather_16")?,
            gather_8: function("gather_8")?,
            ordered_group_sum: function("ordered_group_sum")?,
            reduce_sum: function("reduce_sum")?,
            warp_reduce_sum: function("warp_reduce_sum")?,
            join_reduce_sum: function("join_reduce_sum")?,
            block_reduce_sum: function("block_reduce_sum")?,
            reduce_in_threads: function("reduce_in_threads")?,
            reduce_in_blocks: function("reduce_in_blocks")?,
            cumulative: function("cumulative")?,
            large_top_k: function("large_top_k")?,
            sort_lines: function("sort_lines")?,
            softmax: function("softmax")?,
            warp_softmax: function("warp_softmax")?,
            softmax_parts: function("softmax_parts")?,
            softmax_join: function("softmax_join")?,
            top_k: function("top_k")?,
            top_k_join: function("top_k_join")?,
            top_k_ranks: function("top_k_ranks")?,
            top_1: function("top_1")?,
            mma_add: function("matmul_i8_mma_add")?,
            rows_i8: function("rows_i8")?,
            rows_q8: function("rows_q8")?,
        })
    }
}

/// An argument of a kernel.
#[repr(transparent)]
struct Space(Strided);
#[repr(transparent)]
struct Wide(tensor_engine_runtime::strided::Wide);
// SAFETY: repr(C) integer parameters matching the device declaration.
unsafe impl DeviceRepr for Wide {}

// SAFETY: plain integers, with the layout of the C struct.
unsafe impl DeviceRepr for Space {}

#[repr(transparent)]
struct Scatter([u32; 9]);

// SAFETY: the nine unsigned fields of ScatterParams in matmul.cu.
unsafe impl DeviceRepr for Scatter {}

#[repr(transparent)]
struct Convolution([u32; 20]);

// SAFETY: exactly the twenty unsigned fields of Conv2dParams in matmul.cu.
unsafe impl DeviceRepr for Convolution {}

/// `Bank` in the kernels: the matrices that a product selects, or zeros.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bank {
    chosen: u64,
    invalid: u64,
    start: u64,
    matrices: u32,
}

// SAFETY: plain integers, with the layout of the C struct.
unsafe impl DeviceRepr for Bank {}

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
    transpose: [bool; 2],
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
    fn new(batch: &Strided, rows: u32, k: u32, m: u32, transpose: [bool; 2]) -> Option<Self> {
        let mut axes: Vec<_> = (0..batch.axes as usize)
            .map(|axis| (batch.dims[axis], batch.a[axis], batch.b[axis]))
            .collect();
        // Matrices next to each other that are multiplied by the same matrix
        // are one matrix.
        let mut all_rows = rows;
        if !transpose[0]
            && let Some(&(dim, a, 0)) = axes.last()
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
            transpose,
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
        double: bool,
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
            macro_rules! gemm {
                ($ty:ty,$gemm:ident) => {
                    // SAFETY: dimensions and element offsets were checked by the caller.
                    unsafe {
                        sys::$gemm(
                            *blas.handle(),
                            if self.transpose[1] {
                                CUBLAS_OP_T
                            } else {
                                CUBLAS_OP_N
                            },
                            if self.transpose[0] {
                                CUBLAS_OP_T
                            } else {
                                CUBLAS_OP_N
                            },
                            m,
                            rows,
                            k,
                            &1.0,
                            (b + size_of::<$ty>() as u64 * b_start) as *const $ty,
                            if self.transpose[1] { k } else { m },
                            self.steps[1],
                            (a + size_of::<$ty>() as u64 * a_start) as *const $ty,
                            if self.transpose[0] { rows } else { k },
                            self.steps[0],
                            &0.0,
                            (out + size_of::<$ty>() as u64 * out_start) as *mut $ty,
                            m,
                            self.steps[2],
                            self.count,
                        )
                        .result()
                    }
                };
            }
            if double {
                gemm!(f64, cublasDgemmStridedBatched)
            } else {
                gemm!(f32, cublasSgemmStridedBatched)
            }
            .map_err(|e| error(ErrorCode::Internal, format!("cuBLAS GEMM: {e:?}")))?;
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

impl Device {
    pub(super) fn direct_integer(
        &self,
        lhs: &[u8],
        weights: &CudaSlice<i8>,
        output: &mut [u8],
        params: tensor_engine_runtime::strided::Wide,
        count: u32,
    ) -> Result<(), TensorError> {
        let x = self.upload_values(lhs)?;
        let mut out = self
            .stream
            .alloc_zeros::<u8>(output.len())
            .map_err(|e| driver_error("allocate integer output", &e))?;
        let params = Wide(params);
        let mut launch = self.stream.launch_builder(&self.strided.wide);
        launch
            .arg(&x)
            .arg(weights)
            .arg(&mut out)
            .arg(&params)
            .arg(&count);
        // SAFETY: matmul checked both dense inputs and the exact output size.
        unsafe { launch.launch(threads(count)) }
            .map_err(|e| driver_error("integer product", &e))?;
        self.stream
            .memcpy_dtoh(&out, output)
            .map_err(|e| driver_error("download integer product", &e))?;
        self.stream
            .synchronize()
            .map_err(|e| driver_error("finish integer product", &e))
    }

    /// Sum contiguous F32 values shaped [outer, len, inner] into [outer, inner].
    pub(super) fn launch_reduce_sum(
        &mut self,
        input: &GraphBuffer,
        out: &mut GraphBuffer,
        count: u32,
        len: u32,
        inner: u32,
        adders: Option<Adders>,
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
            Some(Adders::Blocks(parts)) => parts,
            adders => {
                let (kernel, config) = match adders {
                    // Grouped Q8_1 promises ordered Float32 addition.
                    None => (&self.strided.ordered_group_sum, threads(count)),
                    Some(Adders::Warp) => {
                        (&self.strided.warp_reduce_sum, blocks(count.div_ceil(8)))
                    }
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
            let mut launch = stream.launch_builder(&self.strided.join_reduce_sum);
            launch
                .arg(&self.partial_sums)
                .arg(out.values_mut())
                .arg(&parts);
            // SAFETY: the launch above wrote the parts, on the same stream.
            unsafe { launch.launch(blocks(count)) }.map_err(failed)?;
        }
        Ok(())
    }

    /// Queues products `[rows, k] x [k, m]` with `Int8` matrices, one for each
    /// position of `batch`. Their elements are converted.
    fn converted_product(
        &mut self,
        batch: Strided,
        [rows, k, m]: [u32; 3],
        bank: Bank,
        inputs: &[&GraphBuffer],
        out: &mut GraphBuffer,
    ) -> Result<(), TensorError> {
        let functions = &self.strided;
        let (columns, tiles) = (m.div_ceil(32), rows.div_ceil(64));
        let is_row = rows == 1 && batch.count <= MAX_GRID;
        let in_blocks = |y, z| LaunchConfig {
            grid_dim: (columns, y, z),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        let (function, config) = if is_row {
            (&functions.gemv_8, in_blocks(batch.count, 1))
        } else if tiles <= MAX_GRID && batch.count <= MAX_GRID {
            (&functions.tiled_matmul_8, in_blocks(tiles, batch.count))
        } else {
            (&functions.matmul_8, threads(batch.count * rows * m))
        };
        let space = Space(batch);
        let stream = self.kernel_stream().clone();
        let mut launch = stream.launch_builder(function);
        launch
            .arg(inputs[0].values())
            .arg(inputs[1].values())
            .arg(out.values_mut())
            .arg(&space)
            .arg(&bank);
        if !is_row {
            launch.arg(&rows);
        }
        launch.arg(&k).arg(&m);
        // SAFETY: the space covers the operands, whose sizes the caller has
        // checked, and every row of the output once. The kernels check every
        // index before they read a matrix.
        unsafe { launch.launch(config) }
            .map(|_| ())
            .map_err(|e| driver_error("launch a product of Int8 matrices", &e))
    }

    // Homogeneous dense operands can use cuBLAS without rounding a
    // Float32 input or widening an entire matrix. The handle is tied to
    // the ordinary stream, so explicit graph capture uses the tiled kernel.
    #[cfg(not(te_rocm))]
    fn half_gemm(
        &self,
        inputs: &[&GraphBuffer],
        out: &mut GraphBuffer,
        [rows, k, m]: [u32; 3],
        encoding: u32,
    ) -> Result<bool, TensorError> {
        use sys::cudaDataType_t::{CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F};
        use tensor_engine_core::Encoding;
        let Some(blas) = &self.blas else {
            return Ok(false);
        };
        if self.recording.is_some()
            || [rows, k, m].iter().any(|&d| d == 0 || d > i32::MAX as u32)
            || u64::from(rows) * u64::from(k) * 2 > inputs[0].byte_len() as u64
            || u64::from(k) * u64::from(m) * 2 > inputs[1].byte_len() as u64
            || u64::from(rows) * u64::from(m) * 4 > out.byte_len() as u64
        {
            return Ok(false);
        }
        let (ty, min_major) = match Encoding::try_from(encoding)? {
            Encoding::Float16 => (CUDA_R_16F, 7),
            Encoding::BFloat16 => (CUDA_R_16BF, 8),
            _ => return Ok(false),
        };
        let stream = &self.stream;
        if stream
            .context()
            .compute_capability()
            .map_err(|e| driver_error("compute capability", &e))?
            .0
            < min_major
        {
            return Ok(false);
        }
        let (a, _a) = inputs[0].values().device_ptr(stream);
        let (b, _b) = inputs[1].values().device_ptr(stream);
        let (c, _c) = out.values_mut().device_ptr_mut(stream);
        let (rows, k, m) = (rows as i32, k as i32, m as i32);
        // SAFETY: the caller verified one dense, zero-offset product.
        // Lengths above cover column-major C^T = B^T A^T and C is separate.
        let status = unsafe {
            sys::cublasGemmEx(
                *blas.handle(),
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                m,
                rows,
                k,
                (&1f32 as *const f32).cast(),
                b as *const _,
                ty,
                m,
                a as *const _,
                ty,
                k,
                (&0f32 as *const f32).cast(),
                c as *mut _,
                CUDA_R_32F,
                m,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if status == sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED {
            return Ok(false);
        }
        status
            .result()
            .map_err(|e| error(ErrorCode::Internal, format!("half cuBLAS GEMM: {e:?}")))?;
        Ok(true)
    }

    /// Queues an operation that `Call::select` has accepted.
    pub(super) fn strided(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        self.strided_product(op, inputs, [false; 2])
    }

    pub(super) fn strided_product(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
        transpose: [bool; 2],
    ) -> Result<GraphBuffer, TensorError> {
        let call = Call::select_with_float64(op)
            .ok_or_else(|| error(ErrorCode::InvalidGraph, "unsupported CUDA graph operation"))?;
        self.strided_call(call, op, inputs, transpose)
    }

    /// Validate the physical inputs for both ordinary and view-aware layouts.
    pub(super) fn strided_call(
        &mut self,
        call: Call,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
        transpose: [bool; 2],
    ) -> Result<GraphBuffer, TensorError> {
        Self::validate_strided_inputs(op, inputs)?;
        let mut out = self.graph_output(op)?;
        self.strided_with_layout(call, op, inputs, &mut out, transpose)?;
        Ok(out)
    }

    pub(super) fn validate_strided_inputs(
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<(), TensorError> {
        if inputs.len() != op.operands.len() {
            return Err(error(
                ErrorCode::InputMismatch,
                "wrong device operand count",
            ));
        }
        for (buffer, operand) in inputs.iter().zip(op.operands) {
            let rows = if operand.is_constant { 1 } else { op.rows };
            if operand
                .offset
                .checked_add(operand.descriptor.byte_size(rows)?)
                .is_none_or(|end| end > buffer.byte_len())
            {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "device operand is too short",
                ));
            }
        }
        Ok(())
    }

    #[cfg(not(te_rocm))]
    pub(super) fn strided_reduction(
        &mut self,
        (space, len, stride): (Strided, u32, u32),
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        Self::validate_strided_inputs(op, inputs)?;
        let [input] = inputs else {
            return Err(error(
                ErrorCode::InputMismatch,
                "expected one reduction input",
            ));
        };
        if !input.is_on(self) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "view belongs to another stream",
            ));
        }
        let mut out = self.graph_output(op)?;
        // Mirror the dense product/min/max reduction tree, including rounding.
        // Sum a line within a warp to avoid block-wide barriers and
        // a separate partial-sum buffer for ordinary views.
        let (parallel, config) = match space.op {
            0 if (32..2048).contains(&len) => (2u32, blocks(space.count.div_ceil(8))),
            0 if len >= 2048 => (1, blocks(space.count)),
            1..=3 if len >= 64 && space.count < 4096 => (1, blocks(space.count)),
            _ => (0, threads(space.count)),
        };
        let params = Space(space);
        let stream = self.kernel_stream().clone();
        let mut launch = stream.launch_builder(&self.strided.view_reduce);
        launch
            .arg(input.values())
            .arg(out.values_mut())
            .arg(&params)
            .arg(&len)
            .arg(&stride)
            .arg(&parallel);
        // SAFETY: ViewReduction::call validates the view geometry against the
        // base operand, checked above. Each line writes one dense output.
        unsafe { launch.launch(config) }.map_err(|e| driver_error("reduce strided view", &e))?;
        self.reduction_dispatches += 1;
        Ok(out)
    }

    pub(super) fn strided_into(
        &mut self,
        call: Call,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
        out: &mut GraphBuffer,
    ) -> Result<(), TensorError> {
        self.strided_with_layout(call, op, inputs, out, [false; 2])
    }

    fn strided_with_layout(
        &mut self,
        call: Call,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
        out: &mut GraphBuffer,
        transpose: [bool; 2],
    ) -> Result<(), TensorError> {
        let stream = self.kernel_stream().clone();
        let count = elements(op.output, op.rows) as u32;
        let functions = &self.strided;
        let launched = |result: Result<_, _>| {
            result
                .map(|_: Option<_>| ())
                .map_err(|e| driver_error("launch a graph operation", &e))
        };
        let double = op.operands[0].descriptor.dtype == DType::Float64;
        match call {
            Call::SumPartial { dtype, len, inner } => {
                let mut call = stream.launch_builder(&functions.sum_partial);
                call.arg(inputs[0].values())
                    .arg(out.values_mut())
                    .arg(&dtype)
                    .arg(&len)
                    .arg(&inner);
                // SAFETY: one block per lane writes two words within the
                // checked output. The leading-axis stride is inner.
                launched(unsafe { call.launch(blocks(count / 2)) })?;
            }
            Call::Contains {
                len,
                queries,
                set_step,
                query_step,
            } => {
                let mut launch = stream.launch_builder(&functions.contains);
                launch
                    .arg(inputs[0].values())
                    .arg(inputs[1].values())
                    .arg(out.values_mut())
                    .arg(&count)
                    .arg(&len)
                    .arg(&queries)
                    .arg(&set_step)
                    .arg(&query_step);
                // SAFETY: checked UInt32 rows, with zero steps for shared inputs.
                launched(unsafe { launch.launch(threads(count)) })?;
            }
            Call::Scatter(params) => {
                self.graph_kernel = Some(if params[7] == 0 {
                    "Scatter"
                } else {
                    "ScatterAdd"
                });
                let shape = Scatter(params);
                let mut launch = stream.launch_builder(&functions.scatter);
                launch
                    .arg(inputs[0].values())
                    .arg(inputs[1].values())
                    .arg(inputs[2].values())
                    .arg(out.values_mut())
                    .arg(&shape);
                // SAFETY: Call validates the three input shapes and row strides.
                // Indices are compared to a valid coordinate, never dereferenced.
                launched(unsafe { launch.launch(threads(count)) })?;
            }
            Call::Conv2d(params) => {
                self.graph_kernel = Some("Conv2d");
                // Keep a tile inside one group. The kernel uses the same
                // width when it maps the thread index to output channels.
                let per_group = params[5] / params[16];
                let lanes = if per_group.is_multiple_of(4) { 4 } else { 1 };
                let shape = Convolution(params);
                let mut launch = stream.launch_builder(&functions.conv2d);
                launch
                    .arg(inputs[0].values())
                    .arg(inputs[1].values())
                    .arg(out.values_mut())
                    .arg(&shape);
                // SAFETY: Call validated NCHW/OIHW extents and group divisibility.
                // Each thread owns distinct output words and skips padded taps.
                launched(unsafe { launch.launch(threads(count / lanes)) })?;
            }
            Call::HalfDecode {
                count: stored,
                encoding,
            } => {
                let mut launch = stream.launch_builder(&functions.decode_half);
                launch
                    .arg(inputs[0].values())
                    .arg(out.values_mut())
                    .arg(&count)
                    .arg(&stored)
                    .arg(&encoding);
                // SAFETY: the validated source holds stored half words and
                // the kernel repeats those words over the dense output.
                launched(unsafe { launch.launch(threads(count)) })?;
            }
            Call::HalfMatMul {
                batch,
                rows,
                k,
                m,
                lhs,
                rhs,
            } => {
                #[cfg(not(te_rocm))]
                if lhs == rhs
                    && batch.count == 1
                    && batch.a_start == 0
                    && batch.b_start == 0
                    && batch.out_start == 0
                    && transpose == [false; 2]
                    && self.half_gemm(inputs, out, [rows, k, m], lhs)?
                {
                    self.graph_kernel = Some("HalfGemmEx");
                    return Ok(());
                }
                self.graph_kernel = Some("HalfMatMul");
                let space = Space(batch);
                let mut launch = stream.launch_builder(&functions.matmul_half);
                launch
                    .arg(inputs[0].values())
                    .arg(inputs[1].values())
                    .arg(out.values_mut())
                    .arg(&space)
                    .arg(&rows)
                    .arg(&k)
                    .arg(&m)
                    .arg(&lhs)
                    .arg(&rhs);
                let config = LaunchConfig {
                    grid_dim: (
                        m.div_ceil(64),
                        rows.div_ceil(64).min(MAX_GRID),
                        batch.count.min(MAX_GRID),
                    ),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: batch offsets count elements, the kernel reads
                // each operand at its checked width, and clips edge tiles.
                launched(unsafe { launch.launch(config) })?;
            }
            Call::DequantizeQ8 { n, m, stored } => {
                let mut launch = stream.launch_builder(&functions.dequantize_q8);
                launch
                    .arg(inputs[0].values())
                    .arg(out.values_mut())
                    .arg(&count)
                    .arg(&n)
                    .arg(&m)
                    .arg(&stored);
                // SAFETY: validated Q8_0 matrices contain complete column blocks.
                launched(unsafe { launch.launch(threads(count)) })?;
            }
            Call::Wide(params) => {
                let params = Wide(params);
                let mut launch = stream.launch_builder(&functions.wide);
                launch
                    .arg(inputs[0].values())
                    .arg(inputs[inputs.len() - 1].values())
                    .arg(out.values_mut())
                    .arg(&params)
                    .arg(&count);
                // SAFETY: checked strided geometry and matching integer buffers.
                launched(unsafe { launch.launch(threads(count)) })?;
            }
            Call::Map(first, second) => {
                let last = inputs[inputs.len() - 1];
                for (index, space) in [Some(first), second].into_iter().enumerate() {
                    let Some(space) = space.filter(|space| space.count > 0) else {
                        continue;
                    };
                    let (threads, space) = (threads(space.count), Space(space));
                    let mut launch = stream.launch_builder(if double {
                        &functions.strided_map_f64
                    } else {
                        &functions.map
                    });
                    launch
                        .arg(inputs[index].values())
                        .arg(last.values())
                        .arg(out.values_mut())
                        .arg(&space);
                    // SAFETY: the space covers the operands, whose sizes are
                    // checked above, and every output element once.
                    launched(unsafe { launch.launch(threads) })?;
                }
            }
            Call::MatMul {
                batch,
                rows,
                k,
                m,
                bytes,
            } => {
                if !bytes
                    && !double
                    && !transpose[0]
                    && batch.count == 1
                    && self.packed_product(
                        inputs[0],
                        inputs[1],
                        out.values_mut(),
                        [rows, k, m],
                        [batch.a_start, batch.b_start],
                        transpose[1],
                    )?
                {
                    return Ok(());
                }
                // A left transpose prevents collapsing the batch into one
                // tall GEMM. Stage each single-tile matrix in one block.
                let one_tile = transpose[0] && batch.count > 1 && rows <= 64 && m <= 64;
                if !bytes
                    && !one_tile
                    && let Some(blas) = &self.blas
                    && let Some(products) = Products::new(&batch, rows, k, m, transpose)
                {
                    // SAFETY: the space covers the operands, whose sizes are
                    // checked above, and the output, a separate allocation.
                    return unsafe {
                        products.run(
                            blas,
                            double,
                            inputs[0].values(),
                            inputs[1].values(),
                            out.values_mut(),
                        )
                    };
                }
                if bytes {
                    return self.converted_product(
                        batch,
                        [rows, k, m],
                        Bank::default(),
                        inputs,
                        out,
                    );
                }
                let space = Space(batch);
                let flags = u32::from(transpose[0]) | (u32::from(transpose[1]) << 1);
                let mut launch = stream.launch_builder(if flags != 0 {
                    &functions.transposed
                } else if double {
                    &functions.strided_matmul_f64
                } else {
                    &functions.matmul
                });
                launch
                    .arg(inputs[0].values())
                    .arg(inputs[1].values())
                    .arg(out.values_mut())
                    .arg(&space)
                    .arg(&rows)
                    .arg(&k)
                    .arg(&m);
                let config = if flags != 0 {
                    launch.arg(&flags);
                    LaunchConfig {
                        grid_dim: (
                            m.div_ceil(64),
                            rows.div_ceil(64).min(MAX_GRID),
                            batch.count.min(MAX_GRID),
                        ),
                        block_dim: (16, 16, 1),
                        shared_mem_bytes: 0,
                    }
                } else {
                    threads(count)
                };
                // SAFETY: as above, for the matrices of the space.
                launched(unsafe { launch.launch(config) })?;
            }
            Call::SelectedMatMul {
                batch,
                rows,
                k,
                m,
                matrices,
                bank,
            } => {
                // An invalid selection skips writes. A later graph can
                // consume this buffer before the status reaches the host.
                stream
                    .memset_zeros(out.values_mut())
                    .map_err(|e| driver_error("initialize selected result", &e))?;
                self.check_status = true;
                let bank = Bank {
                    chosen: inputs[2].values().device_ptr(&stream).0,
                    invalid: self.status.device_ptr(&stream).0,
                    start: bank,
                    matrices,
                };
                self.converted_product(batch, [rows, k, m], bank, inputs, out)?;
            }
            Call::Gather {
                outer,
                len,
                inner,
                selected,
                input_step,
                index_step,
                width,
            } => {
                let count = (op.output.byte_size(op.rows)? / width as usize) as u32;
                let function = match width {
                    1 => &functions.gather_8,
                    2 => &functions.gather_16,
                    4 => &functions.gather_32,
                    _ => &functions.gather_64,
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
            Call::ReduceSum { len, inner } | Call::Reduce { len, inner, .. } if double => {
                let code = if let Call::Reduce { op, .. } = call {
                    op
                } else {
                    3u32
                };
                let mut launch = stream.launch_builder(&functions.reduce_in_blocks_f64);
                launch
                    .arg(inputs[0].values())
                    .arg(out.values_mut())
                    .arg(&len)
                    .arg(&inner)
                    .arg(&code);
                // SAFETY: one block for each output, with the checked reduction stride.
                launched(unsafe { launch.launch(blocks(count)) })?;
            }
            Call::LargeTopK(plan) => {
                let mut src = GraphBuffer::uninit(&stream, plan.buffer_bytes())?;
                let mut dst = GraphBuffer::uninit(&stream, plan.buffer_bytes())?;
                let precision = u32::from(double);
                for pass in plan.passes() {
                    let target = if pass.final_pass { &mut *out } else { &mut dst };
                    let mut launch = stream.launch_builder(&functions.large_top_k);
                    launch
                        .arg(inputs[0].values())
                        .arg(src.values())
                        .arg(target.values_mut());
                    for arg in &pass.args {
                        launch.arg(arg);
                    }
                    launch.arg(&precision);
                    // SAFETY: the tile pass ignores src. Each merge reads only
                    // initialized ranks, and only the final pass writes out.
                    launched(unsafe { launch.launch(blocks(pass.blocks)) })?;
                    std::mem::swap(&mut src, &mut dst);
                }
            }
            Call::TopK {
                lines,
                len,
                k,
                indices,
            }
            | Call::Sort {
                lines,
                len,
                k,
                indices,
            } if double => {
                let indices = u32::from(indices);
                let mut launch = stream.launch_builder(&functions.top_k_f64);
                launch
                    .arg(inputs[0].values())
                    .arg(out.values_mut())
                    .arg(&len)
                    .arg(&k)
                    .arg(&indices);
                // SAFETY: each block reads len doubles and writes k values or indices.
                launched(unsafe { launch.launch(blocks(lines)) })?;
            }
            Call::Softmax { lines, len } if double => {
                let mut launch = stream.launch_builder(&functions.softmax_f64);
                launch
                    .arg(inputs[0].values())
                    .arg(out.values_mut())
                    .arg(&len);
                // SAFETY: one block for each checked input and output line.
                launched(unsafe { launch.launch(blocks(lines)) })?;
            }
            Call::ReduceSum { len, inner } => {
                // Adjacent threads read adjacent elements, which wins for wide steps.
                let adders = if inner > 2048 {
                    Adders::Thread
                } else {
                    Adders::select(count, len)
                };
                self.launch_reduce_sum(inputs[0], out, count, len, inner, Some(adders))?;
            }
            Call::Reduce { op, len, inner } => {
                let (x, out) = (inputs[0].values(), out.values_mut());
                // Many results keep the device busy with a thread each.
                if len < 64 || count >= 4096 {
                    let mut launch = stream.launch_builder(&functions.reduce_in_threads);
                    launch.arg(x).arg(out).arg(&count).arg(&len).arg(&inner);
                    launch.arg(&op);
                    // SAFETY: as above, with a thread for each result.
                    launched(unsafe { launch.launch(threads(count)) })?;
                } else {
                    let mut launch = stream.launch_builder(&functions.reduce_in_blocks);
                    launch.arg(x).arg(out).arg(&len).arg(&inner).arg(&op);
                    // SAFETY: as above, with a block for each result.
                    launched(unsafe { launch.launch(blocks(count)) })?;
                }
            }
            Call::Cumulative { op, lines, len } => {
                let mut launch = stream.launch_builder(if double {
                    &functions.cumulative_f64
                } else {
                    &functions.cumulative
                });
                launch
                    .arg(inputs[0].values())
                    .arg(out.values_mut())
                    .arg(&len)
                    .arg(&op);
                // SAFETY: as above, with a block for each stored line.
                launched(unsafe { launch.launch(blocks(lines)) })?;
            }
            Call::Sort {
                lines,
                len,
                k,
                indices,
            } => {
                let indices = u32::from(indices);
                let mut launch = stream.launch_builder(&functions.sort_lines);
                launch
                    .arg(inputs[0].values())
                    .arg(out.values_mut())
                    .arg(&len)
                    .arg(&k)
                    .arg(&indices);
                // SAFETY: as above, with a block for each stored line of at
                // most `MAX_SORTED` elements.
                launched(unsafe { launch.launch(blocks(lines)) })?;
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
            Call::Bytes(call) => self.byte_product(call, inputs, out, false)?,
        }
        Ok(())
    }

    pub(super) fn byte_product(
        &mut self,
        call: tensor_engine_runtime::strided::Bytes,
        inputs: &[&GraphBuffer],
        out: &mut GraphBuffer,
        accumulate: bool,
    ) -> Result<(), TensorError> {
        let stream = self.kernel_stream().clone();
        let functions = &self.strided;
        let add = u32::from(accumulate);
        let launched = |result: Result<_, _>| {
            result
                .map(|_: Option<_>| ())
                .map_err(|e| driver_error("launch a quantized product", &e))
        };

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
            let mut launch = stream.launch_builder(if accumulate {
                &functions.mma_add
            } else {
                &self.kernel_i8_mma
            });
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

        if call.matrices != 0 && !accumulate {
            stream
                .memset_zeros(out.values_mut())
                .map_err(|e| driver_error("initialize selected byte result", &e))?;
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
                .arg(&first)
                .arg(&add);
            let config = LaunchConfig {
                grid_dim: (
                    call.m.div_ceil(if call.is_q8 { 8 } else { 32 }),
                    MAX_GRID.min(call.rows - first),
                    1,
                ),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: a block for 8 or 32 columns of each output row. The
            // kernel reads indices only to select, and checks them.
            launched(unsafe { launch.launch(config) })?;
        }
        Ok(())
    }
}
