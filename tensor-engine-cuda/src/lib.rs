//! Matrix multiplication on an NVIDIA GPU with CUDA. Only Linux has this
//! backend; on other systems the crate is empty.
//!
//! A [`Device`] owns a CUDA context, a stream and the kernels compiled with
//! NVRTC. [`Device::upload`] copies a constant right operand into device
//! memory once. Each [`Device::matmul`] call copies the left operand to the
//! device, runs the kernels, waits for the stream and copies the result back.
//! The same [`DeviceMatrix`] can serve any number of calls.
//!
//! The supported operands are the same as for `tensor_engine_cpu::matmul`:
//! `Float32` times `Float32`, `Int8` or `Q8_0`, and `Float64` times `Float64`.
//! For the 8-bit operands the left rows are rounded to 8 bits in groups of 32
//! values, as the CPU does, and products are summed in integers.
//!
//! The CUDA driver and NVRTC are loaded when [`Device::new`] runs, so the crate
//! builds without the CUDA toolkit. The GPU may fuse operations differently
//! from the CPU, so floating-point results agree with
//! `tensor_engine_cpu::matmul` only up to the rounding error of the sum.

#![cfg(target_os = "linux")]

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::sys::CUstream;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::compile_ptx;
use tensor_engine_core::{
    DType, Element, ErrorCode, MatmulAccelerator, Q8Block, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError, infer_matmul,
};

/// Kernels. Each output element is one thread, except in `quantize`, where
/// one thread rounds one group of up to 32 values of the left operand.
///
/// `lhs_period` is 0 when the left operand has a row for every output row,
/// and otherwise the number of rows it is stored with, since a constant
/// operand repeats.
const SOURCE: &str = r#"
#define GROUP 32

extern "C" __global__ void matmul_f32(
    const float *lhs, const float *rhs, float *out,
    unsigned int rows, unsigned int n, unsigned int m, unsigned int lhs_period)
{
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= m) {
        return;
    }
    unsigned int lhs_row = lhs_period == 0 ? row : row % lhs_period;
    const float *a = lhs + (size_t)lhs_row * n;
    float sum = 0.0f;
    for (unsigned int i = 0; i < n; i++) {
        sum = fmaf(a[i], rhs[(size_t)i * m + col], sum);
    }
    out[(size_t)row * m + col] = sum;
}

extern "C" __global__ void matmul_f64(
    const double *lhs, const double *rhs, double *out,
    unsigned int rows, unsigned int n, unsigned int m, unsigned int lhs_period)
{
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= m) {
        return;
    }
    unsigned int lhs_row = lhs_period == 0 ? row : row % lhs_period;
    const double *a = lhs + (size_t)lhs_row * n;
    double sum = 0.0;
    for (unsigned int i = 0; i < n; i++) {
        sum = fma(a[i], rhs[(size_t)i * m + col], sum);
    }
    out[(size_t)row * m + col] = sum;
}

/// Rounds one group of up to 32 values of the left operand to 8 bits, as the
/// CPU does: the scale is max|x| / 127, and values are rounded to the nearest
/// integer with ties to even. A group with NaN or infinity gets a NaN scale,
/// and an all-zero group gets scale 0.
extern "C" __global__ void quantize(
    const float *x, signed char *q, float *scales,
    unsigned int rows, unsigned int n, unsigned int blocks)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * blocks) {
        return;
    }
    unsigned int r = idx / blocks;
    unsigned int b = idx % blocks;
    unsigned int start = b * GROUP;
    unsigned int end = min(n, start + GROUP);
    const float *xs = x + (size_t)r * n;
    signed char *qs = q + (size_t)r * n;

    float maxabs = 0.0f;
    bool finite = true;
    for (unsigned int i = start; i < end; i++) {
        float v = xs[i];
        finite = finite && isfinite(v);
        maxabs = fmaxf(maxabs, fabsf(v));
    }
    if (!finite) {
        scales[idx] = __int_as_float(0x7fc00000);
        for (unsigned int i = start; i < end; i++) qs[i] = 0;
        return;
    }
    if (maxabs == 0.0f) {
        scales[idx] = 0.0f;
        for (unsigned int i = start; i < end; i++) qs[i] = 0;
        return;
    }
    float s = maxabs / 127.0f;
    float inv = 1.0f / s;
    for (unsigned int i = start; i < end; i++) {
        float v;
        if (isfinite(inv)) {
            v = rintf(xs[i] * inv);
        } else {
            // The scale is subnormal, so the reciprocal does not fit in a float.
            v = (float)rint((double)xs[i] / ((double)maxabs / 127.0));
        }
        v = fminf(fmaxf(v, -127.0f), 127.0f);
        qs[i] = (signed char)v;
    }
    scales[idx] = s;
}

/// Converts an IEEE 754 half-precision number, given as its bits.
__device__ float half_to_float(unsigned int h) {
    unsigned int sign = (h >> 15) & 1u;
    unsigned int exponent = (h >> 10) & 0x1Fu;
    unsigned int mantissa = h & 0x3FFu;
    float v;
    if (exponent == 0) {
        v = ldexpf((float)mantissa, -24);
    } else if (exponent == 31) {
        v = mantissa ? __int_as_float(0x7fc00000) : __int_as_float(0x7f800000);
    } else {
        v = ldexpf((float)(mantissa | 0x400u), (int)exponent - 25);
    }
    return sign ? -v : v;
}

/// Products of quantized rows and `Int8` weights, which are row-major.
extern "C" __global__ void matmul_i8(
    const signed char *q, const float *scales, const signed char *w, float *out,
    unsigned int rows, unsigned int n, unsigned int m, unsigned int blocks,
    unsigned int lhs_period)
{
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= m) {
        return;
    }
    unsigned int lr = lhs_period == 0 ? row : row % lhs_period;
    const signed char *qr = q + (size_t)lr * n;
    const float *sr = scales + (size_t)lr * blocks;
    float acc = 0.0f;
    for (unsigned int b = 0; b < blocks; b++) {
        unsigned int start = b * GROUP;
        unsigned int end = min(n, start + GROUP);
        int isum = 0;
        for (unsigned int i = start; i < end; i++) {
            isum += (int)qr[i] * (int)w[(size_t)i * m + col];
        }
        acc = fmaf((float)isum, sr[b], acc);
    }
    out[(size_t)row * m + col] = acc;
}

/// Products of quantized rows and `Q8_0` weights. Each column is a run of
/// 34-byte blocks: a half-precision scale, then 32 values.
extern "C" __global__ void matmul_q8(
    const signed char *q, const float *scales, const unsigned char *w, float *out,
    unsigned int rows, unsigned int n, unsigned int m, unsigned int blocks,
    unsigned int lhs_period)
{
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= m) {
        return;
    }
    unsigned int lr = lhs_period == 0 ? row : row % lhs_period;
    const signed char *qr = q + (size_t)lr * n;
    const float *sr = scales + (size_t)lr * blocks;
    float acc = 0.0f;
    for (unsigned int b = 0; b < blocks; b++) {
        const unsigned char *blk = w + ((size_t)col * blocks + b) * 34;
        float wscale = half_to_float((unsigned int)blk[0] | ((unsigned int)blk[1] << 8));
        const signed char *vals = (const signed char *)(blk + 2);
        unsigned int start = b * GROUP;
        unsigned int end = min(n, start + GROUP);
        int isum = 0;
        for (unsigned int i = start; i < end; i++) {
            isum += (int)qr[i] * (int)vals[i - start];
        }
        acc = fmaf((float)isum * wscale, sr[b], acc);
    }
    out[(size_t)row * m + col] = acc;
}
"#;

const BLOCK: u32 = 16;
const GROUP: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

/// A floating-point element type that the kernels handle.
pub trait Scalar: Element + DeviceRepr + ValidAsZeroBits + Copy {}

impl Scalar for f32 {}
impl Scalar for f64 {}

/// A CUDA device with a stream and the compiled kernels.
pub struct Device {
    stream: Arc<CudaStream>,
    kernel_f32: CudaFunction,
    kernel_f64: CudaFunction,
    quantize: CudaFunction,
    kernel_i8: CudaFunction,
    kernel_q8: CudaFunction,
}

/// The default limit of the device memory that `CachedDevice` keeps for
/// constant matrices.
pub const DEFAULT_CACHE_BYTES: usize = 4 << 30;

/// A device that keeps each constant matrix in device memory, once per
/// cache_key, so the runtime can reuse it for every call.
///
/// The matrices together stay within a limit. When a new matrix does not fit,
/// the least recently used ones are dropped. A matrix over the whole limit is
/// computed without being kept.
pub struct CachedDevice {
    device: Device,
    matrices: HashMap<([u8; 16], TensorDescriptor, usize), CachedMatrix>,
    /// Device bytes of the matrices in `matrices`.
    cached_bytes: usize,
    limit: usize,
    /// Counts calls, to order uses for eviction.
    clock: u64,
}

struct CachedMatrix {
    matrix: DeviceMatrix,
    bytes: usize,
    last_use: u64,
}

impl CachedDevice {
    /// Opens the first CUDA device, like `Device::new`, with the default limit.
    pub fn new() -> Result<Self, TensorError> {
        Self::with_ordinal(0)
    }

    /// Opens the CUDA device with the given ordinal, from 0, with the default
    /// limit.
    pub fn with_ordinal(ordinal: usize) -> Result<Self, TensorError> {
        Self::with_limit(ordinal, DEFAULT_CACHE_BYTES)
    }

    /// Opens the CUDA device with the given ordinal, from 0, like
    /// `Device::with_external_stream`, with the default limit.
    ///
    /// # Safety
    ///
    /// See `Device::with_external_stream`.
    pub unsafe fn with_external_stream(
        ordinal: usize,
        stream: CUstream,
    ) -> Result<Self, TensorError> {
        Ok(Self {
            // SAFETY: as the caller of this function guarantees.
            device: unsafe { Device::with_external_stream(ordinal, stream)? },
            matrices: HashMap::new(),
            cached_bytes: 0,
            limit: DEFAULT_CACHE_BYTES,
            clock: 0,
        })
    }

    /// Opens the CUDA device with the given ordinal, from 0, and keeps at most
    /// `limit` bytes of constant matrices.
    pub fn with_limit(ordinal: usize, limit: usize) -> Result<Self, TensorError> {
        Ok(Self {
            device: Device::with_ordinal(ordinal)?,
            matrices: HashMap::new(),
            cached_bytes: 0,
            limit,
            clock: 0,
        })
    }

    /// Device bytes of the constant matrices kept now.
    pub fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }
}

impl MatmulAccelerator for CachedDevice {
    fn matmul(
        &mut self,
        cache_key: &[u8; 16],
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<bool, TensorError> {
        // Equal cache_keys name equal contents, and the descriptor and size
        // are part of the key, so a mismatched reuse cannot happen.
        let key = (*cache_key, rhs.descriptor.clone(), rhs.data.byte_len());
        self.clock += 1;
        if !self.matrices.contains_key(&key) {
            let bytes = rhs.data.byte_len();
            if bytes > self.limit {
                // Too large to keep: compute with a matrix that is dropped.
                let matrix = self.device.upload(rhs)?;
                self.device.matmul(lhs, &matrix, output)?;
                return Ok(true);
            }
            while self.cached_bytes + bytes > self.limit {
                let oldest = self
                    .matrices
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_use)
                    .map(|(key, _)| key.clone());
                let Some(oldest) = oldest else { break };
                if let Some(entry) = self.matrices.remove(&oldest) {
                    self.cached_bytes -= entry.bytes;
                }
            }
            let matrix = self.device.upload(rhs)?;
            self.cached_bytes += bytes;
            self.matrices.insert(
                key.clone(),
                CachedMatrix {
                    matrix,
                    bytes,
                    last_use: 0,
                },
            );
        }
        let entry = self
            .matrices
            .get_mut(&key)
            .ok_or_else(|| error(ErrorCode::Internal, "the cache lost a matrix"))?;
        entry.last_use = self.clock;
        self.device.matmul(lhs, &entry.matrix, output)?;
        Ok(true)
    }
}

/// A constant matrix `[n, m]` that stays in device memory.
pub struct DeviceMatrix {
    descriptor: TensorDescriptor,
    buffer: Buffer,
}

/// Device storage of a matrix, by element type.
enum Buffer {
    F32(CudaSlice<f32>),
    F64(CudaSlice<f64>),
    I8(CudaSlice<i8>),
    /// The raw bytes of the blocks, see `matmul_q8`.
    Q8(CudaSlice<u8>),
}

impl DeviceMatrix {
    /// Descriptor of one matrix, with shape `[n, m]`.
    pub fn descriptor(&self) -> &TensorDescriptor {
        &self.descriptor
    }
}

/// Sizes of one product, and the arguments of the kernels that use them.
#[derive(Clone, Copy)]
struct Dims {
    /// Rows of the output.
    rows: u32,
    n: u32,
    m: u32,
    /// Groups of 32 values in a row of the left operand.
    blocks: u32,
    /// Rows of the left operand that are stored.
    stored_rows: u32,
    lhs_period: u32,
}

impl Device {
    /// Opens the first CUDA device and compiles the kernels.
    pub fn new() -> Result<Self, TensorError> {
        Self::with_ordinal(0)
    }

    /// Opens the CUDA device with the given ordinal, from 0.
    pub fn with_ordinal(ordinal: usize) -> Result<Self, TensorError> {
        Self::open(ordinal, None)
    }

    /// Opens the CUDA device with the given ordinal, from 0, and runs the products on `stream`, which the caller
    /// owns, instead of a stream of its own. The device's primary context is retained, so memory allocated through
    /// it is the device's default memory pool, the same one other users of the primary context allocate from.
    ///
    /// # Safety
    ///
    /// `stream` must be a valid stream of the primary context of the device `ordinal`. It must not be destroyed while
    /// the returned device, or anything holding it, is in use. Work queued on `stream` before a product runs before
    /// it, in stream order.
    pub unsafe fn with_external_stream(
        ordinal: usize,
        stream: CUstream,
    ) -> Result<Self, TensorError> {
        Self::open(ordinal, Some(stream))
    }

    fn open(ordinal: usize, external_stream: Option<CUstream>) -> Result<Self, TensorError> {
        // Without the libraries, cudarc panics instead of returning an error.
        // Check first, so that callers without a GPU get an error.
        // SAFETY: the checks only try to load the libraries.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "no CUDA driver library (libcuda)",
            ));
        }
        // SAFETY: as above, for NVRTC.
        if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
            return Err(error(ErrorCode::ResourceExhausted, "no NVRTC library"));
        }
        let context = CudaContext::new(ordinal).map_err(|e| driver_error("open the device", &e))?;
        let stream = match external_stream {
            // SAFETY: the caller of `with_external_stream` guarantees that the stream belongs to this primary context
            // and outlives the device.
            Some(cu_stream) => unsafe { context.wrap_borrowed_stream(cu_stream) },
            None => context.default_stream(),
        };
        let ptx = compile_ptx(SOURCE).map_err(|e| {
            error(
                ErrorCode::Internal,
                format!("cannot compile the kernels: {e:?}"),
            )
        })?;
        let module = context
            .load_module(ptx)
            .map_err(|e| driver_error("load the kernels", &e))?;
        let function = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| driver_error("find a kernel", &e))
        };
        Ok(Self {
            stream,
            kernel_f32: function("matmul_f32")?,
            kernel_f64: function("matmul_f64")?,
            quantize: function("quantize")?,
            kernel_i8: function("matmul_i8")?,
            kernel_q8: function("matmul_q8")?,
        })
    }

    /// Copies a constant matrix of shape `[n, m]` to the device. The element
    /// type is `Float32`, `Float64`, `Int8` or `Q8_0`. The row count of
    /// `matrix` is not kept: the matrix is shared by all rows.
    pub fn upload(&self, matrix: &TensorBatch<'_>) -> Result<DeviceMatrix, TensorError> {
        let descriptor = &matrix.descriptor;
        if !matches!(
            descriptor.dtype,
            DType::Float32 | DType::Float64 | DType::Int8 | DType::Q8_0
        ) {
            return Err(error(
                ErrorCode::UnsupportedDType,
                format!("CUDA matmul does not support {:?}", descriptor.dtype),
            ));
        }
        if descriptor.rank() != 2 {
            return Err(error(
                ErrorCode::UnsupportedRank,
                format!("a device matrix has rank 2, not {}", descriptor.rank()),
            ));
        }
        if !matrix.is_constant {
            return Err(error(
                ErrorCode::InputMismatch,
                "a device matrix must be constant",
            ));
        }
        matrix.check("matrix")?;
        let buffer = match descriptor.dtype {
            DType::Float32 => Buffer::F32(self.upload_values(matrix.data.as_slice::<f32>()?)?),
            DType::Float64 => Buffer::F64(self.upload_values(matrix.data.as_slice::<f64>()?)?),
            DType::Int8 => Buffer::I8(self.upload_values(matrix.data.as_slice::<i8>()?)?),
            _ => Buffer::Q8(self.upload_values(q8_bytes(matrix)?)?),
        };
        Ok(DeviceMatrix {
            descriptor: descriptor.clone(),
            buffer,
        })
    }

    /// Multiplies each row of `lhs` by `rhs`, like `tensor_engine_cpu::matmul`
    /// does for the same operand types. Waits until the GPU has finished.
    ///
    /// On error discard the output.
    pub fn matmul(
        &self,
        lhs: &TensorBatch<'_>,
        rhs: &DeviceMatrix,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let result = infer_matmul(&lhs.descriptor, &rhs.descriptor)?;
        if output.descriptor != result {
            return Err(error(
                ErrorCode::OutputMismatch,
                format!("output is {:?}, expected {result:?}", output.descriptor),
            ));
        }
        if lhs.rows != output.rows {
            return Err(error(
                ErrorCode::RowCountMismatch,
                format!(
                    "row counts are {} (lhs), {} (output)",
                    lhs.rows, output.rows
                ),
            ));
        }
        lhs.check("lhs")?;
        output.check("output")?;

        let n = rhs.descriptor.shape[0];
        let m = rhs.descriptor.shape[1];
        let k = if lhs.descriptor.rank() == 1 {
            1
        } else {
            lhs.descriptor.shape[0]
        };
        let rows = lhs.rows.checked_mul(k).ok_or_else(overflow)?;
        let out_elements = rows.checked_mul(m).ok_or_else(overflow)?;
        if out_elements == 0 {
            return Ok(());
        }
        let blocks = n.div_ceil(GROUP);
        let stored_rows = if lhs.is_constant { k } else { rows };
        // Every buffer is indexed with 32-bit integers in the kernels.
        let dims = Dims {
            rows: to_u32(rows)?,
            n: to_u32(n)?,
            m: to_u32(m)?,
            blocks: to_u32(blocks)?,
            stored_rows: to_u32(stored_rows)?,
            lhs_period: if lhs.is_constant { to_u32(k)? } else { 0 },
        };
        to_u32(out_elements)?;
        to_u32(stored_rows * n)?;

        // `infer_matmul` has checked that the operand types are supported.
        match &rhs.buffer {
            Buffer::F32(weights) => {
                let lhs_values = lhs.data.as_slice::<f32>()?;
                let computed =
                    self.run(&self.kernel_f32, lhs_values, weights, dims, out_elements)?;
                write_output(output, &computed)
            }
            Buffer::F64(weights) => {
                let lhs_values = lhs.data.as_slice::<f64>()?;
                let computed =
                    self.run(&self.kernel_f64, lhs_values, weights, dims, out_elements)?;
                write_output(output, &computed)
            }
            Buffer::I8(weights) => {
                let lhs_values = lhs.data.as_slice::<f32>()?;
                let computed =
                    self.run_quantized(&self.kernel_i8, lhs_values, weights, dims, out_elements)?;
                write_output(output, &computed)
            }
            Buffer::Q8(weights) => {
                let lhs_values = lhs.data.as_slice::<f32>()?;
                let computed =
                    self.run_quantized(&self.kernel_q8, lhs_values, weights, dims, out_elements)?;
                write_output(output, &computed)
            }
        }
    }

    /// Launches `kernel` for a product of two floating-point operands.
    fn run<T: Scalar>(
        &self,
        kernel: &CudaFunction,
        lhs: &[T],
        rhs: &CudaSlice<T>,
        dims: Dims,
        out_elements: usize,
    ) -> Result<Vec<T>, TensorError> {
        let lhs_buffer = self.upload_values(lhs)?;
        let out_buffer = self
            .stream
            .alloc_zeros::<T>(out_elements)
            .map_err(|e| driver_error("allocate output", &e))?;

        let config = LaunchConfig {
            grid_dim: (dims.m.div_ceil(BLOCK), dims.rows.div_ceil(BLOCK), 1),
            block_dim: (BLOCK, BLOCK, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(kernel);
        builder
            .arg(&lhs_buffer)
            .arg(rhs)
            .arg(&out_buffer)
            .arg(&dims.rows)
            .arg(&dims.n)
            .arg(&dims.m)
            .arg(&dims.lhs_period);
        // SAFETY: the arguments match the parameters of the kernel, and the
        // grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;

        self.stream
            .clone_dtoh(&out_buffer)
            .map_err(|e| driver_error("copy the result", &e))
    }

    /// Rounds the left operand to 8 bits, then launches `kernel` with the
    /// 8-bit weights.
    fn run_quantized<W: DeviceRepr>(
        &self,
        kernel: &CudaFunction,
        lhs: &[f32],
        weights: &CudaSlice<W>,
        dims: Dims,
        out_elements: usize,
    ) -> Result<Vec<f32>, TensorError> {
        let stored = dims.stored_rows as usize;
        let n = dims.n as usize;
        let blocks = dims.blocks as usize;
        let lhs_buffer = self.upload_values(lhs)?;
        let quantized = self
            .stream
            .alloc_zeros::<i8>((stored * n).max(1))
            .map_err(|e| driver_error("allocate quantized rows", &e))?;
        let scales = self
            .stream
            .alloc_zeros::<f32>((stored * blocks).max(1))
            .map_err(|e| driver_error("allocate scales", &e))?;
        let out_buffer = self
            .stream
            .alloc_zeros::<f32>(out_elements)
            .map_err(|e| driver_error("allocate output", &e))?;

        // One thread per group of the left operand.
        let groups = stored * blocks;
        let rounding = LaunchConfig {
            grid_dim: (groups.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let stored_rows = dims.stored_rows;
        let mut builder = self.stream.launch_builder(&self.quantize);
        builder
            .arg(&lhs_buffer)
            .arg(&quantized)
            .arg(&scales)
            .arg(&stored_rows)
            .arg(&dims.n)
            .arg(&dims.blocks);
        // SAFETY: the arguments match the parameters of `quantize`, and the
        // grid covers every group, which the kernel checks again.
        unsafe { builder.launch(rounding) }
            .map_err(|e| driver_error("launch the rounding kernel", &e))?;

        let config = LaunchConfig {
            grid_dim: (dims.m.div_ceil(BLOCK), dims.rows.div_ceil(BLOCK), 1),
            block_dim: (BLOCK, BLOCK, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(kernel);
        builder
            .arg(&quantized)
            .arg(&scales)
            .arg(weights)
            .arg(&out_buffer)
            .arg(&dims.rows)
            .arg(&dims.n)
            .arg(&dims.m)
            .arg(&dims.blocks)
            .arg(&dims.lhs_period);
        // SAFETY: the arguments match the parameters of the kernel, and the
        // grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;

        self.stream
            .clone_dtoh(&out_buffer)
            .map_err(|e| driver_error("copy the result", &e))
    }

    /// Copies `values` to a new buffer. An empty slice still gets a buffer.
    fn upload_values<T: DeviceRepr + ValidAsZeroBits + Copy>(
        &self,
        values: &[T],
    ) -> Result<CudaSlice<T>, TensorError> {
        if values.is_empty() {
            return self
                .stream
                .alloc_zeros::<T>(1)
                .map_err(|e| driver_error("allocate a buffer", &e));
        }
        self.stream
            .clone_htod(values)
            .map_err(|e| driver_error("copy to the device", &e))
    }
}

/// The bytes of a `Q8_0` matrix, as stored.
fn q8_bytes<'a>(matrix: &TensorBatch<'a>) -> Result<&'a [u8], TensorError> {
    let blocks = matrix.data.as_slice::<Q8Block>()?;
    debug_assert_eq!(size_of::<Q8Block>(), Q8_BLOCK_BYTES);
    // SAFETY: `Q8Block` is `repr(C)` and holds only `u8` and `i8` arrays, so
    // it has no padding, and every one of its bytes is initialized.
    Ok(unsafe { std::slice::from_raw_parts(blocks.as_ptr().cast::<u8>(), size_of_val(blocks)) })
}

/// Stores the result in the caller's output.
fn write_output<T: Scalar>(
    output: &mut TensorBatchOutput<'_>,
    values: &[T],
) -> Result<(), TensorError> {
    // SAFETY: every element of the output is initialized below, before the
    // call returns, and nothing else reads the output meanwhile.
    let destination = unsafe { output.data.as_uninit_slice::<T>()? };
    for (slot, &value) in destination.iter_mut().zip(values) {
        slot.write(value);
    }
    Ok(())
}

fn to_u32(value: usize) -> Result<u32, TensorError> {
    u32::try_from(value).map_err(|_| overflow())
}

fn overflow() -> TensorError {
    error(
        ErrorCode::SizeOverflow,
        "matmul is too large for the GPU kernel",
    )
}

fn error(code: ErrorCode, message: impl Into<String>) -> TensorError {
    TensorError::new(code, message)
}

fn driver_error(context: &str, e: &DriverError) -> TensorError {
    error(ErrorCode::Internal, format!("cannot {context}: {e:?}"))
}

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
