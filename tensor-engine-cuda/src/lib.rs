//! Matrix multiplication on an NVIDIA GPU with CUDA. Only Linux has this
//! backend; on other systems the crate is empty.
//!
//! A [`Device`] owns a CUDA context, a stream and the kernels, which nvcc
//! compiles to PTX when the crate is built. [`Device::upload`] copies a constant right operand into device
//! memory once. Each [`Device::matmul`] call copies the left operand to the
//! device, runs the kernels, waits for the stream and copies the result back.
//! The same [`DeviceMatrix`] can serve any number of calls.
//!
//! The supported operands are the same as for `tensor_engine_cpu::matmul`:
//! `Float32` times `Float32`, `Int8` or `Q8_0`, and `Float64` times `Float64`.
//! For the 8-bit operands the left rows are rounded to 8 bits in groups of 32
//! values, as the CPU does, and products are summed in integers.
//!
//! The CUDA driver is loaded when [`Device::new`] runs. Building the crate
//! needs nvcc, from the CUDA toolkit. The GPU may fuse operations differently
//! from the CPU, so floating-point results agree with
//! `tensor_engine_cpu::matmul` only up to the rounding error of the sum.

#![cfg(target_os = "linux")]

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use dev::DevValue;

mod elementwise;

pub use elementwise::Elementwise;
mod unary;

pub use unary::Unary;
mod batched;
mod blocks;
mod dev;
mod execute;
mod reduce;
mod replay;
pub use replay::Step;
mod topk;
mod view;

pub use topk::MAX_TOP_K;

use cudarc::driver::sys::CUstream;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::Ptx;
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
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/matmul.ptx"));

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
    /// Set while a CUDA graph is being captured: values are then not pooled.
    capturing: std::cell::Cell<bool>,
    /// Buffers of values that are no longer used, for the next values of a similar size.
    pool: RefCell<Vec<CudaSlice<u8>>>,
    kernel_f32: CudaFunction,
    kernel_f64: CudaFunction,
    quantize: CudaFunction,
    quantize_group: CudaFunction,
    kernel_i8: CudaFunction,
    kernel_q8: CudaFunction,
    binary_f32: CudaFunction,
    unary_f32: CudaFunction,
    fill_f32: CudaFunction,
    reduce_sum_f32: CudaFunction,
    softmax_f32: CudaFunction,
    rms_norm_f32: CudaFunction,
    silu_mul_f32: CudaFunction,
    rope_f32: CudaFunction,
    attention_f32: CudaFunction,
    softmax_partial_f32: CudaFunction,
    softmax_merge_f32: CudaFunction,
    slice_bytes: CudaFunction,
    transpose_bytes: CudaFunction,
    concat_bytes: CudaFunction,
    gather_bytes: CudaFunction,
    dequantize_i8: CudaFunction,
    top_k_f32: CudaFunction,
    top1_f32: CudaFunction,
    top_k_small: CudaFunction,
    matmul_nd_f32: CudaFunction,
    matmul_nd_quant: CudaFunction,
    dequantize_q8: CudaFunction,
    copy_rows_f32: CudaFunction,
}

/// The default limit of the device memory that `CachedDevice` keeps for
/// constant matrices.
pub const DEFAULT_CACHE_BYTES: usize = 4 << 30;

/// A device that keeps constants in device memory, once per cache_key, so the
/// runtime can reuse them for every call. A constant is a matrix of
/// `MatmulAccelerator::matmul`, or an input of `CachedDevice::execute`.
///
/// The constants together stay within a limit. When a new one does not fit,
/// the least recently used ones are dropped. A constant over the whole limit
/// is used without being kept.
pub struct CachedDevice {
    device: Device,
    entries: HashMap<(Kind, CacheKey), CachedEntry>,
    /// Device state of each session: the value that a graph keeps for an input.
    sessions: HashMap<u64, HashMap<usize, DevValue>>,
    /// Inputs that keep their device copy at one address, by key. See `replay`.
    pinned: HashMap<[u8; 16], DevValue>,
    /// The scalars of graphs, by value and shape: a constant is made once.
    scalars: HashMap<(u64, Vec<usize>, usize, bool), DevValue>,
    /// Device bytes of the constants in `entries`.
    cached_bytes: usize,
    limit: usize,
    /// Counts calls, to order uses for eviction.
    clock: u64,
}

/// A constant is named by its cache_key, its type and its size.
type CacheKey = ([u8; 16], TensorDescriptor, usize);

/// What a cache entry holds, so that one constant can be kept both as a
/// matrix and as a value.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Matrix,
    Value,
}

struct CachedEntry {
    buffer: Cached,
    bytes: usize,
    last_use: u64,
}

enum Cached {
    Matrix(DeviceMatrix),
    Value(DevValue),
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
            entries: HashMap::new(),
            sessions: HashMap::new(),
            pinned: HashMap::new(),
            scalars: HashMap::new(),
            cached_bytes: 0,
            limit: DEFAULT_CACHE_BYTES,
            clock: 0,
        })
    }

    /// Opens the CUDA device with the given ordinal, from 0, and keeps at most
    /// `limit` bytes of constants.
    pub fn with_limit(ordinal: usize, limit: usize) -> Result<Self, TensorError> {
        Ok(Self {
            device: Device::with_ordinal(ordinal)?,
            entries: HashMap::new(),
            sessions: HashMap::new(),
            pinned: HashMap::new(),
            scalars: HashMap::new(),
            cached_bytes: 0,
            limit,
            clock: 0,
        })
    }

    /// Device bytes of the constants kept now.
    pub fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }

    /// Drops the least recently used constants until `bytes` more fit in the limit.
    fn make_room(&mut self, bytes: usize) {
        while self.cached_bytes + bytes > self.limit {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_use)
                .map(|(key, _)| key.clone());
            let Some(oldest) = oldest else { break };
            if let Some(entry) = self.entries.remove(&oldest) {
                self.cached_bytes -= entry.bytes;
            }
        }
    }

    /// Keeps `buffer` as the constant `key`, which must not be kept yet.
    fn insert(&mut self, key: (Kind, CacheKey), buffer: Cached, bytes: usize) {
        self.cached_bytes += bytes;
        self.entries.insert(
            key,
            CachedEntry {
                buffer,
                bytes,
                last_use: self.clock,
            },
        );
    }

    /// The value of a constant input, uploaded once per cache_key.
    pub(crate) fn cached_value(
        &mut self,
        cache_key: &[u8; 16],
        batch: &TensorBatch<'_>,
    ) -> Result<DevValue, TensorError> {
        let key = (
            Kind::Value,
            (*cache_key, batch.descriptor.clone(), batch.data.byte_len()),
        );
        self.clock += 1;
        if !self.entries.contains_key(&key) {
            let value = self.device.upload_batch(batch)?;
            let bytes = value.byte_len()?;
            if bytes > self.limit {
                // Too large to keep: the value is used once and dropped.
                return Ok(value);
            }
            self.make_room(bytes);
            self.insert(key.clone(), Cached::Value(value), bytes);
        }
        let entry = self
            .entries
            .get_mut(&key)
            .ok_or_else(|| error(ErrorCode::Internal, "the cache lost a value"))?;
        entry.last_use = self.clock;
        match &entry.buffer {
            Cached::Value(value) => Ok(value.clone()),
            Cached::Matrix(_) => Err(error(
                ErrorCode::Internal,
                "the cache holds a matrix, not a value",
            )),
        }
    }
}

impl MatmulAccelerator for CachedDevice {
    fn forget(&mut self, identity: &[u8; 16]) {
        let cached_bytes = &mut self.cached_bytes;
        self.entries.retain(|(_, (id, _, _)), entry| {
            if id != identity {
                return true;
            }
            *cached_bytes -= entry.bytes;
            false
        });
    }

    fn matmul(
        &mut self,
        cache_key: &[u8; 16],
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<bool, TensorError> {
        // Equal cache_keys name equal contents, and the descriptor and size
        // are part of the key, so a mismatched reuse cannot happen.
        let key = (
            Kind::Matrix,
            (*cache_key, rhs.descriptor.clone(), rhs.data.byte_len()),
        );
        self.clock += 1;
        if !self.entries.contains_key(&key) {
            let bytes = rhs.data.byte_len();
            if bytes > self.limit {
                // Too large to keep: compute with a matrix that is dropped.
                let matrix = self.device.upload(rhs)?;
                self.device.matmul(lhs, &matrix, output)?;
                return Ok(true);
            }
            self.make_room(bytes);
            let matrix = self.device.upload(rhs)?;
            self.insert(key.clone(), Cached::Matrix(matrix), bytes);
        }
        let entry = self
            .entries
            .get_mut(&key)
            .ok_or_else(|| error(ErrorCode::Internal, "the cache lost a matrix"))?;
        entry.last_use = self.clock;
        let Cached::Matrix(matrix) = &entry.buffer else {
            return Err(error(
                ErrorCode::Internal,
                "the cache holds a value, not a matrix",
            ));
        };
        self.device.matmul(lhs, matrix, output)?;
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
        let context = CudaContext::new(ordinal).map_err(|e| driver_error("open the device", &e))?;
        // SAFETY: every operation of the device is on this one stream, so the
        // values need no events to order them against other streams.
        unsafe { context.disable_event_tracking() };
        let stream = match external_stream {
            // SAFETY: the caller of `with_external_stream` guarantees that the stream belongs to this primary context
            // and outlives the device.
            Some(cu_stream) => unsafe { context.wrap_borrowed_stream(cu_stream) },
            // Not the default stream, which cannot be captured in a graph.
            None => context
                .new_stream()
                .map_err(|e| driver_error("create a stream", &e))?,
        };
        if PTX.is_empty() {
            return Err(error(
                ErrorCode::Internal,
                "the crate was built without nvcc, so it has no CUDA kernels",
            ));
        }
        let module = context
            .load_module(Ptx::from_src(PTX))
            .map_err(|e| driver_error("load the kernels", &e))?;
        let function = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| driver_error("find a kernel", &e))
        };
        Ok(Self {
            stream,
            pool: RefCell::new(Vec::new()),
            capturing: std::cell::Cell::new(false),
            kernel_f32: function("matmul_f32")?,
            kernel_f64: function("matmul_f64")?,
            quantize: function("quantize")?,
            quantize_group: function("quantize_group")?,
            kernel_i8: function("matmul_i8")?,
            kernel_q8: function("matmul_q8")?,
            binary_f32: function("binary_f32")?,
            unary_f32: function("unary_f32")?,
            fill_f32: function("fill_f32")?,
            reduce_sum_f32: function("reduce_sum_f32")?,
            softmax_f32: function("softmax_f32")?,
            rms_norm_f32: function("rms_norm_f32")?,
            silu_mul_f32: function("silu_mul_f32")?,
            rope_f32: function("rope_f32")?,
            attention_f32: function("attention_f32")?,
            softmax_partial_f32: function("softmax_partial_f32")?,
            softmax_merge_f32: function("softmax_merge_f32")?,
            slice_bytes: function("slice_bytes")?,
            transpose_bytes: function("transpose_bytes")?,
            concat_bytes: function("concat_bytes")?,
            gather_bytes: function("gather_bytes")?,
            dequantize_i8: function("dequantize_i8")?,
            top_k_f32: function("top_k_f32")?,
            top1_f32: function("top1_f32")?,
            top_k_small: function("top_k_small")?,
            matmul_nd_f32: function("matmul_nd_f32")?,
            matmul_nd_quant: function("matmul_nd_quant")?,
            dequantize_q8: function("dequantize_q8")?,
            copy_rows_f32: function("copy_rows_f32")?,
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
