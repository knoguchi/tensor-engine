//! Matrix multiplication on an NVIDIA GPU with CUDA. Only Linux has this
//! backend; on other systems the crate is empty.
//!
//! A `Device` owns a CUDA context, a stream and the kernels, which nvcc
//! compiles to PTX when the crate is built. `Device::upload` copies a constant right operand into device
//! memory once. Each `Device::matmul` call copies the left operand to the
//! device, runs the kernels, waits for the stream and copies the result back.
//! The same `DeviceMatrix` can serve any number of calls.
//!
//! The direct API supports same-type integers and these floating products.
//! `Float32` times `Float32`, `Int8` or `Q8_0`, and `Float64` times `Float64`.
//! For Float32 times 8-bit weights the left rows are rounded to 8 bits in groups of 32
//! values, as the CPU does, and products are summed in integers.
//! [Device::upload_q81] opts into binary16 activation scales and a
//! different rounding rule for dense Q8_0 weights.
//!
//! Use graph execution for Float16 or BFloat16 storage. Either matrix can
//! use either encoding. Tiles are widened on load and summed in Float32.
//! The separate `Device::native_half` CUDA API rounds products to the
//! input format and lets the caller select the accumulator precision.
//!
//! The CUDA driver is loaded when `Device::new` runs. Building the crate
//! for the full backend needs nvcc from the CUDA toolkit. The limited PascalDevice
//! uses embedded PTX and requires only a driver. The GPU may fuse operations differently
//! from the CPU, so floating-point results agree with
//! `tensor_engine_cpu::matmul` only up to the rounding error of the sum.

#![cfg(any(target_os = "linux", te_rocm))]

#[cfg(not(te_rocm))]
mod native_half;
#[cfg(not(te_rocm))]
mod pascal;
#[cfg(not(te_rocm))]
pub use pascal::{PascalDevice, PascalExpressions};
mod codec;
pub use codec::{Decoder, EncodedBlock};
mod expression;
#[cfg(not(te_rocm))]
mod specialize;
#[cfg(not(te_rocm))]
pub use specialize::SpecializationStats;
mod graph;
mod graph_pipeline;
#[cfg(not(te_rocm))]
mod region;
pub use graph_pipeline::{GraphBatch, GraphPipeline, RowGraphs};
#[cfg(not(te_rocm))]
pub use region::BindingStats;
mod grouped;
mod grouped_graph;
pub use grouped::{GroupLayout, GroupedQ81, GroupedWorkspace, Q81Bank};
pub use grouped_graph::{
    GroupedBatch, GroupedGraph, GroupedGraphCache, GroupedPipeline, SharedGroupedGraphCache,
};
mod on_device;
pub use on_device::DeviceProduct;
mod bf16;
mod product;
mod q81;
mod tile_pipeline;
pub use q81::Q81Gemm;
mod sparse;
pub use sparse::SparseMatrix;
mod scan;
pub use scan::RankOneScan;
mod strided;
pub use expression::{Cones, EpilogueMode, Expressions, PackRows};
pub use graph::GraphBuffer;

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::sys::CUstream;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::Ptx;
use tensor_engine_core::memory::{Space, hold};
use tensor_engine_core::{
    DType, Element, Encoding, ErrorCode, MatmulAccelerator, Q8Block, TensorBatch,
    TensorBatchOutput, TensorDescriptor, TensorError, infer_matmul,
};

/// Compiled CUDA kernels. The quantizer rounds groups of up to 32 values.
///
/// `lhs_period` is 0 when the left operand has a row for every output row,
/// and otherwise the number of rows it is stored with, since a constant
/// operand repeats.
#[cfg(te_rocm)]
const PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmul.hsaco"));
#[cfg(not(te_rocm))]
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
    bf16: Option<bf16::Policy>,
    #[cfg(not(te_rocm))]
    half_functions: [Option<native_half::Functions>; 2],
    sparse_f32: CudaFunction,
    kernel_f32: CudaFunction,
    graph_scratch: graph::Scratch,
    #[cfg(not(te_rocm))]
    regions: Option<region::Regions>,
    reduction_dispatches: u64,
    graph_pool: Option<graph::pool::Pool>,
    graph_upload: graph::Upload,
    tile_pipeline: Option<tile_pipeline::Pipeline>,
    graph_readback: graph::Readback,
    graph_prefetch: graph::Prefetch,
    graph_inputs: graph::InputQueue,
    graph_outputs: Vec<(tensor_engine_ir::ValueId, GraphBuffer)>,
    graph_kernel: Option<&'static str>,
    gemv: CudaFunction,
    blas: Option<cudarc::cublas::CudaBlas>,
    selected_f32: CudaFunction,
    grouped_rows: CudaFunction,
    #[cfg(not(te_rocm))]
    compact_indices: CudaFunction,
    #[cfg(not(te_rocm))]
    lookup_blocks: CudaFunction,
    #[cfg(not(te_rocm))]
    window_positions: CudaFunction,
    #[cfg(not(te_rocm))]
    pack_rows: CudaFunction,
    #[cfg(not(te_rocm))]
    scatter_rows: CudaFunction,
    grouped_rows_enabled: bool,
    grouped_row_dispatches: u64,
    elementwise: CudaFunction,
    scan_f32: CudaFunction,
    binary_upload: CudaFunction,
    kernel_f64: CudaFunction,
    quantize: CudaFunction,
    kernel_i8: CudaFunction,
    kernel_i8_mma: CudaFunction,
    kernel_q8: CudaFunction,
    q81: Q81Gemm,
    grouped: GroupedQ81,
    recording: Option<Arc<CudaStream>>,
    strided: strided::Functions,
    expression: expression::Functions,
    #[cfg(not(te_rocm))]
    specialization: specialize::Cache,
    /// Set to 1 by a kernel that finds an index out of range.
    status: CudaSlice<u32>,
    /// Whether a kernel that writes `status` was queued since the last check.
    check_status: bool,
    /// Sums of the parts of long sums, for the next launch on the stream.
    partial_sums: CudaSlice<f64>,
    /// The same for the parts of long lines of `top_k`.
    partial_keys: CudaSlice<u64>,
}

impl Drop for Device {
    fn drop(&mut self) {
        prepare_to_free(self.status.stream());
        if matches!(self.graph_upload, graph::Upload::Pinned { used: 1.., .. }) {
            self.stream.context().record_err(self.stream.synchronize());
        }
    }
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
    /// Whether streams of callers read the matrix, see `CachedDevice::matmul_on_device`.
    shared: bool,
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

    #[cfg(not(te_rocm))]
    pub fn with_owned_stream(ordinal: usize, limit: usize) -> Result<Self, TensorError> {
        Ok(Self {
            device: Device::with_owned_stream(ordinal)?,
            matrices: HashMap::new(),
            cached_bytes: 0,
            limit,
            clock: 0,
        })
    }

    /// Open a dedicated worker with explicit cross-stream ordering.
    ///
    /// # Safety
    /// The caller must order every cross-stream access, including
    /// allocation, publication and deallocation. Fence initialization
    /// before handing off a buffer and fence its last outstanding use
    /// before writing it again or releasing its owner.
    #[cfg(not(te_rocm))]
    pub unsafe fn with_ordered_worker(ordinal: usize, limit: usize) -> Result<Self, TensorError> {
        Ok(Self {
            device: Device::open(ordinal, StreamSelection::OrderedWorker)?,
            matrices: HashMap::new(),
            cached_bytes: 0,
            limit,
            clock: 0,
        })
    }

    /// The device, to run whole graphs on it.
    pub fn device_mut(&mut self) -> &mut Device {
        &mut self.device
    }

    /// Device bytes of the constant matrices kept now.
    pub fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }
}

/// Names a constant matrix. Equal cache keys name equal contents. The
/// descriptor and size are part of the key, so a mismatched reuse cannot happen.
type MatrixKey = ([u8; 16], TensorDescriptor, usize);

impl CachedDevice {
    /// Uploads the matrix of `key` unless the device has it. Returns false,
    /// without an upload, for a matrix over the whole limit.
    fn keep(&mut self, key: &MatrixKey, rhs: &TensorBatch<'_>) -> Result<bool, TensorError> {
        self.clock += 1;
        if !self.matrices.contains_key(key) {
            let bytes = rhs.data.byte_len();
            if bytes > self.limit {
                return Ok(false);
            }
            while self.cached_bytes + bytes > self.limit {
                let oldest = self
                    .matrices
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_use)
                    .map(|(key, _)| key.clone());
                let Some(oldest) = oldest else { break };
                self.remove(&oldest)?;
            }
            let matrix = self.device.upload(rhs)?;
            self.cached_bytes += bytes;
            self.matrices.insert(
                key.clone(),
                CachedMatrix {
                    matrix,
                    bytes,
                    last_use: 0,
                    shared: false,
                },
            );
        }
        let clock = self.clock;
        self.entry(key)?.last_use = clock;
        Ok(true)
    }

    fn entry(&mut self, key: &MatrixKey) -> Result<&mut CachedMatrix, TensorError> {
        self.matrices
            .get_mut(key)
            .ok_or_else(|| error(ErrorCode::Internal, "the cache lost a matrix"))
    }

    /// Frees a matrix, once the streams that read it are done.
    fn remove(&mut self, key: &MatrixKey) -> Result<(), TensorError> {
        if self.matrices.get(key).is_some_and(|entry| entry.shared) {
            self.device
                .stream
                .context()
                .synchronize()
                .map_err(|e| driver_error("wait for the device", &e))?;
        }
        if let Some(entry) = self.matrices.remove(key) {
            self.cached_bytes -= entry.bytes;
        }
        Ok(())
    }
}

impl MatmulAccelerator for CachedDevice {
    fn forget(&mut self, identity: &[u8; 16]) {
        let keys: Vec<_> = self
            .matrices
            .keys()
            .filter(|(id, _, _)| id == identity)
            .cloned()
            .collect();
        for key in keys {
            // If the wait fails, the device has failed. The matrix is then
            // kept: other streams may still read it.
            let _ = self.remove(&key);
        }
    }

    fn matmul(
        &mut self,
        cache_key: &[u8; 16],
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<bool, TensorError> {
        // Half storage is supported by graph execution. This legacy
        // accelerator only caches DeviceMatrix operands.
        if lhs.descriptor.encoding.is_half() || rhs.descriptor.encoding.is_half() {
            return Ok(false);
        }
        let key = (*cache_key, rhs.descriptor.clone(), rhs.data.byte_len());
        if !self.keep(&key, rhs)? {
            // Too large to keep: compute with a matrix that is dropped.
            let _held = hold(Space::Device, rhs.data.byte_len());
            let matrix = self.device.upload(rhs)?;
            self.device.matmul(lhs, &matrix, output)?;
            return Ok(true);
        }
        let entry = self
            .matrices
            .get(&key)
            .ok_or_else(|| error(ErrorCode::Internal, "the cache lost a matrix"))?;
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
    Integer(CudaSlice<i8>), // raw bytes, also used by Float32 × Int8
    /// The raw bytes of the blocks, see `matmul_q8`.
    Q8(CudaSlice<u8>),
    Q81(CudaSlice<u8>),
}

impl Drop for DeviceMatrix {
    fn drop(&mut self) {
        prepare_to_free(match &self.buffer {
            Buffer::F32(values) => values.stream(),
            Buffer::F64(values) => values.stream(),
            Buffer::Integer(values) => values.stream(),
            Buffer::Q8(values) | Buffer::Q81(values) => values.stream(),
        });
    }
}

/// Makes the context of a buffer current on this thread, which may not have
/// used it yet. `CudaSlice` does not do so when it frees its memory. The free
/// then fails, and the next operation on the device reports the error.
pub(crate) fn prepare_to_free(stream: &CudaStream) {
    let context = stream.context();
    // `bind_to_thread` would first return an error from before, and not bind.
    // SAFETY: the buffer keeps its context alive.
    context.record_err(unsafe { cudarc::driver::result::ctx::set_current(context.cu_ctx()) });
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

// Four independent 16×32 warp tiles. Both strides must permit aligned
// word loads and complete MMA fragments. Leave tall grids to the
// chunked graph implementation when they exceed CUDA's Y limit.
fn int8_mma_grid(rows: u32, k: u32, cols: u32) -> Option<LaunchConfig> {
    let y = rows.div_ceil(16);
    (rows >= 8 && y <= 65535 && k.is_multiple_of(32) && cols.is_multiple_of(32)).then_some(
        LaunchConfig {
            grid_dim: (cols.div_ceil(128), y, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        },
    )
}

impl Dims {
    fn scalar_grid(self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (self.m.div_ceil(BLOCK), self.rows.div_ceil(BLOCK), 1),
            block_dim: (BLOCK, BLOCK, 1),
            shared_mem_bytes: 0,
        }
    }
}

enum StreamSelection {
    Default,
    Borrowed(CUstream),
    #[cfg(not(te_rocm))]
    Owned,
    #[cfg(not(te_rocm))]
    OrderedWorker,
}

impl Device {
    /// Enable grouped Float32 products for compatible matrix banks (default).
    /// Disable to compare with the direct one-vector-per-route kernel.
    pub fn with_grouped_rows(mut self, enabled: bool) -> Self {
        self.grouped_rows_enabled = enabled;
        self
    }

    /// Grouped Float32 row kernels successfully enqueued on this device.
    pub fn grouped_row_dispatches(&self) -> u64 {
        self.grouped_row_dispatches
    }

    /// Number of fused reduction consumer programs submitted for execution.
    pub fn reduction_dispatches(&self) -> u64 {
        self.reduction_dispatches
    }

    /// Opens the first CUDA device and compiles the kernels.
    pub fn new() -> Result<Self, TensorError> {
        Self::with_ordinal(0)
    }

    /// Opens the CUDA device with the given ordinal, from 0.
    pub fn with_ordinal(ordinal: usize) -> Result<Self, TensorError> {
        Self::open(ordinal, StreamSelection::Default)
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
        Self::open(ordinal, StreamSelection::Borrowed(stream))
    }

    /// Open an independent, non-default CUDA stream.
    #[cfg(not(te_rocm))]
    pub fn with_owned_stream(ordinal: usize) -> Result<Self, TensorError> {
        Self::open(ordinal, StreamSelection::Owned)
    }

    fn open(ordinal: usize, selection: StreamSelection) -> Result<Self, TensorError> {
        let context = open_context(ordinal)?;
        let stream = match selection {
            StreamSelection::Default => context.default_stream(),
            // SAFETY: as guaranteed by the caller of with_external_stream.
            StreamSelection::Borrowed(stream) => unsafe { context.wrap_borrowed_stream(stream) },
            #[cfg(not(te_rocm))]
            StreamSelection::Owned | StreamSelection::OrderedWorker => {
                if matches!(selection, StreamSelection::OrderedWorker) {
                    // SAFETY: this fresh wrapper belongs to one ordered worker,
                    // whose constructor requires fencing cross-stream access.
                    unsafe { context.disable_event_tracking() };
                }
                context
                    .new_stream()
                    .map_err(|e| driver_error("open independent stream", &e))?
            }
        };
        if PTX.is_empty() {
            return Err(error(
                ErrorCode::Internal,
                if cfg!(te_rocm) {
                    "rebuild tensor-engine-rocm with hipcc to enable HIP kernels"
                } else {
                    "the crate was built without nvcc, so it has no CUDA kernels"
                },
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
        let status = stream
            .alloc_zeros::<u32>(1)
            .map_err(|e| driver_error("allocate index status", &e))?;
        let partial_sums = stream
            .alloc_zeros::<f64>(strided::MAX_PARTS as usize)
            .map_err(|e| driver_error("allocate partial sums", &e))?;
        let partial_keys = stream
            .alloc_zeros::<u64>(strided::PARTIAL_KEYS)
            .map_err(|e| driver_error("allocate partial keys", &e))?;
        Ok(Self {
            partial_keys,
            partial_sums,
            strided: strided::Functions::load(&module)?,
            expression: expression::Functions::load(&module)?,
            #[cfg(not(te_rocm))]
            specialization: specialize::Cache::default(),
            status,
            check_status: false,
            blas: product::open_blas(&stream),
            stream,
            graph_scratch: Default::default(),
            graph_pool: None,
            reduction_dispatches: 0,
            #[cfg(not(te_rocm))]
            regions: None,
            graph_upload: Default::default(),
            tile_pipeline: None,
            graph_readback: Default::default(),
            graph_prefetch: Default::default(),
            graph_inputs: Default::default(),
            graph_outputs: Vec::new(),
            graph_kernel: None,
            gemv: function("gemv_f32")?,
            bf16: None,
            #[cfg(not(te_rocm))]
            half_functions: [None, None],
            sparse_f32: function("csr_product_f32")?,
            kernel_f32: function("matmul_f32")?,
            selected_f32: function("selected_matmul_f32")?,
            grouped_rows: function("grouped_rows_f32")?,
            #[cfg(not(te_rocm))]
            compact_indices: function("compact_indices")?,
            #[cfg(not(te_rocm))]
            lookup_blocks: function("lookup_blocks")?,
            #[cfg(not(te_rocm))]
            window_positions: function("window_positions")?,
            #[cfg(not(te_rocm))]
            pack_rows: function("pack_rows")?,
            #[cfg(not(te_rocm))]
            scatter_rows: function("scatter_rows")?,
            grouped_rows_enabled: true,
            grouped_row_dispatches: 0,
            elementwise: function("elementwise_f32")?,
            scan_f32: function("rank_one_scan_f32")?,
            binary_upload: function("binary_upload_f32")?,
            kernel_f64: function("matmul_f64")?,
            quantize: function("quantize")?,
            kernel_i8: function("matmul_i8")?,
            kernel_i8_mma: function("matmul_i8_mma")?,
            kernel_q8: function("matmul_q8")?,
            q81: Q81Gemm::load(function)?,
            recording: None,
            grouped: GroupedQ81::load(&context, &module)
                .map_err(|e| driver_error("load grouped GEMM", &e))?,
        })
    }

    /// Copies a constant matrix of shape `[n, m]` to the device. The element
    /// type is `Float32`, also encoded as `Q8_0`, `Float64` or any integer. The row count of
    /// `matrix` is not kept: the matrix is shared by all rows.
    pub fn upload(&self, matrix: &TensorBatch<'_>) -> Result<DeviceMatrix, TensorError> {
        let descriptor = &matrix.descriptor;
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
        if descriptor.encoding.is_half() {
            return Err(error(
                ErrorCode::UnsupportedDType,
                "use graph execution for half storage",
            ));
        }
        let buffer = match descriptor.dtype {
            _ if descriptor.encoding == Encoding::Q8_0 => {
                Buffer::Q8(self.upload_values(q8_bytes(matrix)?)?)
            }
            DType::Float32 => Buffer::F32(self.upload_values(matrix.data.as_slice::<f32>()?)?),
            DType::Float64 => Buffer::F64(self.upload_values(matrix.data.as_slice::<f64>()?)?),
            _ => Buffer::Integer(self.upload_values(matrix.data.as_slice::<i8>()?)?),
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
        if lhs.descriptor.encoding != Encoding::Plain {
            return Err(error(
                ErrorCode::UnsupportedDType,
                "device matrix requires a plain left operand",
            ));
        }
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

        let output_bytes = result.byte_size(output.rows)?;
        let rounded_bytes = match &rhs.buffer {
            Buffer::F32(_) | Buffer::F64(_) => 0,
            Buffer::Integer(_) if !result.dtype.is_float() => 0,
            _ => stored_rows * (n + blocks * size_of::<f32>()),
        };
        let _on_device = hold(
            Space::Device,
            lhs.data.byte_len() + rounded_bytes + output_bytes,
        );
        let _on_host = hold(Space::Host, output_bytes);

        // `infer_matmul` has checked that the operand types are supported.
        match &rhs.buffer {
            Buffer::F32(weights) => {
                let x = self.upload_values(lhs.data.as_slice::<f32>()?)?;
                let mut out = self
                    .stream
                    .alloc_zeros::<f32>(out_elements)
                    .map_err(|e| driver_error("allocate output", &e))?;
                self.product(
                    &x,
                    weights,
                    &mut out,
                    product::Shape {
                        rows: dims.rows,
                        k: dims.n,
                        n: dims.m,
                        period: dims.lhs_period,
                    },
                )?;
                let computed = self
                    .stream
                    .clone_dtoh(&out)
                    .map_err(|e| driver_error("copy the result", &e))?;
                write_output(output, &computed)
            }
            Buffer::F64(weights) => {
                let lhs_values = lhs.data.as_slice::<f64>()?;
                let computed =
                    self.run(&self.kernel_f64, lhs_values, weights, dims, out_elements)?;
                write_output(output, &computed)
            }
            Buffer::Integer(weights) if !result.dtype.is_float() => {
                let params = tensor_engine_runtime::strided::Wide::direct(
                    result.dtype,
                    dims.stored_rows,
                    dims.n,
                    dims.m,
                );
                self.direct_integer(
                    lhs.data.as_slice::<u8>()?,
                    weights,
                    output.data.overwrite_bytes()?,
                    params,
                    out_elements as u32,
                )
            }
            Buffer::Integer(weights) => {
                let lhs_values = lhs.data.as_slice::<f32>()?;
                let launch = match int8_mma_grid(dims.rows, dims.n, dims.m) {
                    Some(grid) => (&self.kernel_i8_mma, grid),
                    None => (&self.kernel_i8, dims.scalar_grid()),
                };
                let computed =
                    self.run_quantized(launch, lhs_values, weights, dims, out_elements)?;
                write_output(output, &computed)
            }
            Buffer::Q81(weights) => {
                self.run_q81(lhs.data.as_slice::<f32>()?, weights, dims, output)
            }
            Buffer::Q8(weights) => {
                let lhs_values = lhs.data.as_slice::<f32>()?;
                let computed = self.run_quantized(
                    (&self.kernel_q8, dims.scalar_grid()),
                    lhs_values,
                    weights,
                    dims,
                    out_elements,
                )?;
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

        let config = dims.scalar_grid();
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
        (kernel, config): (&CudaFunction, LaunchConfig),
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

fn open_context(ordinal: usize) -> Result<Arc<CudaContext>, TensorError> {
    #[cfg(not(te_rocm))]
    // Without the libraries, cudarc panics instead of returning an error.
    // Check first, so that callers without a GPU get an error.
    // SAFETY: the checks only try to load the libraries.
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Err(error(
            ErrorCode::ResourceExhausted,
            "no CUDA driver library (libcuda)",
        ));
    }
    CudaContext::new(ordinal).map_err(|e| driver_error("open the device", &e))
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
    #[cfg(te_rocm)]
    let code = e.code();
    #[cfg(not(te_rocm))]
    let code = ErrorCode::Internal;
    error(code, format!("cannot {context}: {e:?}"))
}

/// Compiles and runs the examples of the README.
#[cfg(all(doctest, not(te_rocm)))]
#[doc = include_str!("../README.md")]
struct Readme;
