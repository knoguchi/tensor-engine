//! Matrix multiplication on the GPU with Metal. Only macOS has this backend;
//! on other systems the crate is empty.
//!
//! A `Device` owns the Metal device, a command queue and the compiled
//! kernels. `Device::upload` copies a constant right operand into device
//! memory once. Each `Device::matmul` call copies the left operand to the
//! device, runs the kernels, waits for them to finish and copies the result
//! back. The same `DeviceMatrix` can serve any number of calls.
//!
//! Products support same-type integers, pairs of Float64 operands and
//! `Float32` times `Float32`, `Int8` or `Q8_0`.
//! Either Float32 input may also use Float16 or BFloat16 storage with
//! a plain or 16-bit Float32 counterpart. Products accumulate in Float32.
//! Metal implements binary64 arithmetic in software. For Float32 times
//! 8-bit weights the left rows are rounded to 8 bits in groups of 32 values,
//! as the CPU does, and products are summed in integers. The GPU may fuse
//! floating-point operations differently from the CPU, so results agree with
//! `tensor_engine_cpu::matmul` only up to the rounding error of the sum.

#![cfg(target_os = "macos")]

mod bindings;
pub use bindings::BindingStats;
mod bytes;
mod codec;
mod costs;
pub use costs::m4_pro_float64_costs;
mod double;
mod expression;
mod graph;
pub use expression::Expressions;
mod native_half;
mod operators;
mod packed;
mod product;
mod queue;
mod scan;
mod sparse;
pub use scan::RankOneScan;
pub use sparse::SparseMatrix;
mod transfer;
pub use transfer::Readback;
mod timeline;
pub use timeline::flush_timeline;

pub use queue::{GraphBuffer, Observation};

use operators::Operators;
use product::Product;
use queue::{Pool, Queue};
use std::cell::RefCell;
use std::ffi::c_void;
use std::mem::{size_of, size_of_val};
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCopyAllDevices,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};
use tensor_engine_core::{
    DType, Encoding, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
    infer_matmul,
};
use tensor_engine_runtime::strided::Bytes;

/// A Metal device with a command queue and the compiled kernels.
pub struct Device {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    elementwise: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    binary_upload: Pipeline,
    product_elements: Pipeline,
    product_vector: Pipeline,
    compact_indices: Pipeline,
    lookup_blocks: Pipeline,
    window_positions: Pipeline,
    pack_rows: Pipeline,
    scatter_rows: Pipeline,
    selected_rows: Pipeline,
    grouped_rows: Pipeline,
    grouped_rows_simd: Option<Pipeline>,
    group_rows: bool,
    grouped_dispatches: u64,
    packed_products: Option<packed::Cache>,
    copy_slice: Pipeline,
    resident_update: Pipeline,
    rank_one_scan: Pipeline,
    sparse_matmul: Pipeline,
    native_half: [Option<Pipeline>; 2],
    transpose_product: Option<[Pipeline; 3]>,
    double: Pipeline,
    column: Pipeline,
    merge_column: Pipeline,
    operators: Operators,
    /// Not 0 if `gather` has found an index out of range.
    invalid_index: SharedBuffer,
    byte_products: bytes::Pipelines,
    /// Buffers reused by every call, grown when a call needs more room.
    scratch: Scratch,
    /// Operations of graphs.
    pending: RefCell<Queue>,
    bindings: bindings::Cache,
    pool: Pool,
    reduction_dispatches: std::cell::Cell<u64>,
    dispatches: std::cell::Cell<u64>,
    mps_products: std::cell::Cell<u64>,
    /// When unused memory of the pool was released.
    trimmed: u64,
}

type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// The binding offset is relative to the allocation, independent of
/// operand offsets within this logical buffer.
#[derive(Clone)]
struct SharedBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
}

impl std::ops::Deref for SharedBuffer {
    type Target = ProtocolObject<dyn MTLBuffer>;
    fn deref(&self) -> &Self::Target {
        &self.raw
    }
}

#[derive(Default)]
struct Scratch {
    lhs: RefCell<Option<SharedBuffer>>,
    out: RefCell<Option<SharedBuffer>>,
}

/// A constant matrix `[n, m]` that stays in device memory.
pub struct DeviceMatrix {
    descriptor: TensorDescriptor,
    buffer: SharedBuffer,
}

impl DeviceMatrix {
    /// Descriptor of one matrix, with shape `[n, m]`.
    pub fn descriptor(&self) -> &TensorDescriptor {
        &self.descriptor
    }
}

impl Device {
    /// Disable grouping to run one direct product per selected row instead.
    pub fn with_grouped_rows(mut self, enabled: bool) -> Self {
        self.group_rows = enabled;
        self
    }

    /// Encoded grouped row kernels, excluding direct per-row products.
    pub fn grouped_row_dispatches(&self) -> u64 {
        self.grouped_dispatches
    }

    /// Number of compute dispatches encoded through the graph kernel helpers.
    /// Excludes internal commands of Metal Performance Shaders.
    pub fn dispatch_count(&self) -> u64 {
        self.dispatches.get()
    }

    /// Encoded MPS matrix multiplications. One encode can cover a batch.
    /// MPS does not expose its internal compute dispatch count here.
    pub fn mps_product_count(&self) -> u64 {
        self.mps_products.get()
    }

    /// Remaining recommended working set after current Metal allocations.
    /// This is an advisory limit, not system-wide free physical RAM.
    pub fn working_set_headroom(&self) -> u64 {
        self.device
            .recommendedMaxWorkingSetSize()
            .saturating_sub(self.device.currentAllocatedSize() as u64)
    }

    /// Whether CPU and GPU allocations draw on the same physical memory.
    pub fn has_unified_memory(&self) -> bool {
        self.device.hasUnifiedMemory()
    }

    /// Opens the default Metal device and compiles the kernels.
    pub fn new() -> Result<Self, TensorError> {
        // On some Macs with two GPUs the default device is missing for a
        // process, although the GPUs are listed. Then use the first GPU listed.
        let device = MTLCreateSystemDefaultDevice()
            .or_else(|| MTLCopyAllDevices().firstObject())
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no Metal device"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no Metal command queue"))?;
        const STRIDED: &str = include_str!("../kernels/strided.metal");
        let library = |source: [&str; 3], options: Option<&MTLCompileOptions>| {
            let source = NSString::from_str(&source.concat());
            device
                .newLibraryWithSource_options_error(&source, options)
                .map_err(|e| ns_error("compile the kernels", &e))
        };
        let pipeline = |library: &ProtocolObject<dyn MTLLibrary>, name: &str| {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| error(ErrorCode::Internal, format!("no kernel {name}")))?;
            device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| ns_error("create a pipeline", &e))
        };
        let exact = MTLCompileOptions::new();
        // Newer systems replace the option with one that older ones lack.
        #[allow(deprecated)]
        exact.setFastMathEnabled(false);
        let operators = include_str!("../kernels/operators.metal");
        let bytes = include_str!("../kernels/bytes.metal");
        // Use the same floating-point rules for dense and strided graph
        // operations. Approximate reciprocals drift in long time integrations.
        let elementwise = include_str!("../kernels/elementwise.metal");
        let simd = device.supportsFamily(objc2_metal::MTLGPUFamily::Apple7);
        let operators = [
            include_str!("../kernels/sum_pair.metal"),
            operators,
            "\n",
            tensor_engine_core::WIDE_KERNEL,
            "\n",
            elementwise,
            "\n",
            include_str!("../kernels/sparse.metal"),
            "\n",
            include_str!("../kernels/conv2d.metal"),
            "\n",
            include_str!("../kernels/codec.metal"),
            "\n",
            include_str!("../kernels/double.metal"),
            "\n",
            include_str!("../kernels/scan.metal"),
            if simd {
                "\n#define HALF_SIMD 1\n"
            } else {
                "\n"
            },
            include_str!("../kernels/half_storage.metal"),
            "\n",
        ]
        .concat();
        let exact = library([STRIDED, &operators, bytes], Some(&exact))?;
        let operators = Operators::new(simd, |name| pipeline(&exact, name))?;
        let byte_products = bytes::Pipelines::new(&device, |name| pipeline(&exact, name))?;
        let elementwise = pipeline(&exact, "elementwise_f32")?;
        let products = include_str!("../kernels/product.metal");
        let tiles = if simd {
            include_str!("../kernels/transpose_product.metal")
        } else {
            ""
        };
        let library = library([STRIDED, products, tiles], None)?;
        let transpose_product = if simd {
            let tiles = [
                pipeline(&library, "transpose_product")?,
                pipeline(&library, "transpose_wide")?,
                pipeline(&library, "transpose_full")?,
            ];
            tiles
                .iter()
                .all(|p| p.threadExecutionWidth() == 32 && p.maxTotalThreadsPerThreadgroup() >= 256)
                .then_some(tiles)
        } else {
            None
        };
        let invalid_index = device
            .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
            .map(|raw| SharedBuffer { raw, offset: 0 })
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "cannot allocate a GPU buffer"))?;
        Ok(Self {
            elementwise,
            binary_upload: pipeline(&exact, "binary_upload_f32")?,
            double: pipeline(&exact, "soft_double")?,
            column: pipeline(&exact, "column")?,
            merge_column: pipeline(&exact, "merge_column")?,
            transpose_product,
            product_elements: pipeline(&library, "product_elements")?,
            resident_update: pipeline(&library, "resident_update")?,
            rank_one_scan: pipeline(&exact, "rank_one_scan")?,
            sparse_matmul: pipeline(&exact, "csr_matmul_f32")?,
            native_half: [None, None],
            copy_slice: pipeline(&library, "copy_slice")?,
            product_vector: pipeline(&library, "product_vector")?,
            compact_indices: pipeline(&library, "compact_indices")?,
            lookup_blocks: pipeline(&library, "lookup_blocks")?,
            window_positions: pipeline(&library, "window_positions")?,
            pack_rows: pipeline(&library, "pack_rows")?,
            scatter_rows: pipeline(&library, "scatter_rows")?,
            selected_rows: pipeline(&library, "selected_rows_f32")?,
            grouped_rows: pipeline(&library, "grouped_rows_f32")?,
            grouped_rows_simd: if simd {
                let p = pipeline(&library, "grouped_rows_simd")?;
                (p.threadExecutionWidth() == 32 && p.maxTotalThreadsPerThreadgroup() >= 256)
                    .then_some(p)
            } else {
                None
            },
            group_rows: true,
            grouped_dispatches: 0,
            packed_products: None,
            byte_products,
            operators,
            invalid_index,
            device,
            pending: RefCell::new(Queue::new(queue.clone())),
            queue,
            scratch: Scratch::default(),
            bindings: bindings::Cache::new(),
            pool: Pool::default(),
            reduction_dispatches: std::cell::Cell::new(0),
            dispatches: std::cell::Cell::new(0),
            mps_products: std::cell::Cell::new(0),
            trimmed: 0,
        })
    }

    /// Copies a constant matrix of shape `[n, m]` without changing its encoding.
    /// The matrix is shared by all rows and has no stored row count.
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
        let buffer = self.buffer_with(matrix.data.as_slice::<u8>()?)?;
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
        let stored_rows = if lhs.is_constant { k } else { rows };
        // Every buffer is indexed with 32-bit integers in the kernels.
        let [rows, n, m] = [to_u32(rows)?, to_u32(n)?, to_u32(m)?];
        let period = if lhs.is_constant { to_u32(k)? } else { 0 };
        to_u32(out_elements)?;
        to_u32(stored_rows.checked_mul(n as usize).ok_or_else(overflow)?)?;

        if result.dtype != DType::Float32 {
            let params = tensor_engine_runtime::strided::Wide::direct(
                result.dtype,
                to_u32(stored_rows)?,
                n,
                m,
            );
            let a = self.staged(&self.scratch.lhs, lhs.data.as_slice::<u8>()?)?;
            let destination = output.data.overwrite_bytes()?;
            let out = self.reusable(&self.scratch.out, destination.len())?;
            let mut queue = Queue::new(self.queue.clone());
            let encoder = queue.encoder()?;
            self.step(
                &encoder,
                if result.dtype == DType::Float64 {
                    &self.double
                } else {
                    &self.operators.wide
                },
                &[&a, &rhs.buffer, &out],
                &params,
                [out_elements, 1, 1],
            );
            queue.wait()?;
            // SAFETY: the completed kernel initialized every output byte.
            destination.copy_from_slice(unsafe {
                std::slice::from_raw_parts(out.contents().as_ptr().cast::<u8>(), destination.len())
            });
            return Ok(());
        }
        let lhs_buffer = self.staged(&self.scratch.lhs, lhs.data.as_slice::<u8>()?)?;
        let out_buffer = self.reusable(&self.scratch.out, out_elements * size_of::<f32>())?;

        let mut queue = Queue::new(self.queue.clone());
        // `infer_matmul` has checked that the operand types are supported.
        match rhs.descriptor.plain() {
            _ if lhs.descriptor.encoding.is_half() || rhs.descriptor.encoding.is_half() => {
                let params = operators::HalfProduct {
                    batch: tensor_engine_runtime::strided::Strided {
                        count: 1,
                        ..Default::default()
                    },
                    rows,
                    k: n,
                    m,
                    period,
                    lhs: lhs.descriptor.encoding as u32,
                    rhs: rhs.descriptor.encoding as u32,
                };
                self.half_product(
                    &queue.encoder()?,
                    [&lhs_buffer, &rhs.buffer, &out_buffer],
                    &params,
                );
            }
            Some(DType::Float32) => self.product(
                &mut queue,
                &Product::new(rows, n, m, period),
                [&lhs_buffer, &rhs.buffer, &out_buffer],
            )?,
            _ => {
                let call = Bytes {
                    stored: to_u32(stored_rows)?,
                    rows,
                    k: n,
                    m,
                    matrices: 0,
                    repeat: 1,
                    period,
                    is_q8: rhs.descriptor.encoding == Encoding::Q8_0,
                };
                let encoder = queue.encoder()?;
                self.bytes(
                    &encoder,
                    &call,
                    &[&lhs_buffer, &rhs.buffer],
                    &out_buffer,
                    false,
                )?;
            }
        }
        queue.wait()?;

        // SAFETY: the command has completed, so the GPU no longer writes the
        // buffer, and it holds `out_elements` floats as the kernel wrote them.
        let computed = unsafe {
            std::slice::from_raw_parts(out_buffer.contents().as_ptr().cast::<f32>(), out_elements)
        };
        // SAFETY: the output is written only through this slice, and every
        // element is initialized below.
        let destination = unsafe { output.data.as_uninit_slice::<f32>()? };
        for (slot, &value) in destination.iter_mut().zip(computed) {
            slot.write(value);
        }
        Ok(())
    }

    fn prepared_step<const N: usize>(
        &self,
        q: &mut Queue,
        pipeline: &Pipeline,
        buffers: &[&SharedBuffer],
        dispatch: &bindings::Dispatch<N>,
    ) -> Result<(), TensorError> {
        let encoder = q.encoder()?;
        Self::bind(&encoder, pipeline, buffers, &dispatch.args);
        self.dispatches.set(self.dispatches.get() + 1);
        encoder.dispatchThreads_threadsPerThreadgroup(dispatch.grid, dispatch.group);
        Ok(())
    }

    /// Encodes one kernel with its buffers, then the arguments in `params`
    /// after them. `threads` is their number in each dimension.
    fn step<P: Copy>(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[&SharedBuffer],
        params: &P,
        threads: [usize; 3],
    ) {
        Self::bind(encoder, pipeline, buffers, params);
        let size = |[width, height, depth]: [usize; 3]| MTLSize {
            width,
            height,
            depth,
        };
        let [width, height, _] = threads;
        // Wide groups keep enough threads busy when there is only one row.
        let most = pipeline.maxTotalThreadsPerThreadgroup();
        let threads_wide = most.min(width.min(256)).max(1);
        let threads_high = (most / threads_wide).min(height).max(1);
        self.dispatches.set(self.dispatches.get() + 1);
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(threads),
            size([threads_wide, threads_high, 1]),
        );
    }

    /// Like `step`, with `groups` threadgroups of 256 threads.
    fn groups<P: Copy>(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[&SharedBuffer],
        params: &P,
        groups: usize,
    ) {
        Self::bind(encoder, pipeline, buffers, params);
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        self.dispatches.set(self.dispatches.get() + 1);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(256));
    }

    fn bind<P: Copy>(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[&SharedBuffer],
        params: &P,
    ) {
        encoder.setComputePipelineState(pipeline);
        for (index, buffer) in buffers.iter().enumerate() {
            // SAFETY: the binding starts at a checked, aligned offset. The
            // kernel reads it with the type that it declares.
            unsafe { encoder.setBuffer_offset_atIndex(Some(*buffer), buffer.offset, index) };
        }
        // SAFETY: callers supply the struct that the kernel declares. The
        // argument is copied when it is set.
        unsafe {
            encoder.setBytes_length_atIndex(
                NonNull::from(params).cast::<c_void>(),
                size_of::<P>(),
                buffers.len(),
            );
        }
    }

    /// Copies `values` to a new buffer. An empty slice still gets a buffer,
    /// because Metal does not create zero-length ones.
    fn buffer_with<T: Copy>(&self, values: &[T]) -> Result<SharedBuffer, TensorError> {
        if values.is_empty() {
            return self.empty_buffer(size_of::<f32>());
        }
        let bytes = size_of_val(values);
        let pointer = NonNull::new(values.as_ptr().cast_mut().cast::<c_void>())
            .ok_or_else(|| error(ErrorCode::InvalidBuffer, "null buffer"))?;
        // SAFETY: `bytes` bytes at `pointer` are valid and initialized for the
        // duration of the call, and Metal copies them.
        unsafe {
            self.device.newBufferWithBytes_length_options(
                pointer,
                bytes,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .map(|raw| SharedBuffer { raw, offset: 0 })
        .ok_or_else(|| error(ErrorCode::ResourceExhausted, "cannot allocate a GPU buffer"))
    }

    /// Returns the slot's buffer, allocating a larger one when needed.
    fn reusable(
        &self,
        slot: &RefCell<Option<SharedBuffer>>,
        bytes: usize,
    ) -> Result<SharedBuffer, TensorError> {
        let bytes = bytes.max(size_of::<f32>());
        if let Some(buffer) = slot.borrow().as_ref()
            && buffer.length() >= bytes
        {
            return Ok(buffer.clone());
        }
        let buffer = self.empty_buffer(bytes)?;
        *slot.borrow_mut() = Some(buffer.clone());
        Ok(buffer)
    }

    /// Copies `values` into the slot's reusable buffer.
    fn staged<T: Copy>(
        &self,
        slot: &RefCell<Option<SharedBuffer>>,
        values: &[T],
    ) -> Result<SharedBuffer, TensorError> {
        let bytes = size_of_val(values);
        let buffer = self.reusable(slot, bytes)?;
        // SAFETY: the buffer holds at least `bytes` bytes, the source holds
        // `bytes` initialized bytes, and the two do not overlap, because the
        // buffer is owned by the device and not borrowed from `values`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                buffer.contents().as_ptr().cast::<u8>(),
                bytes,
            );
        }
        Ok(buffer)
    }

    fn empty_buffer(&self, bytes: usize) -> Result<SharedBuffer, TensorError> {
        self.device
            .newBufferWithLength_options(
                bytes.max(size_of::<f32>()),
                MTLResourceOptions::StorageModeShared,
            )
            .map(|raw| SharedBuffer { raw, offset: 0 })
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "cannot allocate a GPU buffer"))
    }
}

fn check_completed(command: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), TensorError> {
    if command.status() == MTLCommandBufferStatus::Completed {
        return Ok(());
    }
    let detail = command
        .error()
        .map(|e| ns_error_text(&e))
        .unwrap_or_default();
    Err(error(
        ErrorCode::Internal,
        format!("GPU command failed: {detail}"),
    ))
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

fn ns_error(context: &str, e: &NSError) -> TensorError {
    error(
        ErrorCode::Internal,
        format!("cannot {context}: {}", ns_error_text(e)),
    )
}

fn ns_error_text(e: &NSError) -> String {
    e.localizedDescription().to_string()
}

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
