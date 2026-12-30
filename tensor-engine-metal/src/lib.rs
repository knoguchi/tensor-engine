//! Matrix multiplication on the GPU with Metal. Only macOS has this backend;
//! on other systems the crate is empty.
//!
//! A `Device` owns the Metal device, a command queue and the compiled
//! kernels. `Device::upload` copies a constant right operand into device
//! memory once. Each `Device::matmul` call copies the left operand to the
//! device, runs the kernels, waits for them to finish and copies the result
//! back. The same `DeviceMatrix` can serve any number of calls.
//!
//! The supported operands are `Float32` times `Float32`, `Int8` or `Q8_0`.
//! Apple GPUs have no double precision, so `Float64` is not supported. For the
//! 8-bit operands the left rows are rounded to 8 bits in groups of 32 values,
//! as the CPU does, and products are summed in integers. The GPU may fuse
//! floating-point operations differently from the CPU, so results agree with
//! `tensor_engine_cpu::matmul` only up to the rounding error of the sum.

#![cfg(target_os = "macos")]

mod graph;
mod operators;
mod product;
mod queue;

pub use queue::GraphBuffer;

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
    DType, ErrorCode, Q8Block, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
    infer_matmul,
};

/// Kernels. Each output element is one thread, except in `quantize`, where
/// one thread rounds one group of up to 32 values of the left operand.
///
/// `lhs_period` is 0 when the left operand has a row for every output row,
/// and otherwise the number of rows it is stored with, since a constant
/// operand repeats.
const SOURCE: &str = r#"
constant uint GROUP = 32;

struct Params {
    uint rows;
    uint n;
    uint m;
    uint lhs_period;
    uint blocks;
    uint stored_rows;
};

// Codes match tensor_engine_runtime::dense::Elementwise.
struct Elementwise {
    uint op, width, aw, a_stride, bw, b_stride;
};

kernel void elementwise_f32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Elementwise &p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    uint row = i / p.width, col = i % p.width;
    float x = a[row * p.a_stride + col % p.aw];
    switch (p.op) {
        case 0: out[i] = x + b[row * p.b_stride + col % p.bw]; break;
        case 1: out[i] = x * b[row * p.b_stride + col % p.bw]; break;
        case 2: out[i] = exp(x); break;
        case 3: out[i] = sqrt(x); break;
        case 4: out[i] = 1.0f / x; break;
    }
}

/// Rounds one group of up to 32 values of the left operand to 8 bits, as the
/// CPU does: the scale is max|x| / 127, and values are rounded to the nearest
/// integer with ties to even. A group with NaN or infinity gets a NaN scale,
/// and an all-zero group gets scale 0.
kernel void quantize(
    device const float *x [[buffer(0)]],
    device char *q [[buffer(1)]],
    device float *scales [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.stored_rows * p.blocks) {
        return;
    }
    uint r = idx / p.blocks;
    uint b = idx % p.blocks;
    uint start = b * GROUP;
    uint end = min(p.n, start + GROUP);
    device const float *xs = x + r * p.n;
    device char *qs = q + r * p.n;

    float maxabs = 0.0f;
    bool finite = true;
    for (uint i = start; i < end; i++) {
        float v = xs[i];
        finite = finite && isfinite(v);
        maxabs = max(maxabs, fabs(v));
    }
    if (!finite) {
        scales[idx] = as_type<float>(0x7fc00000u);
        for (uint i = start; i < end; i++) qs[i] = 0;
        return;
    }
    if (maxabs == 0.0f) {
        scales[idx] = 0.0f;
        for (uint i = start; i < end; i++) qs[i] = 0;
        return;
    }
    float s = maxabs / 127.0f;
    float inv = 1.0f / s;
    for (uint i = start; i < end; i++) {
        // A subnormal scale has no finite reciprocal. Dividing by the scale
        // then saturates the largest values, which is the right result.
        float v = isfinite(inv) ? rint(xs[i] * inv) : rint(xs[i] / s);
        qs[i] = char(clamp(v, -127.0f, 127.0f));
    }
    scales[idx] = s;
}

/// Products of quantized rows and `Int8` weights, which are row-major.
kernel void matmul_i8(
    device const char *q [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const char *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.rows || col >= p.m) {
        return;
    }
    uint lr = p.lhs_period == 0 ? row : row % p.lhs_period;
    device const char *qr = q + lr * p.n;
    device const float *sr = scales + lr * p.blocks;
    float acc = 0.0f;
    for (uint b = 0; b < p.blocks; b++) {
        uint start = b * GROUP;
        uint end = min(p.n, start + GROUP);
        int isum = 0;
        if (end - start == GROUP) {
            // A full group needs no bounds checks, so the loop unrolls.
            #pragma unroll
            for (uint k = 0; k < GROUP; k++) {
                uint i = start + k;
                isum += int(qr[i]) * int(w[i * p.m + col]);
            }
        } else {
            for (uint i = start; i < end; i++) {
                isum += int(qr[i]) * int(w[i * p.m + col]);
            }
        }
        acc = fma(float(isum), sr[b], acc);
    }
    out[row * p.m + col] = acc;
}

/// Products of quantized rows and `Q8_0` weights. Each column is a run of
/// 34-byte blocks: a half-precision scale, then 32 values.
kernel void matmul_q8(
    device const char *q [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const uchar *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.rows || col >= p.m) {
        return;
    }
    uint lr = p.lhs_period == 0 ? row : row % p.lhs_period;
    device const char *qr = q + lr * p.n;
    device const float *sr = scales + lr * p.blocks;
    float acc = 0.0f;
    for (uint b = 0; b < p.blocks; b++) {
        device const uchar *blk = w + (col * p.blocks + b) * 34;
        ushort bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
        float wscale = float(as_type<half>(bits));
        device const char *vals = (device const char *)(blk + 2);
        uint start = b * GROUP;
        uint end = min(p.n, start + GROUP);
        int isum = 0;
        for (uint i = start; i < end; i++) {
            isum += int(qr[i]) * int(vals[i - start]);
        }
        acc = fma(float(isum) * wscale, sr[b], acc);
    }
    out[row * p.m + col] = acc;
}
"#;

const GROUP: usize = 32;

/// Arguments of the kernels. The layout matches `Params` in [`SOURCE`].
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    rows: u32,
    n: u32,
    m: u32,
    lhs_period: u32,
    blocks: u32,
    stored_rows: u32,
}

/// A Metal device with a command queue and the compiled kernels.
pub struct Device {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    elementwise: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    product_elements: Pipeline,
    operators: Operators,
    /// Not 0 if `gather` has found an index out of range.
    invalid_index: SharedBuffer,
    quantize: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    matmul_i8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    matmul_q8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// Buffers reused by every call, grown when a call needs more room.
    scratch: Scratch,
    /// Operations of graphs.
    pending: RefCell<Queue>,
    pool: Pool,
    /// When unused memory of the pool was released.
    trimmed: u64,
}

type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

type SharedBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;

#[derive(Default)]
struct Scratch {
    lhs: RefCell<Option<SharedBuffer>>,
    out: RefCell<Option<SharedBuffer>>,
    quantized: RefCell<Option<SharedBuffer>>,
    scales: RefCell<Option<SharedBuffer>>,
}

/// A constant matrix `[n, m]` that stays in device memory.
pub struct DeviceMatrix {
    descriptor: TensorDescriptor,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl DeviceMatrix {
    /// Descriptor of one matrix, with shape `[n, m]`.
    pub fn descriptor(&self) -> &TensorDescriptor {
        &self.descriptor
    }
}

impl Device {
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
        let operators = library([STRIDED, operators, ""], Some(&exact))?;
        let operators = Operators::new(|name| pipeline(&operators, name))?;
        let products = include_str!("../kernels/product.metal");
        let library = library([STRIDED, SOURCE, products], None)?;
        let pipeline = |name| pipeline(&library, name);
        let invalid_index = device
            .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "cannot allocate a GPU buffer"))?;
        Ok(Self {
            elementwise: pipeline("elementwise_f32")?,
            product_elements: pipeline("product_elements")?,
            quantize: pipeline("quantize")?,
            matmul_i8: pipeline("matmul_i8")?,
            matmul_q8: pipeline("matmul_q8")?,
            operators,
            invalid_index,
            device,
            pending: RefCell::new(Queue::new(queue.clone())),
            queue,
            scratch: Scratch::default(),
            pool: Pool::default(),
            trimmed: 0,
        })
    }

    /// Copies a constant matrix of shape `[n, m]` to the device. The element
    /// type is `Float32`, `Int8` or `Q8_0`. The row count of `matrix` is not
    /// kept: the matrix is shared by all rows.
    pub fn upload(&self, matrix: &TensorBatch<'_>) -> Result<DeviceMatrix, TensorError> {
        let descriptor = &matrix.descriptor;
        if !matches!(descriptor.dtype, DType::Float32 | DType::Int8 | DType::Q8_0) {
            return Err(error(
                ErrorCode::UnsupportedDType,
                format!("Metal matmul does not support {:?}", descriptor.dtype),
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
            DType::Float32 => self.buffer_with(matrix.data.as_slice::<f32>()?)?,
            DType::Int8 => self.buffer_with(matrix.data.as_slice::<i8>()?)?,
            _ => self.buffer_with(matrix.data.as_slice::<Q8Block>()?)?,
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
        let params = Params {
            rows: to_u32(rows)?,
            n: to_u32(n)?,
            m: to_u32(m)?,
            lhs_period: if lhs.is_constant { to_u32(k)? } else { 0 },
            blocks: to_u32(blocks)?,
            stored_rows: to_u32(stored_rows)?,
        };
        to_u32(out_elements)?;
        to_u32(stored_rows * n)?;

        let lhs_values = lhs.data.as_slice::<f32>()?;
        let lhs_buffer = self.staged(&self.scratch.lhs, lhs_values)?;
        let out_buffer = self.reusable(&self.scratch.out, out_elements * size_of::<f32>())?;

        let mut queue = Queue::new(self.queue.clone());
        // `infer_matmul` has checked that the operand types are supported.
        match rhs.descriptor.dtype {
            DType::Float32 => self.product(
                &mut queue,
                &Product::new(params.rows, params.n, params.m, params.lhs_period),
                [&lhs_buffer, &rhs.buffer, &out_buffer],
            )?,
            dtype => {
                let encoder = queue.encoder()?;
                // The left rows are rounded to 8 bits first, then multiplied.
                let quantized = self.reusable(&self.scratch.quantized, stored_rows * n)?;
                let scales = self.reusable(
                    &self.scratch.scales,
                    stored_rows * blocks * size_of::<f32>(),
                )?;
                let kernel = if dtype == DType::Int8 {
                    &self.matmul_i8
                } else {
                    &self.matmul_q8
                };
                self.step(
                    &encoder,
                    &self.quantize,
                    &[&lhs_buffer, &quantized, &scales],
                    &params,
                    [stored_rows * blocks, 1, 1],
                );
                self.step(
                    &encoder,
                    kernel,
                    &[&quantized, &scales, &rhs.buffer, &out_buffer],
                    &params,
                    [m, rows, 1],
                );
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
            // SAFETY: the buffer is bound at its index with no offset, and the
            // kernel reads it with the type declared in `SOURCE`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(*buffer), 0, index) };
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
    fn buffer_with<T: Copy>(
        &self,
        values: &[T],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, TensorError> {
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

    fn empty_buffer(
        &self,
        bytes: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, TensorError> {
        self.device
            .newBufferWithLength_options(
                bytes.max(size_of::<f32>()),
                MTLResourceOptions::StorageModeShared,
            )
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
