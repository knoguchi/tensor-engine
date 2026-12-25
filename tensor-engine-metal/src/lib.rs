//! Matrix multiplication on the GPU with Metal. Only macOS has this backend;
//! on other systems the crate is empty.
//!
//! A [`Device`] owns the Metal device, a command queue and the compiled
//! kernel. [`Device::upload`] copies a constant right operand into device
//! memory once. Each [`Device::matmul`] call copies the left operand to the
//! device, runs the kernel, waits for it to finish and copies the result back.
//! The same [`DeviceMatrix`] can serve any number of calls.
//!
//! Only `Float32` is supported. The kernel sums each product in the order of
//! the inner dimension, but the GPU may fuse operations differently from the
//! CPU, so results agree with `tensor_engine_cpu::matmul` only up to the
//! rounding error of the sum.

#![cfg(target_os = "macos")]

use std::ffi::c_void;
use std::mem::{size_of, size_of_val};
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLResourceOptions, MTLSize,
};
use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError, infer_matmul,
};

/// One thread computes one output element. `lhs_period` is 0 when the left
/// operand has a row for every output row, and otherwise the number of rows
/// it is stored with, since a constant operand repeats.
const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Params {
    uint rows;
    uint n;
    uint m;
    uint lhs_period;
};

kernel void matmul_f32(
    device const float *lhs [[buffer(0)]],
    device const float *rhs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.rows || col >= p.m) {
        return;
    }
    uint lhs_row = p.lhs_period == 0 ? row : row % p.lhs_period;
    device const float *a = lhs + lhs_row * p.n;
    float sum = 0.0f;
    for (uint i = 0; i < p.n; i++) {
        sum = fma(a[i], rhs[i * p.m + col], sum);
    }
    out[row * p.m + col] = sum;
}
"#;

const KERNEL: &str = "matmul_f32";

/// Arguments of the kernel. The layout matches `Params` in [`SOURCE`].
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    rows: u32,
    n: u32,
    m: u32,
    lhs_period: u32,
}

/// A Metal device with a command queue and the compiled kernel.
pub struct Device {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

/// A constant `Float32` matrix `[n, m]` that stays in device memory.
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
    /// Opens the default Metal device and compiles the kernel.
    pub fn new() -> Result<Self, TensorError> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no Metal device"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no Metal command queue"))?;
        let source = NSString::from_str(SOURCE);
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|e| ns_error("compile the kernel", &e))?;
        let name = NSString::from_str(KERNEL);
        let function = library
            .newFunctionWithName(&name)
            .ok_or_else(|| error(ErrorCode::Internal, "kernel function not found"))?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| ns_error("create the pipeline", &e))?;
        Ok(Self {
            device,
            queue,
            pipeline,
        })
    }

    /// Copies a constant `Float32` matrix of shape `[n, m]` to the device.
    /// The row count of `matrix` is not kept: the matrix is shared by all rows.
    pub fn upload(&self, matrix: &TensorBatch<'_>) -> Result<DeviceMatrix, TensorError> {
        let descriptor = &matrix.descriptor;
        if descriptor.dtype != DType::Float32 {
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
        let values = matrix.data.as_slice::<f32>()?;
        let buffer = self.buffer_with(values)?;
        Ok(DeviceMatrix {
            descriptor: descriptor.clone(),
            buffer,
        })
    }

    /// Multiplies each row of `lhs` by `rhs`, like `tensor_engine_cpu::matmul`
    /// does for `Float32` operands. Waits until the GPU has finished.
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
        let lhs_values = lhs.data.as_slice::<f32>()?;
        let params = Params {
            rows: to_u32(rows)?,
            n: to_u32(n)?,
            m: to_u32(m)?,
            lhs_period: if lhs.is_constant { to_u32(k)? } else { 0 },
        };
        // Every buffer is indexed with 32-bit integers in the kernel.
        for count in [lhs_values.len(), out_elements] {
            to_u32(count)?;
        }

        let lhs_buffer = self.buffer_with(lhs_values)?;
        let out_bytes = out_elements * size_of::<f32>();
        let out_buffer = self.empty_buffer(out_bytes)?;

        let command = self
            .queue
            .commandBuffer()
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no command buffer"))?;
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no command encoder"))?;
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: each index names a buffer or bytes that the kernel reads
        // with the type declared in `SOURCE`. `Params` has that layout.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&lhs_buffer), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&rhs.buffer), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(&out_buffer), 0, 2);
            encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast::<c_void>(),
                size_of::<Params>(),
                3,
            );
        }
        let width = self.pipeline.threadExecutionWidth().min(m).max(1);
        let height = (self.pipeline.maxTotalThreadsPerThreadgroup() / width)
            .min(rows)
            .max(1);
        encoder.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: m,
                height: rows,
                depth: 1,
            },
            MTLSize {
                width,
                height,
                depth: 1,
            },
        );
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let detail = command
                .error()
                .map(|e| ns_error_text(&e))
                .unwrap_or_default();
            return Err(error(
                ErrorCode::Internal,
                format!("GPU command failed: {detail}"),
            ));
        }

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

    /// Copies `values` to a new buffer. An empty slice still gets a buffer,
    /// because Metal does not create zero-length ones.
    fn buffer_with(
        &self,
        values: &[f32],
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
