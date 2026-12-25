//! Matrix multiplication on an NVIDIA GPU with CUDA. Only Linux has this
//! backend; on other systems the crate is empty.
//!
//! A [`Device`] owns a CUDA context, a stream and the kernel compiled with
//! NVRTC. [`Device::upload`] copies a constant right operand into device
//! memory once. Each [`Device::matmul`] call copies the left operand to the
//! device, runs the kernel, waits for the stream and copies the result back.
//! The same [`DeviceMatrix`] can serve any number of calls.
//!
//! The CUDA driver and NVRTC are loaded when [`Device::new`] runs, so the crate
//! builds without the CUDA toolkit. Only `Float32` is supported. The GPU may
//! fuse operations differently from the CPU, so results agree with
//! `tensor_engine_cpu::matmul` only up to the rounding error of the sum.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;
use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError, infer_matmul,
};

/// One thread computes one output element. `lhs_period` is 0 when the left
/// operand has a row for every output row, and otherwise the number of rows
/// it is stored with, since a constant operand repeats.
const SOURCE: &str = r#"
extern "C" __global__ void matmul_f32(
    const float *lhs,
    const float *rhs,
    float *out,
    unsigned int rows,
    unsigned int n,
    unsigned int m,
    unsigned int lhs_period)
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
"#;

const KERNEL: &str = "matmul_f32";
const BLOCK: u32 = 16;

/// A CUDA device with a stream and the compiled kernel.
pub struct Device {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
}

/// A constant `Float32` matrix `[n, m]` that stays in device memory.
pub struct DeviceMatrix {
    descriptor: TensorDescriptor,
    buffer: CudaSlice<f32>,
}

impl DeviceMatrix {
    /// Descriptor of one matrix, with shape `[n, m]`.
    pub fn descriptor(&self) -> &TensorDescriptor {
        &self.descriptor
    }
}

impl Device {
    /// Opens the first CUDA device and compiles the kernel.
    pub fn new() -> Result<Self, TensorError> {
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
        let context = CudaContext::new(0).map_err(|e| driver_error("open the device", &e))?;
        let stream = context.default_stream();
        let ptx = compile_ptx(SOURCE).map_err(|e| {
            error(
                ErrorCode::Internal,
                format!("cannot compile the kernel: {e:?}"),
            )
        })?;
        let module = context
            .load_module(ptx)
            .map_err(|e| driver_error("load the kernel", &e))?;
        let kernel = module
            .load_function(KERNEL)
            .map_err(|e| driver_error("find the kernel", &e))?;
        Ok(Self { stream, kernel })
    }

    /// Copies a constant `Float32` matrix of shape `[n, m]` to the device.
    /// The row count of `matrix` is not kept: the matrix is shared by all rows.
    pub fn upload(&self, matrix: &TensorBatch<'_>) -> Result<DeviceMatrix, TensorError> {
        let descriptor = &matrix.descriptor;
        if descriptor.dtype != DType::Float32 {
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
        // Every buffer is indexed with 32-bit integers in the kernel.
        let rows_arg = to_u32(rows)?;
        let n_arg = to_u32(n)?;
        let m_arg = to_u32(m)?;
        let lhs_period = if lhs.is_constant { to_u32(k)? } else { 0 };
        to_u32(lhs_values.len())?;
        to_u32(out_elements)?;

        let lhs_buffer = self.buffer_with(lhs_values)?;
        let out_buffer = self
            .stream
            .alloc_zeros::<f32>(out_elements)
            .map_err(|e| driver_error("allocate output", &e))?;

        let config = LaunchConfig {
            grid_dim: (m_arg.div_ceil(BLOCK), rows_arg.div_ceil(BLOCK), 1),
            block_dim: (BLOCK, BLOCK, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(&self.kernel);
        builder
            .arg(&lhs_buffer)
            .arg(&rhs.buffer)
            .arg(&out_buffer)
            .arg(&rows_arg)
            .arg(&n_arg)
            .arg(&m_arg)
            .arg(&lhs_period);
        // SAFETY: the arguments match the parameters of `matmul_f32`, and the
        // grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;

        let computed = self
            .stream
            .clone_dtoh(&out_buffer)
            .map_err(|e| driver_error("copy the result", &e))?;
        // SAFETY: the copy above waited for the kernel. Every element of
        // `output.data` is initialized below, before the call returns.
        let destination = unsafe { output.data.as_uninit_slice::<f32>()? };
        for (slot, value) in destination.iter_mut().zip(computed) {
            slot.write(value);
        }
        Ok(())
    }

    /// Copies `values` to a new buffer. An empty slice still gets a buffer.
    fn buffer_with(&self, values: &[f32]) -> Result<CudaSlice<f32>, TensorError> {
        if values.is_empty() {
            return self
                .stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| driver_error("allocate a buffer", &e));
        }
        self.stream
            .clone_htod(values)
            .map_err(|e| driver_error("copy to the device", &e))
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

fn driver_error(context: &str, e: &DriverError) -> TensorError {
    error(ErrorCode::Internal, format!("cannot {context}: {e:?}"))
}

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
