//! Products whose left operand and output are in device memory of the caller.
use super::{
    BLOCK, Buffer, CachedDevice, Device, DeviceMatrix, driver_error, error, overflow, to_u32,
};
use cudarc::{
    cublas::sys::{self as blas_sys, cublasOperation_t::CUBLAS_OP_N},
    driver::{
        CudaStream, LaunchConfig, PushKernelArg,
        sys::{CUdeviceptr, CUstream},
    },
};
use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorDescriptor, TensorError, infer_matmul,
};

/// CUDA limits a grid to this many blocks in the Y direction.
const MAX_GRID_Y: usize = 65535;

/// The left operand and the output of a product, in device memory.
pub struct DeviceProduct<'a> {
    /// Type of one row of the left operand.
    pub lhs: &'a TensorDescriptor,
    /// `rows` dense tensors.
    pub lhs_data: CUdeviceptr,
    pub lhs_bytes: usize,
    pub output: &'a TensorDescriptor,
    /// Room for `rows` dense tensors.
    pub output_data: CUdeviceptr,
    pub output_bytes: usize,
    pub rows: usize,
}

impl DeviceProduct<'_> {
    /// Checks the operands, and returns the rows, `n` and `m` of the product.
    fn check(&self, rhs: &TensorDescriptor) -> Result<(usize, usize, usize), TensorError> {
        let result = infer_matmul(self.lhs, rhs)?;
        if *self.output != result {
            return Err(error(
                ErrorCode::OutputMismatch,
                format!("output is {:?}, expected {result:?}", self.output),
            ));
        }
        for (name, descriptor, data, bytes) in [
            ("lhs", self.lhs, self.lhs_data, self.lhs_bytes),
            ("output", self.output, self.output_data, self.output_bytes),
        ] {
            if descriptor.byte_size(self.rows)? != bytes {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    format!("{name} has {bytes} bytes, not those of {} rows", self.rows),
                ));
            }
            let align = if descriptor.dtype == DType::Float64 {
                8
            } else {
                4
            };
            if bytes != 0 && (data == 0 || !data.is_multiple_of(align)) {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    format!("{name} is null or not aligned"),
                ));
            }
        }
        let k = if self.lhs.rank() == 1 {
            1
        } else {
            self.lhs.shape[0]
        };
        let rows = self.rows.checked_mul(k).ok_or_else(overflow)?;
        Ok((rows, rhs.shape[0], rhs.shape[1]))
    }
}

impl CachedDevice {
    /// Queues the product on `stream`, without waiting for it and without a
    /// copy through host memory. `rhs` is a constant in host memory, which is
    /// kept on the device under `cache_key`, as for `matmul`.
    ///
    /// The operands are `Float32` or `Float64`.
    ///
    /// # Safety
    ///
    /// `stream` is a valid stream of the primary context of this device. The
    /// device memory of `product` belongs to that context, and is valid until
    /// the work queued on `stream` by this call is done. The output does not
    /// overlap the left operand.
    pub unsafe fn matmul_on_device(
        &mut self,
        cache_key: &[u8; 16],
        product: &DeviceProduct<'_>,
        rhs: &TensorBatch<'_>,
        stream: CUstream,
    ) -> Result<(), TensorError> {
        if !matches!(rhs.descriptor.dtype, DType::Float32 | DType::Float64) {
            return Err(error(
                ErrorCode::UnsupportedDType,
                format!(
                    "no product in device memory with {:?}",
                    rhs.descriptor.dtype
                ),
            ));
        }
        let (rows, n, m) = product.check(&rhs.descriptor)?;
        if rows == 0 || m == 0 {
            return Ok(());
        }
        let context = self.device.stream.context().clone();
        context
            .bind_to_thread()
            .map_err(|e| driver_error("use the device", &e))?;

        let key = (*cache_key, rhs.descriptor.clone(), rhs.data.byte_len());
        if !self.keep(&key, rhs)? {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "the matrix is larger than the device memory for constants",
            ));
        }
        if !self.entry(&key)?.shared {
            // The upload was queued on the stream of the device. Other streams
            // may read the matrix once it is done.
            self.device
                .stream
                .synchronize()
                .map_err(|e| driver_error("upload the matrix", &e))?;
            self.entry(&key)?.shared = true;
        }
        let entry = self
            .matrices
            .get(&key)
            .ok_or_else(|| error(ErrorCode::Internal, "the cache lost a matrix"))?;
        // SAFETY: guaranteed by the caller. The wrapper is dropped before the
        // function returns.
        let stream = unsafe { context.wrap_borrowed_stream(stream) };
        // SAFETY: the sizes are checked above, and the rest is guaranteed by the caller.
        unsafe {
            self.device.product_on_device(
                &entry.matrix,
                product.lhs_data,
                product.output_data,
                (rows, n, m),
                &stream,
            )
        }
    }
}

impl Device {
    /// # Safety
    ///
    /// `x` holds `rows * n` values and `y` has room for `rows * m`, of the type
    /// of `matrix`, which has the shape `[n, m]`.
    unsafe fn product_on_device(
        &self,
        matrix: &DeviceMatrix,
        x: CUdeviceptr,
        y: CUdeviceptr,
        (rows, n, m): (usize, usize, usize),
        stream: &CudaStream,
    ) -> Result<(), TensorError> {
        let element = match &matrix.buffer {
            Buffer::F32(_) => size_of::<f32>(),
            Buffer::F64(_) => size_of::<f64>(),
            _ => return Err(error(ErrorCode::Internal, "an 8-bit matrix")),
        };
        // cuBLAS takes no empty sum.
        let blas = self.blas.as_ref().filter(|_| {
            matches!(matrix.buffer, Buffer::F32(_))
                && n != 0
                && i32::try_from(n).is_ok()
                && i32::try_from(m).is_ok()
        });
        // The kernels index the values of a part with 32 bits.
        let limit = match blas {
            Some(_) => i32::MAX as usize,
            None => (MAX_GRID_Y * BLOCK as usize).min(u32::MAX as usize / n.max(m)),
        };
        if limit == 0 {
            return Err(overflow());
        }
        let mut begin = 0;
        while begin < rows {
            let part = limit.min(rows - begin);
            let x = x + (begin * n * element) as CUdeviceptr;
            let y = y + (begin * m * element) as CUdeviceptr;
            begin += part;
            if let (Some(blas), Buffer::F32(w)) = (blas, &matrix.buffer) {
                let (w, _guard) = cudarc::driver::DevicePtr::device_ptr(w, stream);
                // SAFETY: the handle is used by one thread at a time, as the
                // device is. It goes back to its own stream below. Row-major
                // X W = Y is column-major Wᵀ Xᵀ = Yᵀ in the same bytes.
                let status = unsafe {
                    let handle = *blas.handle();
                    blas_sys::cublasSetStream_v2(handle, stream.cu_stream() as _)
                        .result()
                        .and_then(|()| {
                            blas_sys::cublasSgemm_v2(
                                handle,
                                CUBLAS_OP_N,
                                CUBLAS_OP_N,
                                m as i32,
                                part as i32,
                                n as i32,
                                &1.0,
                                w as *const f32,
                                m as i32,
                                x as *const f32,
                                n as i32,
                                &0.0,
                                y as *mut f32,
                                m as i32,
                            )
                            .result()
                        })
                        .and(
                            blas_sys::cublasSetStream_v2(handle, self.stream.cu_stream() as _)
                                .result(),
                        )
                };
                status.map_err(|e| error(ErrorCode::Internal, format!("cuBLAS SGEMM: {e:?}")))?;
                continue;
            }
            let (rows, n, m, period) = (to_u32(part)?, to_u32(n)?, to_u32(m)?, 0u32);
            let grid = LaunchConfig {
                grid_dim: (m.div_ceil(BLOCK), rows.div_ceil(BLOCK), 1),
                block_dim: (BLOCK, BLOCK, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = stream.launch_builder(match matrix.buffer {
                Buffer::F64(_) => &self.kernel_f64,
                _ => &self.kernel_f32,
            });
            launch.arg(&x);
            match &matrix.buffer {
                Buffer::F32(w) => launch.arg(w),
                Buffer::F64(w) => launch.arg(w),
                _ => return Err(error(ErrorCode::Internal, "an 8-bit matrix")),
            };
            launch.arg(&y).arg(&rows).arg(&n).arg(&m).arg(&period);
            // SAFETY: the arguments match the parameters of the kernels, and
            // the grid covers every output element, which they check again.
            unsafe { launch.launch(grid) }.map_err(|e| driver_error("launch the product", &e))?;
        }
        Ok(())
    }
}
