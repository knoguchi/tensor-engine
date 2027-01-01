//! Explicit mixed-precision policy for uploaded left-hand matrices.
use super::{Device, GraphBuffer, PTX, driver_error, error};
#[cfg(not(te_rocm))]
use cudarc::{
    cublas::sys::{
        self,
        cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
        cudaDataType_t::{CUDA_R_16BF, CUDA_R_32F},
    },
    driver::{DevicePtr, DevicePtrMut},
};
use cudarc::{
    driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use tensor_engine_core::{ErrorCode, TensorError};

pub(super) struct Policy {
    pack: CudaFunction,
    #[cfg(te_rocm)]
    gemm: CudaFunction,
    gemv: CudaFunction,
    narrow: CudaFunction,
    scratch: Mutex<CudaSlice<u16>>,
    remaining: Arc<AtomicUsize>,
}

pub(super) struct Weight {
    data: CudaSlice<u16>,
    remaining: Arc<AtomicUsize>,
}

impl Drop for Weight {
    fn drop(&mut self) {
        self.remaining
            .fetch_add(self.data.len() * 2, Ordering::Relaxed);
    }
}

impl Device {
    /// Reserve an additional byte budget for BF16 copies of uploaded left
    /// matrices and a shared conversion scratchpad. Subtract this allowance
    /// from the resident graph budget. CUDA requires SM80 and cuBLAS.
    /// HIP uses tiled kernels with Float32 arithmetic and BF16 storage.
    ///
    /// GEMV retains Float32 activations. GEMM rounds activations to BF16
    /// and accumulates in Float32. Uncached products use normal precision.
    pub fn with_bf16_cache(mut self, bytes: usize) -> Result<Self, TensorError> {
        if self.bf16.is_some() || bytes < 32768 {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "BF16 cache already set or smaller than 32 KiB",
            ));
        }
        #[cfg(not(te_rocm))]
        if self.blas.is_none()
            || self
                .stream
                .context()
                .compute_capability()
                .map_err(|e| driver_error("compute capability", &e))?
                .0
                < 8
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "BF16 cache requires SM80 and cuBLAS",
            ));
        }
        let module = self
            .stream
            .context()
            .load_module(Ptx::from_src(PTX))
            .map_err(|e| driver_error("load BF16 module", &e))?;
        let scratch = self
            .stream
            .alloc_zeros::<u16>(bytes / 16)
            .map_err(|e| driver_error("allocate BF16 scratch", &e))?;
        self.bf16 = Some(Policy {
            pack: module
                .load_function("pack_bf16")
                .map_err(|e| driver_error("find BF16 pack", &e))?,
            narrow: module
                .load_function("narrow_f32_gemv")
                .map_err(|e| driver_error("find narrow GEMV", &e))?,
            #[cfg(te_rocm)]
            gemm: module
                .load_function("bf16_gemm")
                .map_err(|e| driver_error("find BF16 GEMM", &e))?,
            gemv: module
                .load_function("bf16_gemv")
                .map_err(|e| driver_error("find BF16 GEMV", &e))?,
            remaining: Arc::new(AtomicUsize::new(bytes - scratch.len() * 2)),
            scratch: Mutex::new(scratch),
        });
        Ok(self)
    }

    pub(super) fn packed_product(
        &self,
        a: &GraphBuffer,
        b: &GraphBuffer,
        out: &mut CudaSlice<f32>,
        [rows, k, m]: [u32; 3],
        [start, offset]: [u64; 2],
        transpose: bool,
    ) -> Result<bool, TensorError> {
        let Some(policy) = &self.bf16 else {
            return Ok(false);
        };
        #[cfg(not(te_rocm))]
        let Some(blas) = &self.blas else {
            return Ok(false);
        };
        if self.recording.is_some()
            || rows == 0
            || !k.is_multiple_of(128)
            || k == 0
            || m == 0
            || !start.is_multiple_of(4)
            || !offset.is_multiple_of(4)
            || [rows, k, m].iter().any(|&x| x > i32::MAX as u32)
            || !a.byte_len().is_multiple_of(4)
            || start.saturating_add(u64::from(rows) * u64::from(k)) > (a.byte_len() / 4) as u64
            || offset.saturating_add(u64::from(k) * u64::from(m)) > (b.byte_len() / 4) as u64
            || u64::from(rows) * u64::from(m) > out.len() as u64
        {
            return Ok(false);
        }
        // HIP limits the y dimension of the grid. Fall back before
        // reserving any packed storage for an unsupported product.
        #[cfg(te_rocm)]
        if m > 1 && rows.div_ceil(16) > 65535 {
            return Ok(false);
        }
        let stream = &self.stream;
        if rows < 32 && m == 1 {
            let mut launch = stream.launch_builder(&policy.narrow);
            launch
                .arg(a.values())
                .arg(b.values())
                .arg(out)
                .arg(&k)
                .arg(&start)
                .arg(&offset);
            // SAFETY: all logical matrix and vector ranges checked above.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (rows, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| driver_error("narrow GEMV", &e))?;
            return Ok(true);
        }
        let Some(cell) = &a.packed else {
            return Ok(false);
        };
        if rows < 32 {
            return Ok(false);
        }
        let convert = |input: &CudaSlice<f32>,
                       dst: &mut CudaSlice<u16>,
                       off: u64,
                       count: u32|
         -> Result<(), TensorError> {
            let mut launch = stream.launch_builder(&policy.pack);
            launch.arg(input).arg(dst).arg(&off).arg(&count);
            // SAFETY: source and destination lengths checked by the caller.
            unsafe { launch.launch(LaunchConfig::for_num_elems(count)) }
                .map_err(|e| driver_error("pack BF16", &e))?;
            Ok(())
        };
        if cell.get().is_none() {
            let Ok(count) = u32::try_from(a.byte_len() / 4) else {
                return Ok(false);
            };
            let bytes = count as usize * 2;
            // Submission holds the Device exclusively. Other threads can
            // only release allocations, increasing this allowance.
            if bytes > policy.remaining.load(Ordering::Relaxed) {
                return Ok(false);
            }
            policy.remaining.fetch_sub(bytes, Ordering::Relaxed);
            // SAFETY: convert initializes every element before use.
            let data = match unsafe { stream.alloc::<u16>(count as usize) } {
                Ok(data) => data,
                Err(e) => {
                    policy.remaining.fetch_add(bytes, Ordering::Relaxed);
                    return Err(driver_error("allocate BF16 weight", &e));
                }
            };
            let mut weight = Weight {
                data,
                remaining: policy.remaining.clone(),
            };
            convert(a.values(), &mut weight.data, 0, count)?;
            let _ = cell.set(weight);
        }
        let weight = &cell.get().unwrap().data;
        if m == 1 {
            let mut launch = stream.launch_builder(&policy.gemv);
            launch
                .arg(weight)
                .arg(b.values())
                .arg(out)
                .arg(&rows)
                .arg(&k)
                .arg(&start)
                .arg(&offset);
            // SAFETY: lengths and alignment checked above, one warp per row.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (rows.div_ceil(4), 1, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| driver_error("BF16 GEMV", &e))?;
        } else {
            let Some(count) = k.checked_mul(m) else {
                return Ok(false);
            };
            let mut scratch = policy.scratch.lock().unwrap();
            if count as usize > scratch.len() {
                return Ok(false);
            }
            convert(b.values(), &mut scratch, offset, count)?;
            #[cfg(te_rocm)]
            {
                let trans = u32::from(transpose);
                let mut launch = stream.launch_builder(&policy.gemm);
                launch
                    .arg(weight)
                    .arg(&*scratch)
                    .arg(out)
                    .arg(&rows)
                    .arg(&k)
                    .arg(&m)
                    .arg(&start)
                    .arg(&trans);
                // SAFETY: the range checks above cover both matrices, including
                // a left offset. Edge tiles mask all padding reads and writes.
                unsafe {
                    launch.launch(LaunchConfig {
                        grid_dim: (m.div_ceil(16), rows.div_ceil(16), 1),
                        block_dim: (16, 16, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|e| driver_error("BF16 GEMM", &e))?;
            }
            #[cfg(not(te_rocm))]
            {
                let (x, _x) = scratch.device_ptr(stream);
                let (w, _w) = weight.device_ptr(stream);
                let (y, _y) = out.device_ptr_mut(stream);
                let (m, rows, k) = (m as i32, rows as i32, k as i32);
                // SAFETY: verified physical layout and lengths. Row major Y=W X
                // uses column-major Y^T=X^T W^T with separate output storage.
                unsafe {
                    sys::cublasGemmEx(
                        *blas.handle(),
                        if transpose { CUBLAS_OP_T } else { CUBLAS_OP_N },
                        CUBLAS_OP_N,
                        m,
                        rows,
                        k,
                        (&1f32 as *const f32).cast(),
                        x as *const _,
                        CUDA_R_16BF,
                        if transpose { k } else { m },
                        (w + start * 2) as *const _,
                        CUDA_R_16BF,
                        k,
                        (&0f32 as *const f32).cast(),
                        y as *mut _,
                        CUDA_R_32F,
                        m,
                        sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                    )
                    .result()
                    .map_err(|e| error(ErrorCode::Internal, format!("BF16 GEMM: {e:?}")))?;
                }
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::BufferView;
    use tensor_engine_runtime::Device as Backend;

    #[test]
    #[ignore = "requires HIP or SM80+ CUDA with cuBLAS"]
    fn packed_rounding_distinguishes_vector_and_matrix_inputs() -> Result<(), TensorError> {
        let mut gpu = Device::new()?.with_bf16_cache(65536)?;
        // Exactly halfway between adjacent BF16 values. W rounds up
        // to the even mantissa, X rounds down only for matrix inputs.
        let mut weights = vec![0f32; 128 * 128];
        for row in weights.as_chunks_mut::<128>().0 {
            row[0] = 1. + 3. / 256.;
        }
        let a = Backend::upload(&mut gpu, BufferView::from_slice(&weights))?;
        for m in [1, 17] {
            let inputs = vec![1f32 + 1. / 256.; 128 * m];
            let b = Backend::upload(&mut gpu, BufferView::from_slice(&inputs))?;
            let mut out = gpu.stream.alloc_zeros::<f32>(63 * m).unwrap();
            assert!(gpu.packed_product(&a, &b, &mut out, [63, 128, m as u32], [128, 0], false)?);
            let value = (1. + 2. / 128.) * if m == 1 { inputs[0] } else { 1. };
            assert_eq!(gpu.stream.clone_dtoh(&out).unwrap(), vec![value; 63 * m]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires HIP or SM80+ CUDA with cuBLAS"]
    fn packed_matrices_respect_layout_lifetime_and_capacity() -> Result<(), TensorError> {
        let mut gpu = Device::new()?.with_bf16_cache(65536)?;
        let remaining = gpu.bf16.as_ref().unwrap().remaining.clone();
        let initial = remaining.load(Ordering::Relaxed);
        let (rows, k) = (128usize, 128usize);
        let weights: Vec<_> = (0..rows * k).map(|i| (i % 13) as f32 - 6.).collect();
        let mut a = Backend::upload(&mut gpu, BufferView::from_slice(&weights))?;
        for (r, m, transposed) in [
            (4, 1, false),
            (128, 1, false),
            (127, 7, false),
            (128, 16, true),
        ] {
            let mut values: Vec<_> = vec![0.; k * m + 4];
            for i in 0..k {
                for j in 0..m {
                    let idx = if transposed { j * k + i } else { i * m + j };
                    values[4 + idx] = ((i + j) % 3) as f32;
                }
            }
            let b = Backend::upload(&mut gpu, BufferView::from_slice(&values))?;
            let mut out = gpu.stream.alloc_zeros::<f32>(r * m).unwrap();
            assert!(gpu.packed_product(
                &a,
                &b,
                &mut out,
                [r as u32, k as u32, m as u32],
                [0, 4],
                transposed
            )?);
            let result = gpu.stream.clone_dtoh(&out).unwrap();
            for row in 0..r {
                for col in 0..m {
                    let reference: f32 = (0..k)
                        .map(|i| weights[row * k + i] * ((i + col) % 3) as f32)
                        .sum();
                    assert_eq!(result[row * m + col], reference);
                }
            }
            let expected = if r < 32 {
                initial
            } else {
                initial - 2 * weights.len()
            };
            assert_eq!(remaining.load(Ordering::Relaxed), expected);
        }
        let b = Backend::upload(&mut gpu, BufferView::from_slice(&weights))?;
        let mut out = gpu.stream.alloc_zeros::<f32>(rows).unwrap();
        assert!(!gpu.packed_product(&b, &a, &mut out, [128, 128, 1], [0, 0], false)?);
        // A write invalidates the compressed copy, making its allowance reusable.
        let _ = a.values_mut();
        assert_eq!(remaining.load(Ordering::Relaxed), initial);
        assert!(gpu.packed_product(&b, &a, &mut out, [128, 128, 1], [0, 0], false)?);
        drop(b);
        assert_eq!(remaining.load(Ordering::Relaxed), initial);
        Ok(())
    }
}
