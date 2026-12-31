//! Dense row-major F32 products shared by direct and graph execution.
use super::{BLOCK, Device, driver_error, error};
use cudarc::{
    cublas::{CudaBlas, Gemm, GemmConfig, sys::cublasOperation_t::CUBLAS_OP_N},
    driver::{CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
};
use std::sync::Arc;
use tensor_engine_core::{ErrorCode, TensorError};

#[cfg(te_rocm)]
pub(super) fn open_blas(stream: &Arc<CudaStream>) -> Option<CudaBlas> {
    if std::env::var_os("TENSOR_ENGINE_ROCM_DISABLE_BLAS").is_some() {
        return None;
    }
    CudaBlas::new(stream.clone()).ok()
}

#[cfg(not(te_rocm))]
pub(super) fn open_blas(stream: &Arc<CudaStream>) -> Option<CudaBlas> {
    use cudarc::cublas::sys;
    // SAFETY: only probe for the dynamically loaded library.
    if !unsafe { sys::is_culib_present() } {
        return None;
    }
    let blas = CudaBlas::new(stream.clone()).ok()?;
    // SAFETY: this new handle is private, already bound to the device stream.
    // Disable library scratch so the graph's zero-workspace contract holds.
    unsafe {
        sys::cublasSetWorkspace_v2(*blas.handle(), std::ptr::null_mut(), 0)
            .result()
            .ok()?;
        sys::cublasSetMathMode(*blas.handle(), sys::cublasMath_t::CUBLAS_PEDANTIC_MATH)
            .result()
            .ok()?;
    }
    Some(blas)
}

#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub rows: u32,
    pub k: u32,
    pub n: u32,
    pub period: u32,
}

impl Shape {
    fn gemm(self) -> Option<GemmConfig<f32>> {
        if self.rows <= 1 || self.k == 0 || (self.period != 0 && self.period < self.rows) {
            return None;
        }
        self.dense_config(0.)
    }

    pub(super) fn dense_config<T: From<u8>>(self, beta: T) -> Option<GemmConfig<T>> {
        // Row-major X W = Y is column-major Wᵀ Xᵀ = Yᵀ in the same bytes.
        let m = self.n.try_into().ok()?;
        let k = self.k.try_into().ok()?;
        Some(GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m,
            n: self.rows.try_into().ok()?,
            k,
            alpha: T::from(1),
            lda: m,
            ldb: k,
            beta,
            ldc: m,
        })
    }
}

impl Device {
    /// Whether this device can dispatch dense multi-row products to cuBLAS.
    pub fn has_cublas(&self) -> bool {
        self.blas.is_some()
    }

    pub(super) fn product(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        shape: Shape,
    ) -> Result<&'static str, TensorError> {
        let Shape { rows, k, n, period } = shape;
        let stored = if period == 0 { rows } else { period.min(rows) };
        if self.stream.context().ordinal() != w.stream().context().ordinal() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "matrix belongs to a different CUDA context",
            ));
        }
        if x.len() < stored as usize * k as usize
            || w.len() < k as usize * n as usize
            || out.len() < rows as usize * n as usize
        {
            return Err(error(ErrorCode::InvalidBuffer, "short CUDA product buffer"));
        }
        if rows == 1 {
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(32), 1, 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.kernel_stream().launch_builder(&self.gemv);
            launch.arg(x).arg(w).arg(out).arg(&k).arg(&n);
            // SAFETY: checked dimensions, one block per 32 columns, eight warps.
            unsafe { launch.launch(cfg) }.map_err(|e| driver_error("launch GEMV", &e))?;
            Ok("GEMV")
        } else if let Some(blas) = &self.blas
            && let Some(cfg) = shape.gemm()
        {
            // SAFETY: complete non-repeating rows and checked leading dimensions.
            // The output is a separate allocation on the handle's stream.
            unsafe { blas.gemm(cfg, w, x, out) }
                .map_err(|e| error(ErrorCode::Internal, format!("cuBLAS SGEMM: {e:?}")))?;
            Ok(if cfg!(te_rocm) {
                "rocblas_sgemm"
            } else {
                "cuBLAS_SGEMM"
            })
        } else {
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(BLOCK), rows.div_ceil(BLOCK), 1),
                block_dim: (BLOCK, BLOCK, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.kernel_stream().launch_builder(&self.kernel_f32);
            launch
                .arg(x)
                .arg(w)
                .arg(out)
                .arg(&rows)
                .arg(&k)
                .arg(&n)
                .arg(&period);
            // SAFETY: checked sizes include the wrap period for repeated rows.
            unsafe { launch.launch(cfg) }.map_err(|e| driver_error("launch dense product", &e))?;
            Ok("MatMul")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_major_gemm_layout_and_fallbacks() {
        let shape = Shape {
            rows: 5,
            k: 17,
            n: 23,
            period: 0,
        };
        for period in [0, 5] {
            let cfg = Shape { period, ..shape }.gemm().unwrap();
            assert_eq!((cfg.m, cfg.n, cfg.k), (23, 5, 17));
            assert_eq!((cfg.lda, cfg.ldb, cfg.ldc), (23, 17, 23));
        }
        for invalid in [
            Shape { rows: 1, ..shape },
            Shape { k: 0, ..shape },
            Shape { period: 1, ..shape },
            Shape {
                n: u32::MAX,
                ..shape
            },
            Shape {
                rows: u32::MAX,
                ..shape
            },
            Shape {
                k: u32::MAX,
                ..shape
            },
        ] {
            assert!(invalid.gemm().is_none());
        }
    }
}
