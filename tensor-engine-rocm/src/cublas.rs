//! Mapping from the common GPU backend's column-major BLAS calls to rocBLAS.
use crate::{
    driver::{CudaStream, DevicePtr, DevicePtrMut, DriverError, check},
    ffi::{Ptr, blas as api},
};
use std::{ptr::null_mut, sync::Arc};

pub(crate) struct CudaBlas {
    raw: Ptr,
    stream: Arc<CudaStream>,
}
// SAFETY: each operation binds the original device, handle use is serialized.
unsafe impl Send for CudaBlas {}
impl CudaBlas {
    pub fn new(stream: Arc<CudaStream>) -> Result<Self, DriverError> {
        stream.context().bind_to_thread()?;
        let mut raw = null_mut();
        // SAFETY: handle slot is writable and the stream is retained below.
        unsafe {
            check(
                "rocblas_create_handle",
                (api()?.rocblas_create_handle)(&mut raw),
            )?;
            let blas = Self { raw, stream };
            check(
                "rocblas_set_stream",
                (api()?.rocblas_set_stream)(raw, blas.stream.cu_stream()),
            )?;
            Ok(blas)
        }
    }
    pub fn handle(&self) -> &Ptr {
        &self.raw
    }
}
impl Drop for CudaBlas {
    fn drop(&mut self) {
        let ctx = self.stream.context();
        let r = ctx.bind_to_thread().and_then(|_| {
            // SAFETY: unique live handle in the selected device context.
            unsafe {
                check(
                    "rocblas_destroy_handle",
                    (api()?.rocblas_destroy_handle)(self.raw),
                )
            }
        });
        ctx.record_err(r);
    }
}
pub(crate) struct GemmConfig<T> {
    pub transa: i32,
    pub transb: i32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub alpha: T,
    pub lda: i32,
    pub ldb: i32,
    pub beta: T,
    pub ldc: i32,
}
pub(crate) trait Gemm<T> {
    unsafe fn gemm(
        &self,
        cfg: GemmConfig<T>,
        a: &impl DevicePtr<T>,
        b: &impl DevicePtr<T>,
        c: &mut impl DevicePtrMut<T>,
    ) -> Result<(), DriverError>;
}
macro_rules! gemm {
    ($ty:ty,$name:ident) => {
        impl Gemm<$ty> for CudaBlas {
            unsafe fn gemm(
                &self,
                cfg: GemmConfig<$ty>,
                a: &impl DevicePtr<$ty>,
                b: &impl DevicePtr<$ty>,
                c: &mut impl DevicePtrMut<$ty>,
            ) -> Result<(), DriverError> {
                self.stream.context().bind_to_thread()?;
                // SAFETY: common dispatch validates dimensions, ranges, and stream ordering.
                unsafe {
                    check(
                        stringify!($name),
                        (api()?.$name)(
                            self.raw,
                            cfg.transa,
                            cfg.transb,
                            cfg.m,
                            cfg.n,
                            cfg.k,
                            &cfg.alpha,
                            a.address() as _,
                            cfg.lda,
                            b.address() as _,
                            cfg.ldb,
                            &cfg.beta,
                            c.address() as _,
                            cfg.ldc,
                        ),
                    )
                }
            }
        }
    };
}
gemm!(f32, rocblas_sgemm);
gemm!(f64, rocblas_dgemm);

#[allow(non_snake_case, clippy::too_many_arguments)]
pub(crate) mod sys {
    use super::*;
    pub mod cublasOperation_t {
        pub const CUBLAS_OP_N: i32 = crate::ffi::NONE;
        pub const CUBLAS_OP_T: i32 = 112; // rocblas_operation_transpose
    }
    pub struct Status(Result<(), DriverError>);
    impl Status {
        pub fn result(self) -> Result<(), DriverError> {
            self.0
        }
    }
    macro_rules! forward {
        ($name:ident, $roc:ident, $($arg:ident: $ty:ty),* $(,)?) => {
            pub unsafe fn $name($($arg: $ty),*) -> Status {
                Status(api().and_then(|api| {
                    // SAFETY: same C types, host scalar mode, and BLAS layout.
                    unsafe { check(stringify!($roc), (api.$roc)($($arg),*)) }
                }))
            }
        }
    }
    forward!(cublasSetStream_v2, rocblas_set_stream, h: Ptr, s: Ptr);
    forward!(
        cublasSgemm_v2, rocblas_sgemm,
        h: Ptr, ta: i32, tb: i32, m: i32, n: i32, k: i32,
        alpha: *const f32, a: *const f32, lda: i32, b: *const f32, ldb: i32,
        beta: *const f32, c: *mut f32, ldc: i32,
    );
    macro_rules! batched {
        ($name:ident, $roc:ident, $t:ty) => {
            forward!(
                $name, $roc, h: Ptr, ta: i32, tb: i32, m: i32, n: i32, k: i32,
                alpha: *const $t, a: *const $t, lda: i32, sa: i64,
                b: *const $t, ldb: i32, sb: i64,
                beta: *const $t, c: *mut $t, ldc: i32, sc: i64, count: i32,
            );
        }
    }
    batched!(
        cublasSgemmStridedBatched,
        rocblas_sgemm_strided_batched,
        f32
    );
    batched!(
        cublasDgemmStridedBatched,
        rocblas_dgemm_strided_batched,
        f64
    );
}
