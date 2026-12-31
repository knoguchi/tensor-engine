//! HIP runtime and rocBLAS C APIs. Keep both libraries loaded for the
//! process lifetime, including while HIP's thread-local state is torn down.
use libloading::Library;
use std::{ffi::c_void, sync::OnceLock};
use tensor_engine_core::{ErrorCode, TensorError};

pub type Ptr = *mut c_void;
type Status = i32;
type Batched<T> = unsafe extern "C" fn(
    Ptr,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const T,
    *const T,
    i32,
    i64,
    *const T,
    i32,
    i64,
    *const T,
    *mut T,
    i32,
    i64,
    i32,
) -> Status;
type Gemm<T> = unsafe extern "C" fn(
    Ptr,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const T,
    *const T,
    i32,
    *const T,
    i32,
    *const T,
    *mut T,
    i32,
) -> Status;

pub const NONE: i32 = 111; // rocblas_operation_none
pub const HOST_TO_DEVICE: i32 = 1;
pub const DEVICE_TO_HOST: i32 = 2;
pub const DEVICE_TO_DEVICE: i32 = 3;

// HIP can run all kernels without rocBLAS. Load the two libraries
// independently so a missing BLAS never disables graph or codec execution.
macro_rules! bindings {
    ($api:ident, $load:ident, $soname:literal; $($name:ident: $ty:ty),* $(,)?) => {
        #[allow(non_snake_case)]
        pub struct $api {
            $(pub $name: $ty,)*
            _library: Library,
        }
        pub fn $load() -> Result<&'static $api, TensorError> {
            static API: OnceLock<Result<$api, TensorError>> = OnceLock::new();
            API.get_or_init(|| {
                let error = |err: libloading::Error| TensorError::new(
                    ErrorCode::ResourceExhausted, format!("loading {}: {err}", $soname)
                );
                // SAFETY: load the installed ROCm library by its public name.
                let library = unsafe { Library::new($soname).map_err(error)? };
                Ok($api {
                    // SAFETY: types match the C headers and the library remains loaded.
                    $($name: unsafe { *library.get::<$ty>(stringify!($name).as_bytes()).map_err(error)? },)*
                    _library: library,
                })
            }).as_ref().map_err(Clone::clone)
        }
    };
}

bindings! { Api, api, "libamdhip64.so";
    hipSetDevice: unsafe extern "C" fn(i32) -> Status,
    hipDeviceSynchronize: unsafe extern "C" fn() -> Status,
    hipMalloc: unsafe extern "C" fn(*mut Ptr, usize) -> Status,
    hipFree: unsafe extern "C" fn(Ptr) -> Status,
    hipHostMalloc: unsafe extern "C" fn(*mut Ptr, usize, u32) -> Status,
    hipHostFree: unsafe extern "C" fn(Ptr) -> Status,
    hipMemcpyAsync: unsafe extern "C" fn(Ptr, *const c_void, usize, i32, Ptr) -> Status,
    hipMemsetAsync: unsafe extern "C" fn(Ptr, i32, usize, Ptr) -> Status,
    hipStreamCreateWithFlags: unsafe extern "C" fn(*mut Ptr, u32) -> Status,
    hipStreamDestroy: unsafe extern "C" fn(Ptr) -> Status,
    hipStreamSynchronize: unsafe extern "C" fn(Ptr) -> Status,
    hipStreamWaitEvent: unsafe extern "C" fn(Ptr, Ptr, u32) -> Status,
    hipEventCreateWithFlags: unsafe extern "C" fn(*mut Ptr, u32) -> Status,
    hipEventRecord: unsafe extern "C" fn(Ptr, Ptr) -> Status,
    hipEventSynchronize: unsafe extern "C" fn(Ptr) -> Status,
    hipEventDestroy: unsafe extern "C" fn(Ptr) -> Status,
    hipModuleLoadData: unsafe extern "C" fn(*mut Ptr, *const c_void) -> Status,
    hipModuleGetFunction: unsafe extern "C" fn(*mut Ptr, Ptr, *const i8) -> Status,
    hipModuleUnload: unsafe extern "C" fn(Ptr) -> Status,
    hipModuleLaunchKernel: unsafe extern "C" fn(
        Ptr, u32, u32, u32, u32, u32, u32, u32, Ptr, *mut Ptr, *mut Ptr,
    ) -> Status,
    hipStreamBeginCapture: unsafe extern "C" fn(Ptr, i32) -> Status,
    hipStreamEndCapture: unsafe extern "C" fn(Ptr, *mut Ptr) -> Status,
    hipGraphInstantiateWithFlags: unsafe extern "C" fn(*mut Ptr, Ptr, u64) -> Status,
    hipGraphDestroy: unsafe extern "C" fn(Ptr) -> Status,
    hipGraphExecDestroy: unsafe extern "C" fn(Ptr) -> Status,
    hipGraphLaunch: unsafe extern "C" fn(Ptr, Ptr) -> Status,
}

bindings! { Blas, blas, "librocblas.so";
    rocblas_set_stream: unsafe extern "C" fn(Ptr, Ptr) -> Status,
    rocblas_sgemm_strided_batched: Batched<f32>,
    rocblas_dgemm_strided_batched: Batched<f64>,
    rocblas_create_handle: unsafe extern "C" fn(*mut Ptr) -> Status,
    rocblas_destroy_handle: unsafe extern "C" fn(Ptr) -> Status,
    rocblas_sgemm: Gemm<f32>,
    rocblas_dgemm: Gemm<f64>,
}
