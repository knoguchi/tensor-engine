//! AMD GPU backend using HIP code objects and rocBLAS.
//!
//! **Experimental.** This backend has only been tested in PantheonSim.
//! It has never been tested on a physical AMD GPU.
//!
//! The dispatch, cache, graph and pipeline code is shared with CUDA.
//! Only the driver, BLAS bindings and architecture-specific kernels differ.
extern crate self as cudarc;

mod cublas;
pub mod driver;
mod ffi;
mod nvrtc {
    pub struct Ptx(pub &'static [u8]);
    impl Ptx {
        pub fn from_src(bytes: &'static [u8]) -> Self {
            Self(bytes)
        }
    }
}

// The CUDA host-slice trait requires an explicit dereference for nested slices.
#[allow(clippy::explicit_auto_deref)]
#[path = "../shared/src/lib.rs"]
mod backend;
pub use backend::*;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

#[cfg(test)]
mod tests;

impl Device {
    /// Whether a rocBLAS handle is available for dense products.
    pub fn has_rocblas(&self) -> bool {
        self.has_cublas()
    }
}
