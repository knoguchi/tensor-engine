//! Language model operations for portable computation graphs.
//!
//! [Op] lowers model-specific operations into an ordinary Tensor Engine graph.
//! Applications can use these operations independently. The built-in [Granite]
//! implementation owns the weights and graph and creates a [Session] per sequence.
//! The optional `qwen4` feature provides `qwen4::Session` for CPU or device inference
//! with a bounded weight cache and on-demand reads from safetensors.

#[cfg(feature = "qwen4")]
pub mod qwen4;

#[cfg(all(target_os = "linux", feature = "c-api"))]
pub mod c_api;

mod granite;
mod ir;
#[cfg(all(target_os = "linux", feature = "cuda"))]
mod partitioned;
mod weights;
#[cfg(all(target_os = "linux", feature = "cuda"))]
pub use partitioned::{AttentionShape, KvShard, PartitionedAttention};

pub use granite::{DeviceGranite, Granite, Session};
pub use ir::Op;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

#[cfg(all(target_os = "linux", feature = "cuda"))]
pub use granite::{
    BatchToken, ContinuousBatch, ExpertRankStats, ExternalExperts, GraniteQ8, KvPagePool,
    KvPageStats, PreparedQ8, Q8Session,
};

#[cfg(all(target_os = "macos", feature = "metal"))]
mod metal;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub use metal::{MetalGranite, MetalStats};
