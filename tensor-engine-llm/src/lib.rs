//! Language model operations and Granite MoE inference.
//!
//! [Op] lowers model-specific operations into an ordinary Tensor Engine graph.
//! [Granite] owns the weights and graph. Each sequence has a separate [Session].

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
