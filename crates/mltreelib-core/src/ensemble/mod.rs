//! Shared ensemble mechanics (Spec 28): member seeds, row sampling with its
//! in-bag counts, aggregation, out-of-bag scores, fold generation, and the
//! bagging family built on them. Members are plain [`crate::model_tree::ModelTree`]s.

pub mod aggregation;
pub mod cv;
pub mod forest;
pub mod oob;
mod report;
pub mod sampler;

pub use forest::{ForestKind, ForestParams, MaxFeatures, ModelForest};

/// A seed for one random stream of one member, from the ensemble seed alone, so
/// thread scheduling never affects randomness. Never zero (xorshift state).
pub fn derive_seed(seed: u64, member: usize, stream: u64) -> u64 {
    // splitmix64 over a distinct counter per (member, stream).
    let mut z = seed
        .wrapping_add((member as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(stream.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)).max(1)
}
