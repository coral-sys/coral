//! **Which kernels of the H100 DeepSeek-V4-Flash has for its four GPUs beside one GPU's** (plain
//! Rust, no proof): the mixing of its copies and the joins, and at which steps each. Where a kernel
//! is right, and which builds it has, the card's crate says. The step sizes the application says
//! for itself (`engines/deepseek4/h100`).
#![forbid(unsafe_code)]

/// The GPUs that the model is spread over.
pub const GPUS: u64 = 4;

/// The joins of the four GPUs.
pub mod joins;
/// The mixing of the copies, whole on each GPU or by rows.
pub mod mixing;
