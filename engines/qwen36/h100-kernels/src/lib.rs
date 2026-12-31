//! **Which kernels of the H100 the servers of Qwen3.6-35B-A3B have** (plain Rust, no proof): the
//! contracts of each server, in the order of the model's graph, and at which kind of step each.
//! Where a kernel is right, and which builds it has, the card's crate says. The step sizes, and
//! which kernel runs where several are right, each application says for itself.
#![forbid(unsafe_code)]

/// The server on 16-bit weights.
pub mod bf16;
/// The server on FP8 weights, without draft tokens.
pub mod fp8;
/// The server on FP8 weights that tries draft tokens, and its draft model.
pub mod fp8_with_drafts;
