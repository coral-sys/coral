//! **Wrong plans of DeepSeek-V2-Lite over eight chips**, each refused at the start
//! (`mesh/wrong_slices_deepseek.rs`).
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

/// The target of the shared plans, of which nothing is asked here.
type Of = coral_llama31_tpu::TpuV6e;
/// The kind of the chips.
type Chips = coral_kernel_tpu_declarations::V6e;

#[path = "mesh/deepseek_plans.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "each target asks its own part of it"
)]
mod deepseek_plans;
#[path = "mesh/planted.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod planted;
#[path = "mesh/plans.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod plans;
#[path = "mesh/wrong_slices_deepseek.rs"]
mod wrong_slices_deepseek;
