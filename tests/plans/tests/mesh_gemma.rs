//! **Gemma 3 27B over eight ranks**: its plan through a start's checks, what a chip holds, and the
//! faults that are refused (`mesh/gemma.rs`).
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

/// The target of the shared plans, of which nothing is asked here.
type Of = coral_llama31_tpu::TpuV6e;
/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V6e;

#[path = "mesh/gemma.rs"]
mod gemma;
#[path = "mesh/planted.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod planted;
#[path = "mesh/plans.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod plans;
