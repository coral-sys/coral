//! **Wrong cuts of Llama 3.1 8B over eight ranks**, each refused at the start
//! (`mesh/wrong_slices.rs`).
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

/// The target whose plans the shared modules ask.
type Of = coral_llama31_tpu::Tpu;
/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V5e;

/// Calls the macro with a name for each of its step sizes, in its order.
macro_rules! each_size {
    ($what:ident) => {
        $what! { answers 0, prompts 1, }
    };
}

#[path = "mesh/planted.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod planted;
#[path = "mesh/plans.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod plans;
#[path = "mesh/wrong_slices.rs"]
mod wrong_slices;
