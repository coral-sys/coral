//! **Wrong cuts of Llama 3.1 8B in the form of the target `tpu-v6e`**, each refused at the start
//! (`mesh/wrong_slices.rs`), at each of its seven step sizes.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

/// The target whose plans the shared modules ask.
type Of = coral_llama31_tpu::TpuV6e;
/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V6e;

/// Calls the macro with a name for each of its step sizes, in its order.
macro_rules! each_size {
    ($what:ident) => {
        $what! {
            rows_32 0, rows_64 1, rows_128 2, rows_256 3, rows_512 4, rows_1024 5, rows_2048 6,
            rows_512_of_32 7, rows_1024_of_32 8, rows_2048_of_32 9,
        }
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
