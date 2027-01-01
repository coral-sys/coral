//! **Llama 3.1 8B cut over eight chips that are one device**: the plans whose every operator is one
//! program over all ranks, what a start says of them, and the facts that the proof of the compiled
//! backend takes. Wrong cuts are planted in programs of their own, `mesh_slices` for Llama and
//! `mesh_gemma`, so that a run can ask them side by side.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

/// The target whose plans the shared modules ask.
type Of = coral_llama31_tpu::Tpu;
/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V5e;
/// Its merged units have their programs in the kernel library.
const BUILT: bool = true;

/// Why a row of the target's catalog gives no kernel at its step sizes.
fn faults_of_the_catalog() -> Vec<String> {
    coral_kernel_tpu::catalog::faults_ranks(plans::CLASSES)
}

mod chip_memory;
mod deepseek;
mod deepseek_plans;
mod example_text;
mod facts;
mod gemma_on_mesh;
mod gemma_whole;
mod long_copies;
mod merged;
mod merged_facts;
mod plans;
mod sizes;
mod start;
mod start_uses;
mod window_named;
#[path = "../whole_step/window_cells.rs"]
#[allow(dead_code, unused_imports, reason = "the cut alone is asked here")]
mod window_cells;
