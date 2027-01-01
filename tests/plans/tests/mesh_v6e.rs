//! **Llama 3.1 8B in the form of the target `tpu-v6e`** at its published sizes: a step that takes
//! its token on the chips, up to 256 requests with 512 pages of 256 positions each, one program for
//! a step of answers and a program a layer for one with prompts.
//!
//! Asked at every step size, by the modules that ask the same of the target `tpu` (`mesh`): what a
//! start says of the plans, that each merged unit is declared by its parts, and the facts that the
//! proof of the compiled backend takes. And here: each merged unit is the join of its parts, and a
//! wrong step is not. Wrong cuts of the weights are planted in a program of their own,
//! `mesh_slices_v6e`. Nothing runs.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

/// The target whose plans the shared modules ask.
type Of = coral_llama31_tpu::TpuV6e;
/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V6e;
/// Its merged units have their programs in the kernel library.
const BUILT: bool = true;

/// Why a row of the target's catalog gives no kernel at its step sizes.
fn faults_of_the_catalog() -> Vec<String> {
    coral_kernel_tpu::catalog::faults_ranks_v6e()
}

#[path = "merged/asked.rs"]
mod asked;
#[path = "merged/cpu_open.rs"]
#[allow(dead_code, unused_imports, reason = "nothing runs here")]
mod cpu_open;
#[path = "mesh/facts.rs"]
mod facts;
#[path = "mesh/merged.rs"]
mod merged;
#[path = "mesh/merged_facts.rs"]
mod merged_facts;
#[path = "mesh/plans.rs"]
mod plans;
#[path = "whole_step/plants.rs"]
#[allow(dead_code, reason = "each target asks for its own verdict")]
mod plants;
#[path = "merged/stand_in.rs"]
#[allow(dead_code, reason = "nothing runs here")]
mod stand_in;
#[path = "mesh/sizes.rs"]
mod sizes;
#[path = "mesh/start.rs"]
mod start;
#[path = "mesh/start_uses.rs"]
mod start_uses;
#[path = "mesh/twins.rs"]
mod twins;

use asked::{merged_steps_are_joins, wrong_steps_are_no_joins};
use coral_llama31_tpu::Form;
use plans::{model, ClonePlans, Kind, PLANS};

#[test]
fn every_merged_unit_is_the_join_of_its_parts() {
    merged_steps_are_joins(
        "Llama for v6e",
        (model(), PLANS.clone_plans()),
        &Of::merging,
    );
}

#[test]
fn a_wrong_step_is_not_the_join_of_its_parts() {
    wrong_steps_are_no_joins::<Kind>("Llama for v6e", PLANS.clone_plans(), &Of::merging);
}
