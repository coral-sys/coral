//! **The check of the pinned texts of `tpu-gemma3`**: which of its units the proved check takes,
//! and why not the others (`support/pinned_set.rs`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a tool in a test's place: it fails loudly, and what it prints is its result"
)]
use coral_gemma3_tpu::{tpu_gemma3, KERNEL_MANIFESTS};
use coral_lowering_stablehlo::calls::{pinned, Generation};
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
#[path = "../support/pinned_set.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod pinned_set;
use pinned_set::PinnedTarget;

fn target() -> PinnedTarget {
    PinnedTarget {
        application: tpu_gemma3(),
        config: TWENTY_SEVEN_B,
        pin: KERNEL_MANIFESTS,
        calls: || pinned(Generation::V6e),
    }
}

/// How many of the programs are shown, and what is missing of each other one.
#[test]
#[ignore = "a tool over a folder that tpubuild built: run it by name with CORAL_PINNED_PROGRAMS set"]
fn the_pinned_texts_are_right() {
    pinned_set::the_pinned_texts_are_right(&target());
}

/// No unit that draws gives back an f32.
#[test]
fn no_drawing_unit_gives_back_an_f32() {
    pinned_set::no_drawing_unit_gives_back_an_f32(&target(), &[]);
}

/// Planted: a contract that does not say that nobody draws, of each unit in which nobody does.
#[test]
#[ignore = "a tool over a folder that tpubuild built: run it by name with CORAL_PINNED_PROGRAMS set"]
fn a_greedy_unit_without_its_fact_is_refused() {
    pinned_set::a_greedy_unit_without_its_fact_is_refused(&target());
}

/// Planted: a unit that draws, without one of the bounds that the check asks for.
#[test]
#[ignore = "a tool over a folder that tpubuild built: run it by name with CORAL_PINNED_PROGRAMS set"]
fn a_drawing_unit_without_a_bound_is_refused() {
    pinned_set::a_drawing_unit_without_a_bound_is_refused(&target());
}

/// Planted: a window whose first page is that of the next request.
#[test]
#[ignore = "a tool over a folder that tpubuild built: run it by name with CORAL_PINNED_PROGRAMS set"]
fn a_window_by_another_requests_page_is_refused() {
    pinned_set::a_window_by_another_requests_page_is_refused(&target());
}

/// Planted: one constant changed in one text.
#[test]
#[ignore = "a tool over a folder that tpubuild built: run it by name with CORAL_PINNED_PROGRAMS set"]
fn a_changed_constant_is_refused() {
    pinned_set::a_changed_constant_is_refused(&target());
}

/// Planted: a start's data that is other than a program was made for.
#[test]
#[ignore = "a tool over a folder that tpubuild built: run it by name with CORAL_PINNED_PROGRAMS set"]
fn a_start_that_differs_is_refused() {
    pinned_set::a_start_that_differs_is_refused(&target());
}

/// All premises of the theorem over the plan's texts hold together.
#[test]
#[ignore = "a tool over a folder that tpubuild built: run it by name with CORAL_PINNED_PROGRAMS set"]
fn the_premises_hold_together_for_the_served_plan() {
    pinned_set::the_premises_hold_together_for_the_served_plan(&target());
}
