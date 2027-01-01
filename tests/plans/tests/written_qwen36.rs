//! **The engine's record writer writes the records of Qwen3.6 35B's plans in 16 bits, and verified
//! startup takes the plans**: each application of `engines` that serves the model, on each number
//! of GPUs that it has an entry for, with the kernels, pages and states that a start gives it
//! (`support/asks.rs`). No GPU runs. That every target is in one of these programs is asked by
//! `written_targets.rs`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
#[path = "support/asks.rs"]
#[macro_use]
mod asks;
#[path = "support/copy_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod copy_plans;
#[path = "support/opens.rs"]
mod opens;
#[path = "support/own_queue.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod own_queue;
#[path = "support/reserved_pages.rs"]
mod reserved_pages;
#[path = "support/verified_parts.rs"]
mod verified_parts;
#[path = "support/written.rs"]
mod written;

use coral_test_plans::libraries::{LmCodecs, LmLibrary, LmRule};
use coral_qwen36_h100::H100_QWEN36;
use coral_test_plans::qwen36_h100::PUBLISHED;

/// The target of Qwen3.6 35B in 16 bits, on an H100.
const TARGETS: &[asks::Asked] = &[asked_of!(
    LmLibrary,
    LmCodecs,
    LmRule,
    &H100_QWEN36,
    PUBLISHED
)];

asked! {
    TARGETS;
    h100_qwen36_on_1: "h100-qwen36", 1, asks::STATES;
}
