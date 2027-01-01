//! The mesh opens whole, with the small DeepSeek's plans of eight ranks and one program a step: the
//! tests of `both/opening.rs`, in a process of their own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::deepseek::WholeDeepSeek as Model;

#[path = "both/opening.rs"]
mod both;
