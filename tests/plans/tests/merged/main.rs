//! **Plans whose neighbouring units are one** (`coral_planner_lm::merge`), for a device where each
//! launch is a call of a compiled program: the plan verifier takes them, a session that serves them
//! gives the words of the plans that they were made of, and two wrong merges are refused.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
mod cpu_open;
#[path = "../support/cpu_session.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod cpu_session;
mod members;
mod models;
mod published;
mod ranks;
mod session;
mod small_llama;
mod stand_in;
mod whole_step;
