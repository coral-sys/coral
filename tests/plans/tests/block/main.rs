//! The tiny block-diffusion model on the CPU: its plans through the plan verifier and on the
//! simulated device, its blocks against a separate program.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

#[path = "../support/cpu_open.rs"]
mod cpu_open;
mod kept_buffer_parts;
#[path = "../support/names.rs"]
mod names;
mod opening;
mod plan;
mod record;
#[path = "../support/records.rs"]
mod records;
#[path = "../tiny/rule.rs"]
mod rule;
mod run;
mod session;
mod sourcing;
#[path = "../tiny/support.rs"]
mod support;
