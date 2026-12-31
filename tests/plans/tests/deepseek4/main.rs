//! DeepSeek-V4 at small sizes on the CPU: its graph against what the published code gives, operator
//! by operator and word by word, and its plans in the engine's session with prompts that go in by
//! pieces.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

#[path = "../support/cpu_open.rs"]
mod cpu_kernels;
#[allow(dead_code, reason = "other targets read more of the watched kernels")]
#[path = "../support/cpu_watch.rs"]
mod cpu_open;
#[path = "../support/cpu_session.rs"]
mod cpu_session;
#[path = "../support/cpu_swapped.rs"]
mod cpu_swapped;
mod card;
mod closed_block_reads;
mod admission;
mod drafter;
mod ends;
mod index;
mod math;
mod middles;
mod mixing_rows;
mod published;
mod reference;
mod session;
mod walk;
mod window_session;
mod windows;
