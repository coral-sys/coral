//! DeepSeek-V2-Lite at small sizes on the CPU: its plans through the plan verifier and in the
//! engine's session, its tokens and logits against the published code's. And how large a number of
//! the real DeepSeek-V2-Lite can get, for any prompt.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

mod accepted;
mod asked_word;
mod attention_scores;
#[path = "../support/cpu_open.rs"]
mod cpu_kernels;
#[path = "../support/cpu_watch.rs"]
mod cpu_open;
#[path = "../support/cpu_session.rs"]
mod cpu_session;
#[path = "../support/cpu_swapped.rs"]
mod cpu_swapped;
mod kept_pages;
#[path = "../support/pinned.rs"]
mod pinned;
mod published;
mod reference;
mod session;
mod shared_halves;
#[path = "../support/two_norm.rs"]
mod two_norm;
#[path = "../support/weight_sizes.rs"]
mod weight_sizes;
mod weights;
mod worst_case_sizes;
