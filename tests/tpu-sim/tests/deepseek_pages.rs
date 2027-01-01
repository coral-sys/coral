//! **Pages that change hands between hundreds of requests, long ones among them**, in the small
//! DeepSeek with tables of 256 requests and lists of 64 pages, dealt to eight chips: the test of
//! `both/pages.rs`, in a process of its own. A page has old numbers when its next request gets it,
//! and there are too few for all.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::deepseek::WholeDeepSeek as Model;
use coral_tpu_sim::sure::Sure;

#[path = "both/pages.rs"]
mod both;

/// 120 prompts of 60 to 200 words, each with the 4 words behind it.
fn prompts() -> Vec<Sure> {
    Sure::found::<Model>(1_500_000, &[60, 80, 100, 120, 150, 200], 120, 4)
}
