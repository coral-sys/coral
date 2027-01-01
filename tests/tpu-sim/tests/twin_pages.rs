//! **Pages that change hands between hundreds of requests, long ones among them**, with tables of
//! 256 requests and lists of 256 pages: the test of `both/pages.rs`, in a process of its own. A
//! page has old numbers when its next request gets it, and there are too few for all.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;

#[path = "both/pages.rs"]
mod both;

/// 120 prompts of 24 to 150 words, each with the 4 words behind it.
fn prompts() -> Vec<Sure> {
    Sure::found::<Model>(1_500_000, &[24, 28, 33, 38, 41, 150], 120, 4)
}
