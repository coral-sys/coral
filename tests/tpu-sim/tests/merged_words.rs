//! Words over HTTP, with plans of eight ranks whose units are merged: the tests of `both/words.rs`,
//! in a process of their own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::small::MergedInRanks as Model;

#[path = "both/words.rs"]
mod both;
