//! The mesh opens whole, with plans of eight ranks whose units are merged: the tests of
//! `both/opening.rs`, in a process of their own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::small::MergedInRanks as Model;

#[path = "both/opening.rs"]
mod both;
