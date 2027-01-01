//! The first word of the mesh, with plans of eight ranks whose units are merged: the tests of
//! `both/first_word.rs`, in a process of their own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::small::MergedInRanks as Model;

#[path = "both/first_word.rs"]
mod both;
