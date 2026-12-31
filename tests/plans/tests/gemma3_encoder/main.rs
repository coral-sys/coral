//! Gemma 3's picture part: its graph against the authors' forward at tiny sizes, at the published
//! sizes against numbers of the authors' code, and its plan on two devices against the published
//! code's rows.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

mod graph;
mod published_sizes;
#[path = "../tiny/support.rs"]
mod support;
mod two_cards;
