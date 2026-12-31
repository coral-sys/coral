//! Gemma 3 at tiny sizes: its graph against the authors' forward, its plans through the plan
//! verifier, and its tokens from the engine's own session on the CPU backend. And how large an
//! attention score, and every other number, of the real 27B can get.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

mod apart;
mod attention_scores;
mod batch_session;
#[path = "../support/cpu_open.rs"]
mod cpu_kernels;
#[allow(dead_code, reason = "other targets read more of the watched kernels")]
#[path = "../support/cpu_watch.rs"]
mod cpu_open;
#[path = "../support/cpu_server.rs"]
mod cpu_server;
#[path = "../support/cpu_session.rs"]
mod cpu_session;
#[path = "../support/cpu_swapped.rs"]
mod cpu_swapped;
mod more_requests_than_slots;
mod graph;
#[path = "../support/pinned.rs"]
mod pinned;
mod plan;
mod published_window;
#[path = "../support/seen.rs"]
mod seen;
#[path = "../support/server.rs"]
mod server;
mod session;
mod slid_session;
mod target;
mod two_stores;
#[path = "../support/weight_sizes.rs"]
mod weight_sizes;
mod weights;
#[path = "../support/wide_rule.rs"]
mod wide_rule;
mod window_family;
mod window_releases;
mod worst_case_sizes;
