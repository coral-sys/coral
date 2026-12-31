//! Qwen3.6 at tiny sizes: its plans, what the plan verifier and the names check of verified startup
//! say of them, and its words from the engine's own session on the CPU backend. And how large a
//! number of the real Qwen3.6-35B-A3B can get, for any prompt.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

#[path = "../support/cpu_open.rs"]
mod cpu_kernels;
#[path = "state_watch.rs"]
mod cpu_open;
#[path = "../support/cpu_server.rs"]
mod cpu_server;
#[path = "../support/cpu_session.rs"]
mod cpu_session;
#[path = "../support/cpu_swapped.rs"]
mod cpu_swapped;
mod few_places;
mod left;
mod many;
mod names;
mod on_the_way;
#[path = "../support/pinned.rs"]
mod pinned;
mod plan;
mod saved;
#[path = "../support/seen.rs"]
mod seen;
#[path = "../support/server.rs"]
mod server;
mod session;
mod states;
#[path = "../support/weight_sizes.rs"]
mod weight_sizes;
mod weights;
#[path = "../support/wide_rule.rs"]
mod wide_rule;
mod whole_experts;
mod worst_case_sizes;
