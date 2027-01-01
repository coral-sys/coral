//! The tiny dense model on the CPU: its plans through the plan verifier and on the simulated
//! device, its tokens against a separate program.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

mod accepted;
mod cache_writes;
mod carried;
mod carried_drafter;
mod choosing_operators;
mod contracts;
mod cpu_kernels;
#[path = "../support/copy_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod copy_plans;
mod cpu_open;
#[path = "../support/cpu_server.rs"]
mod cpu_server;
#[path = "../support/cpu_session.rs"]
mod cpu_session;
mod cut;
mod bindings_on_threads;
mod block_drafter;
mod drafter;
mod drafter_serves;
mod drafts;
mod fed_chats;
mod feed_edge;
mod few_rows;
mod free_slots;
mod growth;
#[path = "../support/drafted_rows.rs"]
mod drafted_rows;
mod inbox_given;
mod kept_whole;
mod made_up;
mod many_chats;
mod moves;
#[path = "../support/names.rs"]
mod names;
mod no_page;
mod startup;
mod one_layer_met;
mod one_layer_session;
mod own_law;
mod own_unit_fact;
mod paged;
mod proposes;
mod proposes_kind;
#[path = "../support/records.rs"]
mod records;
mod reference;
mod rule;
#[path = "../support/seen.rs"]
mod seen;
mod served_operators;
#[path = "../support/server.rs"]
mod server;
mod session;
mod session_homes;
mod shared_storage;
mod small;
mod sourcing;
mod stacked_experts;
mod state;
mod support;
#[path = "../support/token_engine.rs"]
mod token_engine;
#[path = "../support/wide_rule.rs"]
mod wide_rule;
mod turns;
mod words;
mod written_pages;
#[path = "../support/written.rs"]
mod written;
