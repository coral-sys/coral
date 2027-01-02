//! The plans of the real Llama 3.1 8B on one and on two MI210s, as what serves them reads them: the
//! engine's records. The checks of the plan verifier's rules over the same plans are in
//! `tests/llama`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_test_plans::llama::plans;

mod block_uploads;
mod checked_group;
mod client_leaves;
mod edges;
mod facts_given;
mod host_read_block;
mod kept_block;
mod late_tokens;
mod leaf_lengths;
mod leaf_values;
mod llama_kv_disjoint;
#[path = "../support/names.rs"]
mod names;
mod names_kind;
mod names_served;
mod names_words;
mod open_premises;
mod outputs;
mod path_lists;
mod path_slots;
mod plan_events;
mod place_ties;
mod plan_takes;
mod plugin_words;
mod readbacks;
mod record_build;
mod record_layout;
#[path = "../support/records.rs"]
mod records;
mod refused_steps;
mod right_kernels;
mod sources_placed;
mod staged_alone;
mod uploads_alone;
#[path = "../support/written.rs"]
mod written;
mod written_startup;
