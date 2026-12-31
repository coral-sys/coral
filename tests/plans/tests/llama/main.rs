//! The plans of the real Llama 3.1 8B on one and on two MI210s: each module checks one rule or one
//! table over them.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_test_plans::llama::plans;

mod add_norm;
mod attention_scores;
mod cache_writes;
mod class_lists;
mod collectives;
mod contract_forms;
mod contract_rows;
mod drafter_halves;
mod drafter_kernels;
mod gather_names;
mod host_memory;
mod host_read_name;
mod host_reads;
mod host_units;
mod kept_cells;
mod kept_stated;
mod kept_whole;
mod llama_int_facts;
mod llama_name_links;
mod llama_paged;
mod llama_places;
mod llama_units;
mod llama_values;
mod load_whole;
mod marked_pointers;
mod mi210_target;
mod model_digest;
#[path = "../support/names.rs"]
mod names;
mod one_prompt;
mod other_half;
mod page_limit;
mod paged_hints;
#[path = "../support/pinned.rs"]
mod pinned;
#[path = "../support/two_norm.rs"]
mod two_norm;
mod plan_sources;
mod plan_wire;
mod pool_regions;
mod pointers_named;
mod read_views;
mod record_works;
mod recorded_sizes;
mod shared_storage;
mod slot_count;
mod stored_formats;
mod table_runs;
mod unbounded_words;
mod unnamed_words;
mod window_stages;
mod token_on_rank_1;
mod wrong_ranks;
mod worst_case_sizes;
mod zero_words;
#[path = "../support/zero_words.rs"]
mod floors;
