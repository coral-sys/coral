//! coral-plan-dataflow: a part of the plan verifier. Values: where each read comes from, and that
//! nothing writes it in between. `coral-plan-verifier` holds the entry points and gives the rules
//! their order; its README has the map of the parts.
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a Refusal is built once, on the error path, and carries the site and values a user reads; boxing it buys nothing"
)]
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for enum variants that carry data; plain cargo still checks every written item"
    )
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec-only imports erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "fields read only by spec functions, erased by plain cargo"
    )
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod count_reaches_host;
pub mod restore_params;
pub mod given_facts;
pub mod guarded_words;
pub mod cache_writers;
pub mod card_rows;
pub mod closed_block_reads;
pub mod entry_kinds;
pub mod entry_page;
pub mod exits_by_node;
pub mod host_copies;
pub mod fact_spans;
pub mod restored_unit;
pub mod restored_unit_check;
pub mod restored_unit_whole;
pub mod kept_cells;
pub mod kept_cells_alike;
pub mod kept_cells_check;
pub mod kept_cells_kind;
pub mod kept_cells_page;
pub mod kept_cells_places;
pub mod fed_outputs_promised;
pub mod filled_first;
pub mod first_fills;
pub mod first_positions;
pub mod copy_numbers;
pub mod page_copies;
pub mod kept_covers;
pub mod kept_links;
pub mod kept_named;
pub mod only_reads_pages;
pub mod kept_picks;
pub mod kept_reads;
pub mod kept_buffer_parts;
pub mod kept_stated;
pub mod kept_state;
pub mod kept_state_check;
pub mod recurrent_state_copies;
pub mod kept_state_room;
pub mod kept_state_writes;
pub mod kept_states;
pub mod kept_unit;
pub mod kept_unit_kind;
pub mod kept_values;
pub mod kept_values_cells;
pub mod kept_values_check;
pub mod kept_values_kind;
pub mod kept_values_writes;
pub mod kept_whole;
pub mod kv_terms;
pub mod lasting;
pub mod copied_facts;
pub mod lists_compared;
pub mod lists_same;
pub mod one_answer;
pub mod one_answer_core;
pub mod nodes_order;
pub mod own_name;
pub mod own_name_end;
pub mod own_name_slid;
pub mod own_name_tables;
pub mod own_words;
pub mod page_is_cached_positions;
pub mod param_parts;
pub mod place_link;
pub mod place_name;
pub mod pool_reads;
pub mod proposals;
pub mod reach_facts;
pub mod reach_int;
pub mod quiet_words;
pub mod reach_lin;
pub mod reach_reindex;
pub mod reach_values;
pub mod reach_values_entry;
pub mod reach_values_order;
pub mod reindex_alias_x;
pub mod reindex_gather;
pub mod reindex_gather_x;
pub mod reindex_words;
pub mod reindex_words_x;
pub mod request_plans;
pub mod kept_cache_writes;
pub mod served_library;
pub mod states_by_rows;
pub mod std_stores;
pub mod step_terms;
pub mod store_cells;
pub mod stores;
pub mod table_writer;
pub mod block_table;
pub mod plugin_words;
pub mod token_tables;
pub mod with_writers;
mod table_room;
pub mod values;
pub mod values_alone;
pub mod values_alone_proof;
pub mod values_facts;
pub mod values_given;
pub mod values_of_group;
pub mod values_index;
pub mod values_kv;
pub mod values_kv_x;
pub mod values_pieces;
pub mod values_place;
pub mod values_disjoint;
pub mod values_same;
pub mod values_in_window;
pub mod values_src;
pub mod same_step_kv_read;
pub mod same_step_kv_exit;
pub mod released_pages_terms;
pub mod same_step_kv_read_proof;
pub mod same_step_kv_read_check;
pub mod values_case_split;
pub mod values_word_coord;
pub mod words_live;
pub mod zero_means_same;
