//! coral-plan-analysis: a part of the plan verifier. What the checks share: views and tiles inside
//! buffers, event order, access lists, and the integer pass. `coral-plan-verifier` holds the entry
//! points and gives the rules their order; its README has the map of the parts.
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

pub mod accessed_listed;
pub mod args;
pub mod blocks;
pub mod box_ranges;
pub mod boxed_cells;
pub mod byte_memory;
pub mod bytes_apart;
pub mod carries;
pub mod cells_apart;
pub mod contract_check;
pub mod copies;
pub mod coverage;
pub mod defined;
pub mod evaluates;
pub mod event_tiles;
pub mod events;
pub mod fact_places;
pub mod find_factors;
pub mod follows;
pub mod frame_sizes;
pub mod guard_words;
pub mod hb;
pub mod inside;
pub mod int_args;
pub mod int_lists;
pub mod int_params;
pub mod int_pass;
pub mod listed;
pub mod lists;
pub mod meet;
pub mod meet_tiles;
pub mod meets_earlier;
pub mod moved_tokens;
pub mod order;
pub mod overlap;
pub mod page_bound;
pub mod paged;
pub mod premises;
pub mod ranges;
pub mod reach_sound;
pub mod read_places;
pub mod renum;
pub mod rest_apart;
pub mod room;
pub mod shared_answers;
pub mod span;
pub mod start_facts;
pub mod storage;
pub mod table_words;
pub mod tiles;
pub mod touch;
pub mod view_own;
pub mod word_range;
pub mod write_spares;
pub mod written_first;
