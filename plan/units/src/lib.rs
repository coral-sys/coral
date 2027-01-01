//! coral-plan-units: a part of the plan verifier. Units: each unit's binding, body and keys,
//! against the derived graph. `coral-plan-verifier` holds the entry points and gives the rules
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

pub mod before_record;
pub mod bind_graph;
pub mod bindings;
pub mod card_facts;
pub mod carry_forms;
pub mod coordinates_serve;
pub mod counted_rows;
pub mod counts;
pub mod find_points;
pub mod found_coordinates;
pub mod gaps;
pub mod group_inputs;
pub mod group_read;
pub mod kept_points;
pub mod key_forms;
pub mod key_plans;
pub mod key_ranges;
mod key_reads;
mod key_uses;
pub mod mirror;
pub mod model_match;
pub mod more_facts;
mod more_facts_binding;
pub mod one_output;
pub mod operands_within;
pub mod own_pages;
pub mod own_terms;
pub mod owned_cells;
pub mod request_tokens;
pub mod packed_out;
pub mod packed_position;
pub mod page_out;
pub mod paged_value_layout;
pub mod paged_read;
pub mod point_terms;
pub mod points_rule;
pub mod port_points;
mod port_readers;
pub mod pin_loads;
pub mod read_at_token;
pub mod read_check;
pub mod read_points;
pub mod wanted_points;
pub mod window_read_check;
pub mod window_read;
pub mod static_bindings;
pub mod unit;
pub mod unit_out;
pub mod unit_packed_out;
pub mod unit_pairs;
pub mod unit_pick;
pub mod unit_port;
pub mod unit_sound;
pub mod unit_starts;
pub mod value_cells;
pub mod window_stages;
pub mod words;
