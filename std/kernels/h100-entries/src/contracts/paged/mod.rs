//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod chosen_attention;
pub mod drafter;
pub mod entry_rows;
pub mod index_choice;
pub mod index_entry;
pub mod kept_rows;
pub mod prompt_attention;
pub mod window_attention;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("chosen_attention", chosen_attention::chosen_attention::LAUNCHES),
    ("drafter_means", drafter::drafter_means::LAUNCHES),
    ("kept_row_norm", drafter::kept_row_norm::LAUNCHES),
    ("kept_row_alone", drafter::kept_row_alone::LAUNCHES),
    ("query_and_block", drafter::query_and_block::LAUNCHES),
    ("block_attention", drafter::block_attention::LAUNCHES),
    ("drafter_chain", drafter::drafter_chain::LAUNCHES),
    ("keep_raw_rows", entry_rows::keep_raw_rows::LAUNCHES),
    ("entry_row", entry_rows::entry_row::LAUNCHES),
    ("split_entry_row", entry_rows::split_entry_row::LAUNCHES),
    ("index_choice", index_choice::index_choice::LAUNCHES),
    ("index_choice_many", index_choice::index_choice_many::LAUNCHES),
    ("index_entry_row", index_entry::index_entry_row::LAUNCHES),
    ("query_and_kept_row", kept_rows::query_and_kept_row::LAUNCHES),
    ("prompt_entries", prompt_attention::prompt_entries::LAUNCHES),
    ("prompt_chosen", prompt_attention::prompt_chosen::LAUNCHES),
    ("prompt_chosen_at_once", prompt_attention::prompt_chosen_at_once::LAUNCHES),
    ("window_attention", window_attention::window_attention::LAUNCHES),
    ("entries_attention", window_attention::entries_attention::LAUNCHES),
];
