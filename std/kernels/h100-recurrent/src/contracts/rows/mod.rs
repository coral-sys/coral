//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod recurrent_beside;
pub mod recurrent_drafts;
pub mod recurrent_in_place;
pub mod recurrent_runs;
pub mod recurrent_step;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("conv_words_and_runs", recurrent_beside::conv_words_and_runs::LAUNCHES),
    ("gated_delta_drafts_and_runs", recurrent_beside::gated_delta_drafts_and_runs::LAUNCHES),
    ("conv_drafts_step", recurrent_drafts::conv_drafts_step::LAUNCHES),
    ("gated_delta_drafts_step", recurrent_drafts::gated_delta_drafts_step::LAUNCHES),
    ("conv_step_in_place", recurrent_in_place::conv_step_in_place::LAUNCHES),
    ("gated_delta_step_in_place", recurrent_in_place::gated_delta_step_in_place::LAUNCHES),
    ("conv_runs_step", recurrent_runs::conv_runs_step::LAUNCHES),
    ("gated_delta_prompt", recurrent_runs::gated_delta_prompt::LAUNCHES),
    ("conv_step", recurrent_step::conv_step::LAUNCHES),
    ("gated_delta_step", recurrent_step::gated_delta_step::LAUNCHES),
];
