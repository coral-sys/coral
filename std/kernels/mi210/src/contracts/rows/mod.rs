//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod add_norm;
pub mod collective;
pub mod draft_head;
pub mod embed;
pub mod embed_auxiliary;
pub mod embed_scaled;
pub mod feed_token;
pub mod gated_act;
pub mod gated_gelu;
pub mod head_rows;
pub mod norm;
pub mod norm_generated;
pub mod norm_plus_one;
pub mod rope_rows;
pub mod rotary_normed;
pub mod sample;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("add_norm_split", add_norm::add_norm_split::LAUNCHES),
    ("sum_join", collective::sum_join::LAUNCHES),
    ("head_join", collective::head_join::LAUNCHES),
    ("word_join", collective::word_join::LAUNCHES),
    ("draft_word_join", collective::draft_word_join::LAUNCHES),
    ("draft_head_input", draft_head::draft_head_input::LAUNCHES),
    ("draft_head_start", draft_head::draft_head_start::LAUNCHES),
    ("draft_start_rows", draft_head::draft_start_rows::LAUNCHES),
    ("rotary_k", draft_head::rotary_k::LAUNCHES),
    ("draft_head_pick", draft_head::draft_head_pick::LAUNCHES),
    ("embed", embed::embed::LAUNCHES),
    ("embed_rows", embed::embed_rows::LAUNCHES),
    ("embed_auxiliary", embed_auxiliary::embed_auxiliary::LAUNCHES),
    ("embed_none_auxiliary", embed_auxiliary::embed_none_auxiliary::LAUNCHES),
    ("scale_rows", embed_scaled::scale_rows::LAUNCHES),
    ("feed", feed_token::feed::LAUNCHES),
    ("gated_act", gated_act::gated_act::LAUNCHES),
    ("gated_gelu", gated_gelu::gated_gelu::LAUNCHES),
    ("head_rows", head_rows::head_rows::LAUNCHES),
    ("norm", norm::norm::LAUNCHES),
    ("norm_of_add_norm_generated", norm_generated::norm_of_add_norm_generated::LAUNCHES),
    ("norm_add_norm_add_norm_generated", norm_generated::norm_add_norm_add_norm_generated::LAUNCHES),
    ("norm_plus_one", norm_plus_one::norm_plus_one::LAUNCHES),
    ("rope", rope_rows::rope::LAUNCHES),
    ("rotary_normed_qk", rotary_normed::rotary_normed_qk::LAUNCHES),
    ("sampler", sample::sampler::LAUNCHES),
];
