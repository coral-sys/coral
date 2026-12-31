//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod add_norm;
pub mod collective;
pub mod cut_silu_and_mul;
pub mod draft_head;
pub mod draft_input;
pub mod embed;
pub mod feed_token;
pub mod gate;
pub mod gated_act;
pub mod head_rows;
pub mod hyper;
pub mod lists_alike;
pub mod norm;
pub mod norm_plus_one;
pub mod norm_rotary;
pub mod norm_rounded;
pub mod quantize;
pub mod quantize_mx;
pub mod rope_rows;
pub mod rotary;
pub mod router_root_softplus;
pub mod sample;
pub mod shared_add;
pub mod short_rows;
pub mod silu_and_mul;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("add_norm_split", add_norm::add_norm_split::LAUNCHES),
    ("sum_join", collective::sum_join::LAUNCHES),
    ("head_join", collective::head_join::LAUNCHES),
    ("expert_ids_join", collective::expert_ids_join::LAUNCHES),
    ("draft_token_join", collective::draft_token_join::LAUNCHES),
    ("choice_of_parts_join", collective::choice_of_parts_join::LAUNCHES),
    ("sum_to_owner_join", collective::sum_to_owner_join::LAUNCHES),
    ("gather_rows_join", collective::gather_rows_join::LAUNCHES),
    ("cut_silu_and_mul", cut_silu_and_mul::cut_silu_and_mul::LAUNCHES),
    ("draft_head_start", draft_head::draft_head_start::LAUNCHES),
    ("add_rows", draft_head::add_rows::LAUNCHES),
    ("turn_rows", draft_head::turn_rows::LAUNCHES),
    ("first_largest_at_once", draft_head::first_largest_at_once::LAUNCHES),
    ("mtp_in_fc", draft_input::mtp_in_fc::LAUNCHES),
    ("embed", embed::embed::LAUNCHES),
    ("embed_alike", embed::embed_alike::LAUNCHES),
    ("feed", feed_token::feed::LAUNCHES),
    ("attention_gate", gate::attention_gate::LAUNCHES),
    ("shared_expert_add", gate::shared_expert_add::LAUNCHES),
    ("recurrent_norm", gate::recurrent_norm::LAUNCHES),
    ("gated_norm", gate::gated_norm::LAUNCHES),
    ("gated_act", gated_act::gated_act::LAUNCHES),
    ("head_rows", head_rows::head_rows::LAUNCHES),
    ("hyper_out", hyper::hyper_out::LAUNCHES),
    ("hyper_out_in", hyper::hyper_out_in::LAUNCHES),
    ("hyper_copies", hyper::hyper_copies::LAUNCHES),
    ("hyper_in", hyper::hyper_in::LAUNCHES),
    ("hyper_in_by_parts", hyper::hyper_in_by_parts::LAUNCHES),
    ("hyper_out_in_by_parts", hyper::hyper_out_in_by_parts::LAUNCHES),
    ("hyper_last", hyper::hyper_last::LAUNCHES),
    ("lists_alike", lists_alike::lists_alike::LAUNCHES),
    ("one_list_alike", lists_alike::one_list_alike::LAUNCHES),
    ("norm", norm::norm::LAUNCHES),
    ("norm_by_width", norm::norm_by_width::LAUNCHES),
    ("norm_plus_one", norm_plus_one::norm_plus_one::LAUNCHES),
    ("add_norm_plus_one", norm_plus_one::add_norm_plus_one::LAUNCHES),
    ("norm_rotary", norm_rotary::norm_rotary::LAUNCHES),
    ("add_norm_rounded", norm_rounded::add_norm_rounded::LAUNCHES),
    ("add_norm_rounded_by_row", norm_rounded::add_norm_rounded_by_row::LAUNCHES),
    ("quantize_by_group", quantize::quantize_by_group::LAUNCHES),
    ("quantize_mx_by_group", quantize_mx::quantize_mx_by_group::LAUNCHES),
    ("rope", rope_rows::rope::LAUNCHES),
    ("rotary_qk", rotary::rotary_qk::LAUNCHES),
    ("router_root_softplus", router_root_softplus::router_root_softplus::LAUNCHES),
    ("router_choice", router_root_softplus::router_choice::LAUNCHES),
    ("router_on_each", router_root_softplus::router_on_each::LAUNCHES),
    ("router_weights", router_root_softplus::router_weights::LAUNCHES),
    ("router_by_token", router_root_softplus::router_by_token::LAUNCHES),
    ("sampler", sample::sampler::LAUNCHES),
    ("first_largest", sample::first_largest::LAUNCHES),
    ("sum_of_one", shared_add::sum_of_one::LAUNCHES),
    ("short_norms", short_rows::short_norms::LAUNCHES),
    ("unturn_and_round", short_rows::unturn_and_round::LAUNCHES),
    ("silu_and_mul", silu_and_mul::silu_and_mul::LAUNCHES),
];
