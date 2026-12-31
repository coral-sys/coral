//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod experts;
pub mod experts_folded_sorted;
pub mod experts_halved_live;
pub mod experts_halved_wide;
pub mod experts_routed;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("router", experts::router::LAUNCHES),
    ("router_bf16", experts::router_bf16::LAUNCHES),
    ("few_rows_experts_034", experts::few_rows_experts_034::LAUNCHES),
    ("folded_experts", experts::folded_experts::LAUNCHES),
    ("folded_sorted_experts", experts_folded_sorted::folded_sorted_experts::LAUNCHES),
    ("halved_experts_live", experts_halved_live::halved_experts_live::LAUNCHES),
    ("halved_sorted_experts_live", experts_halved_live::halved_sorted_experts_live::LAUNCHES),
    ("halved_wide_experts_live", experts_halved_wide::halved_wide_experts_live::LAUNCHES),
    ("routed_experts_live", experts_routed::routed_experts_live::LAUNCHES),
];
