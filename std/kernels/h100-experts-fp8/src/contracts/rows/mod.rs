//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod experts_folded_many_fp8;
pub mod experts_folded_sorted_fp8;
pub mod experts_fp4_tiled;
pub mod experts_fp8;
pub mod experts_in_two_fp8;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("folded_many_experts_fp8", experts_folded_many_fp8::folded_many_experts_fp8::LAUNCHES),
    ("folded_sorted_experts_fp8", experts_folded_sorted_fp8::folded_sorted_experts_fp8::LAUNCHES),
    ("sorted_fp4_experts", experts_fp4_tiled::sorted_fp4_experts::LAUNCHES),
    ("folded_experts_fp8", experts_fp8::folded_experts_fp8::LAUNCHES),
    ("experts_in_two_fp8", experts_in_two_fp8::experts_in_two_fp8::LAUNCHES),
];
