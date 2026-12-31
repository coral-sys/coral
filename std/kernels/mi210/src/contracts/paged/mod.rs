//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod attention;
pub mod attention_group;
pub mod attention_last;
pub mod attention_slid;
pub mod kv_write;
pub mod kv_write_slid;
pub mod prefix;
pub mod rotary;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("uattn", attention::uattn::LAUNCHES),
    ("split_kv", attention::split_kv::LAUNCHES),
    ("split_kv_rows", attention::split_kv_rows::LAUNCHES),
    ("mixed_kv", attention::mixed_kv::LAUNCHES),
    ("mixed_ck", attention::mixed_ck::LAUNCHES),
    ("uattn_group", attention_group::uattn_group::LAUNCHES),
    ("uattn_group_slid", attention_group::uattn_group_slid::LAUNCHES),
    ("split_kv_last", attention_last::split_kv_last::LAUNCHES),
    ("uattn_slid", attention_slid::uattn_slid::LAUNCHES),
    ("split_kv_slid", attention_slid::split_kv_slid::LAUNCHES),
    ("split_kv_rows_slid", attention_slid::split_kv_rows_slid::LAUNCHES),
    ("kv_write", kv_write::kv_write::LAUNCHES),
    ("kv_write_slid", kv_write_slid::kv_write_slid::LAUNCHES),
    ("pfx_fwd", prefix::pfx_fwd::LAUNCHES),
    ("rotary_qk", rotary::rotary_qk::LAUNCHES),
];
