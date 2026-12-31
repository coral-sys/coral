//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod attention;
pub mod first_row;
pub mod flash_rows;
pub mod flash_split;
pub mod kv_write;
pub mod latent_in;
pub mod latent_rows_long;
pub mod latent_split;
pub mod split_kv;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("fa3", attention::fa3::LAUNCHES),
    ("fa3_split_from", first_row::fa3_split_from::LAUNCHES),
    ("flash_rows", flash_rows::flash_rows::LAUNCHES),
    ("fa3_split", flash_split::fa3_split::LAUNCHES),
    ("kv_write", kv_write::kv_write::LAUNCHES),
    ("latent_in", latent_in::latent_in::LAUNCHES),
    ("latent_in_apart", latent_in::latent_in_apart::LAUNCHES),
    ("latent_rows_long", latent_rows_long::latent_rows_long::LAUNCHES),
    ("latent_split", latent_split::latent_split::LAUNCHES),
    ("split_kv", split_kv::split_kv::LAUNCHES),
];
