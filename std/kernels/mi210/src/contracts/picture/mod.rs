//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod attention;
pub mod generated;
pub mod joins;
pub mod products;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("attend_picture_rows", attention::attend_picture_rows::LAUNCHES),
    ("patches_generated", generated::patches_generated::LAUNCHES),
    ("bias_generated", generated::bias_generated::LAUNCHES),
    ("bias_gelu_generated", generated::bias_gelu_generated::LAUNCHES),
    ("bias_add_layer_norm_generated", generated::bias_add_layer_norm_generated::LAUNCHES),
    ("bias_add_table_layer_norm_generated", generated::bias_add_table_layer_norm_generated::LAUNCHES),
    ("mean_generated", generated::mean_generated::LAUNCHES),
    ("norm_plus_one_generated", generated::norm_plus_one_generated::LAUNCHES),
    ("picture_rows_join", joins::picture_rows_join::LAUNCHES),
    ("patches_join", joins::patches_join::LAUNCHES),
    ("matmul_picture", products::matmul_picture::LAUNCHES),
    ("matmul_picture_of_part", products::matmul_picture_of_part::LAUNCHES),
    ("matmul_picture_turned", products::matmul_picture_turned::LAUNCHES),
];
