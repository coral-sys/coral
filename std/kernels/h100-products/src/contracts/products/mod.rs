//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod fp8_groups;
pub mod fp8_head;
pub mod fp8_many_rows;
pub mod fp8_matmul;
pub mod matmul;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("fp8_groups", fp8_groups::fp8_groups::LAUNCHES),
    ("fp8_head", fp8_head::fp8_head::LAUNCHES),
    ("fp8_many1", fp8_many_rows::fp8_many1::LAUNCHES),
    ("fp8_many2", fp8_many_rows::fp8_many2::LAUNCHES),
    ("fp8_many3", fp8_many_rows::fp8_many3::LAUNCHES),
    ("fp8_matmul1", fp8_matmul::fp8_matmul1::LAUNCHES),
    ("fp8_matmul2", fp8_matmul::fp8_matmul2::LAUNCHES),
    ("fp8_matmul3", fp8_matmul::fp8_matmul3::LAUNCHES),
    ("matmul1", matmul::matmul1::LAUNCHES),
    ("matmul1_f32", matmul::matmul1_f32::LAUNCHES),
    ("matmul5_f32", matmul::matmul5_f32::LAUNCHES),
    ("matmul2_f32", matmul::matmul2_f32::LAUNCHES),
    ("matmul2", matmul::matmul2::LAUNCHES),
    ("matmul3", matmul::matmul3::LAUNCHES),
];
