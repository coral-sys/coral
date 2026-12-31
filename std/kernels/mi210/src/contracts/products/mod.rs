//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod by_input;
pub mod matmul;
pub mod skinny;

/// Every contract here.
#[rustfmt::skip]
pub const ALL: &[ContractBuilds] = &[
    ("store1_by_input", by_input::store1_by_input::LAUNCHES),
    ("store2_by_input", by_input::store2_by_input::LAUNCHES),
    ("store3_by_input", by_input::store3_by_input::LAUNCHES),
    ("few_rows1_by_input", by_input::few_rows1_by_input::LAUNCHES),
    ("few_rows3_by_input", by_input::few_rows3_by_input::LAUNCHES),
    ("matmul1", matmul::matmul1::LAUNCHES),
    ("matmul2", matmul::matmul2::LAUNCHES),
    ("matmul3", matmul::matmul3::LAUNCHES),
    ("matmul1_by_input", matmul::matmul1_by_input::LAUNCHES),
    ("matmul2_by_input", matmul::matmul2_by_input::LAUNCHES),
    ("matmul3_by_input", matmul::matmul3_by_input::LAUNCHES),
    ("skinny1", skinny::skinny1::LAUNCHES),
    ("skinny2", skinny::skinny2::LAUNCHES),
    ("skinny3", skinny::skinny3::LAUNCHES),
];
