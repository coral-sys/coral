//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod rows;

/// Every contract of this device, by group.
#[rustfmt::skip]
pub const ALL: &[&[ContractBuilds]] = &[rows::ALL];
