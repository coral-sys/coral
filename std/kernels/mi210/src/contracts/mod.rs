//! Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::ContractBuilds;

pub mod paged;
pub mod picture;
pub mod products;
pub mod rows;

/// Every contract of this device, by group.
#[rustfmt::skip]
pub const ALL: &[&[ContractBuilds]] = &[paged::ALL, picture::ALL, products::ALL, rows::ALL];
