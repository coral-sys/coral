//! The catalog: which program a plan builder gets for what it needs. It is a list and nothing of it
//! is trusted: the plan verifier takes a plan by its contracts, and a startup asks
//! [`crate::declared::declared`] by itself.
//!
//! An entry follows from a row of a contract ([`offer`]). A row is offered for the step sizes at
//! which its programs exist.
use crate::declared::table_digest_of;
use offer::{RowNumbers, RowSizes, OfferedRow};
pub use offer::TARGET;
use crate::offered;
use crate::pools::MOST_PAGES;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};

pub mod offer;

mod dealt;
mod ranks;
mod ranks_5376;
mod ranks_latent;
mod ranks_picture;
pub(crate) mod v4;
mod v6e;
pub use dealt::{catalog_dealt, faults_dealt};
pub use ranks::{catalog_ranks, catalog_ranks_latent, faults_ranks, faults_ranks_latent};
pub use v4::{catalog_ranks_v4, faults_ranks_v4};
pub use ranks_5376::{
    catalog_ranks_5376, catalog_ranks_5376_fed, faults_ranks_5376, faults_ranks_5376_fed,
};
pub use ranks_5376::pictures::{
    catalog_ranks_5376_pictures, catalog_ranks_5376_words, faults_ranks_5376_pictures,
    faults_ranks_5376_words,
};
pub use v6e::{
    catalog_ranks_v6e, catalog_without, faults_ranks_v6e, head_choice_v6e, HeadChoice, TARGET_V6E,
};
pub use ranks_picture::{catalog_ranks_picture_cut, faults_ranks_picture_cut};

#[cfg(test)]
#[path = "catalog_tests.rs"]
mod tests;
