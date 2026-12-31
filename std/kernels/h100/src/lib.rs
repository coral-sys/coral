//! coral-kernel-h100: the H100 (sm_90) kernel plugin. It exports the catalog value: for each kernel
//! its contract (`coral_plan_schema::data::ContractWire`), written with `#[kernel_contract]` in
//! [`contracts`], with the digest of its launch. `coral serve h100` makes its plans from this
//! catalog, and `qualify` asks each contract of those plans on a card.
//!
//! The builds are a crate below (`coral-kernel-h100-builds`), and the contracts several above it
//! that build side by side; this one shows both under its own paths.
//!
//! Plain Rust, no Verus. What [`declared`] gives is what the target's root says that its kernels
//! are, so the texts behind it are trusted: [`contracts`], [`binaries`], [`picks`], [`pools`] and
//! [`launch_digests`]. The catalog, the choice of a build and the places are not: a startup asks
//! [`declared::declared`] by itself and compares.
#![forbid(unsafe_code)]

pub use coral_kernel_h100_builds::{binaries, picks, pools};

pub mod catalog;
pub mod collective_digests;
pub mod contracts;
pub mod declared;
pub mod launch_digests;
pub mod places;
pub mod typed;
