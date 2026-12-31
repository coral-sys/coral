//! coral-kernel-mi210: the MI210 (gfx90a) kernel plugin. It exports the kernel catalog value: for
//! each served kernel, its contract (`coral_plan_schema::data::ContractWire`) with the digest of
//! each launch. Every contract is written with `#[kernel_contract]` in [`contracts`]; the lists
//! under `catalog/` say where a row is served. The selection tests (`tests/catalog.rs`,
//! `tests/catalog_vocab.rs`) check which kernels the operations of Llama 3.1 8B get, on one GPU and
//! on two.
//!
//! Plain Rust, no Verus. What [`declared`] gives is what the target's root says that its kernels
//! are, so the texts behind it are trusted: [`contracts`], [`binaries`], [`picks`], [`pools`] and
//! [`launch_digests`]. The catalog is not: a startup asks [`declared::declared`] by itself and
//! compares. The catalog names no model; a plan builder asks it by what a unit needs.

pub mod binaries;
pub mod catalog;
pub mod contracts;
pub mod collective_digests;
pub mod declared;
pub mod launch_digests;
pub mod picks;
mod places;
pub mod pools;
pub mod typed;
