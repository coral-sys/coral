//! Coral's planner for block-diffusion models. It is plain Rust and untrusted: it builds the plans
//! of a model, given by its graph, in memory, choosing each kernel from the catalog that it is
//! given ([`coral_plan_schema::kernel::KernelCatalogWire`]), and `verify_plan` checks the result.
//! The crate names no model, no vendor and no kernel.
#![forbid(unsafe_code)]

pub mod plan;
