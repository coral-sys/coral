//! Coral's planner for language models. It is plain Rust and untrusted: it builds the plans of a
//! model ([`coral_plan_schema::token_step::TokenModel`]) in memory, choosing each kernel from the
//! catalog that it is given ([`coral_plan_schema::kernel::KernelCatalogWire`]), and `verify_plan`
//! checks the result. The crate names no model, no vendor and no kernel. Models, kernel libraries
//! and this crate do not know each other; an application puts them together.
#![forbid(unsafe_code)]

pub mod merge;
pub mod plan;
pub mod twins;
pub mod walk;
pub mod with_drafter;
