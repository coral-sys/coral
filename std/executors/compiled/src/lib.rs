//! **An experiment of expressiveness: no hardware, no simulation, outside Coral's release claim.**
//! It shows that an accelerator that runs one precompiled program for a whole step, as a TPU or
//! Trainium does, fits Coral's public `Executor` and `BatchExecutor`, and so `Runtime` with a
//! controller.
//!
//! [`device`] is what a vendor's binding would have to do, with programs and states that nobody
//! looks into. [`executor`] is the executor over it. Nothing here implements a device:
//! `tests/compose.rs` puts the parts together, and the compiler checks that they fit.
#![forbid(unsafe_code)]
#![allow(
    clippy::len_zero,
    non_shorthand_field_patterns,
    reason = "Verus has no specification for some library calls, reads a plain match, and its macro writes a field pattern `x` out as `x: x`"
)]

pub mod device;
pub mod executor;
