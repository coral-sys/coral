//! Coral's one SHA-256, module [`digest`]: its definition, which is trusted and has known-answer
//! tests, and its code, which Verus proves against it.
//!
//! # What is established, and what is not
//!
//! Verus proves that [`digest::sha256`] and [`digest::Sha256`] compute the function `spec_sha256`.
//! Trusted: that this function is the SHA-256 of FIPS 180-4, and that two inputs compared by their
//! digests never collide. The caller supplies the bytes and the digest it expects, and does the
//! comparison. Hashing cannot fail.
//!
//! # Example
//!
//! ```
//! use coral_tcb::digest::{sha256, Sha256};
//!
//! let whole = sha256(b"abc");
//! assert_eq!(whole[..4], [0xba, 0x78, 0x16, 0xbf]);
//! let pieces = Sha256::start().update(b"a").update(b"bc").finish();
//! assert_eq!(pieces, whole);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod digest;
