//! **The StableHLO lowering with one answer changed**: its list of believed kernels says yes to the
//! two that DeepSeek-V4's experts are computed by, which no chip has run. The build script writes
//! the copy. A test asks it what the check has against V4's programs beside those kernels; see
//! `README.md`.
//!
//! **A yes of this crate is no yes of the check**, and nothing but that test may ask for it: a copy
//! is not proved.
#![forbid(unsafe_code)]
#![allow(
    warnings,
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    clippy::restriction,
    reason = "a copy of a crate that is checked where it stands, with one line changed"
)]
include!(concat!(env!("OUT_DIR"), "/emitter/src/lib.rs"));
