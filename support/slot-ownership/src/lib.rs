//! **Leases that carry the value**: who may have a region of a session's memory read or written by
//! a launch, what it holds, and what each launch read and left.
//!
//! - [`value::SlotRegion`]: an opaque handle (one unit of a store, or one host place, today);
//!   [`value::RegionValue`]: the logical value of a store, which a holder may forget a part of and
//!   never invent.
//! - [`ownership::SlotOwnership`]: one ghost authority for every region of a session, with one step
//!   clock and one log. Its leases (`SlotLease`, named by a `LeaseKey`, held in a `SlotLeases`) are
//!   `Free`, `Writing` or `ReadShare`, and carry the value.
//! - [`transfer::AsyncTransferPin`]: work on another queue holds leases, not a clock of its own;
//!   the authority keeps the state of each transfer ([`ownership::TransferState`]) in one map.
//!
//! # What is established, and what is not
//!
//! Verus proves the theorem `SlotOwnership::lemma_read_from_last_writer`: every record of the log
//! read, in each region, a value that the last record before it that wrote there left (or a part
//! of it), from an earlier launch; and `lemma_launch_apart`: no two records of one launch meet in a
//! region that one of them writes; and `lemma_log_ordered`: a record that writes a region stands
//! (`ownership::place`: its launch, or the launch that was newest when a transfer began) no earlier
//! than every record before it that used the region. All follow from how the authority lends
//! leases: a `Writing` lease is the only lease of its region, a launch takes the value from the
//! lease and gives the new one back at once, only the holder of the newest launch's ticket lends,
//! and a region is given out again only once the launches that may use it completed.
//! Everything here is ghost: a plain build erases it, and it costs nothing when a server runs.
//! Trusted: Verus and vstd. Not established here: that `mark_complete` and
//! `mark_transfer_complete` are called only for work the device finished; the session's edge ties
//! them to the device's completion evidence.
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

pub mod ownership;
pub mod transfer;
pub mod value;

pub use ownership::{
    LaunchRecord, LaunchTicket, LeaseKey, SlotLease, SlotLeases, SlotOwnership, TransferState,
};
pub use transfer::AsyncTransferPin;
pub use value::{SlotRegion, RegionValue};
