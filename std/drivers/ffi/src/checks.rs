//! **What a GPU driver decides before it calls the vendor**, as checked arithmetic over plain
//! numbers and bytes. It names no vendor, holds no handle and makes no call: a driver gives the
//! numbers, asks here, and makes the call when the answer allows it.
//!
//! - [`args`]: the arguments of a launch, from what is pushed to the words and structs that the
//!   driver's table points at.
//! - [`book`]: what a runtime may do next: events, graphs, captures, launches, the turns of a load.
//! - [`code_object`]: where the notes for a kernel stand in an AMD code object.
//! - [`coll`]: which bytes a rank touches in a collective, and whether the libraries define the
//!   call.
//! - [`elf`]: the names that a shared object says of itself, and an order in which such files can
//!   be loaded.
//! - [`mod@env`]: which variables of the environment a vendor's library may open under, now and
//!   when the process began.
//! - [`loaded`]: whether what a process has loaded is what was pinned, and what would make the
//!   loader load something else.
//! - [`lt`]: a matrix product as a library call: the bytes that it spans, the row counts that it
//!   was admitted for.
//! - [`meta`]: the sizes of a kernel's parameters, out of an AMD code object.
//! - [`read`]: what a runtime decides about a copy's ranges, a list of copies, a GPU's name and a
//!   graph's list of nodes.
//! - [`rows`]: which copies of a list are the slices of one copy in three dimensions.
//! - [`span`]: the memory that a runtime holds, and whether a range lies in it.
//! - [`text`]: a text as bytes.
//!
//! Verus proves of each function what its `ensures` says. The callers are plain Rust, where nobody
//! checks a `requires`: so no public function has one, and what must hold of a value between two
//! calls is that value's type invariant. Not established: that a caller asks, or that it tells of
//! each allocation. That is part of the trust assumption of this crate.
//!
//! ```
//! use coral_driver_ffi::checks::span::{LiveKind, LiveSet};
//!
//! let mut live = LiveSet::new();
//! live.hold(4096, 100, LiveKind::Buffer);
//! assert_eq!(live.covers(false, 4096, 100), Some(false));
//! assert_eq!(live.covers(false, 4096, 101), None);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod args;
pub mod book;
pub mod code_object;
pub mod coll;
pub mod elf;
pub mod env;
pub mod loaded;
pub mod lt;
pub mod meta;
pub mod read;
pub mod rows;
pub mod span;
pub mod text;
