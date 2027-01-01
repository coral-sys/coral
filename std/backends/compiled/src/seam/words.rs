//! What the device says when it refuses or ends.
//!
//! **A refusal of ours has fixed words**, one text for each cause. A fault of the session's
//! interface can carry no other: its text has to live as long as the process.
//!
//! **The first refusal that has more to say says it**: of the driver's, the call, the chip, the
//! bytes that were asked for and what the driver says; of one about a range, the range, who asked,
//! and what lies there. A session ends at any refused call, so that text is the one that an
//! operator reads. It is kept for the life of the process. Later ones of the same handle have fixed
//! words.
//!
//! **An end has the driver's own words** (`LastWords`). A handle ends once, so its text is made
//! then and kept for the life of the process, and every later fault of that handle gives the same
//! one.
//!
//! Until then it is all data (`CallStopped`), which checked code can make. `texts` makes the
//! words of it, and nothing is decided by them.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
pub(super) use super::stopped::in_time;
pub(super) use super::stopped::{by_the_driver, fault, told, told_after, LastWords, CallStopped};

verus! {

/// Work for a device that was given up.
pub const ENDED: &'static str = "work for a device that was given up";

/// A slot, a launch or a ticket that another handle made.
pub const OTHER_HANDLE: &'static str = "a slot, a launch or a ticket of another handle";

/// The device has no addresses left.
pub const FULL: &'static str = "this device has no more addresses";

/// A slot of the host that has no more addresses.
pub const HOST_FULL: &'static str = "the host has no more addresses for this device";

/// An event with more than one launch on this device: one event is one execution.
pub const ONE_LAUNCH: &'static str = "an event with more than one launch on this device";

/// A launch that belongs to a group of devices.
pub const NO_GROUP: &'static str =
    "a launch for a group of devices, which this device joins none of";

/// A launch whose digest is that of no program.
pub const UNKNOWN_PROGRAM: &'static str =
    "a launch whose digest is that of no program of this device";

/// A launch with another number of arguments than its program.
pub const ARGUMENT_COUNT: &'static str =
    "a launch with more or fewer arguments than its program knows";

/// A launch with a number for an argument.
pub const NO_POINTER: &'static str = "a launch with a number where its program takes an array";

/// A launch with an address of another device.
pub const OTHER_DEVICE: &'static str = "a launch with an address of another device";

/// A launch with another grid or block than 1.
pub const GRID: &'static str = "a launch of a program has another grid or block than 1";

/// Work outside what was allocated.
pub const OUTSIDE: &'static str = "a range that lies in no allocation of this device";

/// An argument that is an array with a hole beside it.
pub const PARTLY_THERE: &'static str =
    "an argument whose range is an array and a part that holds nothing";

/// An argument that lies in more than one array, or in a part of one.
pub const SEVERAL_ARRAYS: &'static str = "an argument whose range is not one whole array";

/// An argument of another format, shape or place.
pub const OTHER_ARRAY: &'static str =
    "an argument whose array has another format, shape or place than its program takes";

/// An argument that shares bytes with one that the program takes for good.
pub const ARGUMENTS_OVERLAP: &'static str =
    "an argument shares bytes with another that its program takes for good";

/// An argument that a program would take for good, of bytes that only the host has written.
pub const HOST_BYTES_FOR_GOOD: &'static str =
    "a program would take an array for good whose bytes are the host's";

/// A launch of an event that has none on this device.
pub const NOTHING_TO_LAUNCH: &'static str = "an event without a launch on this device was launched";

/// A new array over bytes that the program was given.
pub const RESULT_OVER_ARGUMENT: &'static str =
    "a new result shares bytes with an argument of its launch";

/// Two results that share a byte.
pub const RESULTS_OVERLAP: &'static str = "two results of one launch share a part of their ranges";

/// A readback over more than one array.
pub const READ_SEVERAL: &'static str = "a readback of a range that does not lie in one array";

/// A copy of no byte.
pub const NO_BYTES: &'static str = "a copy of no byte";

/// The owner's number of steps, of which one has to end first.
pub const TOO_MANY_STEPS: &'static str = "as many programs are in flight as this device allows";

/// The driver's own refusal, before it began anything.
pub const DRIVER_REFUSED: &'static str = "the driver refused a call before it began anything";

/// An error of the driver's after which nobody can speak for the device.
pub const DRIVER_ENDED: &'static str = "the driver failed in a call that it had begun";

/// An array that a program takes for good, and that is asked for once more.
pub const TAKEN_TWICE: &'static str =
    "a program takes an array for good that the launch names for another argument too";

/// Any other refusal of the arrays' owner. It means a fault of this backend's.
pub const OWNER_REFUSED: &'static str = "the owner of the device's arrays refused a call";

/// A wait that took longer than its limit.
pub const TOO_LATE: &'static str = "the device did not end its work within the limit";

/// A driver that gave something else than its interface says.
pub const WRONG_ANSWER: &'static str = "the driver gave back something else than was asked";

/// A copy that stays: a launch takes a part of its range, or more than its range.
pub const STAYS_FOR_A_PART: &'static str = "a launch takes another range that shares bytes with it";

/// A copy that stays: launches take its range as arrays of two types.
pub const STAYS_FOR_TWO_TYPES: &'static str = "launches take it as arrays of different types";

/// A copy that stays: a launch takes its range for good.
pub const STAYS_FOR_GOOD: &'static str = "a launch takes it for good";

/// A copy that stays: no packed launch takes a byte of it.
pub const STAYS_UNNAMED: &'static str = "no packed launch takes it";

/// A copy that stays until the first launch that takes it.
pub const STAYS_UNTIL_TAKEN: &'static str = "it goes with the first launch that takes it";

/// An array map that does not agree with what was checked before the call.
pub const LOST_ARRAY: &'static str = "this backend lost track of an array";

} // verus!
