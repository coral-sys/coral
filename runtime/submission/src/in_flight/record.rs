//! **The one function that says what a failed call may have left running** (trust assumption
//! `record-in-flight`).
use super::MaybeRunning;
use coral_spec::execution::run::Submission;
use vstd::prelude::*;

verus! {

/// A call failed, and part of it may have been handed over: `s` is the entry that the call would have logged. Trust assumption `record-in-flight`: called
/// when the driver layer answered so, before the handle says that the call failed.
pub fn record_in_flight(f: &mut MaybeRunning, s: Ghost<Submission>)
    ensures
        final(f).entries() == old(f).entries().push(s@),
        final(f).sid() == old(f).sid() && final(f).dev() == old(f).dev(),
{
    f.entries = Ghost(f.entries@.push(s@));
}

} // verus!
