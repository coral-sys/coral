//! **Each call kept to its event**, one named predicate for each kind of call. A theorem that needs
//! one asks for it in its `requires`, and each has a lemma that shows it; nobody assumes one.
//! `history::theorem_device_assumptions` is proved from them (`lemma_acts_keep_events` puts the
//! four together). Each can be true of a run.
//!
//! One sentence below them is believed for good, and it is of programs alone: that a declared
//! program does what its contract says (`declared::program_right`).
#[cfg(verus_keep_ghost)]
use crate::history::*;
use vstd::prelude::*;

verus! {

/// **Each program that has ended did what is believed of it, over arrays that were the memory's.**
/// Shown by `told::theorem_programs`, from the driver's calls: each program was given the newest
/// array on each range, whole and of the range's length, which the backend's `launch` promises.
/// What it did with them is believed (`declared::program_right`, an assumption in
/// `trust/assumptions`).
#[verifier::opaque]
pub open spec fn programs_keep_events(h: History) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i]) && h.acts[i].work is Program
            ==> act_keeps_event(h, i)
}

/// **Each upload covers only bytes that its event writes.** The engine stages exactly these bytes
/// (`uploads_staged`, one of its duties), and where a copy writes hangs on its arguments alone.
/// Shown by `lemma_uploads_stay` (`compiled-skeleton`, `uploads`), from `uploads_staged` and the
/// form of a copy.
#[verifier::opaque]
pub open spec fn uploads_stay_in_writes(h: History) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i]) && h.acts[i].work is Upload
            ==> stays_in_writes(h.acts[i])
}

/// **Each read covers only bytes of the host that its event writes, and leaves the event's facts**:
/// the bytes that it laid are those of the device's range. Shown by `lemma_reads_keep_events`
/// (`compiled-skeleton`, `reads`), from the copies that the plan's check took.
#[verifier::opaque]
pub open spec fn reads_keep_events(h: History) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i]) && h.acts[i].work is Read
            ==> act_keeps_event(h, i)
}

/// **The host's own work covers only bytes that its events write.** It is the engine's on every
/// device alike. Shown by `lemma_host_work_stays` (`compiled-skeleton`, `host_work`), from
/// `host_works_in_views`, which the session shows of its host kernels at every memory.
#[verifier::opaque]
pub open spec fn host_work_stays_in_writes(h: History) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i]) && h.acts[i].work is Host
            ==> stays_in_writes(h.acts[i])
}

/// A call is a program, an upload, a read or the host's own work.
pub proof fn lemma_acts_keep_events(h: History)
    requires
        programs_keep_events(h),
        uploads_stay_in_writes(h),
        reads_keep_events(h),
        host_work_stays_in_writes(h),
    ensures
        acts_keep_events(h),
{
    reveal(programs_keep_events);
    reveal(uploads_stay_in_writes);
    reveal(reads_keep_events);
    reveal(host_work_stays_in_writes);
    reveal(acts_keep_events);
}

} // verus!
