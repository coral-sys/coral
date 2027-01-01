//! **All together**: a device whose story is right by its driver's calls has a history that is
//! right (`history_right`), and so the claim's assumptions about it hold (`theorem_told_device`).
//!
//! What a backend keeps for this is `keeps_story`. What is believed of the programs is
//! `programs_declared`. The rest is of the engine and of how a run is written down.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::calls::*;
#[cfg(verus_keep_ghost)]
use crate::declared::*;
#[cfg(verus_keep_ghost)]
use crate::ends::*;
#[cfg(verus_keep_ghost)]
use crate::history::*;
#[cfg(verus_keep_ghost)]
use crate::keeps_events::*;
#[cfg(verus_keep_ghost)]
use crate::noted::*;
#[cfg(verus_keep_ghost)]
use crate::story::*;
#[cfg(verus_keep_ghost)]
use crate::told::*;
use vstd::prelude::*;

verus! {

/// **What the backend of such a device keeps, call by call**: its programs are those that the start
/// takes, its story is right by the driver's calls, the driver's ends mean what the driver
/// promised, and its log is the story.
// verus-lint: allow(bytes): a file is named by its digest, and an array holds bytes
#[verifier::opaque]
pub open spec fn keeps_story(
    t: ToldDevice,
    log: SubmitLog,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    &&& table_taken(t.table) && story_right(t.table, t.calls, t.dev, t.story)
    &&& ends_mean(t.calls, file_ran)
    &&& log_tells(t, log)
}

/// **The history `h` is how run `r` of this device is written down**: it follows the story, its
/// calls stand in the log, and what any log knows to have ended stands in time.
#[verifier::opaque]
pub open spec fn written_down(d: Deployment, t: ToldDevice, r: Run, h: History) -> bool {
    &&& tells(d, r, h) && follows(t, h) && calls_in_log(t, r, h)
    &&& ends_in_time(d, r, h, t.dev)
}

/// **The six assumptions about devices hold of a device that keeps its story.**
pub proof fn theorem_told_device(
    d: Deployment,
    t: ToldDevice,
    r: Run,
    h: History,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        r.logs.contains_key(t.dev) && keeps_story(t, r.logs[t.dev], file_ran),
        programs_declared(d, t.table, file_ran),
        // The engine's: each launch has arguments that its plan allows, and of these alone the
        // programs are believed.
        invocations_args_ok(d, r),
        launches_received(t, h),
        written_down(d, t, r, h),
        one_queue(d, r, t.dev),
        // The engine's: each call is submitted once, and copies and the host's work stay inside
        // their events.
        submissions_at_most_once(r),
        uploads_stay_in_writes(h),
        reads_keep_events(h),
        host_work_stays_in_writes(h),
    ensures
        device_trace_wf_ok(d, r),
        device_ran_logged_calls(d, r),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        device_safe(d, r),
        device_trace_logged(d, r),
        acts_keep_events(h),
{
    reveal(keeps_story);
    reveal(written_down);
    assert(!is_host(d.devices, t.dev)) by {
        reveal(one_queue);
    }
    theorem_programs(d, t, r, h, file_ran);
    theorem_held(t, h);
    theorem_order(t, r, h);
    theorem_noted(d, t, r, h);
    theorem_ends(d, r, h, t.dev);
    lemma_acts_keep_events(h);
    theorem_device_assumptions(d, r, h, t.dev, begun_at(r, h));
}

/// The driver's word of one more end, or any other call, keeps what the ends mean.
pub proof fn lemma_ends_grow(
    calls: Seq<CallMade>,
    c: CallMade,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        ends_mean(calls, file_ran),
        c matches CallMade::Ended { call } ==> 0 <= call < calls.len() && (
        calls[call] matches CallMade::RanFile { file, ran } ==> file_ran(file, ran)),
        // An end is told of a call that was made.
        forall|k: int|
            0 <= k < calls.len() ==> (#[trigger] calls[k] matches CallMade::Ended { call } ==> 0
                <= call < calls.len()),
    ensures
        ends_mean(calls.push(c), file_ran),
{
    reveal(ends_mean);
    reveal(call_ended);
    let all = calls.push(c);
    assert forall|e: int| 0 <= e < all.len() && #[trigger] call_ended(all, e) implies (
    all[e] matches CallMade::RanFile { file, ran } ==> file_ran(file, ran)) by {
        let k = choose|k: int|
            0 <= k < all.len() && #[trigger] all[k] == CallMade::Ended { call: e };
        if k < calls.len() {
            assert(calls[k] == CallMade::Ended { call: e });
            assert(call_ended(calls, e));
        }
        assert(all[e] == calls[e]);
    }
}

} // verus!
