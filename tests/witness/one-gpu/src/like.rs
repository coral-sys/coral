//! **A run like this one** (`run_like`): the trace and the records are the example's, and its logs
//! are any that fit them (`logs_fit`). A session keeps no word of how many notes its logs have, how
//! its entries are numbered, or which completions beyond the needed ones a call held, so no lemma
//! here asks for that. What a row's log must have: an entry for each of its events, with the call
//! that was made; events in order; and an entry waits for, and knows the end of, earlier events
//! alone.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::memory::*, coral_spec::execution::run::*, super::host::work_of,
    super::run::*, super::world::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
use vstd::prelude::*;

verus! {

/// Item `q` of a replay's list is the one launch of an event of row `x` that is no upload, of
/// record `k`.
pub open spec fn replays_event(q: (EventRef, nat), x: DeviceId, k: nat) -> bool {
    q.1 == 0 && run_part(q.0, x) && q.0.step == k && !is_upload_at(index_of(q.0))
}

/// Replay `s` of the GPU runs a graph that it captured: it lists events of one record, in order,
/// and the node of each is the call that the event made. Which events a graph holds, and how many,
/// is not asked.
pub open spec fn replay_fits(r: Run, s: Submission, x: DeviceId) -> bool {
    s matches Submission::Replay { launches: at, graph, node_of, edges, .. } && {
        let c = r.captured[(x, graph)];
        &&& x == DeviceId(1) && r.captured.contains_key((x, graph)) && node_of.len() == at.len()
        &&& forall|i: int| 0 <= i < at.len() ==> replays_event(#[trigger] at[i], x, at[0].0.step)
        &&& forall|i: int|
            0 <= i < at.len() ==> #[trigger] node_of[i] < c.nodes.len()
                && c.nodes[node_of[i] as int] == sent_of(index_of(at[i].0))
        &&& forall|i: int, i2: int|
            0 <= i < i2 < at.len() ==> ref_lt((#[trigger] at[i]).0, (#[trigger] at[i2]).0)
        &&& forall|e: EventRef, e2: EventRef| #[trigger]
            edges.contains((e, e2)) ==> ref_lt(e, e2) && entry_has(s, e) && entry_has(s, e2)
    }
}

/// Entry `s` of row `x` is the call of one of the row's events, as it was made, a replay of such
/// calls, or a note of events of one record.
pub open spec fn entry_fits(r: Run, s: Submission, x: DeviceId) -> bool {
    match s {
        Submission::Op { at, sent, staged, .. } => run_part(at, x) && sent == part_sent(
            index_of(at),
        ) && staged == staged_of(index_of(at)),
        Submission::Saw { refs, .. } => forall|e: EventRef, e2: EventRef| #[trigger]
            refs.contains(e) && #[trigger] refs.contains(e2) ==> e.step == e2.step,
        Submission::Replay { .. } => replay_fits(r, s, x),
    }
}

/// **The logs of `r` fit the example's events.**
#[verifier::opaque]
pub open spec fn logs_fit(r: Run) -> bool {
    // Each entry is a call of the row's own events, or a note.
    &&& forall|x: DeviceId, n: int|
        #![trigger r.logs[x][n]]
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> entry_fits(
            r,
            r.logs[x][n],
            x,
        )
    // Each event has its entry.
    &&& forall|e: EventRef, x: DeviceId| #[trigger]
        run_part(e, x) ==> exists|n: int| #[trigger]
            logged(r.logs, x, n, e)
        // The events of a row are in order.
    &&& forall|x: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        n < n2 && #[trigger] logged(r.logs, x, n, e) && #[trigger] logged(r.logs, x, n2, e2)
            ==> ref_lt(
            e,
            e2,
        )
    // A completion that an entry knew is of an event that comes before each event at that entry or
    // after it.
    &&& forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) ==> run_part(e, y)
    &&& forall|x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, e2: EventRef|
        n <= n2 && #[trigger] knew_done(r, x, n, e, y) && #[trigger] logged(r.logs, x, n2, e2)
            ==> ref_lt(
            e,
            e2,
        )
    // So is an event that an entry waits for on a device.
    &&& forall|x: DeviceId, n: int, e: EventRef, y: DeviceId, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e2) && #[trigger] entry_waits(r.logs[x][n]).contains(
            Wait::Device(e, y),
        ) ==> run_part(e, y) && ref_lt(e, e2)
}

/// The records of `r` are the example's, with the values of their units.
pub open spec fn steps_like(r: Run) -> bool {
    r.invocations == run_records()
}

/// **`r` is a run like the example's**: its trace, its records with their units' values, and logs
/// that fit.
pub open spec fn run_like(r: Run) -> bool {
    &&& r.trace == run_device_trace()
    &&& steps_like(r)
    &&& logs_fit(r)
}

/// **What the host rows did, by `ran`, fits**: at the entry of an event, its work.
#[verifier::opaque]
pub open spec fn ran_fits(r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && (x.0 == 0 || x.0 == 2) ==> ran.contains_key((x, n)) && ran[(
            x,
            n,
        )] == work_of(index_of(e))
}

/// An entry that holds an event: which one it is, and its call or the graph that replays it.
pub proof fn lemma_like_entry(r: Run, x: DeviceId, n: int, e: EventRef)
    requires
        logs_fit(r),
        logged(r.logs, x, n, e),
    ensures
        run_part(e, x) && index_of(e) < n_events() && e == ref_of(index_of(e)) && row_of(
            index_of(e),
        ) == x,
        match r.logs[x][n] {
            Submission::Op { at, sent, staged, .. } => at == e && sent == part_sent(index_of(e))
                && staged == staged_of(index_of(e)),
            Submission::Replay { .. } => replay_fits(r, r.logs[x][n], x) && !is_upload_at(
                index_of(e),
            ),
            Submission::Saw { .. } => false,
        },
{
    reveal(logs_fit);
    reveal(entry_has);
    assert(entry_fits(r, r.logs[x][n], x));
    lemma_unit_at(e.step, e.unit);
}

/// Each event has an entry.
pub proof fn lemma_like_logged(r: Run, j: nat) -> (n: int)
    requires
        logs_fit(r),
        j < n_events(),
    ensures
        logged(r.logs, row_of(j), n, ref_of(j)),
{
    reveal(logs_fit);
    lemma_event_at(j);
    assert(run_part(ref_of(j), row_of(j)));
    choose|n: int| #[trigger] logged(r.logs, row_of(j), n, ref_of(j))
}

} // verus!
