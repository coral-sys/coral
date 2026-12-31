//! What `replay_covers_event` gives the proofs that read it. The occurrences of the run are in
//! order. Each launch that the entry lists is one of an event of the record on the entry's device,
//! every such launch is listed, and the list is in order. These are the conjuncts of the core's
//! `submitted_launches_ok` for a replay, over the record's own events.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::runner::entries::lemma_packs_sents;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{event_of, replay_ok, calls_match_launches, Run};
#[cfg(verus_keep_ghost)]
use crate::runner::graph::{
    lemma_replay_ok, run_expected, lemma_run_edge, lemma_run_edges, lemma_run_holds,
    lemma_run_listed_all, lemma_run_listed_on, lemma_run_listed_order, run_launches_on,
    run_ordered,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Launch;

verus! {

/// The launches of event `i` of record `rec`, in the core's terms (none if it launches nothing).
pub closed spec fn event_launches(rec: (nat, InvocationFrame, Seq<EventWork>), i: int) -> Seq<
    Launch,
> {
    match rec.2[i].work {
        Doing::Launch(ls) => ls@.map_values(|l: LaunchData| l.den()),
        _ => Seq::empty(),
    }
}

/// A run of a record's launch events on one device comes in occurrence order.
pub proof fn lemma_run_refs_ordered(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
)
    requires
        events_in_order(rec.0, rec.2),
        run_of_record(rec, first, run, dev),
    ensures
        run_ordered(run_refs(rec, first, run.len())),
        run_shaped(run),
        run_launches_on(run, dev, |q: int| event_launches(rec, first + q)),
{
    reveal(run_of_record);
    let at = run_refs(rec, first, run.len());
    assert forall|q1: int, q2: int| 0 <= q1 < q2 < at.len() implies ref_lt(
        #[trigger] at[q1],
        #[trigger] at[q2],
    ) by {
        assert(run[q1].ix == run[q1].ix && run[q2].ix == run[q2].ix);
        assert(ref_lt(occurrence(rec.0, rec.2[first + q1]), occurrence(rec.0, rec.2[first + q2]))
            || rec.2[first + q1].owner != rec.2[first + q2].owner);
    }
    reveal(run_ordered);
    reveal(run_launches_on);
}

/// The edges of replay `s` are an order of its occurrences `at` that goes forward; which order, its
/// graph says (`replay_of`).
// verus-lint: allow(no-new-open-spec): opaque: one order named; a proof reveals it
#[verifier::opaque]
pub open spec fn joins_forward(s: Submission, at: Seq<EventRef>) -> bool {
    exists|before: ISet<(int, int)>| #[trigger]
        goes_forward(before, at.len()) && s->Replay_edges == edges_at(at, before)
}

/// The edges of a replay go forward, whatever order its graph keeps.
pub proof fn lemma_replay_lists_forward(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    fr: (int, Seq<RunEvent>, ISet<(int, int)>),
    dev: DeviceId,
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
)
    requires
        run_of_record(rec, fr.0, fr.1, dev),
        replay_of(rec, fr, s, caps, held),
    ensures
        joins_forward(s, run_refs(rec, fr.0, fr.1.len())),
{
    reveal(replay_of);
    reveal(joins_forward);
    assert(goes_forward(fr.2, run_refs(rec, fr.0, fr.1.len()).len()));
}

/// **The run a replay entry of a record holds**, event `i` one of its events, for a reader who does
/// not ask what its graph orders.
pub proof fn lemma_replay_lists(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    dev: DeviceId,
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
) -> (r: (int, Seq<RunEvent>))
    requires
        replay_covers_event(rec, i, dev, s, caps, held),
    ensures
        run_of_record(rec, r.0, r.1, dev),
        r.0 <= i < r.0 + r.1.len(),
        s is Replay,
        s->Replay_launches == run_launches(run_refs(rec, r.0, r.1.len()), r.1, r.1.len() as int),
        joins_forward(s, run_refs(rec, r.0, r.1.len())),
{
    let fr = lemma_replay_run(rec, i, dev, s, caps, held);
    lemma_replay_lists_forward(rec, fr, dev, s, caps, held);
    (fr.0, fr.1)
}

/// **The run a replay entry of a record holds, and the order that its graph keeps of it**, event
/// `i` one of its events.
pub proof fn lemma_replay_run(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    dev: DeviceId,
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
) -> (r: (int, Seq<RunEvent>, ISet<(int, int)>))
    requires
        replay_covers_event(rec, i, dev, s, caps, held),
    ensures
        run_of_record(rec, r.0, r.1, dev),
        r.0 <= i < r.0 + r.1.len(),
        replay_of(rec, r, s, caps, held),
        s is Replay,
        s->Replay_launches == run_launches(run_refs(rec, r.0, r.1.len()), r.1, r.1.len() as int),
        s->Replay_edges == edges_at(run_refs(rec, r.0, r.1.len()), r.2),
        goes_forward(r.2, r.1.len()),
{
    reveal(replay_covers_event);
    reveal(replay_of);
    choose|fr: (int, Seq<RunEvent>, ISet<(int, int)>)|
        run_of_record(rec, fr.0, fr.1, dev) && fr.0 <= i < fr.0 + fr.1.len()
            && #[trigger] replay_of(rec, fr, s, caps, held)
}

/// Captures only grow, so an entry that held a run keeps it.
pub proof fn lemma_replay_says_grows(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    dev: DeviceId,
    s: Submission,
    caps: (IMap<nat, RecordedGraph>, IMap<nat, RecordedGraph>),
    held: Seq<HeldSets>,
)
    requires
        replay_covers_event(rec, i, dev, s, caps.0, held),
        caps_grew(caps.0, caps.1),
    ensures
        replay_covers_event(rec, i, dev, s, caps.1, held),
{
    let fr = lemma_replay_run(rec, i, dev, s, caps.0, held);
    assert(replay_of(rec, fr, s, caps.1, held)) by {
        reveal(replay_of);
        reveal(caps_grew);
    }
    assert(run_of_record(rec, fr.0, fr.1, dev));
    reveal(replay_covers_event);
}

/// What `event_launches` is, for a reader outside this module.
pub proof fn lemma_event_launches(rec: (nat, InvocationFrame, Seq<EventWork>), i: int)
    ensures
        event_launches(rec, i) == match rec.2[i].work {
            Doing::Launch(ls) => ls@.map_values(|l: LaunchData| l.den()),
            _ => Seq::<Launch>::empty(),
        },
{
}

/// **What the `n` events of record `rec` from `first` on were built from**: run `r` has the
/// record's arguments, and each launch item has its event's launches in the plan. Any other item (a
/// fill, an upload, a readback, a load) is not asked: its launches are the event's in the plan,
/// never the item's. It is said of a whole record or of a slice of it (`lemma_slice_built`); what
/// the graph of a slice was captured from is `run_of_record`.
#[verifier::opaque]
pub open spec fn run_is_built(
    d: Deployment,
    r: Run,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    n: nat,
) -> bool {
    &&& r.invocations[rec.0 as int].args == frame_args(rec.1)
    &&& forall|e: int|
        first <= e < first + n && rec.2[e].work is Launch ==> event_of(
            d,
            r,
            #[trigger] occurrence(rec.0, rec.2[e]),
        ).launches == event_launches(rec, e)
}

/// A slice of a built record is built.
pub proof fn lemma_slice_built(
    d: Deployment,
    r: Run,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    n: nat,
)
    requires
        run_is_built(d, r, rec, 0, rec.2.len()),
        0 <= first && first + n <= rec.2.len(),
    ensures
        run_is_built(d, r, rec, first, n),
{
    reveal(run_is_built);
}

/// **A record's replay equals its graph as captured** (the core's `replay_ok`): the graph was
/// recorded as the run's calls, and those are what the run's events expect at the record's
/// arguments.
pub proof fn lemma_replay_matches(
    dr: (Deployment, Run),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    fr: (int, Seq<RunEvent>, ISet<(int, int)>),
    dev: DeviceId,
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
)
    requires
        events_in_order(rec.0, rec.2),
        run_of_record(rec, fr.0, fr.1, dev),
        replay_of(rec, fr, s, caps, held),
        run_is_built(dr.0, dr.1, rec, fr.0, fr.1.len()),
        dr.1.captured.contains_key((dev, s->Replay_graph)),
        dr.1.captured[(dev, s->Replay_graph)] == caps[s->Replay_graph],
    ensures
        replay_ok(dr.0, dr.1, dev, s),
{
    let (d, r) = dr;
    reveal(run_is_built);
    let (first, run, before) = fr;
    let at = run_refs(rec, first, run.len());
    lemma_run_refs_ordered(rec, first, run, dev);
    reveal(replay_of);
    assert(run_expected(d, r, dev, at, run)) by {
        reveal(run_expected);
        reveal(run_of_record);
        assert forall|q: int| 0 <= q < at.len() implies run[q].ix == launches_on(
            event_of(d, r, #[trigger] at[q]).launches,
            dev,
        ) && calls_match_launches(d, r, at[q], dev, run[q].calls) by {
            let e = first + q;
            assert(at[q] == occurrence(rec.0, rec.2[e]));
            assert(run[q].ix == launches_on(event_launches(rec, e), dev));
            let m =
                r.invocations[at[q].step as int].units[at[q].unit as int].events[at[q].local as int].m0;
            assert(packs(event_launches(rec, e), dev, frame_args(rec.1), m, run[q].calls));
            lemma_packs_sents(d, r, at[q], dev, run[q].calls);
        }
    }
    lemma_replay_ok(d, r, dev, s, at, run, before);
}

/// Entry `j` of a replay's list: a launch on `dev` of event `e` of the record.
pub proof fn lemma_replay_lists_on(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
    s: Submission,
    j: int,
) -> (e: int)
    requires
        events_in_order(rec.0, rec.2),
        run_of_record(rec, first, run, dev),
        s->Replay_launches == run_launches(run_refs(rec, first, run.len()), run, run.len() as int),
        0 <= j < s->Replay_launches.len(),
    ensures
        first <= e < first + run.len(),
        s->Replay_launches[j].0 == occurrence(rec.0, rec.2[e]),
        s->Replay_launches[j].1 < event_launches(rec, e).len(),
        event_launches(rec, e)[s->Replay_launches[j].1 as int].device == dev,
{
    lemma_run_refs_ordered(rec, first, run, dev);
    first + lemma_run_listed_on(
        run_refs(rec, first, run.len()),
        run,
        dev,
        |q: int| event_launches(rec, first + q),
        j,
    )
}

/// Every launch on `dev` of an event of the run is in a replay's list.
pub proof fn lemma_replay_lists_all(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
    s: Submission,
    e: int,
    x: int,
) -> (j: int)
    requires
        events_in_order(rec.0, rec.2),
        run_of_record(rec, first, run, dev),
        s->Replay_launches == run_launches(run_refs(rec, first, run.len()), run, run.len() as int),
        first <= e < first + run.len(),
        0 <= x < event_launches(rec, e).len(),
        event_launches(rec, e)[x].device == dev,
    ensures
        0 <= j < s->Replay_launches.len(),
        s->Replay_launches[j] == (occurrence(rec.0, rec.2[e]), x as nat),
{
    lemma_run_refs_ordered(rec, first, run, dev);
    let ls = |q: int| event_launches(rec, first + q);
    assert(ls(e - first) == event_launches(rec, e));
    lemma_run_listed_all(run_refs(rec, first, run.len()), run, dev, ls, e - first, x)
}

/// A replay's list is in order, and its edges join two occurrences it holds, the earlier first.
pub proof fn lemma_replay_lists_order(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
    s: Submission,
)
    requires
        events_in_order(rec.0, rec.2),
        run_of_record(rec, first, run, dev),
        s is Replay,
        s->Replay_launches == run_launches(run_refs(rec, first, run.len()), run, run.len() as int),
        joins_forward(s, run_refs(rec, first, run.len())),
    ensures
        forall|j: int, j2: int|
            0 <= j < j2 < s->Replay_launches.len() ==> ref_lt(
                (#[trigger] s->Replay_launches[j]).0,
                (#[trigger] s->Replay_launches[j2]).0,
            ) || (s->Replay_launches[j].0 == s->Replay_launches[j2].0 && s->Replay_launches[j].1
                < s->Replay_launches[j2].1),
        forall|e: EventRef, e2: EventRef| #[trigger]
            s->Replay_edges.contains((e, e2)) ==> ref_lt(e, e2) && entry_has(s, e) && entry_has(
                s,
                e2,
            ),
{
    lemma_run_refs_ordered(rec, first, run, dev);
    let at = run_refs(rec, first, run.len());
    let ls = |q: int| event_launches(rec, first + q);
    let l = s->Replay_launches;
    assert forall|j: int, j2: int| 0 <= j < j2 < l.len() implies ref_lt(
        (#[trigger] l[j]).0,
        (#[trigger] l[j2]).0,
    ) || (l[j].0 == l[j2].0 && l[j].1 < l[j2].1) by {
        lemma_run_listed_order(at, run, dev, ls, j, j2);
    }
    reveal(joins_forward);
    let before = choose|before: ISet<(int, int)>| #[trigger]
        goes_forward(before, at.len()) && s->Replay_edges == edges_at(at, before);
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        s->Replay_edges.contains((e, e2)) implies ref_lt(e, e2) && entry_has(s, e) && entry_has(
        s,
        e2,
    ) by {
        lemma_run_holds(s, at, run);
        let q = lemma_run_edges(at, before, e, e2);
        assert(at[q.0] == e && at[q.1] == e2);
    }
}

/// **A replay keeps the plan's order of the events it holds**: if the plan puts `e.0` before `e.1`,
/// both in the entry, an edge of the entry joins them. What the plan puts before `e.1`, the
/// record's item of it says (`EventWork::after`).
pub proof fn lemma_replay_keeps_after(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    fr: (int, Seq<RunEvent>, ISet<(int, int)>),
    dev: DeviceId,
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
    e: (EventRef, EventRef),
)
    requires
        events_in_order(rec.0, rec.2),
        run_of_record(rec, fr.0, fr.1, dev),
        replay_of(rec, fr, s, caps, held),
        entry_has(s, e.0) && entry_has(s, e.1) && ref_lt(e.0, e.1),
        forall|i: int|
            0 <= i < rec.2.len() && #[trigger] occurrence(rec.0, rec.2[i]) == e.1
                ==> rec.2[i].after@.contains((e.0.unit, e.0.local)),
    ensures
        s->Replay_edges.contains(e),
{
    let (first, run, before) = fr;
    let (e1, e2) = e;
    let at = run_refs(rec, first, run.len());
    lemma_run_refs_ordered(rec, first, run, dev);
    reveal(replay_of);
    lemma_run_holds(s, at, run);
    let a = choose|q: int| 0 <= q < at.len() && #[trigger] at[q] == e1;
    let b = choose|q: int| 0 <= q < at.len() && #[trigger] at[q] == e2;
    assert(a < b) by {
        reveal(run_ordered);
        if b < a {
            assert(ref_lt(at[b], at[a]));
        }
    }
    assert(0 <= first && first + run.len() <= rec.2.len()) by {
        reveal(run_of_record);
    }
    assert(before.contains((a, b))) by {
        reveal(keeps_after);
        assert(occurrence(rec.0, rec.2[first + a]) == e1 && occurrence(rec.0, rec.2[first + b])
            == e2);
    }
    lemma_run_edge(at, before, a, b);
}

} // verus!
