//! **One replayed slice in a record's bookkeeping** (`lemma_slice_replayed`). What `Sides::replay`
//! ensures of events `lo..hi` of a record, all on one GPU, gives the record's two facts for the
//! longer prefix: where each event went (`placed_ok`) and what each entry says
//! (`entries_match_events`). So the session's list, from which the rules about its logs are proved,
//! can hold a replay. The slice is placed whole: a record that stops between two GPUs' replays
//! holds the first GPU's whole slice.
use super::*;
#[cfg(verus_keep_ghost)]
use super::placed::{
    lemma_old_place, lemma_on_log_same, lemma_placed_at, lemma_placed_grew, lemma_placed_intro,
    lemma_prev_on, reveal_placed_len,
};
#[cfg(verus_keep_ghost)]
use super::replayed::{lemma_replay_run, lemma_replay_says_grows, lemma_run_refs_ordered};
#[cfg(verus_keep_ghost)]
use super::runs_at::RunAt;
#[cfg(verus_keep_ghost)]
use crate::runner::graph::lemma_run_holds;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::replay::{replays_run, RunGraph};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::HandleView;

verus! {

/// The places after a slice of `m` events in one entry at position `at` of log `owner`.
// verus-lint: allow(no-new-open-spec): the list after a replay, read by the step that places it
pub open spec fn with_slice(p: Seq<(LogOwner, nat)>, owner: LogOwner, at: nat, m: nat) -> Seq<
    (LogOwner, nat),
> {
    p + Seq::new(m, |q: int| (owner, at))
}

/// The held sets after a slice of `m` events whose call held `h`.
// verus-lint: allow(no-new-open-spec): the list after a replay, read by the step that places it
pub open spec fn held_sets_after_slice(held: Seq<HeldSets>, h: HeldSets, m: nat) -> Seq<HeldSets> {
    held + Seq::new(m, |q: int| h)
}

/// Owner `owner`'s log gained the one entry `ent` from `s.0` to `s.1`, and no other log moved.
pub closed spec fn one_entry_more<B: Backend>(
    s: (Sides<B>, Sides<B>),
    owner: LogOwner,
    ent: Submission,
) -> bool {
    &&& s.1.devices().len() == s.0.devices().len() && s.1.hosts().len() == s.0.hosts().len()
    &&& owner_in(s.0, owner) && log_of(s.1, owner) == log_of(s.0, owner).push(ent)
    &&& forall|r: LogOwner|
        owner_in(s.0, r) && r != owner ==> #[trigger] log_of(s.1, r) == log_of(s.0, r)
}

/// What a replay on GPU `d` leaves (`Sides::replay`): its handle's run log one entry longer, every
/// other handle and every host as they were.
pub proof fn lemma_one_entry_more<B: Backend>(s: (Sides<B>, Sides<B>), d: usize, ent: Submission)
    requires
        d < s.0.devices().len(),
        s.1.devices().len() == s.0.devices().len(),
        s.1.hosts() == s.0.hosts(),
        forall|d2: int|
            0 <= d2 < s.0.devices().len() && d2 != d ==> #[trigger] s.1.devices()[d2]
                == s.0.devices()[d2],
        run_log(s.1.devices()[d as int].view()) == run_log(s.0.devices()[d as int].view()).push(
            ent,
        ),
    ensures
        one_entry_more(s, LogOwner::Device(d), ent),
{
}

/// One more entry leaves every log of the sides a beginning of the log after it.
pub proof fn lemma_one_entry_stands<B: Backend>(
    s: (Sides<B>, Sides<B>),
    owner: LogOwner,
    ent: Submission,
)
    requires
        one_entry_more(s, owner, ent),
    ensures
        forall|r: LogOwner|
            owner_in(s.0, r) ==> log_of(s.0, r).is_prefix_of(#[trigger] log_of(s.1, r)),
{
}

/// **A slice that went out as one replay**: its events are at the one new entry, and no other slice
/// has one of them.
pub proof fn lemma_slice_sent<B: Backend>(
    s: (Sides<B>, Sides<B>),
    placed: Seq<(LogOwner, nat)>,
    x: (LogOwner, Submission),
    at: Seq<RunAt>,
    a: RunAt,
)
    requires
        replays_sent(s.0, placed, at),
        slices_apart(at) && at.contains(a),
        a.lo == placed.len() && a.lo < a.hi,
        one_entry_more(s, x.0, x.1) && x.1 is Replay,
    ensures
        replays_sent(
            s.1,
            with_slice(placed, x.0, log_of(s.0, x.0).len(), (a.hi - a.lo) as nat),
            at,
        ),
{
    let p2 = with_slice(placed, x.0, log_of(s.0, x.0).len(), (a.hi - a.lo) as nat);
    assert(logs_longer(s)) by {
        assert forall|r: LogOwner| #[trigger] owner_in(s.0, r) implies owner_in(s.1, r) && log_of(
            s.0,
            r,
        ).is_prefix_of(log_of(s.1, r)) by {}
    }
    lemma_sent_kept(s, placed, at);
    let m = choose|m: int| 0 <= m < at.len() && at[m] == a;
    reveal(replays_sent);
    reveal(slices_apart);
    assert forall|n: int, i: int|
        #![trigger at[n], p2[i]]
        0 <= n < at.len() && at[n].lo <= i < at[n].hi && i < p2.len() implies {
        &&& p2[i] == p2[at[n].lo as int]
        &&& owner_in(s.1, p2[i].0) && p2[i].1 < log_of(s.1, p2[i].0).len() && log_of(
            s.1,
            p2[i].0,
        )[p2[i].1 as int] is Replay
    } by {
        if i < placed.len() {
            assert(p2[i] == placed[i] && p2[at[n].lo as int] == placed[at[n].lo as int]);
        } else {
            assert(at[m].lo <= i < at[m].hi);
            if n < m {
                assert(at[n].hi <= at[m].lo);
            } else if m < n {
                assert(at[m].hi <= at[n].lo);
            }
            let place = (x.0, log_of(s.0, x.0).len());
            assert(p2[i] == place && p2[a.lo as int] == place);
            assert(owner_in(s.1, x.0) && log_of(s.1, x.0)[place.1 as int] == x.1);
        }
    }
}

/// A slice starts one entry, at its first event: no place before it is on that entry.
proof fn lemma_on_log_slice(
    p: Seq<(LogOwner, nat)>,
    owner: LogOwner,
    at: nat,
    m: nat,
    r: LogOwner,
    n: int,
)
    requires
        p.len() < n <= p.len() + m,
        forall|i: int| 0 <= i < p.len() ==> #[trigger] p[i] != (owner, at),
    ensures
        starts_entry(with_slice(p, owner, at, m), n - 1) == (n - 1 == p.len()),
        entries_started_on(with_slice(p, owner, at, m), r, n) == entries_started_on(
            p,
            r,
            p.len() as int,
        ) + if r == owner {
            1nat
        } else {
            0nat
        },
    decreases n,
{
    let p2 = with_slice(p, owner, at, m);
    assert(p2[n - 1] == (owner, at));
    reveal(starts_entry);
    lemma_prev_on(p2, owner, n - 1);
    if n - 1 > p.len() {
        lemma_on_log_slice(p, owner, at, m, r, n - 1);
        assert(p2[n - 2] == (owner, at));
        assert(prev_on(p2, owner, n - 1) == n - 2);
    } else {
        lemma_on_log_same(p, p2, r, n - 1);
        let j = prev_on(p2, owner, n - 1);
        if j >= 0 {
            assert(p2[j] == p[j]);
        }
    }
}

/// One log after the slice: it grew by its entries among the places.
proof fn lemma_slice_grew<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    placed: Seq<(LogOwner, nat)>,
    x: (LogOwner, Submission, nat),
    r: LogOwner,
)
    requires
        one_entry_more((s.1, s.2), x.0, x.1),
        x.2 > 0,
        owner_in(s.1, r),
        grew_by((s.0, s.1), r, placed, placed.len() as int),
        forall|i: int|
            0 <= i < placed.len() ==> #[trigger] placed[i] != (x.0, log_of(s.1, x.0).len()),
    ensures
        grew_by(
            (s.0, s.2),
            r,
            with_slice(placed, x.0, log_of(s.1, x.0).len(), x.2),
            (placed.len() + x.2) as int,
        ),
{
    lemma_on_log_slice(placed, x.0, log_of(s.1, x.0).len(), x.2, r, (placed.len() + x.2) as int);
    let (l0, l1, l2) = (log_of(s.0, r), log_of(s.1, r), log_of(s.2, r));
    assert(l2.subrange(0, l0.len() as int) =~= l1.subrange(0, l0.len() as int));
}

/// The place of the slice's event `i`: the new entry's, which starts at the slice's first event.
proof fn lemma_slice_at<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    placed: Seq<(LogOwner, nat)>,
    x: (LogOwner, Submission, nat),
    i: int,
)
    requires
        one_entry_more((s.1, s.2), x.0, x.1),
        grew_by((s.0, s.1), x.0, placed, placed.len() as int),
        placed.len() <= i < placed.len() + x.2,
        forall|j: int|
            0 <= j < placed.len() ==> #[trigger] placed[j] != (x.0, log_of(s.1, x.0).len()),
    ensures
        ({
            let p2 = with_slice(placed, x.0, log_of(s.1, x.0).len(), x.2);
            &&& p2[i] == (x.0, log_of(s.1, x.0).len())
            &&& starts_entry(p2, i) ==> p2[i].1 == log_of(s.0, x.0).len() + entries_started_on(
                p2,
                x.0,
                i,
            )
            &&& p2[i].1 < log_of(s.2, x.0).len() && log_of(s.2, x.0)[p2[i].1 as int] == x.1
        }),
{
    let p2 = with_slice(placed, x.0, log_of(s.1, x.0).len(), x.2);
    lemma_on_log_slice(placed, x.0, log_of(s.1, x.0).len(), x.2, x.0, i + 1);
    lemma_on_log_same(placed, p2, x.0, placed.len() as int);
}

/// **A replayed slice is placed**: events `lo..hi`, all on owner `owner` and all held by the one
/// new entry, share its place.
pub proof fn lemma_slice_placed<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    x: (LogOwner, Submission, int, int),
)
    requires
        placed_ok((s.0, s.1), k, ws, placed, x.2),
        x.2 < x.3 <= ws.len(),
        one_entry_more((s.1, s.2), x.0, x.1),
        forall|i: int|
            x.2 <= i < x.3 ==> (#[trigger] ws[i]).owner == x.0 && entry_has(
                x.1,
                occurrence(k, ws[i]),
            ),
    ensures
        placed_ok(
            (s.0, s.2),
            k,
            ws,
            with_slice(placed, x.0, log_of(s.1, x.0).len(), (x.3 - x.2) as nat),
            x.3,
        ),
{
    hide(placed_ok);
    let (owner, ent, lo, hi) = x;
    let (s0, s1, s2) = s;
    let at = log_of(s1, owner).len();
    let y = (owner, ent, (hi - lo) as nat);
    let p2 = with_slice(placed, owner, at, y.2);
    reveal_placed_len(s, k, ws, placed, lo);
    assert forall|i: int| 0 <= i < placed.len() implies #[trigger] placed[i] != (owner, at) by {
        lemma_placed_at((s0, s1), k, ws, placed, lo, i);
    }
    assert(owner_in(s0, owner) && grew_by((s0, s1), owner, placed, lo)) by {
        lemma_placed_grew((s0, s1), k, ws, placed, lo, owner);
    }
    assert forall|r: LogOwner| owner_in(s0, r) implies #[trigger] grew_by((s0, s2), r, p2, hi) by {
        lemma_placed_grew((s0, s1), k, ws, placed, lo, r);
        lemma_slice_grew(s, placed, y, r);
    }
    assert forall|j: int| 0 <= j < hi implies {
        &&& (#[trigger] p2[j]).0 == ws[j].owner && owner_in(s0, p2[j].0)
        &&& starts_entry(p2, j) ==> p2[j].1 == log_of(s0, p2[j].0).len() + entries_started_on(
            p2,
            p2[j].0,
            j,
        )
        &&& p2[j].1 < log_of(s2, p2[j].0).len()
        &&& entry_has(log_of(s2, p2[j].0)[p2[j].1 as int], occurrence(k, ws[j]))
    } by {
        if j < lo {
            lemma_placed_at((s0, s1), k, ws, placed, lo, j);
            assert(owner_in(s1, placed[j].0));
            assert(log_of(s1, placed[j].0).is_prefix_of(log_of(s2, placed[j].0)));
            lemma_old_place(s, k, ws, placed, p2, j);
        } else {
            lemma_slice_at(s, placed, y, j);
            assert(ws[j].owner == owner);
        }
    }
    lemma_placed_intro((s0, s2), k, ws, p2, hi);
}

/// **What the replay of a run is**, from `Sides::replay`: a replay of the record's events `lo..`,
/// holding each of them.
pub proof fn lemma_slice_says<B: Backend>(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    lo: int,
    g: RunGraph<B>,
    v: HandleView,
    ent: Submission,
    held: (Seq<HeldSets>, HeldSets),
)
    requires
        events_in_order(rec.0, rec.2),
        run_of_record(rec, lo, g.run(), v.device),
        g.of(v),
        keeps_after(rec.2, lo, g.run().len(), g.before()),
        replays_run(ent, g, run_refs(rec, lo, g.run().len())),
        held.0.len() == lo,
    ensures
        forall|i: int|
            lo <= i < lo + g.run().len() ==> entry_has(ent, occurrence(rec.0, #[trigger] rec.2[i]))
                && replay_covers_event(
                rec,
                i,
                v.device,
                ent,
                v.captured,
                held_sets_after_slice(held.0, held.1, g.run().len()),
            ),
{
    let run = g.run();
    let refs = run_refs(rec, lo, run.len());
    let h2 = held_sets_after_slice(held.0, held.1, run.len());
    g.lemma_of(v);
    lemma_run_refs_ordered(rec, lo, run, v.device);
    reveal(replays_run);
    lemma_run_holds(ent, refs, run);
    assert(replay_of(rec, (lo, run, g.before()), ent, v.captured, h2)) by {
        reveal(replay_of);
        assert forall|q: int| lo <= q < lo + run.len() implies #[trigger] h2[q] == h2[lo] by {}
    }
    assert forall|i: int| lo <= i < lo + run.len() implies entry_has(
        ent,
        occurrence(rec.0, #[trigger] rec.2[i]),
    ) && replay_covers_event(rec, i, v.device, ent, v.captured, h2) by {
        assert(refs[i - lo] == occurrence(rec.0, rec.2[i]));
        reveal(replay_covers_event);
    }
}

/// An earlier replay entry's text reads only its own events' evidence and its own graph.
proof fn lemma_says_longer(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    dev: DeviceId,
    s: Submission,
    caps: (IMap<nat, RecordedGraph>, IMap<nat, RecordedGraph>),
    held: (Seq<HeldSets>, Seq<HeldSets>),
)
    requires
        replay_covers_event(rec, i, dev, s, caps.0, held.0),
        caps_grew(caps.0, caps.1),
        held.0.len() <= held.1.len(),
        forall|q: int| 0 <= q < held.0.len() ==> #[trigger] held.1[q] == held.0[q],
    ensures
        replay_covers_event(rec, i, dev, s, caps.1, held.1),
{
    lemma_replay_says_grows(rec, i, dev, s, caps, held.0);
    let fr = lemma_replay_run(rec, i, dev, s, caps.1, held.0);
    assert(fr.0 >= 0) by {
        reveal(run_of_record);
    }
    assert(replay_of(rec, fr, s, caps.1, held.1)) by {
        reveal(replay_of);
        assert forall|q: int| fr.0 <= q < fr.0 + fr.1.len() implies #[trigger] held.1[q]
            == held.1[fr.0] by {
            assert(held.1[q] == held.0[q] && held.1[fr.0] == held.0[fr.0]);
        }
    }
    reveal(replay_covers_event);
}

/// What an earlier event's entry said, it says after the replay: its log only grew, its owner's
/// captures only grew, and the evidence and the slot bytes of the earlier events stand.
proof fn lemma_earlier_says<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: (Sides<B>, Sides<B>),
    at: (int, Submission),
    held: (Seq<HeldSets>, Seq<HeldSets>),
    left: (SlotBytesLeft, SlotBytesLeft),
)
    requires
        same_owners(s.0, s.1),
        0 <= at.0 < held.0.len() <= held.1.len(),
        owner_in(s.0, rec.2[at.0].owner),
        entry_matches_event(
            k,
            rec,
            at.0,
            (s.0.sid(), owner_id(s.0, rec.2[at.0].owner), s.0.uses_copy_stream()),
            at.1,
            held.0[at.0],
            left.0,
        ),
        at.1 is Replay ==> replay_covers_event(
            rec,
            at.0,
            owner_id(s.0, rec.2[at.0].owner),
            at.1,
            captures_of(s.0, rec.2[at.0].owner),
            held.0,
        ),
        forall|q: int| 0 <= q < held.0.len() ==> #[trigger] held.1[q] == held.0[q],
        left.0.len() <= left.1.len(),
        forall|q: int| 0 <= q < left.0.len() ==> #[trigger] left.1.get(q) == left.0.get(q),
    ensures
        entry_matches_event(
            k,
            rec,
            at.0,
            (s.1.sid(), owner_id(s.1, rec.2[at.0].owner), s.1.uses_copy_stream()),
            at.1,
            held.1[at.0],
            left.1,
        ),
        at.1 is Replay ==> replay_covers_event(
            rec,
            at.0,
            owner_id(s.1, rec.2[at.0].owner),
            at.1,
            captures_of(s.1, rec.2[at.0].owner),
            held.1,
        ),
{
    let (i, e) = at;
    let r = rec.2[i].owner;
    kept::lemma_same_owner_id(s.0, s.1, r);
    assert(held.1[i] == held.0[i]);
    assert(entry_matches_event(
        k,
        rec,
        i,
        (s.1.sid(), owner_id(s.1, r), s.1.uses_copy_stream()),
        e,
        held.1[i],
        left.1,
    )) by {
        reveal(entry_matches_event);
    }
    if e is Replay {
        assert(caps_grew(captures_of(s.0, r), captures_of(s.1, r))) by {
            reveal(caps_grew);
            reveal(same_handle);
        }
        lemma_says_longer(
            rec,
            i,
            owner_id(s.1, r),
            e,
            (captures_of(s.0, r), captures_of(s.1, r)),
            held,
        );
    }
}

/// **A replayed slice in the record's bookkeeping**: with the first `lo` events placed and their
/// entries saying what they hold, one replay of events `lo..hi` on GPU `x.0`, holding `x.3`, gives
/// both facts for `hi` events.
pub proof fn lemma_slice_replayed<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: (Sides<B>, Sides<B>, Sides<B>),
    placed: Seq<(LogOwner, nat)>,
    held: (Seq<HeldSets>, SlotBytesLeft, SlotBytesLeft),
    g: RunGraph<B>,
    x: (usize, Submission, int, HeldSets),
)
    requires
        placed_ok((s.0, s.1), rec.0, rec.2, placed, x.2),
        entries_match_events(k, rec, s.1, placed, (held.0, held.1)),
        events_in_order(rec.0, rec.2),
        x.0 < s.1.devices().len(),
        same_owners(s.1, s.2),
        one_entry_more((s.1, s.2), LogOwner::Device(x.0), x.1),
        g.of(s.2.devices()[x.0 as int].view()),
        run_of_record(rec, x.2, g.run(), s.2.devices()[x.0 as int].view().device),
        rec.2[x.2].owner == LogOwner::Device(x.0),
        keeps_after(rec.2, x.2, g.run().len(), g.before()),
        replays_run(x.1, g, run_refs(rec, x.2, g.run().len())),
        entry_waits(x.1) == waits_of(s.2.sid(), x.3.0, x.3.1),
        entry_known(x.1) == known_of(x.3.0, x.3.1),
        // A launch leaves nothing in a slot: what earlier events left stays.
        held.2.len() == x.2 + g.run().len(),
        forall|i: int| 0 <= i < x.2 ==> #[trigger] held.2.get(i) == held.1.get(i),
    ensures
        ({
            let n = g.run().len();
            let p2 = with_slice(
                placed,
                LogOwner::Device(x.0),
                log_of(s.1, LogOwner::Device(x.0)).len(),
                n,
            );
            &&& placed_ok((s.0, s.2), rec.0, rec.2, p2, x.2 + n)
            &&& entries_match_events(
                k,
                rec,
                s.2,
                p2,
                (held_sets_after_slice(held.0, x.3, n), held.2),
            )
        }),
{
    let (s0, s1, s2) = s;
    let (d, ent, lo, h) = x;
    let owner = LogOwner::Device(d);
    let v = s2.devices()[d as int].view();
    let run = g.run();
    let n = run.len();
    let at = log_of(s1, owner).len();
    let p2 = with_slice(placed, owner, at, n);
    let h2 = held_sets_after_slice(held.0, h, n);
    assert(n > 0 && lo + n <= rec.2.len() && 0 <= lo) by {
        reveal(run_of_record);
        reveal(run_shaped);
    }
    lemma_slice_says(rec, lo, g, v, ent, (held.0, h));
    assert forall|i: int| lo <= i < lo + n implies (#[trigger] rec.2[i]).owner == owner
        && rec.2[i].work is Launch by {
        reveal(run_of_record);
        assert(run[i - lo].ix == run[i - lo].ix);
    }
    lemma_slice_placed(s, rec.0, rec.2, placed, (owner, ent, lo, lo + n));
    assert forall|i: int| 0 <= i < p2.len() implies entry_matches_event(
        k,
        rec,
        i,
        (s2.sid(), owner_id(s2, rec.2[i].owner), s2.uses_copy_stream()),
        log_of(s2, (#[trigger] p2[i]).0)[p2[i].1 as int],
        h2[i],
        held.2,
    ) && (log_of(s2, p2[i].0)[p2[i].1 as int] is Replay ==> replay_covers_event(
        rec,
        i,
        owner_id(s2, rec.2[i].owner),
        log_of(s2, p2[i].0)[p2[i].1 as int],
        captures_of(s2, p2[i].0),
        h2,
    )) by {
        if i < lo {
            assert(p2[i] == placed[i] && h2[i] == held.0[i]);
            let r = placed[i].0;
            let e = log_of(s1, r)[placed[i].1 as int];
            assert(owner_in(s1, r) && r == rec.2[i].owner && placed[i].1 < log_of(s1, r).len());
            assert(log_of(s2, r)[placed[i].1 as int] == e);
            lemma_earlier_says(k, rec, (s1, s2), (i, e), (held.0, h2), (held.1, held.2));
        } else {
            assert(p2[i] == (owner, at) && h2[i] == h && rec.2[i].owner == owner);
            assert(log_of(s2, owner)[at as int] == ent);
            assert(ent is Replay && entry_stream(ent) == Some(
                queue_of(s1.uses_copy_stream(), rec.2[i].work),
            )) by {
                reveal(replays_run);
            }
            reveal(entry_matches_event);
        }
    }
}

} // verus!
