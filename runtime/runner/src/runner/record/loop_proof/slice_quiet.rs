//! **The loop's host work after a replayed slice**: a slice is launches on one device, so it has no
//! host unit, upload or readback. No host moves, no staging slot moves, and the latest host `Done`
//! stays. So the five clauses that speak of host work, kept over the events before the slice, hold
//! over the slice too (`lemma_slice_quiet`), whether the replay succeeded or faulted with its entry
//! queued. After a success the events that follow may come next on their logs, with the same latest
//! `Done` and the slots' evidence still named (`lemma_slice_ready`). The controls at the end put a
//! host unit into the slice, another record's event into the entry, or one event too many into the
//! graph: a clause then fails.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
#[cfg(verus_keep_ghost)]
use super::super::event_lemmas::{lemma_sets_named_grow, lemma_slots_named_grow};
#[cfg(verus_keep_ghost)]
use super::super::replay_slice::{held_sets_after_slice, with_slice};
use super::*;
#[cfg(verus_keep_ghost)]
use crate::runner::graph::lemma_run_holds;
#[cfg(verus_keep_ghost)]
use crate::runner::held::{log_before, logs_extended};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::replay::{replays_run, RunGraph};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{entry_before, lemma_entry_before, lemma_log_before};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;

verus! {

/// `latest_end_origin` after a slice of `x.1` events at position `x.0`: the host units before it
/// kept their places and their logs.
pub proof fn lemma_slice_seen_from<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    seen: (Option<SeenEnd>, Option<SeenEnd>),
    x: (LogOwner, nat, nat),
)
    requires
        latest_end_origin(seen.0, ws, placed, s.0, placed.len() as int, seen.1),
        s.1.sid() == s.0.sid() && s.1.uses_copy_stream() == s.0.uses_copy_stream() && s.1.hosts()
            == s.0.hosts(),
        forall|j: int|
            0 <= j < placed.len() && (#[trigger] ws[j]).work is Host ==> ws[j].owner is Host,
    ensures
        latest_end_origin(
            seen.0,
            ws,
            with_slice(placed, x.0, x.1, x.2),
            s.1,
            (placed.len() + x.2) as int,
            seen.1,
        ),
{
    let p2 = with_slice(placed, x.0, x.1, x.2);
    if seen.1 != seen.0 {
        let dn = seen.1->0;
        let j = choose|j: int|
            #![trigger host_done_of(s.0, ws, placed, j)]
            0 <= j < placed.len() && j < placed.len() && ws[j].work is Host && dn.tokens()
                == host_done_of(s.0, ws, placed, j);
        assert(p2[j] == placed[j]);
        assert(host_done_of(s.1, ws, p2, j) == host_done_of(s.0, ws, placed, j));
    }
}

/// `seen_latest` after a slice with no host unit: the latest host unit is one before it, its place
/// and its log as they were.
pub proof fn lemma_slice_seen_latest<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    seen: Option<SeenEnd>,
    x: (LogOwner, nat, nat),
)
    requires
        seen_latest(s.0, ws, placed, placed.len() as int, seen),
        s.1.sid() == s.0.sid() && s.1.uses_copy_stream() == s.0.uses_copy_stream() && s.1.hosts()
            == s.0.hosts(),
        forall|j: int|
            0 <= j < placed.len() && (#[trigger] ws[j]).work is Host ==> ws[j].owner is Host,
        forall|j: int|
            placed.len() <= j < placed.len() + x.2 ==> !((#[trigger] ws[j]).work is Host),
    ensures
        seen_latest(s.1, ws, with_slice(placed, x.0, x.1, x.2), (placed.len() + x.2) as int, seen),
{
    let p2 = with_slice(placed, x.0, x.1, x.2);
    let (lo, hi) = (placed.len() as int, (placed.len() + x.2) as int);
    assert forall|j: int|
        #![trigger ws[j]]
        0 <= j < hi && ws[j].work is Host && (forall|j2: int|
            j < j2 < hi ==> !(#[trigger] ws[j2].work is Host)) implies (seen matches Some(dn)
        && exists|q: int|
        #![trigger log_of(s.1, ws[j].owner)[q]]
        p2[j].1 <= q < log_of(s.1, ws[j].owner).len() && dn.tokens() == entry_dones(
            s.1.sid(),
            owner_id(s.1, ws[j].owner),
            log_of(s.1, ws[j].owner)[q],
        )) by {
        assert(j < lo && p2[j] == placed[j]);
        assert(log_of(s.1, ws[j].owner) == log_of(s.0, ws[j].owner) && owner_id(s.1, ws[j].owner)
            == owner_id(s.0, ws[j].owner));
        let dn = seen->0;
        let q = choose|q: int|
            #![trigger log_of(s.0, ws[j].owner)[q]]
            placed[j].1 <= q < log_of(s.0, ws[j].owner).len() && dn.tokens() == entry_dones(
                s.0.sid(),
                owner_id(s.0, ws[j].owner),
                log_of(s.0, ws[j].owner)[q],
            );
        assert(log_of(s.1, ws[j].owner)[q] == log_of(s.0, ws[j].owner)[q]);
    }
}

/// `fills_pending` after a slice of `m` events with no host unit, which touched no slot: a fill
/// that no later fill or upload followed is one before the slice, and its slot, its bytes and its
/// evidence are as they were.
pub proof fn lemma_slice_fills_pending<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    left: (SlotBytesLeft, SlotBytesLeft),
    held: (Seq<HeldSets>, HeldSets),
    m: nat,
)
    requires
        fills_pending(sl, ws, left.0, held.0, held.0.len() as int),
        forall|i: int| 0 <= i < held.0.len() ==> #[trigger] left.1.get(i) == left.0.get(i),
        forall|j: int| held.0.len() <= j < held.0.len() + m ==> !((#[trigger] ws[j]).work is Host),
    ensures
        fills_pending(
            sl,
            ws,
            left.1,
            held_sets_after_slice(held.0, held.1, m),
            (held.0.len() + m) as int,
        ),
{
    reveal(fills_pending);
    let h2 = held_sets_after_slice(held.0, held.1, m);
    let (lo, hi) = (held.0.len() as int, (held.0.len() + m) as int);
    assert forall|f: int|
        0 <= f < hi && ws[f].work is Host && no_fill_since(
            ws,
            f,
            hi,
            ws[f].work->Host_dev,
        ) implies #[trigger] pending_at(sl, ws, left.1, h2, f) by {
        assert(f < lo);
        assert(no_fill_since(ws, f, lo, ws[f].work->Host_dev));
        assert(pending_at(sl, ws, left.0, held.0, f));
        assert(h2[f] == held.0[f] && left.1.get(f) == left.0.get(f));
    }
}

/// `opaque_ran_from` after a slice with no host unit: every host is as it was, and the slice's
/// places are no host unit's.
pub proof fn lemma_slice_ran_kept<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    left: (SlotBytesLeft, SlotBytesLeft),
    x: (LogOwner, nat, nat),
)
    requires
        opaque_ran_from(s.0, s.1, ws, placed, left.0),
        s.2.hosts() == s.1.hosts(),
        forall|i: int| 0 <= i < placed.len() ==> #[trigger] left.1.get(i) == left.0.get(i),
        forall|j: int|
            placed.len() <= j < placed.len() + x.2 ==> !((#[trigger] ws[j]).work is Host),
    ensures
        opaque_ran_from(s.0, s.2, ws, with_slice(placed, x.0, x.1, x.2), left.1),
{
    reveal(opaque_ran_from);
    let p2 = with_slice(placed, x.0, x.1, x.2);
    assert forall|i: int| #![trigger p2[i]] 0 <= i < p2.len() && ws[i].work is Host implies (
    p2[i].0 matches LogOwner::Host(j) && j < s.2.hosts().len() && p2[i].1
        < s.2.hosts()[j as int].ran().len() && s.2.hosts()[j as int].ran()[p2[i].1 as int] == (
    HostWorkEntry::Unit {
        src: ws[i].work->Host_from.range()@,
        from: ws[i].work->Host_from@,
        dst: ws[i].work->Host_dst@,
        after: left.1.get(i),
    })) by {
        assert(i < placed.len());
        assert(p2[i] == placed[i] && left.1.get(i) == left.0.get(i));
    }
}

/// Entry `ent`, a replay of record `rec`'s events from `lo` on, holds occurrences of those events
/// only.
proof fn lemma_slice_holds<B: Backend>(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    lo: int,
    dev: DeviceId,
    g: RunGraph<B>,
    ent: Submission,
)
    requires
        run_of_record(rec, lo, g.run(), dev),
        replays_run(ent, g, run_refs(rec, lo, g.run().len())),
    ensures
        ent is Replay,
        forall|o: EventRef| #[trigger]
            entry_has(ent, o) ==> exists|j: int|
                lo <= j < lo + g.run().len() && o == #[trigger] occurrence(rec.0, rec.2[j]),
{
    let at = run_refs(rec, lo, g.run().len());
    reveal(replays_run);
    assert(run_shaped(g.run())) by {
        reveal(run_of_record);
    }
    lemma_run_holds(ent, at, g.run());
    assert forall|o: EventRef| #[trigger] entry_has(ent, o) implies exists|j: int|
        lo <= j < lo + g.run().len() && o == #[trigger] occurrence(rec.0, rec.2[j]) by {
        let q = choose|q: int| 0 <= q < at.len() && #[trigger] at[q] == o;
        assert(o == occurrence(rec.0, rec.2[lo + q]));
    }
}

/// `next_kept` over a replay on device `x.0` whose entry `x.1` holds only occurrences before the
/// next record's start: that device's log gained the entry, every other log is as it was
/// (`Sides::replay`).
pub proof fn lemma_slice_next_kept<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: nat,
    x: (usize, Submission),
)
    requires
        next_kept(s.0, s.1, k),
        x.0 < s.1.devices().len() && s.2.devices().len() == s.1.devices().len(),
        s.2.hosts() == s.1.hosts(),
        forall|d2: int|
            0 <= d2 < s.1.devices().len() && d2 != x.0 ==> #[trigger] s.2.devices()[d2]
                == s.1.devices()[d2],
        run_log(s.2.devices()[x.0 as int].view()) == run_log(s.1.devices()[x.0 as int].view()).push(
            x.1,
        ),
        entry_before(x.1, record_start(k + 1)),
    ensures
        next_kept(s.0, s.2, k),
{
    reveal(next_kept);
    let e = record_start(k + 1);
    if all_before(s.0, e) {
        assert forall|d2: int| 0 <= d2 < s.2.devices().len() implies s.2.next_on_device(d2, e) by {
            assert(s.1.next_on_device(d2, e));
            if d2 == x.0 {
                lemma_before_push(run_log(s.1.devices()[d2].view()), x.1, e);
            } else {
                assert(s.2.devices()[d2] == s.1.devices()[d2]);
            }
        }
        assert forall|j: int| 0 <= j < s.2.hosts().len() implies s.2.next_on_host(j, e) by {
            assert(s.1.next_on_host(j, e));
        }
    }
}

/// **What the loop has before a slice**, with the first `placed.len()` events of the record done
/// (`s.0` the sides before the record, `s.1` now, `c` what the loop carries): the five clauses
/// about host work, what each event's call held, and that the record's works fit. Opaque: opened
/// together, clauses over all events of the record keep the solver busy without end when it looks
/// for a contradiction in them. `lemma_before_slice_at_start` shows a state that has them all.
#[verifier::opaque]
pub open spec fn loop_before_slice<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
) -> bool {
    &&& latest_end_origin(g.seen, g.rec.2, placed, s.1, placed.len() as int, c.out.seen@)
    &&& seen_latest(s.1, g.rec.2, placed, placed.len() as int, c.out.seen@)
    &&& fills_pending(sl, g.rec.2, c.out.left@, c.out.held@, placed.len() as int)
    &&& opaque_ran_from(s.0, s.1, g.rec.2, placed, c.out.left@)
    &&& next_kept(s.0, s.1, g.rec.0)
    &&& c.out.held@.len() == placed.len()
    &&& works_fit(g.rec.2, fit, s.1)
}

/// The clauses of `loop_before_slice` can hold together: they do at the first event of a record of
/// launches on one device.
proof fn lemma_before_slice_at_start<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
    fit: nat,
    d: usize,
)
    requires
        c.out.held@.len() == 0,
        c.out.seen@ == g.seen,
        d < s.devices().len(),
        forall|i: int|
            0 <= i < g.rec.2.len() ==> (#[trigger] g.rec.2[i]).work is Launch && g.rec.2[i].owner
                == LogOwner::Device(d),
    ensures
        loop_before_slice(g, (s, s), sl, c, Seq::empty(), fit),
{
    reveal(loop_before_slice);
    lemma_slots_start(sl, g.rec.2, c.out.left@, c.out.held@);
    lemma_ran_kept_start(s, g.rec.2, c.out.left@);
    lemma_next_kept_start(s, g.rec.0);
}

/// **A replayed slice leaves the loop's host work as it was**: with the first `placed.len()` events
/// of the record done (`s.0` the sides before the record, `s.1` now) and one replay of the events
/// after them on device `x.0` (`s.2` after it, graph `x.1`, entry `x.2`, holding `x.3`), the five
/// clauses about host work hold over the slice too. `c` is what the loop carries before and after:
/// the slice's events share what the call held, leave nothing in a slot, and no host unit's `Done`
/// is new. The slots are the same `sl` on both sides. It asks for the entry in the run log, not for
/// success, so a replay that faulted after it was queued has it too.
pub proof fn lemma_slice_quiet<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
    x: (usize, RunGraph<B>, Submission, HeldSets),
)
    requires
// The clauses over the events before the slice.

        loop_before_slice(g, (s.0, s.1), sl, c.0, placed, fit),
        // The slice (`runs_fit`) and its call (`Sides::replay`).
        x.0 < s.1.devices().len(),
        run_of_record(
            g.rec,
            placed.len() as int,
            x.1.run(),
            s.1.devices()[x.0 as int].view().device,
        ),
        s.2.sid() == s.1.sid() && s.2.uses_copy_stream() == s.1.uses_copy_stream() && s.2.hosts()
            == s.1.hosts() && s.2.devices().len() == s.1.devices().len(),
        forall|d2: int|
            0 <= d2 < s.1.devices().len() && d2 != x.0 ==> #[trigger] s.2.devices()[d2]
                == s.1.devices()[d2],
        run_log(s.2.devices()[x.0 as int].view()) == run_log(s.1.devices()[x.0 as int].view()).push(
            x.2,
        ),
        replays_run(x.2, x.1, run_refs(g.rec, placed.len() as int, x.1.run().len())),
        // What the loop carries after it.
        c.1.out.seen@ == c.0.out.seen@,
        c.1.out.held@ == held_sets_after_slice(c.0.out.held@, x.3, x.1.run().len()),
        forall|i: int|
            0 <= i < placed.len() ==> #[trigger] c.1.out.left@.get(i) == c.0.out.left@.get(i),
    ensures
        ({
            let n = x.1.run().len();
            let hi = (placed.len() + n) as int;
            let owner = LogOwner::Device(x.0);
            let p2 = with_slice(placed, owner, log_of(s.1, owner).len(), n);
            &&& latest_end_origin(g.seen, g.rec.2, p2, s.2, hi, c.1.out.seen@)
            &&& seen_latest(s.2, g.rec.2, p2, hi, c.1.out.seen@)
            &&& fills_pending(sl, g.rec.2, c.1.out.left@, c.1.out.held@, hi)
            &&& opaque_ran_from(s.0, s.2, g.rec.2, p2, c.1.out.left@)
            &&& next_kept(s.0, s.2, g.rec.0)
        }),
{
    reveal(loop_before_slice);
    let ws = g.rec.2;
    let n = x.1.run().len();
    let lo = placed.len() as int;
    let dev = s.1.devices()[x.0 as int].view().device;
    let owner = LogOwner::Device(x.0);
    let y = (owner, log_of(s.1, owner).len(), n);
    assert(lo + n <= ws.len() && forall|j: int|
        lo <= j < lo + n ==> !((#[trigger] ws[j]).work is Host)) by {
        reveal(run_of_record);
        assert forall|j: int| lo <= j < lo + n implies !((#[trigger] ws[j]).work is Host) by {
            assert(x.1.run()[j - lo].ix == x.1.run()[j - lo].ix);
        }
    }
    assert(forall|j: int| 0 <= j < lo && (#[trigger] ws[j]).work is Host ==> ws[j].owner is Host);
    lemma_slice_seen_from((s.1, s.2), ws, placed, (g.seen, c.0.out.seen@), y);
    lemma_slice_seen_latest((s.1, s.2), ws, placed, c.0.out.seen@, y);
    lemma_slice_fills_pending(sl, ws, (c.0.out.left@, c.1.out.left@), (c.0.out.held@, x.3), n);
    lemma_slice_ran_kept(s, ws, placed, (c.0.out.left@, c.1.out.left@), y);
    lemma_slice_holds(g.rec, lo, dev, x.1, x.2);
    lemma_entry_before(x.2, record_start(g.rec.0 + 1));
    lemma_slice_next_kept(s, g.rec.0, (x.0, x.2));
}

/// `ready_from` after a replay on device `x.0` of the events from `lo` on: a later event on that
/// device has a later occurrence than each one the entry holds, and every other log is as it was.
proof fn lemma_slice_ready_from<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    lo: int,
    x: (usize, RunGraph<B>, Submission),
)
    requires
        ready_from(s.0, rec.0, rec.2, lo),
        events_in_order(rec.0, rec.2),
        x.0 < s.0.devices().len(),
        rec.2[lo].owner == LogOwner::Device(x.0),
        run_of_record(rec, lo, x.1.run(), s.0.devices()[x.0 as int].view().device),
        s.1.hosts() == s.0.hosts() && s.1.devices().len() == s.0.devices().len(),
        forall|d2: int|
            0 <= d2 < s.0.devices().len() && d2 != x.0 ==> #[trigger] s.1.devices()[d2]
                == s.0.devices()[d2],
        run_log(s.1.devices()[x.0 as int].view()) == run_log(s.0.devices()[x.0 as int].view()).push(
            x.2,
        ),
        replays_run(x.2, x.1, run_refs(rec, lo, x.1.run().len())),
    ensures
        ready_from(s.1, rec.0, rec.2, lo + x.1.run().len()),
{
    let (k, ws) = (rec.0, rec.2);
    let hi = lo + x.1.run().len();
    lemma_slice_holds(rec, lo, s.0.devices()[x.0 as int].view().device, x.1, x.2);
    assert(0 <= lo && forall|j: int| lo <= j < hi ==> (#[trigger] ws[j]).owner == ws[lo].owner) by {
        reveal(run_of_record);
        assert forall|j: int| lo <= j < hi implies (#[trigger] ws[j]).owner == ws[lo].owner by {
            assert(x.1.run()[j - lo].ix == x.1.run()[j - lo].ix);
        }
    }
    assert forall|i2: int| hi <= i2 < ws.len() implies match (#[trigger] ws[i2]).owner {
        LogOwner::Device(d) => s.1.next_on_device(d as int, occurrence(k, ws[i2])),
        LogOwner::Host(j) => s.1.next_on_host(j as int, occurrence(k, ws[i2])),
    } by {
        let e = occurrence(k, ws[i2]);
        if let LogOwner::Device(d) = ws[i2].owner {
            assert(s.0.next_on_device(d as int, e));
            if d == x.0 {
                assert forall|o: EventRef| #[trigger] entry_has(x.2, o) implies ref_lt(o, e) by {
                    let j = choose|j: int| lo <= j < hi && o == #[trigger] occurrence(k, ws[j]);
                    assert(ws[j].owner == ws[i2].owner);
                }
                lemma_entry_before(x.2, e);
                lemma_before_push(run_log(s.0.devices()[d as int].view()), x.2, e);
            }
        }
    }
}

/// **The loop can go on after a replayed slice**: with event `lo` on device `x.0` next and one
/// replay of the events from `lo` on (`s.0` to `s.1`), every event after the slice may come next on
/// its log, the latest host `Done` suits each of them and the next record's start, and the evidence
/// in the slots is still named. No host unit ran, so the `Done` is the one before.
pub proof fn lemma_slice_ready<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    lo: int,
    sl: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    x: (usize, RunGraph<B>, Submission),
)
    requires
// The invariants before the slice.

        s.0.inv(),
        ready_from(s.0, rec.0, rec.2, lo),
        events_in_order(rec.0, rec.2),
        forall|i2: int|
            lo <= i2 < rec.2.len() ==> s.0.carry_ok(&c.0, occurrence(rec.0, #[trigger] rec.2[i2])),
        s.0.carry_ok(&c.0, record_start(rec.0 + 1)),
        slots_named(s.0, sl),
        // The slice (`runs_fit`) and its call (`Sides::replay`).
        x.0 < s.0.devices().len(),
        rec.2[lo].owner == LogOwner::Device(x.0),
        run_of_record(rec, lo, x.1.run(), s.0.devices()[x.0 as int].view().device),
        same_owners(s.0, s.1),
        s.1.hosts() == s.0.hosts(),
        forall|d2: int|
            0 <= d2 < s.0.devices().len() && d2 != x.0 ==> #[trigger] s.1.devices()[d2]
                == s.0.devices()[d2],
        run_log(s.1.devices()[x.0 as int].view()) == run_log(s.0.devices()[x.0 as int].view()).push(
            x.2,
        ),
        replays_run(x.2, x.1, run_refs(rec, lo, x.1.run().len())),
        c.1.out.seen@ == c.0.out.seen@,
    ensures
        ready_from(s.1, rec.0, rec.2, lo + x.1.run().len()),
        forall|i2: int|
            lo + x.1.run().len() <= i2 < rec.2.len() ==> s.1.carry_ok(
                &c.1,
                occurrence(rec.0, #[trigger] rec.2[i2]),
            ),
        s.1.carry_ok(&c.1, record_start(rec.0 + 1)),
        slots_named(s.1, sl),
        logs_extended(s.0.logs(), s.1.logs()),
{
    lemma_slice_ready_from(s, rec, lo, x);
    let d = x.0 as int;
    lemma_owner_id_same(s.0, s.1, LogOwner::Device(x.0));
    s.1.lemma_logs_dev(s.0, d);
    assert(logs_extended(s.0.logs(), s.1.logs())) by {
        reveal(logs_extended);
    }
    lemma_sets_named_grow(s.0, s.1, seen_sets(c.0.out.seen@));
    lemma_slots_named_grow(s.0, s.1, sl);
    assert forall|i2: int| lo + x.1.run().len() <= i2 < rec.2.len() implies s.1.carry_ok(
        &c.1,
        occurrence(rec.0, #[trigger] rec.2[i2]),
    ) by {
        assert(s.0.carry_ok(&c.0, occurrence(rec.0, rec.2[i2])));
    }
}

/// Events with a host unit among them are no slice.
proof fn lemma_host_unit_no_run(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    lo: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
    e: int,
)
    requires
        lo <= e < lo + run.len(),
        rec.2[e].work is Host,
    ensures
        !run_of_record(rec, lo, run, dev),
{
    reveal(run_of_record);
    if run_of_record(rec, lo, run, dev) {
        assert(run[e - lo].ix == run[e - lo].ix);
    }
}

/// **With a host unit in the slice `seen_latest` fails**: host unit `e` is the last one among the
/// events from `r.0` on, and the carried `Done` is of no entry of its owner at `e`'s place or
/// later. Such events are no slice, and the clause does not hold over them.
proof fn control_host_unit_not_seen<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    placed: Seq<(LogOwner, nat)>,
    seen: Option<SeenEnd>,
    r: (int, Seq<RunEvent>, DeviceId),
    e: int,
)
    requires
        0 <= r.0 <= e < r.0 + r.1.len(),
        rec.2[e].work is Host,
        forall|j: int| e < j < r.0 + r.1.len() ==> !((#[trigger] rec.2[j]).work is Host),
        seen matches Some(dn) ==> forall|q: int|
            placed[e].1 <= q < log_of(s, rec.2[e].owner).len() ==> dn.tokens() != entry_dones(
                s.sid(),
                owner_id(s, rec.2[e].owner),
                #[trigger] log_of(s, rec.2[e].owner)[q],
            ),
    ensures
        !run_of_record(rec, r.0, r.1, r.2),
        !seen_latest(s, rec.2, placed, r.0 + r.1.len(), seen),
{
    lemma_host_unit_no_run(rec, r.0, r.1, r.2, e);
    assert(rec.2[e] == rec.2[e]);
}

/// **A host unit in the slice loses `fills_pending`**: host unit `e` with no later fill or upload,
/// over slots whose top one does not hold what `e` left (no call of the slice wrote a slot).
proof fn control_host_unit_not_pending<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    left: SlotBytesLeft,
    held: Seq<HeldSets>,
    r: (int, Seq<RunEvent>, DeviceId),
    e: int,
)
    requires
        0 <= r.0 <= e < r.0 + r.1.len(),
        rec.2[e].work is Host,
        no_fill_since(rec.2, e, r.0 + r.1.len(), rec.2[e].work->Host_dev),
        B::slot(&sl[rec.2[e].work->Host_dev as int].stage@.last().slot).bytes != left.get(e),
    ensures
        !run_of_record(rec, r.0, r.1, r.2),
        !fills_pending(sl, rec.2, left, held, r.0 + r.1.len()),
{
    lemma_host_unit_no_run(rec, r.0, r.1, r.2, e);
    reveal(fills_pending);
    assert(!pending_at(sl, rec.2, left, held, e));
}

/// **A host unit in the slice loses `opaque_ran_from`**: placed with the slice, on a device's log,
/// it is no unit that a host ran.
proof fn control_host_unit_not_ran<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    placed: Seq<(LogOwner, nat)>,
    left: SlotBytesLeft,
    r: (Seq<RunEvent>, DeviceId),
    x: (usize, nat, int),
)
    requires
        placed.len() <= x.2 < placed.len() + r.0.len(),
        rec.2[x.2].work is Host,
    ensures
        !run_of_record(rec, placed.len() as int, r.0, r.1),
        !opaque_ran_from(
            s.0,
            s.1,
            rec.2,
            with_slice(placed, LogOwner::Device(x.0), x.1, r.0.len()),
            left,
        ),
{
    lemma_host_unit_no_run(rec, placed.len() as int, r.0, r.1, x.2);
    reveal(opaque_ran_from);
    assert(with_slice(placed, LogOwner::Device(x.0), x.1, r.0.len())[x.2] == (
        LogOwner::Device(x.0),
        x.1,
    ));
}

/// **An entry with a later record's event loses `next_kept`**: a replay that holds an occurrence
/// `o` not before the next record's start leaves no room for that record.
proof fn control_later_record_replayed<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    d: usize,
    n: int,
    o: EventRef,
)
    requires
        all_before(s.0, record_start(k + 1)),
        d < s.1.devices().len(),
        0 <= n < run_log(s.1.devices()[d as int].view()).len(),
        entry_has(run_log(s.1.devices()[d as int].view())[n], o),
        !ref_lt(o, record_start(k + 1)),
    ensures
        !next_kept(s.0, s.1, k),
{
    reveal(next_kept);
    if all_before(s.1, record_start(k + 1)) {
        assert(s.1.next_on_device(d as int, record_start(k + 1)));
        lemma_log_before(run_log(s.1.devices()[d as int].view()), record_start(k + 1));
        reveal(log_before);
    }
}

/// **A graph with one event too many loses `ready_from`**: if the entry already holds event `i2`,
/// counted as after the slice, that event may not come next on its log.
proof fn control_event_already_replayed<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    hi: int,
    i2: int,
    d: usize,
    n: int,
)
    requires
        hi <= i2 < ws.len(),
        ws[i2].owner == LogOwner::Device(d),
        d < s.devices().len(),
        0 <= n < run_log(s.devices()[d as int].view()).len(),
        entry_has(run_log(s.devices()[d as int].view())[n], occurrence(k, ws[i2])),
    ensures
        !ready_from(s, k, ws, hi),
{
    let e = occurrence(k, ws[i2]);
    if ready_from(s, k, ws, hi) {
        assert(ws[i2].owner == LogOwner::Device(d));
        assert(s.next_on_device(d as int, e));
        lemma_log_before(run_log(s.devices()[d as int].view()), e);
        reveal(log_before);
        assert(ref_lt(e, e));
    }
}

} // verus!
