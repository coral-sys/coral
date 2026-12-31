//! Two logged parts of different records that share a byte of a host's memory are joined by a part
//! path, one way or the other (`host_parts_ordered`). `host_cover`, which comes from the plans and
//! the binding, puts both on one slot or outbox. There are two cases.
//!
//! Both are on one log, a host's or a GPU's: all uses of a slot are on one queue
//! (`range_one_queue`), so the later entry's part waits for the earlier one's, also if the GPU has
//! a second queue for its copies.
//!
//! They are on two logs: one of the two writes, so the buffer history joins them (`range_waits`),
//! through the log of the earlier one and a host wait.
//!
//! Two copies on two GPUs share no host byte.
//!
//! This file proves a premise of the submission rules, so it uses none of the facts that rest on
//! those rules (`device_respects_waits`, `completion_reports_truthful`, `device_ran_logged_calls`,
//! `device_trace_wf_ok`, `device_safe`, `device_ok`): only the logs, the touches and the plans'
//! static facts.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::host_parts_ordered;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::{lemma_part_path_join, lemma_queue_path};
#[cfg(verus_keep_ghost)]
use super::slots_kept::one_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::parts::{
    log_on_queues, on_queues, logs_on_streams, occurrence_seen_by_log,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **The cover of each logged entry**: two logged parts of different records that share a host byte
/// used one slot or outbox, and if they are on two logs, one of them writes it. (On one log two may
/// read one place, and within one record two events may read one source.) This comes from the
/// plans' static facts and the binding: a part's host bytes lie in its own slot or outbox, or in
/// bytes that no op writes. Slots and outboxes of different GPUs do not overlap, by the check at
/// startup over the homes, slots and outboxes of all GPUs.
// verus-lint: allow(no-new-open-spec): opaque: the binding's and the plans' conclusion per entry; a proof reveals it
#[verifier::opaque]
pub open spec fn host_cover(d: Deployment, r: Run, t: Touches) -> bool {
    // Planted control: the cover does not say that one of the two writes. Verus refuses
    // lemma_host_parts_ordered, since the buffer history does not join two reads of one range.
    let one_writes = |a: Part, b: Part| t(a.0)->Some_0.writes || t(b.0)->Some_0.writes;
    forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && a.0.step != b.0.step
            && !host_bytes(d, r, a.0).disjoint(host_bytes(d, r, b.0)) ==> t(a.0) is Some && t(
            b.0,
        ) is Some && t(a.0)->Some_0.range == t(b.0)->Some_0.range && (a.1 != b.1 ==> one_writes(
            a,
            b,
        ))
}

/// A wait is a path of one step.
pub(super) proof fn lemma_path_one(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        waits_for(logs, a, b),
    ensures
        part_path(logs, a, b),
{
    let path = seq![a, b];
    assert(part_link(logs, path, 0));
    assert(path.len() >= 2 && path[0] == a && path.last() == b);
}

/// Case 1: two parts of different records on one log that used one slot are joined along the queue
/// of the slot's uses.
proof fn lemma_same_row(r: Run, t: Touches, a: Part, b: Part)
    requires
        range_one_queue(r.logs, t),
        part_logged(r.logs, a),
        part_logged(r.logs, b),
        t(a.0) is Some && t(b.0) is Some && t(a.0)->Some_0.range == t(b.0)->Some_0.range,
        a.1 == b.1,
        a.0 != b.0,
    ensures
        part_path(r.logs, a, b) || part_path(r.logs, b, a),
{
    reveal(part_logged);
    let x = a.1;
    let na = choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0);
    let nb = choose|n: int| #[trigger] logged(r.logs, b.1, n, b.0);
    assert(r.logs[x][na] is Op && entry_stream(r.logs[x][na]) == entry_stream(r.logs[x][nb])) by {
        reveal(range_one_queue);
    }
    if na == nb {
        reveal(entry_has);
        assert(a.0 == b.0);
    }
    if na < nb {
        lemma_queue_path(r.logs, x, (na, nb), a.0, b.0);
    } else {
        lemma_queue_path(r.logs, x, (nb, na), b.0, a.0);
    }
}

/// The host wait of a `occurrence_seen_by_log` gives a path from part `oa` to part `(e2, c)`, which
/// entry `nc` of `c`'s log holds. The path leads through an earlier entry of that log if that one
/// holds the wait.
proof fn lemma_seen_path(r: Run, oa: Part, c: DeviceId, nc: int, e2: EventRef)
    requires
        logs_on_streams(r),
        logged(r.logs, c, nc, e2),
        occurrence_seen_by_log(r.logs, oa.1, oa.0, c, nc),
    ensures
        part_path(r.logs, oa, (e2, c)),
{
    reveal(occurrence_seen_by_log);
    reveal(host_seen_wait);
    reveal(wait_kind);
    reveal(waits_for);
    let b = (e2, c);
    assert(logged(r.logs, b.1, nc, b.0));
    if exists|n0: int| 0 <= n0 < nc && #[trigger] entry_saw(r.logs[c][n0]).contains(oa.0) {
        let n0 = choose|n0: int| 0 <= n0 < nc && #[trigger] entry_saw(r.logs[c][n0]).contains(oa.0);
        assert(entry_saw(r.logs[b.1][n0]).contains(oa.0));
        assert(host_seen_wait(r.logs, oa, b));
        lemma_path_one(r.logs, oa, (e2, c));
    } else {
        let mc = choose|mc: int|
            0 <= mc <= nc && entry_stream(r.logs[c][mc]) == entry_stream(r.logs[c][nc])
                && #[trigger] entry_waits(r.logs[c][mc]).contains(Wait::HostObserved(oa.0, oa.1));
        if mc == nc {
            assert(entry_waits(r.logs[b.1][nc]).contains(Wait::HostObserved(oa.0, oa.1)));
            assert(host_seen_wait(r.logs, oa, b));
            lemma_path_one(r.logs, oa, (e2, c));
        } else {
            // The waiting entry holds an occurrence (a `Saw` has no waits), which waits for `oa`,
            // and `e2` follows it on `c`.
            reveal(logs_on_streams);
            reveal(log_on_queues);
            reveal(entry_has);
            assert(on_queues(r.logs[c][mc], true));
            let s = r.logs[c][mc];
            let e1 = match s {
                Submission::Op { at, .. } => at,
                Submission::Replay { launches, .. } => launches[0].0,
                Submission::Saw { .. } => e2,
            };
            assert(!(s is Saw));
            assert(logged(r.logs, c, mc, e1));
            let b1 = (e1, c);
            assert(logged(r.logs, b1.1, mc, b1.0) && entry_waits(r.logs[b1.1][mc]).contains(
                Wait::HostObserved(oa.0, oa.1),
            ));
            assert(host_seen_wait(r.logs, oa, b1));
            lemma_path_one(r.logs, oa, (e1, c));
            lemma_queue_path(r.logs, c, (mc, nc), e1, e2);
            lemma_part_path_join(r.logs, oa, (e1, c), (e2, c));
        }
    }
}

/// If two touched occurrences are joined and their parts are on two logs, a part path leads from
/// the earlier to the later.
proof fn lemma_joined_path(r: Run, hist: (Touches, SlotUses), a: Part, b: Part)
    requires
        logs_on_streams(r),
        one_entry(r.logs, hist.0, hist.1),
        joined_occurrences(r.logs, a.0, b.0),
        part_logged(r.logs, a),
        part_logged(r.logs, b),
        hist.0(a.0) is Some && hist.0(b.0) is Some,
        a.1 != b.1,
    ensures
        part_path(r.logs, a, b),
{
    let (t, uses) = hist;
    reveal(part_logged);
    reveal(one_entry);
    reveal(joined_occurrences);
    let na0 = choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0);
    let nb0 = choose|n: int| #[trigger] logged(r.logs, b.1, n, b.0);
    if exists|dev: DeviceId, n1: int, n2: int| #[trigger]
        logged(r.logs, dev, n1, a.0) && #[trigger] logged(r.logs, dev, n2, b.0) && entry_stream(
            r.logs[dev][n1],
        ) == entry_stream(r.logs[dev][n2]) {
        // One log holds both, so it is the log of each. But the two logs differ.
        let (dev, n1, n2) = choose|dev: DeviceId, n1: int, n2: int| #[trigger]
            logged(r.logs, dev, n1, a.0) && #[trigger] logged(r.logs, dev, n2, b.0);
        assert(dev == a.1 && dev == b.1);
    } else {
        let (aa, na, ma, o, c, nc) = choose|
            aa: DeviceId,
            na: int,
            ma: int,
            o: EventRef,
            c: DeviceId,
            nc: int,
        | #[trigger]
            logged(r.logs, aa, na, a.0) && #[trigger] logged(r.logs, c, nc, b.0)
                && #[trigger] logged(r.logs, aa, ma, o) && ((na < ma && entry_stream(r.logs[aa][na])
                == entry_stream(r.logs[aa][ma])) || o == a.0) && #[trigger] occurrence_seen_by_log(
                r.logs,
                aa,
                o,
                c,
                nc,
            );
        assert(aa == a.1 && c == b.1);
        lemma_seen_path(r, (o, aa), c, nc, b.0);
        if o != a.0 {
            lemma_queue_path(r.logs, aa, (na, ma), a.0, o);
            lemma_part_path_join(r.logs, a, (o, aa), b);
        }
    }
}

/// **`host_parts_ordered` follows from the buffer history**: from its waits (`range_waits`), one
/// queue for all uses of a slot (`range_one_queue`), one log per touched occurrence (`one_entry`),
/// and the cover of each logged entry (`host_cover`).
pub proof fn lemma_host_parts_ordered(d: Deployment, r: Run, hist: (Touches, SlotUses))
    requires
        range_waits(r.logs, hist.0) && range_one_queue(r.logs, hist.0),
        one_entry(r.logs, hist.0, hist.1),
        logs_on_streams(r),
        host_cover(d, r, hist.0),
    ensures
        host_parts_ordered(d, r),
{
    let t = hist.0;
    reveal(host_parts_ordered);
    assert forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && a.0.step != b.0.step && meet(
            d,
            r,
            a,
            b,
        ) && !host_bytes(d, r, a.0).disjoint(host_bytes(d, r, b.0)) implies part_path(r.logs, a, b)
        || part_path(r.logs, b, a) by {
        assert(t(a.0) is Some && t(b.0) is Some && t(a.0)->Some_0.range == t(b.0)->Some_0.range)
            by {
            reveal(host_cover);
        }
        if a.1 == b.1 {
            lemma_same_row(r, t, a, b);
        } else {
            reveal(host_cover);
            reveal(range_waits);
            if a.0.step < b.0.step {
                assert(joined_occurrences(r.logs, a.0, b.0));
                lemma_joined_path(r, hist, a, b);
            } else {
                assert(joined_occurrences(r.logs, b.0, a.0));
                lemma_joined_path(r, hist, b, a);
            }
        }
    }
}

} // verus!
