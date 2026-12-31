//! The submitter's rules hold of the cut, last part: waits cover happens-before, waits are known,
//! waits point forward, ops name events, early parts keep apart.
//!
//! One fact carries most of them: a wait or a fence of `r` points forward in submission order, so a
//! chain of them that ends in an invocation in `0..=k` passes only through invocations in `0..=k`,
//! and the cut keeps exactly those waits and fences (`lemma_cut_waits_for`, `lemma_cut_fences`). So
//! a chain of fences or a part path of `r` into a kept part is one of the cut, and happens-before
//! in the cut is happens-before in `r` (the cut's fences are some of `r`'s). A wait of a kept entry
//! points into a part that entry holds, so it names an invocation in `0..=k`, and the tokens
//! backing it are kept. No early part is left: invocations `0..=k` ran to the end, so each of their
//! events has a trace op, and the cut keeps it.
#[cfg(verus_keep_ghost)]
use super::logs::{
    lemma_cut_complete, lemma_cut_fences, lemma_cut_knew, lemma_cut_knew_done, lemma_cut_logged,
    lemma_cut_part_path, lemma_entry_upto,
};
#[cfg(verus_keep_ghost)]
use super::trace::{kept_at, lemma_cut_op, lemma_kept_at, lemma_kept_order};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::trace::kept;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Kept ops
/// Trace op `i` of an invocation in `0..=k` is the cut's op `kept_at(r, k, i)`, with the same
/// occurrence.
proof fn lemma_cut_pos(r: Run, k: nat, i: int)
    requires
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
    ensures
        0 <= kept_at(r, k, i) < cut_device_trace(r, k).ops.len(),
        kept(r, k)[kept_at(r, k, i)] == i,
        op_ref(cut_device_trace(r, k).ops[kept_at(r, k, i)]) == op_ref(r.trace.ops[i]),
{
    lemma_kept_at(r, k, i);
    lemma_cut_op(r, k, kept_at(r, k, i));
}

/// At an invocation in `0..=k` the cut's event, participants, touched devices and host bytes are
/// `r`'s.
proof fn lemma_cut_event(d: Deployment, r: Run, k: nat, e: EventRef)
    requires
        k < r.invocations.len(),
        e.step <= k,
    ensures
        is_event(d, cut(r, k), e) == is_event(d, r, e),
        event_of(d, cut(r, k), e) == event_of(d, r, e),
        parts(d, cut(r, k), e) == parts(d, r, e),
        host_access_bytes(d, cut(r, k), e) == host_access_bytes(d, r, e),
        host_write_bytes(d, cut(r, k), e) == host_write_bytes(d, r, e),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    assert(c.invocations[e.step as int] == r.invocations[e.step as int]);
    assert(parts(d, c, e) =~= parts(d, r, e));
    reveal(host_access_bytes);
    assert(host_access_bytes(d, c, e) =~= host_access_bytes(d, r, e));
    reveal(host_write_bytes);
    assert(host_write_bytes(d, c, e) =~= host_write_bytes(d, r, e));
}

/// Two parts of invocations in `0..=k` need an order in the cut exactly when they do in `r`.
proof fn lemma_cut_order_meet(d: Deployment, r: Run, k: nat, a: Part, b: Part)
    requires
        k < r.invocations.len(),
        a.0.step <= k,
        b.0.step <= k,
    ensures
        order_meet(d, cut(r, k), a, b) == order_meet(d, r, a, b),
{
    let c = cut(r, k);
    lemma_cut_event(d, r, k, a.0);
    lemma_cut_event(d, r, k, b.0);
    assert(touches(d, c, a.0, a.1) =~= touches(d, r, a.0, a.1));
    assert(touches(d, c, b.0, b.1) =~= touches(d, r, b.0, b.1));
    reveal(order_meet);
}

// ---------------------------------------------------------------- Chains point forward
/// The run's fences are its submitted waits.
proof fn lemma_fences_are_waits(r: Run)
    ensures
        run_fences(r) == submitted_waits(r.logs),
{
    reveal(run_fences);
}

/// Along a chain of `r`'s fences, every occurrence is of an invocation no later than the last
/// one's.
proof fn lemma_chain_steps(r: Run, p: Seq<EventRef>, j: int)
    requires
        fences_forward(r),
        0 <= j < p.len(),
        forall|m: int| 0 <= m < p.len() - 1 ==> #[trigger] run_fences(r).contains((p[m], p[m + 1])),
    ensures
        p[j].step <= p.last().step,
    decreases p.len() - j,
{
    if j < p.len() - 1 {
        lemma_chain_steps(r, p, j + 1);
        assert(run_fences(r).contains((p[j], p[j + 1])));
    }
}

/// A direct happens-before edge between two ops of the cut is one between them in `r`.
proof fn lemma_hb_edge_back(d: Deployment, r: Run, k: nat, t: int, t2: int)
    requires
        submission_prefix_rules(d, r),
        0 <= t < cut_device_trace(r, k).ops.len(),
        0 <= t2 < cut_device_trace(r, k).ops.len(),
        hb_edge(
            d,
            run_fences(cut(r, k)),
            cut_device_trace(r, k).ops[t],
            cut_device_trace(r, k).ops[t2],
        ),
    ensures
        hb_edge(d, run_fences(r), r.trace.ops[kept(r, k)[t]], r.trace.ops[kept(r, k)[t2]]),
{
    lemma_cut_op(r, k, t);
    lemma_cut_op(r, k, t2);
    lemma_cut_fences(
        d,
        r,
        k,
        op_ref(cut_device_trace(r, k).ops[t]),
        op_ref(cut_device_trace(r, k).ops[t2]),
    );
}

/// **Happens-before between two ops of the cut is happens-before between them in `r`.**
pub proof fn lemma_cut_hb(d: Deployment, r: Run, k: nat, t: int, t2: int)
    requires
        submission_prefix_rules(d, r),
        hb(d, run_fences(cut(r, k)), cut_device_trace(r, k), t, t2),
    ensures
        0 <= t < cut_device_trace(r, k).ops.len(),
        0 <= t2 < cut_device_trace(r, k).ops.len(),
        hb(d, run_fences(r), r.trace, kept(r, k)[t], kept(r, k)[t2]),
{
    let ct = cut_device_trace(r, k);
    let fc = run_fences(cut(r, k));
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == t && path.last() == t2 && (forall|m: int|
            0 <= m < path.len() ==> 0 <= #[trigger] path[m] < ct.ops.len()) && (forall|m: int|
            #![trigger path[m]]
            0 <= m < path.len() - 1 ==> hb_edge(d, fc, ct.ops[path[m]], ct.ops[path[m + 1]]));
    assert(0 <= path[0] < ct.ops.len());
    assert(0 <= path[path.len() - 1] < ct.ops.len());
    let rp = path.map_values(|x: int| kept(r, k)[x]);
    assert forall|m: int| 0 <= m < rp.len() implies 0 <= #[trigger] rp[m] < r.trace.ops.len() by {
        assert(0 <= path[m] < ct.ops.len());
        lemma_cut_op(r, k, path[m]);
    }
    assert forall|m: int| #![trigger rp[m]] 0 <= m < rp.len() - 1 implies hb_edge(
        d,
        run_fences(r),
        r.trace.ops[rp[m]],
        r.trace.ops[rp[m + 1]],
    ) by {
        assert(hb_edge(d, fc, ct.ops[path[m]], ct.ops[path[m + 1]]));
        assert(0 <= path[m] < ct.ops.len());
        assert(0 <= path[m + 1] < ct.ops.len());
        lemma_hb_edge_back(d, r, k, path[m], path[m + 1]);
    }
    assert(rp[0] == kept(r, k)[t]);
    assert(rp.last() == kept(r, k)[t2]);
}

/// **A chain of `r`'s fences into an occurrence of an invocation in `0..=k` is one of the cut's**:
/// every occurrence on it is of such an invocation (fences point forward), so the cut keeps each of
/// its fences.
proof fn lemma_cut_fence_chain(d: Deployment, r: Run, k: nat, e1: EventRef, e2: EventRef)
    requires
        submission_prefix_rules(d, r),
        fences_forward(r),
        fence_chain(run_fences(r), e1, e2),
        e2.step <= k,
    ensures
        fence_chain(run_fences(cut(r, k)), e1, e2),
{
    reveal(fence_chain);
    let (fr, fc) = (run_fences(r), run_fences(cut(r, k)));
    let p = choose|p: Seq<EventRef>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == e1 && p.last() == e2 && forall|m: int|
            0 <= m < p.len() - 1 ==> #[trigger] fr.contains((p[m], p[m + 1]));
    assert forall|m: int| 0 <= m < p.len() - 1 implies #[trigger] fc.contains((p[m], p[m + 1])) by {
        assert(fr.contains((p[m], p[m + 1])));
        lemma_chain_steps(r, p, m + 1);
        lemma_cut_fences(d, r, k, p[m], p[m + 1]);
    }
    assert(p.len() >= 2 && p[0] == e1 && p.last() == e2);
}

// ---------------------------------------------------------------- waits_cover_hb
/// Every plan edge into a fully logged occurrence of the cut is in the cut's waits: it is one of
/// `r`'s.
proof fn lemma_cut_plan_edges(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        fences_forward(r),
        plan_edges_logged(d, r),
    ensures
        plan_edges_logged(d, cut(r, k)),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    reveal(plan_edges_logged);
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, c, e1, e2) && fully_logged(d, c, e2) implies fence_chain(
        run_fences(c),
        e1,
        e2,
    ) by {
        assert(e1.step <= k && e2.step <= k);
        lemma_cut_event(d, r, k, e1);
        lemma_cut_event(d, r, k, e2);
        assert(c.invocations[e2.step as int] == r.invocations[e2.step as int]);
        assert(plan_edge(d, r, e1, e2));
        lemma_cut_fully_logged(d, r, k, e2);
        lemma_cut_fence_chain(d, r, k, e1, e2);
    }
}

/// An occurrence that is fully logged in the cut is fully logged in `r`.
proof fn lemma_cut_fully_logged(d: Deployment, r: Run, k: nat, e: EventRef)
    requires
        k < r.invocations.len(),
        e.step <= k,
        fully_logged(d, cut(r, k), e),
    ensures
        fully_logged(d, r, e),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_cut_event(d, r, k, e);
    reveal(fully_logged);
    assert forall|dev: DeviceId| #[trigger] parts(d, r, e).contains(dev) implies exists|n: int|
     #[trigger]
        logged(r.logs, dev, n, e) by {
        assert(parts(d, c, e).contains(dev));
        let n = choose|n: int| #[trigger] logged(c.logs, dev, n, e);
        lemma_cut_logged(r, k, dev, n, e);
    }
}

/// A part the cut's logs hold is in `r`'s.
proof fn lemma_cut_part_logged(r: Run, k: nat, p: Part)
    requires
        part_logged(cut(r, k).logs, p),
    ensures
        part_logged(r.logs, p),
{
    reveal(part_logged);
    lemma_cut_parts(r, k);
    let n = choose|n: int| #[trigger] logged(cut(r, k).logs, p.1, n, p.0);
    lemma_cut_logged(r, k, p.1, n, p.0);
}

/// One pair of parts that the cut's happens-before orders and that needs an order has a part path
/// in the cut.
proof fn lemma_cut_parts_waited_at(
    d: Deployment,
    r: Run,
    k: nat,
    t: int,
    t2: int,
    d1: DeviceId,
    d2: DeviceId,
)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
        ordered_parts_have_waits(d, r),
        hb(d, submitted_waits(cut(r, k).logs), cut(r, k).trace, t, t2),
        parts(d, cut(r, k), op_ref(cut(r, k).trace.ops[t])).contains(d1),
        parts(d, cut(r, k), op_ref(cut(r, k).trace.ops[t2])).contains(d2),
        part_logged(cut(r, k).logs, (op_ref(cut(r, k).trace.ops[t]), d1)),
        part_logged(cut(r, k).logs, (op_ref(cut(r, k).trace.ops[t2]), d2)),
        order_meet(
            d,
            cut(r, k),
            (op_ref(cut(r, k).trace.ops[t]), d1),
            (op_ref(cut(r, k).trace.ops[t2]), d2),
        ),
    ensures
        part_path(
            cut(r, k).logs,
            (op_ref(cut(r, k).trace.ops[t]), d1),
            (op_ref(cut(r, k).trace.ops[t2]), d2),
        ),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_fences_are_waits(c);
    lemma_fences_are_waits(r);
    lemma_cut_hb(d, r, k, t, t2);
    lemma_cut_op(r, k, t);
    lemma_cut_op(r, k, t2);
    let i = kept(r, k)[t];
    let i2 = kept(r, k)[t2];
    let e1 = op_ref(r.trace.ops[i]);
    let e2 = op_ref(r.trace.ops[i2]);
    assert(op_ref(c.trace.ops[t]) == e1);
    assert(op_ref(c.trace.ops[t2]) == e2);
    lemma_cut_event(d, r, k, e1);
    lemma_cut_event(d, r, k, e2);
    lemma_cut_order_meet(d, r, k, (e1, d1), (e2, d2));
    reveal(ordered_parts_have_waits);
    assert(hb(d, submitted_waits(r.logs), r.trace, i, i2));
    lemma_cut_part_logged(r, k, (e1, d1));
    lemma_cut_part_logged(r, k, (e2, d2));
    assert(order_meet(d, r, (e1, d1), (e2, d2)));
    assert(part_path(r.logs, (e1, d1), (e2, d2)));
    lemma_cut_part_path(d, r, k, (e1, d1), (e2, d2));
}

/// Every pair of parts that the cut's happens-before orders and that needs an order has a part path
/// in the cut.
proof fn lemma_cut_parts_waited(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
        ordered_parts_have_waits(d, r),
    ensures
        ordered_parts_have_waits(d, cut(r, k)),
{
    let c = cut(r, k);
    assert forall|t: int, t2: int, d1: DeviceId, d2: DeviceId|
        0 <= t < c.trace.ops.len() && 0 <= t2 < c.trace.ops.len() && #[trigger] hb(
            d,
            submitted_waits(c.logs),
            c.trace,
            t,
            t2,
        ) && parts(d, c, op_ref(c.trace.ops[t])).contains(d1) && parts(
            d,
            c,
            op_ref(c.trace.ops[t2]),
        ).contains(d2) && part_logged(c.logs, (op_ref(c.trace.ops[t]), d1)) && part_logged(
            c.logs,
            (op_ref(c.trace.ops[t2]), d2),
        ) && #[trigger] order_meet(
            d,
            c,
            (op_ref(c.trace.ops[t]), d1),
            (op_ref(c.trace.ops[t2]), d2),
        ) implies part_path(
        c.logs,
        (op_ref(c.trace.ops[t]), d1),
        (op_ref(c.trace.ops[t2]), d2),
    ) by {
        lemma_cut_parts_waited_at(d, r, k, t, t2, d1, d2);
    }
    reveal(ordered_parts_have_waits);
}

/// **The cut's waits cover its happens-before.**
proof fn lemma_cut_waits_cover_hb(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
        fences_forward(r),
        waits_cover_hb(d, r),
    ensures
        waits_cover_hb(d, cut(r, k)),
{
    lemma_cut_plan_edges(d, r, k);
    lemma_cut_parts_waited(d, r, k);
}

/// The cut's device waits are backed by `Submitted` tokens.
proof fn lemma_cut_known_device(
    d: Deployment,
    r: Run,
    k: nat,
    dev: DeviceId,
    n: int,
    e: EventRef,
    x: DeviceId,
)
    requires
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
        waits_backed_by_tokens(d, r),
        cut(r, k).logs.contains_key(dev),
        0 <= n < cut(r, k).logs[dev].len(),
        entry_waits(cut(r, k).logs[dev][n]).contains(Wait::Device(e, x)),
    ensures
        exists|num: nat| #[trigger]
            knew(cut(r, k), dev, n, Know::Submitted(cut(r, k).sid, num, e, x)),
{
    lemma_cut_parts(r, k);
    lemma_cut_logs(r, k, dev);
    lemma_entry_upto(r.logs[dev][n], k);
    assert(entry_waits(r.logs[dev][n]).contains(Wait::Device(e, x)));
    reveal(waits_backed_by_tokens);
    let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Submitted(r.sid, num, e, x));
    lemma_cut_knew(r, k, dev, n, Know::Submitted(r.sid, num, e, x));
}

/// The cut's host-seen waits are backed by `Done` tokens.
proof fn lemma_cut_known_host(
    d: Deployment,
    r: Run,
    k: nat,
    dev: DeviceId,
    n: int,
    e: EventRef,
    x: DeviceId,
)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
        waits_backed_by_tokens(d, r),
        cut(r, k).logs.contains_key(dev),
        0 <= n < cut(r, k).logs[dev].len(),
        entry_waits(cut(r, k).logs[dev][n]).contains(Wait::HostObserved(e, x)),
    ensures
        if x == dev {
            knew_done(cut(r, k), dev, n, e, dev)
        } else {
            complete(d, cut(r, k), cut(r, k).sid, done_at(cut(r, k), dev, n), e)
        },
{
    lemma_cut_parts(r, k);
    lemma_cut_logs(r, k, dev);
    lemma_entry_upto(r.logs[dev][n], k);
    assert(entry_waits(r.logs[dev][n]).contains(Wait::HostObserved(e, x)));
    reveal(waits_backed_by_tokens);
    if x == dev {
        assert(knew_done(r, dev, n, e, dev));
        lemma_cut_knew_done(r, k, dev, n, e, dev);
    } else {
        assert(complete(d, r, r.sid, done_at(r, dev, n), e));
        lemma_cut_complete(d, r, k, dev, n, e);
    }
}

/// The occurrences of the cut's `Saw` entries are complete.
proof fn lemma_cut_known_saw(d: Deployment, r: Run, k: nat, dev: DeviceId, n: int, e: EventRef)
    requires
        k < r.invocations.len(),
        waits_backed_by_tokens(d, r),
        cut(r, k).logs.contains_key(dev),
        0 <= n < cut(r, k).logs[dev].len(),
        entry_saw(cut(r, k).logs[dev][n]).contains(e),
    ensures
        complete(d, cut(r, k), cut(r, k).sid, done_at(cut(r, k), dev, n), e),
{
    lemma_cut_parts(r, k);
    lemma_cut_logs(r, k, dev);
    lemma_entry_upto(r.logs[dev][n], k);
    let s = r.logs[dev][n];
    assert(entry_kept(s, k));
    reveal(entry_kept);
    assert(s is Saw);
    assert(e.step <= k);
    reveal(waits_backed_by_tokens);
    assert(complete(d, r, r.sid, done_at(r, dev, n), e));
    lemma_cut_complete(d, r, k, dev, n, e);
}

/// **Every wait of the cut is backed by a token its call held.**
proof fn lemma_cut_waits_known(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
        waits_backed_by_tokens(d, r),
    ensures
        waits_backed_by_tokens(d, cut(r, k)),
{
    let c = cut(r, k);
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId|
        c.logs.contains_key(dev) && 0 <= n < c.logs[dev].len() && #[trigger] entry_waits(
            c.logs[dev][n],
        ).contains(Wait::Device(e, x)) implies exists|num: nat| #[trigger]
        knew(c, dev, n, Know::Submitted(c.sid, num, e, x)) by {
        lemma_cut_known_device(d, r, k, dev, n, e, x);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId|
        c.logs.contains_key(dev) && 0 <= n < c.logs[dev].len() && #[trigger] entry_waits(
            c.logs[dev][n],
        ).contains(Wait::HostObserved(e, x)) implies (if x == dev {
        knew_done(c, dev, n, e, dev)
    } else {
        complete(d, c, c.sid, done_at(c, dev, n), e)
    }) by {
        lemma_cut_known_host(d, r, k, dev, n, e, x);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef|
        c.logs.contains_key(dev) && 0 <= n < c.logs[dev].len() && #[trigger] entry_saw(
            c.logs[dev][n],
        ).contains(e) implies complete(d, c, c.sid, done_at(c, dev, n), e) by {
        lemma_cut_known_saw(d, r, k, dev, n, e);
    }
    reveal(waits_backed_by_tokens);
}

// ---------------------------------------------------------------- fences_forward, ops_name_events,
// early_parts_apart
/// **The cut's waits point forward**: each is one of `r`'s.
proof fn lemma_cut_fences_forward(d: Deployment, r: Run, k: nat)
    requires
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
    ensures
        fences_forward(cut(r, k)),
{
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(cut(r, k)).contains((e, e2)) implies ref_lt(e, e2) by {
        lemma_cut_fences(d, r, k, e, e2);
    }
}

/// **Every op of the cut names an event of its invocation, with its plan, and no two name one**:
/// each is `r`'s op, kept indices increase, and invocations `0..=k` are `r`'s.
proof fn lemma_cut_ops_name_events(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        ops_name_events(cut(r, k)),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_ops_name_events(d, r);
    assert forall|t: int|
        #![trigger c.trace.ops[t]]
        0 <= t < c.trace.ops.len() implies c.trace.ops[t].step < c.invocations.len()
        && c.trace.ops[t].plan == c.invocations[c.trace.ops[t].step as int].plan
        && c.trace.ops[t].unit < c.invocations[c.trace.ops[t].step as int].units.len()
        && c.trace.ops[t].local
        < c.invocations[c.trace.ops[t].step as int].units[c.trace.ops[t].unit as int].events.len() by {
        lemma_cut_op(r, k, t);
        let o = r.trace.ops[kept(r, k)[t]];
        assert(c.invocations[o.step as int] == r.invocations[o.step as int]);
    }
    assert forall|t: int, t2: int| 0 <= t < t2 < c.trace.ops.len() implies (
    #[trigger] c.trace.ops[t]).step != (#[trigger] c.trace.ops[t2]).step || c.trace.ops[t].unit
        != c.trace.ops[t2].unit || c.trace.ops[t].local != c.trace.ops[t2].local by {
        lemma_cut_op(r, k, t);
        lemma_cut_op(r, k, t2);
        lemma_kept_order(r, k, t, t2);
        let i = kept(r, k)[t];
        let i2 = kept(r, k)[t2];
        assert(r.trace.ops[i].step != r.trace.ops[i2].step || r.trace.ops[i].unit
            != r.trace.ops[i2].unit || r.trace.ops[i].local != r.trace.ops[i2].local);
    }
    reveal(ops_name_events);
}

/// An event of the cut that a log holds has a trace op in the cut: invocations `0..=k` ran to the
/// end.
proof fn lemma_cut_op_present(d: Deployment, r: Run, k: nat, e: EventRef, x: DeviceId)
    requires
        k < r.invocations.len(),
        invocations_complete(d, r, k as int),
        part_logged(cut(r, k).logs, (e, x)),
        is_event(d, cut(r, k), e),
    ensures
        op_present(cut(r, k), e),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    reveal(part_logged);
    let n = choose|n: int| #[trigger] logged(c.logs, x, n, e);
    lemma_cut_logged(r, k, x, n, e);
    assert(c.invocations[e.step as int] == r.invocations[e.step as int]);
    let k2 = e.step as int;
    let u = e.unit as int;
    let j = e.local as int;
    lemma_event_op(d, r, k as int, k2, u, j);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k2 && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j;
    lemma_cut_pos(r, k, i);
    let t = kept_at(r, k, i);
    assert(op_ref(c.trace.ops[t]) == e);
    reveal(op_present);
}

/// **No early part is left in the cut**: every part the cut's logs hold of an event has that
/// event's op in the cut.
proof fn lemma_cut_early_parts(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_complete(d, r, k as int),
    ensures
        early_parts_apart(d, cut(r, k)),
{
    let c = cut(r, k);
    assert forall|e: EventRef, x: DeviceId| #[trigger]
        part_logged(c.logs, (e, x)) && is_event(d, c, e) implies op_present(c, e) by {
        lemma_cut_op_present(d, r, k, e, x);
    }
    reveal(early_parts_apart);
}

// ---------------------------------------------------------------- The lemma
/// **The cut's waits cover happens-before, are known and point forward; its ops name events; no
/// early part is left.**
pub proof fn lemma_run_prefix_waits_and_early_parts(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        waits_cover_hb(d, cut(r, k)),
        waits_backed_by_tokens(d, cut(r, k)),
        fences_forward(cut(r, k)),
        ops_name_events(cut(r, k)),
        early_parts_apart(d, cut(r, k)),
{
    lemma_unfinished(d, r, k);
    lemma_submission_prefix_rules(d, r);
    lemma_cut_waits_cover_hb(d, r, k);
    lemma_cut_waits_known(d, r, k);
    lemma_cut_fences_forward(d, r, k);
    lemma_cut_ops_name_events(d, r, k);
    lemma_cut_early_parts(d, r, k);
}

} // verus!
