//! Ownership holds of the cut, and its invocations all ran to the end.
//!
//! Invocations `0..=k` of the cut are `r`'s, so they ran to the end as in `r`: their parts are
//! logged within the cut prefix, their ops are kept, and kept ops keep `r`'s unfinished parts. Two
//! kept ops that the cut leaves unordered are unordered in `r` too: a happens-before path in `r`
//! that ends at an op of an invocation in `0..=k` never leaves those invocations (same-invocation
//! edges keep the invocation, and fences point forward), and its fences are the cut's.
#[cfg(verus_keep_ghost)]
use super::logs::{lemma_cut_fences, lemma_cut_logged, lemma_logged_kept};
#[cfg(verus_keep_ghost)]
use super::trace::{kept_at, lemma_cut_op, lemma_cut_op_start, lemma_kept_at, lemma_kept_order};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::trace::kept;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::physical_safety::{lemma_event_moves, lemma_words_in_footprint};
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The invocations ran to the end
/// Every part of an event of the cut's invocations is logged in the cut.
proof fn lemma_cut_parts_logged(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        invocations_complete(d, r, k as int),
    ensures
        forall|k2: int, u: int, j: int, dev: DeviceId|
            0 <= k2 <= k && k2 < cut(r, k).invocations.len() && 0 <= u < cut(
                r,
                k,
            ).invocations[k2].units.len() && 0 <= j < cut(
                r,
                k,
            ).invocations[k2].units[u].events.len() && #[trigger] parts(
                d,
                cut(r, k),
                EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
            ).contains(dev) ==> exists|n: int| #[trigger]
                logged(
                    cut(r, k).logs,
                    dev,
                    n,
                    EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
                ),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_invocations_complete(d, r, k as int);
    assert forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 <= k && k2 < c.invocations.len() && 0 <= u < c.invocations[k2].units.len() && 0 <= j
            < c.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            c,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) implies exists|n: int| #[trigger]
        logged(c.logs, dev, n, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }) by {
        let e = EventRef { step: k2 as nat, unit: u as nat, local: j as nat };
        assert(c.invocations[k2] == r.invocations[k2]);
        lemma_cut_events(d, r, k, e);
        let n = choose|n: int| #[trigger] logged(r.logs, dev, n, e);
        lemma_logged_kept(d, r, k, dev, n, e);
        lemma_cut_logged(r, k, dev, n, e);
        assert(logged(c.logs, dev, n, e));
    }
}

/// Every event of the cut's invocations has an op in the cut trace.
proof fn lemma_cut_op_present(d: Deployment, r: Run, k: nat, k2: int, u: int, j: int)
    requires
        k < r.invocations.len(),
        invocations_complete(d, r, k as int),
        0 <= k2 <= k,
        0 <= u < r.invocations[k2].units.len(),
        0 <= j < r.invocations[k2].units[u].events.len(),
    ensures
        has_op(cut(r, k), k2, u, j),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_event_op(d, r, k as int, k2, u, j);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k2 && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j;
    lemma_kept_at(r, k, i);
    let t = kept_at(r, k, i);
    lemma_cut_op(r, k, t);
    assert(0 <= t < c.trace.ops.len() && c.trace.ops[t].step == k2 && c.trace.ops[t].unit == u
        && c.trace.ops[t].local == j);
    reveal(has_op);
}

/// Every op of the cut trace finished: it is a kept op, with `r`'s unfinished parts, of an
/// invocation in `0..=k`.
proof fn lemma_cut_ops_finished(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_complete(d, r, k as int),
    ensures
        forall|t: int|
            0 <= t < cut(r, k).trace.ops.len() && (#[trigger] cut(r, k).trace.ops[t]).step <= k
                ==> finished(cut(r, k).trace.ops[t]),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_invocations_complete(d, r, k as int);
    assert forall|t: int|
        0 <= t < c.trace.ops.len() && (#[trigger] c.trace.ops[t]).step <= k implies finished(
        c.trace.ops[t],
    ) by {
        lemma_cut_op(r, k, t);
        assert(finished(r.trace.ops[kept(r, k)[t]]));
    }
}

/// **The cut's invocations all ran to the end.**
proof fn lemma_cut_complete(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        invocations_complete(d, r, k as int),
    ensures
        invocations_complete(d, cut(r, k), cut(r, k).invocations.len() - 1),
{
    lemma_cut_parts(r, k);
    assert(cut(r, k).invocations.len() - 1 == k);
    let c = cut(r, k);
    lemma_cut_parts_logged(d, r, k);
    lemma_cut_ops_finished(d, r, k);
    reveal(invocations_complete);
    assert forall|k2: int, u: int, j: int|
        0 <= k2 <= c.invocations.len() - 1 && k2 < c.invocations.len() && 0 <= u
            < c.invocations[k2].units.len() && 0 <= j
            < c.invocations[k2].units[u].events.len() implies #[trigger] has_op(c, k2, u, j) by {
        assert(c.invocations[k2] == r.invocations[k2]);
        lemma_cut_op_present(d, r, k, k2, u, j);
    }
}

// ---------------------------------------------------------------- Happens-before among kept ops
/// Along a happens-before edge the invocation does not decrease: same-invocation edges keep it, and
/// fences point forward.
proof fn lemma_edge_step(d: Deployment, r: Run, a: DeviceOp, b: DeviceOp)
    requires
        hb_forward(d, run_fences(r)),
        hb_edge(d, run_fences(r), a, b),
    ensures
        a.step <= b.step,
{
    if run_fences(r).contains((op_ref(a), op_ref(b))) {
        assert(ref_lt(op_ref(a), op_ref(b)));
    }
}

/// Every op on a happens-before path of `r` is of an invocation no later than the path's last op.
proof fn lemma_path_steps(d: Deployment, r: Run, path: Seq<int>, m: int)
    requires
        hb_forward(d, run_fences(r)),
        path.len() >= 2,
        forall|q: int| 0 <= q < path.len() ==> 0 <= #[trigger] path[q] < r.trace.ops.len(),
        forall|q: int|
            #![trigger path[q]]
            0 <= q < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[q]],
                r.trace.ops[path[q + 1]],
            ),
        0 <= m < path.len(),
    ensures
        r.trace.ops[path[m]].step <= r.trace.ops[path.last()].step,
    decreases path.len() - m,
{
    if m < path.len() - 1 {
        lemma_path_steps(d, r, path, m + 1);
        lemma_edge_step(d, r, r.trace.ops[path[m]], r.trace.ops[path[m + 1]]);
    }
}

/// An edge of `r` between two kept ops, the second of an invocation in `0..=k`, is an edge of the
/// cut between their kept indices.
proof fn lemma_edge_kept(d: Deployment, r: Run, k: nat, x: int, y: int)
    requires
        submission_prefix_rules(d, r),
        0 <= x < r.trace.ops.len(),
        0 <= y < r.trace.ops.len(),
        r.trace.ops[x].step <= k,
        r.trace.ops[y].step <= k,
        hb_edge(d, run_fences(r), r.trace.ops[x], r.trace.ops[y]),
    ensures
        hb_edge(
            d,
            run_fences(cut(r, k)),
            cut_device_trace(r, k).ops[kept_at(r, k, x)],
            cut_device_trace(r, k).ops[kept_at(r, k, y)],
        ),
{
    lemma_kept_at(r, k, x);
    lemma_kept_at(r, k, y);
    let (tx, ty) = (kept_at(r, k, x), kept_at(r, k, y));
    lemma_cut_op(r, k, tx);
    lemma_cut_op(r, k, ty);
    let (a, b) = (r.trace.ops[x], r.trace.ops[y]);
    let (a2, b2) = (cut_device_trace(r, k).ops[tx], cut_device_trace(r, k).ops[ty]);
    assert(op_ref(a2) == op_ref(a) && op_ref(b2) == op_ref(b));
    lemma_cut_fences(d, r, k, op_ref(a), op_ref(b));
}

/// **A happens-before path of `r` ending at an op of an invocation in `0..=k` is a path of the
/// cut** between the kept indices of its ends.
proof fn lemma_hb_kept(d: Deployment, r: Run, k: nat, i: int, i2: int)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        r.trace.ops[i2].step <= k,
        hb(d, run_fences(r), r.trace, i, i2),
    ensures
        hb(d, run_fences(cut(r, k)), cut_device_trace(r, k), kept_at(r, k, i), kept_at(r, k, i2)),
{
    let fr = run_fences(r);
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|q: int|
            0 <= q < path.len() ==> 0 <= #[trigger] path[q] < r.trace.ops.len()) && (forall|q: int|
            #![trigger path[q]]
            0 <= q < path.len() - 1 ==> hb_edge(
                d,
                fr,
                r.trace.ops[path[q]],
                r.trace.ops[path[q + 1]],
            ));
    assert forall|q: int| 0 <= q < path.len() implies r.trace.ops[#[trigger] path[q]].step <= k by {
        lemma_path_steps(d, r, path, q);
    }
    let kp = Seq::new(path.len(), |q: int| kept_at(r, k, path[q]));
    let ct = cut_device_trace(r, k);
    assert forall|q: int| 0 <= q < kp.len() implies 0 <= #[trigger] kp[q] < ct.ops.len() by {
        assert(r.trace.ops[path[q]].step <= k);
        lemma_kept_at(r, k, path[q]);
    }
    assert forall|q: int| #![trigger kp[q]] 0 <= q < kp.len() - 1 implies hb_edge(
        d,
        run_fences(cut(r, k)),
        ct.ops[kp[q]],
        ct.ops[kp[q + 1]],
    ) by {
        assert(r.trace.ops[path[q]].step <= k);
        assert(r.trace.ops[path[q + 1]].step <= k);
        lemma_edge_kept(d, r, k, path[q], path[q + 1]);
    }
    assert(kp[0] == kept_at(r, k, i));
    assert(kp.last() == kept_at(r, k, i2));
    lemma_cut_parts(r, k);
}

/// The kept index of a kept op's trace index is the op itself.
proof fn lemma_kept_back(r: Run, k: nat, t: int)
    requires
        0 <= t < cut_device_trace(r, k).ops.len(),
    ensures
        0 <= kept(r, k)[t] < r.trace.ops.len(),
        r.trace.ops[kept(r, k)[t]].step <= k,
        kept_at(r, k, kept(r, k)[t]) == t,
{
    lemma_cut_op(r, k, t);
    let i = kept(r, k)[t];
    lemma_kept_at(r, k, i);
    lemma_kept_order(r, k, t, kept_at(r, k, i));
}

/// **Two kept ops the cut leaves unordered are unordered in `r`**, of one invocation or of two.
proof fn lemma_cut_ops_unordered(d: Deployment, r: Run, k: nat, t: int, t2: int)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
        0 <= t < cut(r, k).trace.ops.len(),
        0 <= t2 < cut(r, k).trace.ops.len(),
        ops_unordered(d, cut(r, k), t, t2),
    ensures
        ops_unordered(d, r, kept(r, k)[t], kept(r, k)[t2]),
{
    lemma_cut_parts(r, k);
    lemma_kept_back(r, k, t);
    lemma_kept_back(r, k, t2);
    let (i, i2) = (kept(r, k)[t], kept(r, k)[t2]);
    if hb(d, run_fences(r), r.trace, i, i2) {
        lemma_hb_kept(d, r, k, i, i2);
    }
    if hb(d, run_fences(r), r.trace, i2, i) {
        lemma_hb_kept(d, r, k, i2, i);
    }
}

/// Two kept ops of two invocations that the cut leaves unordered are unordered in `r`.
proof fn lemma_cut_unordered(d: Deployment, r: Run, k: nat, t: int, t2: int)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        hb_forward(d, run_fences(r)),
        0 <= t < cut(r, k).trace.ops.len(),
        0 <= t2 < cut(r, k).trace.ops.len(),
        unordered(d, cut(r, k), t, t2),
    ensures
        unordered(d, r, kept(r, k)[t], kept(r, k)[t2]),
{
    lemma_cut_parts(r, k);
    lemma_cut_op(r, k, t);
    lemma_cut_op(r, k, t2);
    assert(t != t2);
    lemma_cut_ops_unordered(d, r, k, t, t2);
}

/// Facts whose bytes lie in `cs` name no other bytes over a memory that agrees on `cs`.
proof fn lemma_asserts_move(m: Mem, m2: Mem, args: Args, asks: Seq<MemAssert>, cs: ISet<Addr>)
    requires
        agree_on(m, m2, cs),
        forall|x: Addr| #[trigger] asserts_footprint(m, args, asks).contains(x) ==> cs.contains(x),
    ensures
        forall|x: Addr| #[trigger]
            asserts_footprint(m2, args, asks).contains(x) ==> asserts_footprint(
                m,
                args,
                asks,
            ).contains(x),
{
    assert forall|x: Addr| #[trigger]
        asserts_footprint(m2, args, asks).contains(x) implies asserts_footprint(
        m,
        args,
        asks,
    ).contains(x) by {
        let q = choose|q: int|
            0 <= q < asks.len() && #[trigger] footprint(m2, args, asks[q]).contains(x);
        assert forall|y: Addr| #[trigger]
            footprint(m, args, asks[q]).contains(y) implies cs.contains(y) by {
            assert(asserts_footprint(m, args, asks).contains(y));
        }
        lemma_footprint_agree(m, m2, args, asks[q]);
    }
}

/// An event over a memory that agrees on `cs` with the one it ran on leaves one that agrees there
/// with what it left.
proof fn lemma_applied_agree(m: Mem, e: EventExecution, cs: ISet<Addr>)
    requires
        agree_on(m, e.m0, cs) && same_outside(e.m0, e.m1, e.stores),
    ensures
        agree_on(e.m1, apply(m, e), cs),
{
    let m1 = apply(m, e);
    assert forall|x: Addr| #[trigger] cs.contains(x) implies (e.m1.bytes.contains_key(x)
        <==> m1.bytes.contains_key(x)) && (e.m1.bytes.contains_key(x) ==> e.m1.bytes[x]
        == m1.bytes[x]) by {
        if !e.stores.contains(x) {
            assert(e.stores.complement().contains(x));
        }
    }
}

/// An op of a trace stores nowhere but where its event says.
proof fn lemma_op_outside(t: DeviceTrace, i: int)
    requires
        device_trace_wf(t) && 0 <= i < t.ops.len(),
    ensures
        same_outside(t.ops[i].event.m0, t.ops[i].event.m1, t.ops[i].event.stores),
{
}

/// What an op consults has the bytes of its facts, of its reads and of the words that place its
/// writes.
proof fn lemma_consults_parts(d: Deployment, r: Run, i: int)
    ensures
        ({
            let o = r.trace.ops[i];
            let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
            let (args, cs) = (r.invocations[o.step as int].args, op_consults(d, r, i));
            &&& forall|x: Addr| #[trigger]
                asserts_footprint(o.event.m0, args, ae.int_pre).contains(x) ==> cs.contains(x)
            &&& forall|x: Addr| #[trigger]
                asserts_footprint(o.event.m1, args, ae.int_post).contains(x) ==> cs.contains(x)
            &&& forall|x: Addr| #[trigger]
                views_footprint(o.event.m0, args, ae.reads).contains(x) ==> cs.contains(x)
            &&& forall|x: Addr| #[trigger]
                views_index_words(args, ae.writes).contains(x) ==> cs.contains(x)
        }),
{
}

/// Memories that agree on `cs` agree on whatever lies in it.
proof fn lemma_agree_within(m: Mem, m2: Mem, s: ISet<Addr>, cs: ISet<Addr>)
    requires
        agree_on(m, m2, cs),
        forall|x: Addr| #[trigger] s.contains(x) ==> cs.contains(x),
    ensures
        agree_on(m, m2, s),
{
}

/// Op `t` of `c` is op `i` of `r` over a memory that agrees with its own on what it consults: then
/// it consults and writes nothing more. The two runs are any two, so that no rule of a trace is
/// read here: from op to op those send the solver along the trace without end.
proof fn lemma_consults_moved(d: Deployment, r: Run, c: Run, i: int, t: int)
    requires
        ({
            let (o, o2) = (r.trace.ops[i], c.trace.ops[t]);
            &&& o2.step == o.step && o2.plan == o.plan && o2.unit == o.unit && o2.local == o.local
                && c.invocations[o.step as int] == r.invocations[o.step as int]
            &&& o2.event.loads == o.event.loads && o2.event.stores == o.event.stores && o2.event.m1
                == apply(o2.event.m0, o.event)
            &&& agree_on(o2.event.m0, o.event.m0, op_consults(d, r, i)) && same_outside(
                o.event.m0,
                o.event.m1,
                o.event.stores,
            )
        }),
    ensures
        op_writes(d, c, t) == op_writes(d, r, i) && op_consults(d, c, t).subset_of(
            op_consults(d, r, i),
        ),
        contract_writes(d, c, t).subset_of(contract_writes(d, r, i)) && contract_consults(
            d,
            c,
            t,
        ).subset_of(contract_consults(d, r, i)),
{
    let (o, o2) = (r.trace.ops[i], c.trace.ops[t]);
    let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    let (args, cs) = (r.invocations[o.step as int].args, op_consults(d, r, i));
    lemma_consults_parts(d, r, i);
    lemma_asserts_move(o.event.m0, o2.event.m0, args, ae.int_pre, cs);
    lemma_applied_agree(o2.event.m0, o.event, cs);
    lemma_asserts_move(o.event.m1, o2.event.m1, args, ae.int_post, cs);
    lemma_words_in_footprint(o.event.m0, args, ae.reads);
    assert forall|x: Addr| #[trigger]
        views_index_words(args, ae.reads).contains(x) implies cs.contains(x) by {
        assert(views_footprint(o.event.m0, args, ae.reads).contains(x));
    }
    lemma_agree_within(o2.event.m0, o.event.m0, views_index_words(args, ae.reads), cs);
    lemma_agree_within(o2.event.m0, o.event.m0, views_index_words(args, ae.writes), cs);
    lemma_event_moves(o2.event.m0, o.event.m0, args, ae);
    assert(op_writes(d, c, t) == op_writes(d, r, i));
    assert(op_consults(d, c, t).subset_of(cs));
    assert(contract_writes(d, c, t).subset_of(contract_writes(d, r, i)));
    assert(contract_consults(d, c, t).subset_of(contract_consults(d, r, i)));
}

// ---------------------------------------------------------------- What a kept op consults
/// **A kept op consults nothing the run's op does not**: it starts from a memory that agrees with
/// the run's op on what that op consults, so its integer facts' footprints (fixed by agreement on
/// them) and its read views' footprints are within the run's; its loads, stores and write views'
/// index words are the run's. So its contract names no byte the run's op's does not, either.
proof fn lemma_cut_consults(d: Deployment, r: Run, k: nat, t: int)
    requires
        k < r.invocations.len(),
        device_trace_wf(r.trace),
        hb_forward(d, run_fences(r)),
        device_trace_ops_wf(d, r.trace),
        device_trace_linearizes_hb(d, r),
        unordered_invocations_disjoint(d, r),
        0 <= t < cut(r, k).trace.ops.len(),
    ensures
        op_writes(d, cut(r, k), t) == op_writes(d, r, kept(r, k)[t]),
        op_consults(d, cut(r, k), t).subset_of(op_consults(d, r, kept(r, k)[t])),
        contract_writes(d, cut(r, k), t).subset_of(contract_writes(d, r, kept(r, k)[t])),
        contract_consults(d, cut(r, k), t).subset_of(contract_consults(d, r, kept(r, k)[t])),
{
    let i = kept(r, k)[t];
    lemma_cut_parts(r, k);
    lemma_cut_op(r, k, t);
    lemma_cut_op_start(d, r, k, t);
    lemma_op_outside(r.trace, i);
    assert(cut(r, k).invocations[r.trace.ops[i].step as int]
        == r.invocations[r.trace.ops[i].step as int]);
    lemma_consults_moved(d, r, cut(r, k), i, t);
}

/// **Ownership holds of the cut**: two kept ops it leaves unordered are unordered in `r`, where the
/// one's stores miss all the other consults, and the cut ops store and consult no more.
proof fn lemma_cut_ownership(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        device_trace_wf(r.trace),
        hb_forward(d, run_fences(r)),
        device_trace_ops_wf(d, r.trace),
        device_trace_linearizes_hb(d, r),
        unordered_invocations_disjoint(d, r),
    ensures
        unordered_invocations_disjoint(d, cut(r, k)),
{
    reveal(cut);
    let c = cut(r, k);
    assert forall|t: int, t2: int|
        0 <= t < c.trace.ops.len() && 0 <= t2 < c.trace.ops.len() && #[trigger] unordered(
            d,
            c,
            t,
            t2,
        ) implies op_writes(d, c, t).disjoint(op_consults(d, c, t2)) by {
        lemma_cut_unordered(d, r, k, t, t2);
        lemma_kept_back(r, k, t);
        lemma_kept_back(r, k, t2);
        assert(unordered(d, r, kept(r, k)[t], kept(r, k)[t2]));
        lemma_cut_consults(d, r, k, t);
        lemma_cut_consults(d, r, k, t2);
    }
}

/// **No data race in the cut**: two kept ops it leaves unordered are unordered in `r`, where their
/// contracts do not meet, and the cut ops' contracts name no more.
proof fn lemma_cut_apart(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        device_trace_wf(r.trace),
        hb_forward(d, run_fences(r)),
        device_trace_ops_wf(d, r.trace),
        device_trace_linearizes_hb(d, r),
        unordered_invocations_disjoint(d, r),
        contracts_apart(d, r),
    ensures
        contracts_apart(d, cut(r, k)),
{
    let c = cut(r, k);
    reveal(contracts_apart);
    assert forall|t: int, t2: int|
        0 <= t < c.trace.ops.len() && 0 <= t2 < c.trace.ops.len() && #[trigger] ops_unordered(
            d,
            c,
            t,
            t2,
        ) implies contract_writes(d, c, t).disjoint(contract_consults(d, c, t2)) by {
        lemma_cut_ops_unordered(d, r, k, t, t2);
        lemma_cut_parts(r, k);
        lemma_kept_back(r, k, t);
        lemma_kept_back(r, k, t2);
        lemma_cut_consults(d, r, k, t);
        lemma_cut_consults(d, r, k, t2);
    }
}

// ---------------------------------------------------------------- The lemma
/// **Ownership and `contracts_apart` hold of the cut, and every invocation of it ran to the end.**
pub proof fn lemma_cut_owner(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        unordered_invocations_disjoint(d, cut(r, k)),
        contracts_apart(d, cut(r, k)),
        invocations_complete(d, cut(r, k), cut(r, k).invocations.len() - 1),
{
    lemma_unfinished(d, r, k);
    lemma_cut_complete(d, r, k);
    lemma_cut_ownership(d, r, k);
    lemma_cut_apart(d, r, k);
}

} // verus!
