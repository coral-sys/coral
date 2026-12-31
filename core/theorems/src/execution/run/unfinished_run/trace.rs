//! The cut's trace: an op of invocations `0..=k` consults the same bytes when only the ops of
//! invocations `0..=k` are replayed. A dropped op (of a later invocation) that ran before a kept op
//! is neither before it in happens-before (happens-before points forward in submission order) nor
//! after it (the trace linearizes happens-before), so the two are unordered and
//! `unordered_invocations_disjoint` keeps the dropped op's stores off everything the kept op
//! consults.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::execution::run::unfinished_run::trace::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::trace::{kept, replay};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::serialization::order::lemma_path_key;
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

/// The memory before trace op `p` of `r`.
pub closed spec fn mem_before(r: Run, p: int) -> Mem {
    if p <= 0 {
        r.trace.mem0
    } else {
        r.trace.ops[p - 1].event.m1
    }
}

/// A dropped op that ran before a kept op is unordered with it.
proof fn lemma_dropped_unordered(d: Deployment, r: Run, k: nat, j: int, i: int)
    requires
        hb_forward(d, run_fences(r)),
        device_trace_ops_wf(d, r.trace),
        device_trace_linearizes_hb(d, r),
        0 <= j < i < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
        r.trace.ops[j].step > k,
    ensures
        unordered(d, r, j, i),
{
    let fences = run_fences(r);
    if hb(d, fences, r.trace, j, i) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == j && path.last() == i && (forall|q: int|
                0 <= q < path.len() ==> 0 <= #[trigger] path[q] < r.trace.ops.len()) && (forall|
                q: int,
            |
                #![trigger path[q]]
                0 <= q < path.len() - 1 ==> hb_edge(
                    d,
                    fences,
                    r.trace.ops[path[q]],
                    r.trace.ops[path[q + 1]],
                ));
        lemma_path_key(d, fences, r.trace, path, path.len() - 1);
    }
    if hb(d, fences, r.trace, i, j) {
        crate::execution::run::physical_safety::lemma_hb_forward(d, r, i, j);
    }
}

/// The replay of the kept ops among `0..p` agrees with `r`'s memory before op `p` on any byte set
/// `s` that no dropped op before `i` stores into (`p <= i`).
pub proof fn lemma_replay_agrees(r: Run, k: nat, s: ISet<Addr>, i: int, p: nat)
    requires
        device_trace_wf(r.trace),
        0 <= i < r.trace.ops.len(),
        p <= i,
        forall|j: int|
            0 <= j < i && #[trigger] r.trace.ops[j].step > k
                ==> r.trace.ops[j].event.stores.disjoint(s),
    ensures
        agree_on(
            replay(r, r.trace.mem0, kept_op_indices_below(r, k, p)),
            mem_before(r, p as int),
            s,
        ),
    decreases p,
{
    reveal(kept_op_indices_below);
    reveal(replay);
    if p > 0 {
        let q = (p - 1) as nat;
        lemma_replay_agrees(r, k, s, i, q);
        assert(r.trace.ops[q as int].event.m0 == mem_before(r, q as int));
        assert(same_outside(
            r.trace.ops[q as int].event.m0,
            r.trace.ops[q as int].event.m1,
            r.trace.ops[q as int].event.stores,
        ));
        if r.trace.ops[q as int].step <= k {
            assert(kept_op_indices_below(r, k, q).push(q as int).drop_last()
                =~= kept_op_indices_below(r, k, q));
            lemma_kept_step(
                replay(r, r.trace.mem0, kept_op_indices_below(r, k, q)),
                r.trace.ops[q as int].event,
                s,
            );
        } else {
            lemma_dropped_step(
                replay(r, r.trace.mem0, kept_op_indices_below(r, k, q)),
                r.trace.ops[q as int].event,
                s,
            );
        }
    }
}

/// A kept op's step: replaying its event keeps the agreement with the memory after it.
proof fn lemma_kept_step(prev: Mem, ev: EventExecution, s: ISet<Addr>)
    requires
        agree_on(prev, ev.m0, s),
        same_outside(ev.m0, ev.m1, ev.stores),
    ensures
        agree_on(apply(prev, ev), ev.m1, s),
{
    assert forall|x: Addr| #[trigger] s.contains(x) implies (apply(prev, ev).bytes.contains_key(x)
        <==> ev.m1.bytes.contains_key(x)) && (apply(prev, ev).bytes.contains_key(x) ==> apply(
        prev,
        ev,
    ).bytes[x] == ev.m1.bytes[x]) by {
        if !ev.stores.contains(x) {
            assert(ev.stores.complement().contains(x));
        }
    }
}

/// A dropped op's step: it stores none of `s`, so the agreement carries to the memory after it.
proof fn lemma_dropped_step(prev: Mem, ev: EventExecution, s: ISet<Addr>)
    requires
        agree_on(prev, ev.m0, s),
        same_outside(ev.m0, ev.m1, ev.stores),
        ev.stores.disjoint(s),
    ensures
        agree_on(prev, ev.m1, s),
{
    assert forall|x: Addr| #[trigger] s.contains(x) implies (prev.bytes.contains_key(x)
        <==> ev.m1.bytes.contains_key(x)) && (prev.bytes.contains_key(x) ==> prev.bytes[x]
        == ev.m1.bytes[x]) by {
        assert(!ev.stores.contains(x));
        assert(ev.stores.complement().contains(x));
    }
}

/// **A kept op consults the same bytes in the replay of the kept ops**: before trace op `i` of an
/// invocation in `0..=k`, the replay of the kept ops before it agrees with the memory op `i`
/// started from, on every byte it consults.
pub proof fn lemma_kept_start(d: Deployment, r: Run, k: nat, i: int)
    requires
// `device_trace_wf`, each start read off the op before: read forwards, it and the premises on order
// send the solver along the trace without end.

        r.trace.ops.len() > 0 ==> r.trace.ops[0].event.m0 == r.trace.mem0,
        forall|j: int|
            0 < j < r.trace.ops.len() ==> #[trigger] r.trace.ops[j].event.m0 == r.trace.ops[j
                - 1].event.m1,
        forall|j: int|
            0 <= j < r.trace.ops.len() ==> same_outside(
                #[trigger] r.trace.ops[j].event.m0,
                r.trace.ops[j].event.m1,
                r.trace.ops[j].event.stores,
            ),
        hb_forward(d, run_fences(r)),
        device_trace_ops_wf(d, r.trace),
        device_trace_linearizes_hb(d, r),
        unordered_invocations_disjoint(d, r),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
    ensures
        agree_on(
            replay(r, r.trace.mem0, kept_op_indices_below(r, k, i as nat)),
            r.trace.ops[i].event.m0,
            op_consults(d, r, i),
        ),
{
    assert(device_trace_wf(r.trace));
    let s = op_consults(d, r, i);
    assert forall|j: int|
        0 <= j < i && #[trigger] r.trace.ops[j].step
            > k implies r.trace.ops[j].event.stores.disjoint(s) by {
        lemma_dropped_unordered(d, r, k, j, i);
        assert(op_writes(d, r, j).disjoint(s));
    }
    lemma_replay_agrees(r, k, s, i, i as nat);
    if i > 0 {
        assert(r.trace.ops[i - 1].event.m1 == r.trace.ops[i].event.m0);
    }
}

// ---------------------------------------------------------------- The kept indices
/// Every kept index below `p` is a trace index of an invocation in `0..=k`, and they increase.
pub proof fn lemma_kept_elems(r: Run, k: nat, p: nat)
    requires
        p <= r.trace.ops.len(),
    ensures
        forall|t: int|
            0 <= t < kept_op_indices_below(r, k, p).len() ==> 0 <= #[trigger] kept_op_indices_below(
                r,
                k,
                p,
            )[t] < p && r.trace.ops[kept_op_indices_below(r, k, p)[t]].step <= k,
        forall|t: int, u: int|
            0 <= t < u < kept_op_indices_below(r, k, p).len() ==> #[trigger] kept_op_indices_below(
                r,
                k,
                p,
            )[t] < #[trigger] kept_op_indices_below(r, k, p)[u],
    decreases p,
{
    reveal(kept_op_indices_below);
    if p > 0 {
        lemma_kept_elems(r, k, (p - 1) as nat);
    }
}

/// The kept indices below `p` begin the kept indices below `n`, for `p <= n`.
pub proof fn lemma_kept_prefix(r: Run, k: nat, p: nat, n: nat)
    requires
        p <= n,
    ensures
        kept_op_indices_below(r, k, p).len() <= kept_op_indices_below(r, k, n).len(),
        kept_op_indices_below(r, k, n).take(kept_op_indices_below(r, k, p).len() as int)
            == kept_op_indices_below(r, k, p),
    decreases n,
{
    reveal(kept_op_indices_below);
    if p < n {
        lemma_kept_prefix(r, k, p, (n - 1) as nat);
        let a = kept_op_indices_below(r, k, (n - 1) as nat);
        let m = kept_op_indices_below(r, k, p).len() as int;
        if r.trace.ops[n - 1].step <= k {
            assert(a.push(n - 1).take(m) =~= a.take(m));
        }
    } else {
        assert(kept_op_indices_below(r, k, n).take(kept_op_indices_below(r, k, n).len() as int)
            =~= kept_op_indices_below(r, k, n));
    }
}

/// **Kept op `i` is kept index `t = kept_op_indices_below(i).len()`**, and the kept indices before
/// it are those below `i`.
pub proof fn lemma_kept_index(r: Run, k: nat, i: int, n: nat)
    requires
        0 <= i < n,
        r.trace.ops[i].step <= k,
    ensures
        kept_op_indices_below(r, k, i as nat).len() < kept_op_indices_below(r, k, n).len(),
        kept_op_indices_below(r, k, n)[kept_op_indices_below(r, k, i as nat).len() as int] == i,
        kept_op_indices_below(r, k, n).take(kept_op_indices_below(r, k, i as nat).len() as int)
            == kept_op_indices_below(r, k, i as nat),
{
    reveal(kept_op_indices_below);
    let t = kept_op_indices_below(r, k, i as nat).len() as int;
    lemma_kept_prefix(r, k, (i + 1) as nat, n);
    assert(kept_op_indices_below(r, k, (i + 1) as nat) == kept_op_indices_below(
        r,
        k,
        i as nat,
    ).push(i));
    let big = kept_op_indices_below(r, k, n);
    assert(big.take(t + 1) == kept_op_indices_below(r, k, i as nat).push(i));
    assert(big[t] == big.take(t + 1)[t]);
    assert(big.take(t) =~= big.take(t + 1).take(t));
    assert(kept_op_indices_below(r, k, i as nat).push(i).take(t) =~= kept_op_indices_below(
        r,
        k,
        i as nat,
    ));
}

/// Applying an event changes a memory only at its stores, and every stored byte is present after
/// (when the event's own memories say so).
pub proof fn lemma_apply_same_outside(m: Mem, e: EventExecution)
    requires
        same_outside(e.m0, e.m1, e.stores),
    ensures
        same_outside(m, apply(m, e), e.stores),
{
    assert forall|x: Addr| #[trigger] e.stores.complement().contains(x) implies (
    m.bytes.contains_key(x) <==> apply(m, e).bytes.contains_key(x)) && (m.bytes.contains_key(x)
        ==> m.bytes[x] == apply(m, e).bytes[x]) by {}
    assert forall|x: Addr| #[trigger] e.stores.contains(x) implies apply(m, e).bytes.contains_key(
        x,
    ) by {}
}

/// **The cut trace is well formed**: its ops run back to back from `r`'s first memory, each
/// changing memory only at its stores.
pub proof fn lemma_cut_device_trace_wf(r: Run, k: nat)
    requires
        device_trace_wf(r.trace),
    ensures
        device_trace_wf(cut_device_trace(r, k)),
{
    reveal(replay);
    reveal(cut_op);
    reveal(kept);
    reveal(cut_m0);
    reveal(cut_device_trace);
    let t = cut_device_trace(r, k);
    let kk = kept(r, k);
    lemma_kept_elems(r, k, r.trace.ops.len());
    if t.ops.len() > 0 {
        assert(kk.take(0) =~= Seq::<int>::empty());
    }
    assert forall|u: int| 0 <= u < t.ops.len() - 1 implies #[trigger] t.ops[u].event.m1 == t.ops[u
        + 1].event.m0 by {
        assert(kk.take(u + 1).drop_last() =~= kk.take(u));
        assert(kk.take(u + 1).last() == kk[u]);
    }
    assert forall|u: int| 0 <= u < t.ops.len() implies same_outside(
        #[trigger] t.ops[u].event.m0,
        t.ops[u].event.m1,
        t.ops[u].event.stores,
    ) by {
        let i = kk[u];
        assert(same_outside(
            r.trace.ops[i].event.m0,
            r.trace.ops[i].event.m1,
            r.trace.ops[i].event.stores,
        ));
        lemma_apply_same_outside(cut_m0(r, k, u), r.trace.ops[i].event);
    }
}

/// **Kept op `t` starts from the memory `r`'s op started from, on every byte it consults.**
pub proof fn lemma_cut_op_start(d: Deployment, r: Run, k: nat, t: int)
    requires
// `device_trace_wf`, each start read off the op before: read forwards, it and the premises on order
// send the solver along the trace without end.

        r.trace.ops.len() > 0 ==> r.trace.ops[0].event.m0 == r.trace.mem0,
        forall|j: int|
            0 < j < r.trace.ops.len() ==> #[trigger] r.trace.ops[j].event.m0 == r.trace.ops[j
                - 1].event.m1,
        forall|j: int|
            0 <= j < r.trace.ops.len() ==> same_outside(
                #[trigger] r.trace.ops[j].event.m0,
                r.trace.ops[j].event.m1,
                r.trace.ops[j].event.stores,
            ),
        hb_forward(d, run_fences(r)),
        device_trace_ops_wf(d, r.trace),
        device_trace_linearizes_hb(d, r),
        unordered_invocations_disjoint(d, r),
        0 <= t < cut_device_trace(r, k).ops.len(),
    ensures
        agree_on(
            cut_device_trace(r, k).ops[t].event.m0,
            r.trace.ops[kept(r, k)[t]].event.m0,
            op_consults(d, r, kept(r, k)[t]),
        ),
{
    reveal(cut_m0);
    reveal(cut_op);
    reveal(kept);
    reveal(cut_device_trace);
    let i = kept(r, k)[t];
    lemma_kept_elems(r, k, r.trace.ops.len());
    lemma_kept_index(r, k, i, r.trace.ops.len());
    lemma_kept_elems(r, k, i as nat);
    let ti = kept_op_indices_below(r, k, i as nat).len() as int;
    // The kept index of op i is t itself: the kept indices increase.
    assert(kept(r, k)[ti] == i);
    if ti != t {
        if ti < t {
            assert(kept(r, k)[ti] < kept(r, k)[t]);
        } else {
            assert(kept(r, k)[t] < kept(r, k)[ti]);
        }
    }
    lemma_kept_start(d, r, k, i);
}

/// **Kept op `t` of the cut is `r`'s op `kept(r, k)[t]`**, a trace op of an invocation in `0..=k`,
/// with the same names, calls, staged bytes, unfinished parts, loads and stores, ending in its
/// start memory with `r`'s op's stores applied.
pub proof fn lemma_cut_op(r: Run, k: nat, t: int)
    requires
        0 <= t < cut_device_trace(r, k).ops.len(),
    ensures
        cut_device_trace(r, k).ops.len() == kept(r, k).len(),
        0 <= kept(r, k)[t] < r.trace.ops.len(),
        r.trace.ops[kept(r, k)[t]].step <= k,
        ({
            let o = r.trace.ops[kept(r, k)[t]];
            let o2 = cut_device_trace(r, k).ops[t];
            &&& o2.step == o.step && o2.plan == o.plan && o2.unit == o.unit && o2.local == o.local
            &&& o2.sent == o.sent && o2.staged == o.staged && o2.unfinished == o.unfinished
            &&& o2.event.loads == o.event.loads && o2.event.stores == o.event.stores
            &&& o2.event.m1 == apply(o2.event.m0, o.event)
        }),
{
    reveal(cut_op);
    reveal(kept);
    reveal(cut_device_trace);
    lemma_kept_elems(r, k, r.trace.ops.len());
}

/// Applying two events with the same stores and the same stored bytes gives the same memory.
proof fn lemma_apply_same_stores(m: Mem, ev: EventExecution, ev2: EventExecution)
    requires
        ev.stores == ev2.stores,
        forall|x: Addr| #[trigger]
            ev.stores.contains(x) ==> (ev.m1.bytes.contains_key(x) <==> ev2.m1.bytes.contains_key(
                x,
            )) && (ev.m1.bytes.contains_key(x) ==> ev.m1.bytes[x] == ev2.m1.bytes[x]),
    ensures
        apply(m, ev) == apply(m, ev2),
{
    assert(apply(m, ev).bytes =~= apply(m, ev2).bytes);
}

/// **The cut's invocations replay its trace**: each kept op has `r`'s loads and stores and stores
/// `r`'s bytes.
pub proof fn lemma_cut_invocations_replay(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_replay_through(d, r, k),
    ensures
        invocations_replay(d, cut(r, k)),
{
    reveal(cut_device_trace);
    let c = cut(r, k);
    reveal(invocations_replay_through);
    lemma_cut_parts(r, k);
    assert(c.invocations[0] == r.invocations[0]);
    assert forall|t: int|
        #![trigger c.trace.ops[t]]
        0 <= t < c.trace.ops.len() && c.trace.ops[t].step < c.invocations.len()
            && c.trace.ops[t].unit < c.invocations[c.trace.ops[t].step as int].units.len()
            && c.trace.ops[t].local
            < c.invocations[c.trace.ops[t].step as int].units[c.trace.ops[t].unit as int].events.len() implies {
        let e =
            c.invocations[c.trace.ops[t].step as int].units[c.trace.ops[t].unit as int].events[c.trace.ops[t].local as int];
        &&& e.loads == c.trace.ops[t].event.loads
        &&& e.stores == c.trace.ops[t].event.stores
        &&& e.m1 == apply(e.m0, c.trace.ops[t].event)
    } by {
        lemma_cut_op(r, k, t);
        let i = kept(r, k)[t];
        let o = r.trace.ops[i];
        let o2 = c.trace.ops[t];
        assert(c.invocations[o.step as int] == r.invocations[o.step as int]);
        let e = r.invocations[o.step as int].units[o.unit as int].events[o.local as int];
        lemma_apply_same_stores(e.m0, o.event, o2.event);
    }
}

/// **The cut's trace meets the device's half and the host's half of a well-formed trace.**
pub proof fn lemma_cut_device_trace_wf_ok(d: Deployment, r: Run, k: nat)
    requires
        device_trace_wf(r.trace),
        forall|i: int|
            0 <= i < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).unfinished.subset_of(
                parts(d, r, op_ref(r.trace.ops[i])),
            ),
        k < r.invocations.len(),
    ensures
        device_trace_wf_ok(d, cut(r, k)),
        back_to_back(d, cut(r, k)),
        host_back_to_back(d, cut(r, k)),
{
    lemma_cut_parts(r, k);
    lemma_cut_device_trace_wf(r, k);
    reveal(back_to_back);
    reveal(host_back_to_back);
    reveal(unfinished_in_parts);
    let c = cut(r, k);
    assert forall|t: int| 0 <= t < c.trace.ops.len() implies (
    #[trigger] c.trace.ops[t]).unfinished.subset_of(parts(d, c, op_ref(c.trace.ops[t]))) by {
        lemma_cut_op(r, k, t);
        let i = kept(r, k)[t];
        assert(r.trace.ops[i].unfinished.subset_of(parts(d, r, op_ref(r.trace.ops[i]))));
        let e = op_ref(r.trace.ops[i]);
        assert(op_ref(c.trace.ops[t]) == e);
        assert(c.invocations[e.step as int] == r.invocations[e.step as int]);
        assert(parts(d, c, e) =~= parts(d, r, e));
    }
}

/// The kept index of trace op `i` (meaningful for an op of an invocation in `0..=k`).
pub closed spec fn kept_at(r: Run, k: nat, i: int) -> int {
    kept_op_indices_below(r, k, i as nat).len() as int
}

/// **Every op of an invocation in `0..=k` is kept**: it is op `kept_at(r, k, i)` of the cut.
pub proof fn lemma_kept_at(r: Run, k: nat, i: int)
    requires
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
    ensures
        0 <= kept_at(r, k, i) < cut_device_trace(r, k).ops.len(),
        kept(r, k)[kept_at(r, k, i)] == i,
{
    reveal(kept);
    reveal(cut_device_trace);
    lemma_kept_index(r, k, i, r.trace.ops.len());
}

/// The kept ops are in `r`'s order.
pub proof fn lemma_kept_order(r: Run, k: nat, t: int, t2: int)
    requires
        0 <= t < cut_device_trace(r, k).ops.len(),
        0 <= t2 < cut_device_trace(r, k).ops.len(),
    ensures
        (kept(r, k)[t] < kept(r, k)[t2]) == (t < t2),
        (kept(r, k)[t] == kept(r, k)[t2]) == (t == t2),
{
    reveal(kept);
    reveal(cut_device_trace);
    lemma_kept_elems(r, k, r.trace.ops.len());
    if t < t2 {
        assert(kept(r, k)[t] < kept(r, k)[t2]);
    } else if t2 < t {
        assert(kept(r, k)[t2] < kept(r, k)[t]);
    }
}

// ---------------------------------------------------------------- A run with nothing after
// invocation k
/// With every op of an invocation in `0..=k`, every op is kept.
proof fn lemma_kept_all(r: Run, k: nat, p: nat)
    requires
        p <= r.trace.ops.len(),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).step <= k,
    ensures
        kept_op_indices_below(r, k, p) == Seq::new(p, |i: int| i),
    decreases p,
{
    reveal(kept_op_indices_below);
    if p > 0 {
        lemma_kept_all(r, k, (p - 1) as nat);
        assert(r.trace.ops[p - 1].step <= k);
        assert(kept_op_indices_below(r, k, p) =~= Seq::new(p, |i: int| i));
    } else {
        assert(kept_op_indices_below(r, k, p) =~= Seq::new(p, |i: int| i));
    }
}

/// An op applied to its own start memory gives its own end memory.
proof fn lemma_apply_own(e: EventExecution)
    requires
        same_outside(e.m0, e.m1, e.stores),
    ensures
        apply(e.m0, e) == e.m1,
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    let a = apply(e.m0, e).bytes;
    let b = e.m1.bytes;
    assert forall|x: Addr| #[trigger] a.dom().contains(x) == b.dom().contains(x) by {
        if !e.stores.contains(x) {
            assert(e.stores.complement().contains(x));
        }
    }
    assert forall|x: Addr| a.dom().contains(x) implies #[trigger] a[x] == b[x] by {
        if !e.stores.contains(x) {
            assert(e.stores.complement().contains(x));
        }
    }
    assert(a.dom() =~= b.dom());
    vstd::imap::lemma_imap_ext_equal(a, b);
    assert(a =~= b);
}

/// Replaying the first `t` ops of a well-formed trace gives the memory before op `t`.
proof fn lemma_replay_all(r: Run, t: nat)
    requires
        device_trace_wf(r.trace),
        t <= r.trace.ops.len(),
    ensures
        replay(r, r.trace.mem0, Seq::new(t, |i: int| i)) == mem_before(r, t as int),
    decreases t,
{
    reveal(replay);
    if t > 0 {
        let ids = Seq::new(t, |i: int| i);
        assert(ids.drop_last() =~= Seq::new((t - 1) as nat, |i: int| i));
        lemma_replay_all(r, (t - 1) as nat);
        let e = r.trace.ops[t - 1].event;
        if t > 1 {
            assert(r.trace.ops[t - 2].event.m1 == r.trace.ops[(t - 2) + 1].event.m0);
        }
        assert(same_outside(r.trace.ops[t - 1].event.m0, e.m1, e.stores));
        lemma_apply_own(e);
    }
}

/// **A run cut after its last op's invocation keeps its trace**: with every op of an invocation in
/// `0..=k`, the cut trace is the trace.
pub proof fn lemma_cut_device_trace_whole(r: Run, k: nat)
    requires
        device_trace_wf(r.trace),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).step <= k,
    ensures
        cut_device_trace(r, k) == r.trace,
{
    reveal(kept);
    reveal(cut_m0);
    reveal(cut_op);
    reveal(cut_device_trace);
    let n = r.trace.ops.len();
    lemma_kept_all(r, k, n);
    assert forall|t: int| 0 <= t < n implies #[trigger] cut_op(r, k, t) == r.trace.ops[t] by {
        assert(kept(r, k).take(t) =~= Seq::new(t as nat, |i: int| i));
        lemma_replay_all(r, t as nat);
        let o = r.trace.ops[t];
        if t > 0 {
            assert(r.trace.ops[t - 1].event.m1 == r.trace.ops[(t - 1) + 1].event.m0);
        }
        assert(cut_m0(r, k, t) == o.event.m0);
        assert(same_outside(r.trace.ops[t].event.m0, o.event.m1, o.event.stores));
        lemma_apply_own(o.event);
    }
    assert(cut_device_trace(r, k).ops =~= r.trace.ops);
}

} // verus!
