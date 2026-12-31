//! **Physical safety at invocation level** (`lemma_invocation_physical`): once every op of
//! invocations `0..=k` has its integer precondition at its trace memory, every event of invocation
//! `k` met the physical half of its contract at INVOCATION memory, and the invocation's integer
//! exit facts hold at its exit.
//!
//! The ops ran on trace memory (`ops_event_ok`); the invocations replay their stores in submission
//! order. What an event may touch depends on memory only through its TABLES (its views' index
//! words), and its integer postcondition only through that fact's words, so `event_ok` moves to
//! invocation memory once the two memories agree on those bytes. They do
//! ([`lemma_physical_safety_agree`]), byte by byte: happens-before runs forward both in the trace
//! and in submission order, so when the writers of a byte are ordered by it, the byte's last writer
//! before the op is the same op in both orders.
//! - An op that writes another op's table byte is ordered with it ([`lemma_writer_side`]): in
//!   another invocation by `unordered_invocations_disjoint`, in the same invocation by
//!   `unordered_spare_index_words` (the writer's integer precondition only).
//! - Two writers of one byte are ordered ([`lemma_writers_ordered`]):
//!   `lemma_physical_safety_race_same_invocation` and
//!   `lemma_physical_safety_race_cross_invocation`.
//!
//! Data cells are not compared: two unordered events may each see an ownership word that gives them
//! the same page, so nothing is claimed of them here.
//!
//! The reaching-definitions check then gives the exit facts; its entry facts come from the startup
//! tables or, through `crate::execution::run::lemma_carry`, from an earlier invocation's exit.
#[cfg(verus_keep_ghost)]
use super::parts::*;
#[cfg(verus_keep_ghost)]
use super::holds::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::holds::*;
#[cfg(verus_keep_ghost)]
use super::race_same_record::{lemma_event_moves, lemma_ints_move};
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- what the premises say of one op
/// The integer precondition of every op of invocations `0..=k`.
pub open spec fn entry_facts_hold_through_invocation(d: Deployment, r: Run, k: int) -> bool {
    forall|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step <= k ==> op_entry_facts_hold(
            d,
            r,
            i,
        )
}

/// Event occurrence `e` exists in the invocations.
pub open spec fn ref_in(r: Run, e: EventRef) -> bool {
    &&& e.step < r.invocations.len()
    &&& e.unit < r.invocations[e.step as int].units.len()
    &&& e.local < r.invocations[e.step as int].units[e.unit as int].events.len()
}

/// The invocation's event `e`.
pub open spec fn recorded_event(r: Run, e: EventRef) -> EventExecution {
    r.invocations[e.step as int].units[e.unit as int].events[e.local as int]
}

pub open spec fn ref_at(r: Run, i: int) -> EventRef {
    op_ref(r.trace.ops[i])
}

/// The two memories hold the same byte, or none, at `x`.
pub open spec fn same_at(m0: Mem, m1: Mem, x: Addr) -> bool {
    &&& m0.bytes.contains_key(x) <==> m1.bytes.contains_key(x)
    &&& m0.bytes.contains_key(x) ==> m0.bytes[x] == m1.bytes[x]
}

pub open spec fn op_args(r: Run, i: int) -> Args {
    r.invocations[r.trace.ops[i].step as int].args
}

/// What the premises say of op `i`: its invocation event exists, its arguments fit its plan's
/// frame, and it met the physical half of its contract.
#[verifier::spinoff_prover]
pub proof fn lemma_op(d: Deployment, r: Run, i: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        ref_in(r, ref_at(r, i)),
        r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan,
        plan_event(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int, r.trace.ops[i].local as int),
        args_ok(d, r.trace.ops[i].plan, op_args(r, i)),
        event_ok(ev_of(d, r, i), op_args(r, i), r.trace.ops[i].event),
{
    reveal(physical_safety_premises);
    lemma_ops_name_events(d, r);
    assert(op_in_plan(d, r.trace.ops[i]));
    assert(invocation_args_ok(d, r.invocations[r.trace.ops[i].step as int]));
}

/// The invocation's copy of op `i` is the op's stores applied to its own start memory.
#[verifier::spinoff_prover]
proof fn lemma_op_rec(d: Deployment, r: Run, i: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        recorded_event(r, ref_at(r, i)).loads == r.trace.ops[i].event.loads,
        recorded_event(r, ref_at(r, i)).stores == r.trace.ops[i].event.stores,
        recorded_event(r, ref_at(r, i)).m1 == apply(
            recorded_event(r, ref_at(r, i)).m0,
            r.trace.ops[i].event,
        ),
{
    lemma_op(d, r, i);
    reveal(physical_safety_premises);
}

/// Every invocation event is some op's.
#[verifier::spinoff_prover]
pub proof fn lemma_ref_op(d: Deployment, r: Run, e: EventRef) -> (i: int)
    requires
        physical_safety_premises(d, r),
        ref_in(r, e),
    ensures
        0 <= i < r.trace.ops.len(),
        ref_at(r, i) == e,
{
    lemma_physical_safety_complete(d, r);
    let (k, u, j) = (e.step as int, e.unit as int, e.local as int);
    lemma_event_op(d, r, r.invocations.len() - 1, k, u, j);
    assert(r.invocations[k].units[u].events[j] == recorded_event(r, e));
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j;
    assert(ref_at(r, i) == e);
    i
}

pub proof fn lemma_same_ref(d: Deployment, r: Run, i: int, i2: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        ref_at(r, i) == ref_at(r, i2),
    ensures
        i == i2,
{
    lemma_physical_safety_rules(d, r);
    lemma_ops_name_events(d, r);
    if i < i2 {
        assert(r.trace.ops[i].step != r.trace.ops[i2].step || r.trace.ops[i].unit
            != r.trace.ops[i2].unit || r.trace.ops[i].local != r.trace.ops[i2].local);
    } else if i2 < i {
        assert(r.trace.ops[i2].step != r.trace.ops[i].step || r.trace.ops[i2].unit
            != r.trace.ops[i].unit || r.trace.ops[i2].local != r.trace.ops[i].local);
    }
}

// ---------------------------------------------------------------- one byte along the trace
/// An op that does not store `x` keeps it; the next op starts where this one ended.
proof fn lemma_device_trace_step(d: Deployment, r: Run, i: int, x: Addr)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        !r.trace.ops[i].event.stores.contains(x) ==> same_at(
            r.trace.ops[i].event.m0,
            r.trace.ops[i].event.m1,
            x,
        ),
        i + 1 < r.trace.ops.len() ==> r.trace.ops[i].event.m1 == r.trace.ops[i + 1].event.m0,
        r.trace.ops[i].event.stores.contains(x) ==> r.trace.ops[i].event.m1.bytes.contains_key(x),
{
    lemma_physical_safety_device_trace_wf(d, r);
    let e = r.trace.ops[i].event;
    assert(same_outside(
        r.trace.ops[i].event.m0,
        r.trace.ops[i].event.m1,
        r.trace.ops[i].event.stores,
    ));
    if !e.stores.contains(x) {
        assert(e.stores.complement().contains(x));
    }
}

/// The last op before `i` that stores `x` (-1 if none), and the byte op `i` starts with: that op's,
/// or the trace's first.
proof fn lemma_last_writer(d: Deployment, r: Run, i: int, x: Addr) -> (w: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        -1 <= w < i,
        w >= 0 ==> r.trace.ops[w].event.stores.contains(x) && same_at(
            r.trace.ops[w].event.m1,
            r.trace.ops[i].event.m0,
            x,
        ),
        w < 0 ==> same_at(r.trace.mem0, r.trace.ops[i].event.m0, x),
        forall|j: int| w < j < i ==> !(#[trigger] r.trace.ops[j]).event.stores.contains(x),
    decreases i,
{
    if i == 0 {
        assert(r.trace.ops[0].event.m0 == r.trace.mem0) by {
            reveal(physical_safety_premises);
        }
        -1
    } else {
        lemma_device_trace_step(d, r, i - 1, x);
        if r.trace.ops[i - 1].event.stores.contains(x) {
            i - 1
        } else {
            lemma_last_writer(d, r, i - 1, x)
        }
    }
}

// ---------------------------------------------------------------- one byte along the invocations
pub open spec fn is_first_event(e: EventRef) -> bool {
    e.step == 0 && e.unit == 0 && e.local == 0
}

/// The event submitted just before `e`.
pub open spec fn prev(r: Run, e: EventRef) -> EventRef {
    if e.local > 0 {
        EventRef { step: e.step, unit: e.unit, local: (e.local - 1) as nat }
    } else if e.unit > 0 {
        let u = (e.unit - 1) as nat;
        EventRef {
            step: e.step,
            unit: u,
            local: (r.invocations[e.step as int].units[u as int].events.len() - 1) as nat,
        }
    } else {
        let k = (e.step - 1) as nat;
        let u = (r.invocations[k as int].units.len() - 1) as nat;
        EventRef {
            step: k,
            unit: u,
            local: (r.invocations[k as int].units[u as int].events.len() - 1) as nat,
        }
    }
}

/// Invocation `k` has its plan's shape (its units chain, and each unit's events do) and arguments
/// that fit; the next invocation starts where it ends, and the trace starts at the first
/// invocation's entry.
pub proof fn lemma_shape(d: Deployment, r: Run, k: int)
    requires
        physical_safety_premises(d, r),
        0 <= k < r.invocations.len(),
    ensures
        invocation_shape_ok(d, r.invocations[k]),
        invocation_args_ok(d, r.invocations[k]),
        k + 1 < r.invocations.len() ==> invocation_exit(r.invocations[k]) == invocation_entry(
            r.invocations[k + 1],
        ),
        r.trace.mem0 == invocation_entry(r.invocations[0]),
{
    lemma_physical_safety_step_shape(d, r, k);
    lemma_physical_safety_step_args(d, r, k);
    lemma_physical_safety_start(d, r);
}

/// `prev(e)` exists and ends where `e` starts.
#[verifier::spinoff_prover]
proof fn lemma_prev(d: Deployment, r: Run, e: EventRef)
    requires
        physical_safety_premises(d, r),
        ref_in(r, e),
        !is_first_event(e),
    ensures
        ref_in(r, prev(r, e)),
        ref_lt(prev(r, e), e),
        recorded_event(r, prev(r, e)).m1 == recorded_event(r, e).m0,
{
    let k = e.step as int;
    lemma_shape(d, r, k);
    let st = r.invocations[k];
    let u = e.unit as int;
    assert(event_chain_ok(st.units[u]));
    if e.local > 0 {
        assert(st.units[u].events[e.local - 1].m1 == st.units[u].events[e.local - 1 + 1].m0);
    } else if u > 0 {
        assert(event_chain_ok(st.units[u - 1]));
        assert(exit(st.units[u - 1]) == entry(st.units[u - 1 + 1]));
    } else {
        lemma_shape(d, r, k - 1);
        let us = r.invocations[k - 1].units;
        assert(event_chain_ok(us[us.len() - 1]));
    }
}

/// Nothing is submitted between `prev(e)` and `e`.
proof fn lemma_prev_next(r: Run, e: EventRef, f: EventRef)
    requires
        !is_first_event(e),
        ref_in(r, f),
        ref_lt(f, e),
    ensures
        f == prev(r, e) || ref_lt(f, prev(r, e)),
{
}

/// An invocation event that does not store `x` keeps it.
proof fn lemma_rec_keeps(d: Deployment, r: Run, e: EventRef, x: Addr)
    requires
        physical_safety_premises(d, r),
        ref_in(r, e),
    ensures
        !recorded_event(r, e).stores.contains(x) ==> same_at(
            recorded_event(r, e).m0,
            recorded_event(r, e).m1,
            x,
        ),
{
    let i = lemma_ref_op(d, r, e);
    lemma_op_rec(d, r, i);
}

/// The byte `e` starts with is `w`'s, when nothing submitted between them stores it.
proof fn lemma_rec_from(d: Deployment, r: Run, w: EventRef, e: EventRef, x: Addr)
    requires
        physical_safety_premises(d, r),
        ref_in(r, w),
        ref_in(r, e),
        ref_lt(w, e),
        forall|f: EventRef| #[trigger]
            ref_in(r, f) && ref_lt(w, f) && ref_lt(f, e) ==> !recorded_event(r, f).stores.contains(
                x,
            ),
    ensures
        same_at(recorded_event(r, w).m1, recorded_event(r, e).m0, x),
    decreases e.step, e.unit, e.local,
{
    let p = prev(r, e);
    lemma_prev(d, r, e);
    lemma_prev_next(r, e, w);
    if p != w {
        lemma_rec_from(d, r, w, p, x);
        lemma_rec_keeps(d, r, p, x);
    }
}

/// The byte `e` starts with is the first memory's, when nothing submitted before it stores it.
proof fn lemma_rec_start(d: Deployment, r: Run, e: EventRef, x: Addr)
    requires
        physical_safety_premises(d, r),
        ref_in(r, e),
        forall|f: EventRef| #[trigger]
            ref_in(r, f) && ref_lt(f, e) ==> !recorded_event(r, f).stores.contains(x),
    ensures
        same_at(r.trace.mem0, recorded_event(r, e).m0, x),
    decreases e.step, e.unit, e.local,
{
    if is_first_event(e) {
        lemma_shape(d, r, 0);
    } else {
        let p = prev(r, e);
        lemma_prev(d, r, e);
        lemma_rec_start(d, r, p, x);
        lemma_rec_keeps(d, r, p, x);
    }
}

// ---------------------------------------------------------------- the two orders
/// Happens-before implies trace order and submission order.
pub proof fn lemma_hb_both(d: Deployment, r: Run, i: int, i2: int)
    requires
        physical_safety_premises(d, r),
        hb(d, run_fences(r), r.trace, i, i2),
    ensures
        i < i2,
        ref_lt(ref_at(r, i), ref_at(r, i2)),
{
    assert(device_trace_linearizes_hb(d, r) && plans_forward(d) && fences_forward(r)
        && device_trace_ops_wf(d, r.trace)) by {
        reveal(physical_safety_premises);
    }
    super::holds::lemma_hb_forward(d, r, i, i2);
    lemma_hb_submission(d, r, i, i2);
}

/// **Agreement at two points**: invocation memory before op `i`'s event and trace memory before op
/// `n` hold the same bytes on `s`, when (a) every writer of a byte of `s` is on the same side of
/// the two points, and (b) any two writers of one byte of `s` before op `n` are ordered by
/// happens-before.
pub proof fn lemma_physical_safety_agree(d: Deployment, r: Run, i: int, n: int, s: ISet<Addr>)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= n < r.trace.ops.len(),
        forall|w: int, x: Addr|
            0 <= w < r.trace.ops.len() && s.contains(x)
                && #[trigger] r.trace.ops[w].event.stores.contains(x) ==> (ref_lt(
                op_ref(r.trace.ops[w]),
                op_ref(r.trace.ops[i]),
            ) <==> w < n),
        forall|w1: int, w2: int, x: Addr|
            0 <= w1 < n && 0 <= w2 < n && w1 != w2 && s.contains(x)
                && #[trigger] r.trace.ops[w1].event.stores.contains(x)
                && #[trigger] r.trace.ops[w2].event.stores.contains(x) ==> hb(
                d,
                run_fences(r),
                r.trace,
                w1,
                w2,
            ) || hb(d, run_fences(r), r.trace, w2, w1),
    ensures
        agree_on(recorded_event(r, op_ref(r.trace.ops[i])).m0, r.trace.ops[n].event.m0, s),
{
    assert forall|x: Addr| #[trigger] s.contains(x) implies same_at(
        recorded_event(r, ref_at(r, i)).m0,
        r.trace.ops[n].event.m0,
        x,
    ) by {
        lemma_agree_byte(d, r, i, n, x);
    }
}

/// The same for one byte.
#[verifier::spinoff_prover]
proof fn lemma_agree_byte(d: Deployment, r: Run, i: int, n: int, x: Addr)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= n < r.trace.ops.len(),
        forall|w: int|
            0 <= w < r.trace.ops.len() && #[trigger] r.trace.ops[w].event.stores.contains(x) ==> (
            ref_lt(ref_at(r, w), ref_at(r, i)) <==> w < n),
        forall|w1: int, w2: int|
            0 <= w1 < n && 0 <= w2 < n && w1 != w2
                && #[trigger] r.trace.ops[w1].event.stores.contains(x)
                && #[trigger] r.trace.ops[w2].event.stores.contains(x) ==> hb(
                d,
                run_fences(r),
                r.trace,
                w1,
                w2,
            ) || hb(d, run_fences(r), r.trace, w2, w1),
    ensures
        same_at(recorded_event(r, ref_at(r, i)).m0, r.trace.ops[n].event.m0, x),
{
    let e = ref_at(r, i);
    lemma_op(d, r, i);
    let w = lemma_last_writer(d, r, n, x);
    if w < 0 {
        assert forall|f: EventRef| #[trigger] ref_in(r, f) && ref_lt(f, e) implies !recorded_event(
            r,
            f,
        ).stores.contains(x) by {
            let j = lemma_ref_op(d, r, f);
            lemma_op_rec(d, r, j);
            if r.trace.ops[j].event.stores.contains(x) {
                assert(j < n);
            }
        }
        lemma_rec_start(d, r, e, x);
    } else {
        let we = ref_at(r, w);
        lemma_op(d, r, w);
        lemma_op_rec(d, r, w);
        assert(ref_lt(we, e));
        assert forall|f: EventRef| #[trigger]
            ref_in(r, f) && ref_lt(we, f) && ref_lt(f, e) implies !recorded_event(
            r,
            f,
        ).stores.contains(x) by {
            let j = lemma_ref_op(d, r, f);
            lemma_op_rec(d, r, j);
            if r.trace.ops[j].event.stores.contains(x) {
                assert(j < n && j != w);
                if hb(d, run_fences(r), r.trace, j, w) {
                    lemma_hb_both(d, r, j, w);
                } else {
                    lemma_hb_both(d, r, w, j);
                }
            }
        }
        lemma_rec_from(d, r, we, e, x);
        assert(same_at(r.trace.ops[w].event.m1, recorded_event(r, we).m1, x));
    }
}

/// A direct edge is happens-before.
pub proof fn lemma_edge_hb(d: Deployment, r: Run, i: int, i2: int)
    requires
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let path = seq![i, i2];
    assert(path.len() == 2 && path[0] == i && path[1] == i2 && path.last() == i2);
}

// ---------------------------------------------------------------- an op's tables
/// The bytes on which `event_ok` of op `o` depends: its views' index words, and its integer
/// postcondition's words.
pub open spec fn op_words(d: Deployment, r: Run, o: int) -> ISet<Addr> {
    views_index_words(op_args(r, o), ev_of(d, r, o).reads).union(
        views_index_words(op_args(r, o), ev_of(d, r, o).writes),
    ).union(asserts_footprint(r.trace.ops[o].event.m1, op_args(r, o), ev_of(d, r, o).int_post))
}

/// A same-invocation op that writes one of `o`'s table bytes is ordered with `o`
/// (`unordered_spare_index_words`).
#[verifier::spinoff_prover]
proof fn lemma_writer_same_invocation(d: Deployment, r: Run, w: int, o: int, x: Addr)
    requires
        physical_safety_premises(d, r),
        0 <= w < r.trace.ops.len(),
        0 <= o < r.trace.ops.len(),
        w != o,
        r.trace.ops[w].step == r.trace.ops[o].step,
        op_entry_facts_hold(d, r, w),
        r.trace.ops[w].event.stores.contains(x),
        op_words(d, r, o).contains(x),
    ensures
        hb(d, run_fences(r), r.trace, w, o) || hb(d, run_fences(r), r.trace, o, w),
{
    let (a, b) = (r.trace.ops[w], r.trace.ops[o]);
    lemma_op(d, r, w);
    lemma_op(d, r, o);
    if a.unit == b.unit && a.local == b.local {
        lemma_same_ref(d, r, w, o);
    }
    let (q, u, j, u2, j2) = (a.plan, a.unit as int, a.local as int, b.unit as int, b.local as int);
    if plan_hb(d, q, u, j, u2, j2) {
        assert(hb_edge(d, run_fences(r), a, b));
        lemma_edge_hb(d, r, w, o);
    } else if plan_hb(d, q, u2, j2, u, j) {
        assert(hb_edge(d, run_fences(r), b, a));
        lemma_edge_hb(d, r, o, w);
    } else {
        assert(plan_accesses_safe(d) && plans_closed(d) && plans_have_contracts(d)) by {
            reveal(physical_safety_premises);
        }
        assert(plan_unordered(d, q, u, j, u2, j2));
        lemma_unordered_spare_index_words(
            d,
            q,
            op_args(r, w),
            u,
            j,
            u2,
            j2,
            a.event.m0,
            b.event.m1,
        );
        assert(views_write_bytes(a.event.m0, op_args(r, w), ev_of(d, r, w).writes).contains(x));
    }
}

/// A writer of one of `o`'s table bytes ran before `o` exactly when it was submitted before it.
proof fn lemma_writer_side(d: Deployment, r: Run, k: int, w: int, o: int, x: Addr)
    requires
        physical_safety_premises(d, r),
        entry_facts_hold_through_invocation(d, r, k),
        0 <= w < r.trace.ops.len(),
        0 <= o < r.trace.ops.len(),
        r.trace.ops[o].step <= k,
        r.trace.ops[w].event.stores.contains(x),
        op_words(d, r, o).contains(x),
    ensures
        ref_lt(ref_at(r, w), ref_at(r, o)) <==> w < o,
{
    if w != o {
        if r.trace.ops[w].step == r.trace.ops[o].step {
            assert(r.trace.ops[w].step <= k);
            lemma_writer_same_invocation(d, r, w, o, x);
        } else if !hb(d, run_fences(r), r.trace, w, o) && !hb(d, run_fences(r), r.trace, o, w) {
            assert(unordered(d, r, w, o));
            assert(unordered_invocations_disjoint(d, r)) by {
                reveal(physical_safety_premises);
            }
            lemma_words_consulted(d, r, o, x);
            assert(op_writes(d, r, w).disjoint(op_consults(d, r, o)));
            assert(op_writes(d, r, w).contains(x));
        }
        if hb(d, run_fences(r), r.trace, w, o) {
            lemma_hb_both(d, r, w, o);
        } else {
            lemma_hb_both(d, r, o, w);
        }
    }
}

/// An op consults its tables.
proof fn lemma_words_consulted(d: Deployment, r: Run, o: int, x: Addr)
    requires
        op_words(d, r, o).contains(x),
    ensures
        op_consults(d, r, o).contains(x),
{
    let (m, args, vs) = (r.trace.ops[o].event.m0, op_args(r, o), ev_of(d, r, o).reads);
    if views_index_words(args, vs).contains(x) {
        let v = choose|v: int|
            0 <= v < vs.len() && #[trigger] view_index_words(args, vs[v]).contains(x);
        assert(view_footprint(m, args, vs[v]).contains(x));
    }
}

/// Two ops of invocations `0..=k` that both store `x` are ordered by happens-before.
proof fn lemma_writers_ordered(d: Deployment, r: Run, k: int, i: int, i2: int, x: Addr)
    requires
        physical_safety_premises(d, r),
        entry_facts_hold_through_invocation(d, r, k),
        0 <= i < i2 < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
        r.trace.ops[i2].step <= k,
        r.trace.ops[i].event.stores.contains(x),
        r.trace.ops[i2].event.stores.contains(x),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let (a, b) = (r.trace.ops[i].event, r.trace.ops[i2].event);
    assert(a.stores.contains(x) && b.loads.union(b.stores).contains(x));
    assert(conflict(a, b));
    if r.trace.ops[i].step == r.trace.ops[i2].step {
        super::race_same_record::lemma_physical_safety_race_same_invocation(d, r, i, i2);
    } else {
        lemma_physical_safety_race_cross_invocation(d, r, i, i2);
    }
}

/// Op `o` and its invocation event start with the same bytes in `o`'s tables.
proof fn lemma_words_agree(d: Deployment, r: Run, k: int, o: int)
    requires
        physical_safety_premises(d, r),
        entry_facts_hold_through_invocation(d, r, k),
        0 <= o < r.trace.ops.len(),
        r.trace.ops[o].step <= k,
    ensures
        agree_on(recorded_event(r, ref_at(r, o)).m0, r.trace.ops[o].event.m0, op_words(d, r, o)),
{
    let s = op_words(d, r, o);
    assert forall|w: int, x: Addr|
        0 <= w < r.trace.ops.len() && s.contains(x)
            && #[trigger] r.trace.ops[w].event.stores.contains(x) implies (ref_lt(
        op_ref(r.trace.ops[w]),
        op_ref(r.trace.ops[o]),
    ) <==> w < o) by {
        lemma_writer_side(d, r, k, w, o, x);
    }
    assert forall|w1: int, w2: int, x: Addr|
        0 <= w1 < o && 0 <= w2 < o && w1 != w2 && s.contains(x)
            && #[trigger] r.trace.ops[w1].event.stores.contains(x)
            && #[trigger] r.trace.ops[w2].event.stores.contains(x) implies hb(
        d,
        run_fences(r),
        r.trace,
        w1,
        w2,
    ) || hb(d, run_fences(r), r.trace, w2, w1) by {
        lemma_writer_side(d, r, k, w1, o, x);
        lemma_writer_side(d, r, k, w2, o, x);
        if w1 < w2 {
            lemma_writers_ordered(d, r, k, w1, w2, x);
        } else {
            lemma_writers_ordered(d, r, k, w2, w1, x);
        }
    }
    lemma_physical_safety_agree(d, r, o, o, s);
}

// ---------------------------------------------------------------- event_ok at invocation memory
/// Op `o`'s invocation event met the physical half of its contract.
#[verifier::spinoff_prover]
proof fn lemma_event_at_invocation(d: Deployment, r: Run, k: int, o: int)
    requires
        physical_safety_premises(d, r),
        entry_facts_hold_through_invocation(d, r, k),
        0 <= o < r.trace.ops.len(),
        r.trace.ops[o].step <= k,
    ensures
        event_ok(ev_of(d, r, o), op_args(r, o), recorded_event(r, ref_at(r, o))),
{
    let (t, e, args, ae) = (
        r.trace.ops[o].event,
        recorded_event(r, ref_at(r, o)),
        op_args(r, o),
        ev_of(d, r, o),
    );
    lemma_op(d, r, o);
    lemma_op_rec(d, r, o);
    assert(op_entry_facts_hold(d, r, o));
    lemma_words_agree(d, r, k, o);
    let s = op_words(d, r, o);
    assert forall|x: Addr| #[trigger] s.contains(x) implies same_at(t.m0, e.m0, x) && same_at(
        t.m1,
        e.m1,
        x,
    ) by {
        lemma_device_trace_step(d, r, o, x);
    }
    assert forall|x: Addr| #[trigger]
        views_index_words(args, ae.reads).contains(x) implies s.contains(x) by {}
    assert forall|x: Addr| #[trigger]
        views_index_words(args, ae.writes).contains(x) implies s.contains(x) by {}
    assert forall|x: Addr| #[trigger]
        asserts_footprint(t.m1, args, ae.int_post).contains(x) implies s.contains(x) by {}
    lemma_event_moves(t.m0, e.m0, args, ae);
    lemma_ints_move(ae.int_post, t.m1, e.m1, args);
    assert forall|x: Addr| #[trigger] e.stores.contains(x) implies e.m1.bytes.contains_key(x) by {
        lemma_device_trace_step(d, r, o, x);
    }
    assert(same_outside(e.m0, e.m1, e.stores));
}

/// Every event of invocation `k`.
proof fn lemma_events(d: Deployment, r: Run, k: int)
    requires
        physical_safety_premises(d, r),
        entry_facts_hold_through_invocation(d, r, k),
        0 <= k < r.invocations.len(),
    ensures
        events_physical_ok(d, r.invocations[k]),
{
    let st = r.invocations[k];
    assert forall|u: int, j: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies event_ok(
        contract_of(d, st.plan, u).events[j],
        st.args,
        #[trigger] st.units[u].events[j],
    ) by {
        let e = EventRef { step: k as nat, unit: u as nat, local: j as nat };
        let o = lemma_ref_op(d, r, e);
        lemma_op(d, r, o);
        assert(r.trace.ops[o].step == k);
        lemma_event_at_invocation(d, r, k, o);
    }
}

// ---------------------------------------------------------------- integer facts across invocations
/// An integer fact reads no names, codecs or valuation.
proof fn lemma_int_fact(cx: CodecEnv, m: Mem, args: Args, names: Names, a: MemAssert, env: Env)
    requires
        !(a is Stores),
    ensures
        holds(cx, m, args, names, a, env) <==> int_fact_holds(m, args, a),
{
}

/// Exit fact `y` of invocation `j`, carried to entry fact `x` of invocation `k`.
#[verifier::spinoff_prover]
proof fn lemma_carried_from(d: Deployment, r: Run, j: int, y: int, k: int, x: int)
    requires
        physical_safety_premises(d, r),
        0 <= j < k < r.invocations.len(),
        0 <= y < exit_of(d, r, j).len(),
        0 <= x < entry_of(d, r, k).len(),
        !(entry_of(d, r, k)[x] is Stores),
        carried(d, r, j, y, k, x),
        int_exit_holds(d, r.invocations[j]),
    ensures
        int_fact_holds(
            invocation_entry(r.invocations[k]),
            r.invocations[k].args,
            entry_of(d, r, k)[x],
        ),
{
    let (sj, st) = (r.invocations[j], r.invocations[k]);
    let (a, b) = (exit_of(d, r, j)[y], entry_of(d, r, k)[x]);
    assert(a == b);
    assert(a == d.plans[sj.plan as int].exit[y]);
    lemma_int_fact(no_codecs(), invocation_exit(sj), sj.args, sj.names, a, IMap::empty());
    assert(run_wf(d, r) && device_trace_wf(r.trace) && device_trace_submits_ok(d, r)) by {
        reveal(physical_safety_premises);
    }
    lemma_carry(no_codecs(), d, r, j, y, k, x, IMap::empty());
    lemma_int_fact(no_codecs(), invocation_entry(st), st.args, st.names, b, IMap::empty());
}

/// Every integer entry fact of a later invocation is carried from an earlier one.
proof fn lemma_carry_source(d: Deployment, r: Run, k: int, x: int) -> (s: (int, int))
    requires
        physical_safety_premises(d, r),
        0 < k < r.invocations.len(),
        0 <= x < entry_of(d, r, k).len(),
        !(entry_of(d, r, k)[x] is Stores),
    ensures
        0 <= s.0 < k,
        0 <= s.1 < exit_of(d, r, s.0).len(),
        carried(d, r, s.0, s.1, k, x),
{
    assert(int_carry_ok(d, r)) by {
        reveal(physical_safety_premises);
    }
    assert(!(entry_of(d, r, k)[x] is Stores));
    choose|j: int, y: int|
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k, x)
}

/// Invocation `k`'s integer entry facts, given the earlier invocations' exit facts.
pub proof fn lemma_entry_facts(d: Deployment, r: Run, k: int)
    requires
        physical_safety_premises(d, r),
        0 <= k < r.invocations.len(),
        forall|j: int| 0 <= j < k ==> int_exit_holds(d, #[trigger] r.invocations[j]),
    ensures
        int_entry_holds(d, r.invocations[k]),
{
    let st = r.invocations[k];
    let en = d.plans[st.plan as int].entry;
    assert forall|x: int|
        0 <= x < en.len() && !((#[trigger] en[x]) is Stores) implies int_fact_holds(
        invocation_entry(st),
        st.args,
        en[x],
    ) by {
        assert(entry_of(d, r, k)[x] == en[x]);
        if k > 0 {
            let s = lemma_carry_source(d, r, k, x);
            assert(int_exit_holds(d, r.invocations[s.0]));
            lemma_carried_from(d, r, s.0, s.1, k, x);
        } else {
            assert(startup_ints_ok(d, r)) by {
                reveal(physical_safety_premises);
            }
        }
    }
}

pub proof fn lemma_exit_facts(d: Deployment, r: Run, k: int)
    requires
        physical_safety_premises(d, r),
        entry_facts_hold_through_invocation(d, r, k),
        0 <= k < r.invocations.len(),
    ensures
        int_exit_holds(d, r.invocations[k]),
    decreases k,
{
    assert forall|j: int| 0 <= j < k implies int_exit_holds(d, #[trigger] r.invocations[j]) by {
        assert(entry_facts_hold_through_invocation(d, r, j));
        lemma_exit_facts(d, r, j);
    }
    lemma_entry_facts(d, r, k);
    lemma_events(d, r, k);
    lemma_shape(d, r, k);
    assert(reaching_defs_int_ok(d)) by {
        reveal(physical_safety_premises);
    }
    assert(invocation_shape_ok(d, r.invocations[k]));
}

// ---------------------------------------------------------------- The lemma
/// What a finished invocation met, at its own memories: its units are its plan's, back to back,
/// over arguments that fit; every event met the physical half of its contract, its integer
/// precondition among it; and the plan's integer entry and exit facts held.
#[verifier::opaque]
pub open spec fn invocation_physical(d: Deployment, st: PlanInvocation) -> bool {
    &&& invocation_shape_ok(d, st)
    &&& invocation_args_ok(d, st)
    &&& events_physical_ok(d, st)
    &&& events_int_pre(d, st)
    &&& int_entry_holds(d, st)
    &&& int_exit_holds(d, st)
}

/// **Every invocation of a run that meets the premises of `lemma_physical_safety`**, read at
/// INVOCATION memory: its events met the physical half of their contracts, its integer entry and
/// exit facts held, and so did every event's integer precondition.
pub proof fn lemma_invocation_physical(d: Deployment, r: Run, k: int)
    requires
        seal_physical(d),
        run_wf(d, r),
        device_trace_ok(d, r),
        ops_in_events(d, r),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_ok(d, r),
        unordered_invocations_disjoint(d, r),
        0 <= k < r.invocations.len(),
    ensures
        invocation_physical(d, r.invocations[k]),
{
    lemma_ops_event_ok(d, r);
    lemma_device_trace_linearizes(d, r);
    lemma_device_trace_ops_wf(d, r);
    lemma_device_trace_wf(d, r);
    assert(physical_safety_premises(d, r)) by {
        reveal(physical_safety_premises);
    }
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step
            <= k implies op_entry_facts_hold(d, r, i) by {
        lemma_physical_safety_int_pre(d, r, i);
    }
    assert(entry_facts_hold_through_invocation(d, r, k));
    assert forall|j: int| 0 <= j < k implies int_exit_holds(d, #[trigger] r.invocations[j]) by {
        assert(entry_facts_hold_through_invocation(d, r, j));
        lemma_exit_facts(d, r, j);
    }
    lemma_entry_facts(d, r, k);
    lemma_exit_facts(d, r, k);
    lemma_events(d, r, k);
    lemma_shape(d, r, k);
    assert(reaching_defs_int_ok(d)) by {
        reveal(physical_safety_premises);
    }
    assert(invocation_shape_ok(d, r.invocations[k]));
    reveal(invocation_physical);
}

} // verus!
