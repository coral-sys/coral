//! **The entry case of the integer-precondition step** (`lemma_entry_fact_case`): a fact of op
//! `n`'s `int_pre` whose source is an entry fact of its invocation's plan holds at the op's trace
//! memory.
//!
//! The fact holds at INVOCATION memory, at the invocation's entry: from the startup tables for
//! invocation 0, else carried from an earlier invocation's exit
//! (`crate::execution::run::physical_safety::record_level::lemma_entry_facts`). It moves to trace
//! memory before op `n` through the two-point agreement `lemma_physical_safety_agree`, between the
//! invocation's first event and op `n`. The writers of the fact's bytes are on the same side of
//! both points ([`lemma_sides`]):
//! - an op of the same invocation that ran before `n` does not write them: the plan orders it
//!   before `n` and the source has no writer in between, or it is unordered with `n` and
//!   `unordered_spare_index_words` applies;
//! - an op of a later invocation that ran before `n`, or of an earlier invocation that ran after
//!   it, is unordered with `n`, and `unordered_invocations_disjoint` applies.
//!
//! `unordered_invocations_disjoint` speaks of the fact's footprint at op `n`'s memory, the fact is
//! known at invocation memory. So the guard bytes, which are in the footprint at every memory,
//! agree first; then the two footprints are one set, and it agrees.
#[cfg(verus_keep_ghost)]
use super::holds::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::holds::*;
#[cfg(verus_keep_ghost)]
use super::record_level::*;
#[cfg(verus_keep_ghost)]
use super::trace_frame::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The step's hypothesis: every op of an earlier invocation, and every op of `n`'s invocation that
/// ran before it, had its integer precondition.
pub open spec fn earlier_ops_met_entry_facts(d: Deployment, r: Run, n: int) -> bool {
    &&& forall|i: int|
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step < r.trace.ops[n].step
            ==> #[trigger] op_entry_facts_hold(d, r, i)
    &&& forall|i: int|
        0 <= i < n && r.trace.ops[i].step == r.trace.ops[n].step ==> #[trigger] op_entry_facts_hold(
            d,
            r,
            i,
        )
}

/// Fact `f` of op `n`'s integer precondition is entry fact `x` of its plan, with no writer in
/// between.
pub open spec fn from_entry(d: Deployment, r: Run, n: int, f: int, x: nat) -> bool {
    let o = r.trace.ops[n];
    let a = ev_of(d, r, n).int_pre[f];
    &&& 0 <= f < ev_of(d, r, n).int_pre.len()
    &&& int_fact_source_valid(d, o.plan, o.unit as int, o.local as int, a, IntFactSource::Entry(x))
    &&& no_writer_between(
        d,
        o.plan,
        op_args(r, n),
        o.unit as int,
        o.local as int,
        a,
        IntFactSource::Entry(x),
    )
}

/// An op of `n`'s invocation that ran before `n` writes no byte the fact reads, at any memory.
#[verifier::spinoff_prover]
proof fn lemma_same_invocation_misses(d: Deployment, r: Run, n: int, f: int, x: nat, w: int, m: Mem)
    requires
        physical_safety_premises(d, r),
        0 <= w < n < r.trace.ops.len(),
        r.trace.ops[w].step == r.trace.ops[n].step,
        op_entry_facts_hold(d, r, w),
        from_entry(d, r, n, f, x),
    ensures
        r.trace.ops[w].event.stores.disjoint(
            footprint(m, op_args(r, n), ev_of(d, r, n).int_pre[f]),
        ),
{
    let (a, b) = (r.trace.ops[w], r.trace.ops[n]);
    let (args, e, fact) = (op_args(r, n), ev_of(d, r, n), ev_of(d, r, n).int_pre[f]);
    lemma_op(d, r, w);
    lemma_op(d, r, n);
    if a.unit == b.unit && a.local == b.local {
        lemma_same_ref(d, r, w, n);
    }
    let (q, u, j, u2, j2) = (a.plan, a.unit as int, a.local as int, b.unit as int, b.local as int);
    assert(a.event.stores.subset_of(views_write_bytes(a.event.m0, args, ev_of(d, r, w).writes)));
    if plan_hb(d, q, u, j, u2, j2) {
        assert(may_run_between(d, q, u, j, u2, j2, IntFactSource::Entry(x)));
        assert(writes_disjoint_from_fact(ev_of(d, r, w), args, fact));
        assert(ints_hold(ev_of(d, r, w).int_pre, a.event.m0, args));
        assert(views_write_bytes(a.event.m0, args, ev_of(d, r, w).writes).disjoint(
            footprint(m, args, fact),
        ));
    } else if plan_hb(d, q, u2, j2, u, j) {
        assert(hb_edge(d, run_fences(r), b, a));
        lemma_edge_hb(d, r, n, w);
        lemma_hb_both(d, r, n, w);
    } else {
        assert(plan_accesses_safe(d) && plans_closed(d) && plans_have_contracts(d)) by {
            reveal(physical_safety_premises);
        }
        assert(plan_unordered(d, q, u, j, u2, j2));
        lemma_unordered_spare_index_words(d, q, args, u, j, u2, j2, a.event.m0, m);
        assert forall|y: Addr| footprint(m, args, fact).contains(y) implies asserts_footprint(
            m,
            args,
            e.int_pre,
        ).contains(y) by {
            assert(footprint(m, args, e.int_pre[f]).contains(y));
        }
    }
}

/// An op of another invocation that happens-before leaves unordered with `n` writes no byte the
/// fact reads at `n`'s memory.
proof fn lemma_unordered_misses(d: Deployment, r: Run, n: int, f: int, w: int)
    requires
        physical_safety_premises(d, r),
        0 <= w < r.trace.ops.len(),
        0 <= n < r.trace.ops.len(),
        0 <= f < ev_of(d, r, n).int_pre.len(),
        r.trace.ops[w].step != r.trace.ops[n].step,
        !hb(d, run_fences(r), r.trace, w, n),
        !hb(d, run_fences(r), r.trace, n, w),
    ensures
        r.trace.ops[w].event.stores.disjoint(
            footprint(r.trace.ops[n].event.m0, op_args(r, n), ev_of(d, r, n).int_pre[f]),
        ),
{
    let (m, args, s) = (r.trace.ops[n].event.m0, op_args(r, n), ev_of(d, r, n).int_pre);
    assert(unordered_invocations_disjoint(d, r)) by {
        reveal(physical_safety_premises);
    }
    assert(unordered(d, r, w, n));
    assert(op_writes(d, r, w).disjoint(op_consults(d, r, n)));
    assert forall|y: Addr| footprint(m, args, s[f]).contains(y) implies op_consults(
        d,
        r,
        n,
    ).contains(y) by {
        assert(asserts_footprint(m, args, s).contains(y));
    }
}

/// A writer of a byte the fact reads (at both memories) ran before `n` exactly when its invocation
/// is earlier than `n`'s.
proof fn lemma_sides(d: Deployment, r: Run, n: int, f: int, x: nat, w: int, m: Mem, y: Addr)
    requires
        physical_safety_premises(d, r),
        earlier_ops_met_entry_facts(d, r, n),
        0 <= w < r.trace.ops.len(),
        0 <= n < r.trace.ops.len(),
        from_entry(d, r, n, f, x),
        r.trace.ops[w].event.stores.contains(y),
        footprint(m, op_args(r, n), ev_of(d, r, n).int_pre[f]).contains(y),
        footprint(r.trace.ops[n].event.m0, op_args(r, n), ev_of(d, r, n).int_pre[f]).contains(y),
    ensures
        r.trace.ops[w].step < r.trace.ops[n].step <==> w < n,
{
    let (sw, sn) = (r.trace.ops[w].step, r.trace.ops[n].step);
    if sw == sn {
        if w < n {
            assert(op_entry_facts_hold(d, r, w));
            lemma_same_invocation_misses(d, r, n, f, x, w, m);
        }
    } else {
        if hb(d, run_fences(r), r.trace, w, n) {
            lemma_hb_both(d, r, w, n);
        } else if hb(d, run_fences(r), r.trace, n, w) {
            lemma_hb_both(d, r, n, w);
        } else {
            lemma_unordered_misses(d, r, n, f, w);
        }
    }
}

/// Two writers of one byte in earlier invocations are ordered.
proof fn lemma_earlier_writers(d: Deployment, r: Run, n: int, i: int, i2: int, y: Addr)
    requires
        physical_safety_premises(d, r),
        earlier_ops_met_entry_facts(d, r, n),
        0 <= n < r.trace.ops.len(),
        0 <= i < i2 < r.trace.ops.len(),
        r.trace.ops[i].step < r.trace.ops[n].step,
        r.trace.ops[i2].step < r.trace.ops[n].step,
        r.trace.ops[i].event.stores.contains(y),
        r.trace.ops[i2].event.stores.contains(y),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let (a, b) = (r.trace.ops[i].event, r.trace.ops[i2].event);
    assert(a.stores.contains(y) && b.loads.union(b.stores).contains(y));
    assert(conflict(a, b));
    if r.trace.ops[i].step == r.trace.ops[i2].step {
        assert forall|w: int|
            0 <= w <= i2 && #[trigger] r.trace.ops[w].step
                == r.trace.ops[i].step implies op_entry_facts_hold(d, r, w) by {}
        super::race_same_record::lemma_physical_safety_race_same_invocation(d, r, i, i2);
    } else {
        lemma_physical_safety_race_cross_invocation(d, r, i, i2);
    }
}

/// The invocation's entry memory and trace memory before op `n` agree on any bytes the fact reads
/// at both.
proof fn lemma_entry_agrees(d: Deployment, r: Run, n: int, f: int, x: nat, s: ISet<Addr>)
    requires
        physical_safety_premises(d, r),
        earlier_ops_met_entry_facts(d, r, n),
        0 <= n < r.trace.ops.len(),
        from_entry(d, r, n, f, x),
        s.subset_of(
            footprint(
                invocation_entry(r.invocations[r.trace.ops[n].step as int]),
                op_args(r, n),
                ev_of(d, r, n).int_pre[f],
            ),
        ),
        s.subset_of(footprint(r.trace.ops[n].event.m0, op_args(r, n), ev_of(d, r, n).int_pre[f])),
    ensures
        agree_on(
            invocation_entry(r.invocations[r.trace.ops[n].step as int]),
            r.trace.ops[n].event.m0,
            s,
        ),
{
    let k = r.trace.ops[n].step;
    let m = invocation_entry(r.invocations[k as int]);
    lemma_op(d, r, n);
    lemma_shape(d, r, k as int);
    let e0 = EventRef { step: k, unit: 0, local: 0 };
    assert(event_chain_ok(r.invocations[k as int].units[0]));
    let i0 = lemma_ref_op(d, r, e0);
    assert forall|w: int, y: Addr|
        0 <= w < r.trace.ops.len() && s.contains(y)
            && #[trigger] r.trace.ops[w].event.stores.contains(y) implies (ref_lt(
        op_ref(r.trace.ops[w]),
        op_ref(r.trace.ops[i0]),
    ) <==> w < n) by {
        lemma_sides(d, r, n, f, x, w, m, y);
    }
    assert forall|w1: int, w2: int, y: Addr|
        0 <= w1 < n && 0 <= w2 < n && w1 != w2 && s.contains(y)
            && #[trigger] r.trace.ops[w1].event.stores.contains(y)
            && #[trigger] r.trace.ops[w2].event.stores.contains(y) implies hb(
        d,
        run_fences(r),
        r.trace,
        w1,
        w2,
    ) || hb(d, run_fences(r), r.trace, w2, w1) by {
        lemma_sides(d, r, n, f, x, w1, m, y);
        lemma_sides(d, r, n, f, x, w2, m, y);
        if w1 < w2 {
            lemma_earlier_writers(d, r, n, w1, w2, y);
        } else {
            lemma_earlier_writers(d, r, n, w2, w1, y);
        }
    }
    lemma_physical_safety_agree(d, r, i0, n, s);
    assert(recorded_event(r, op_ref(r.trace.ops[i0])).m0 == m);
}

/// The fact holds at the invocation's entry.
proof fn lemma_entry_holds(d: Deployment, r: Run, n: int, f: int, x: nat)
    requires
        physical_safety_premises(d, r),
        earlier_ops_met_entry_facts(d, r, n),
        0 <= n < r.trace.ops.len(),
        from_entry(d, r, n, f, x),
    ensures
        !(ev_of(d, r, n).int_pre[f] is Stores),
        int_fact_holds(
            invocation_entry(r.invocations[r.trace.ops[n].step as int]),
            op_args(r, n),
            ev_of(d, r, n).int_pre[f],
        ),
{
    let k = r.trace.ops[n].step as int;
    lemma_op(d, r, n);
    assert forall|j: int| 0 <= j < k implies int_exit_holds(d, #[trigger] r.invocations[j]) by {
        assert forall|i: int|
            0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step
                <= j implies op_entry_facts_hold(d, r, i) by {}
        lemma_exit_facts(d, r, j);
    }
    lemma_entry_facts(d, r, k);
    let en = d.plans[r.invocations[k].plan as int].entry;
    assert(en[x as int] == ev_of(d, r, n).int_pre[f]);
}

/// **The entry case**: a fact of op `n`'s integer precondition whose source is entry fact `x` of
/// its plan holds at the op's trace memory.
pub proof fn lemma_entry_fact_case(d: Deployment, r: Run, n: int, f: int, x: nat)
    requires
        physical_safety_premises(d, r),
        earlier_ops_met_entry_facts(d, r, n),
        0 <= n < r.trace.ops.len(),
        ({
            let o = r.trace.ops[n];
            let q = o.plan;
            let args = r.invocations[o.step as int].args;
            let a = contract_of(d, q, o.unit as int).events[o.local as int].int_pre[f];
            &&& 0 <= f < contract_of(d, q, o.unit as int).events[o.local as int].int_pre.len()
            &&& int_fact_source_valid(
                d,
                q,
                o.unit as int,
                o.local as int,
                a,
                IntFactSource::Entry(x),
            )
            &&& no_writer_between(
                d,
                q,
                args,
                o.unit as int,
                o.local as int,
                a,
                IntFactSource::Entry(x),
            )
        }),
    ensures
        ({
            let o = r.trace.ops[n];
            let a = contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre[f];
            holds(
                no_codecs(),
                o.event.m0,
                r.invocations[o.step as int].args,
                IMap::empty(),
                a,
                IMap::empty(),
            )
        }),
{
    assert(from_entry(d, r, n, f, x));
    let (args, a) = (op_args(r, n), ev_of(d, r, n).int_pre[f]);
    let (m0, m1) = (
        invocation_entry(r.invocations[r.trace.ops[n].step as int]),
        r.trace.ops[n].event.m0,
    );
    lemma_entry_holds(d, r, n, f, x);
    lemma_guard_bytes_in_footprint(m0, args, a);
    lemma_guard_bytes_in_footprint(m1, args, a);
    lemma_entry_agrees(d, r, n, f, x, guard_bytes(args, a));
    lemma_footprint_guards(m0, m1, args, a);
    lemma_entry_agrees(d, r, n, f, x, footprint(m0, args, a));
    lemma_frame(no_codecs(), m0, m1, args, IMap::empty(), a, IMap::empty());
}

} // verus!
