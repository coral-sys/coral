//! The bridge from the device trace to the invocations: every recorded event read the bytes the
//! device read (`loads_agree`). `lemma_physical_safety` gives race freedom; `theorem_serialization`
//! replays the trace in invocation order (step, unit, local); the invocations are that replay,
//! because they chain event to event and each recorded event is its op's stores applied to its
//! start memory (`invocations_replay`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The recorded event an event reference names.
pub open spec fn recorded_event_of(r: Run, e: EventRef) -> EventExecution {
    r.invocations[e.step as int].units[e.unit as int].events[e.local as int]
}

/// Event occurrence `e` exists in the run's invocations.
pub open spec fn ref_valid(r: Run, e: EventRef) -> bool {
    &&& e.step < r.invocations.len()
    &&& e.unit < r.invocations[e.step as int].units.len()
    &&& e.local < r.invocations[e.step as int].units[e.unit as int].events.len()
}

/// The events of unit `u` of invocation `k`, in order.
pub open spec fn unit_refs(r: Run, k: int, u: int) -> Seq<EventRef> {
    Seq::new(
        r.invocations[k].units[u].events.len(),
        |l: int| EventRef { step: k as nat, unit: u as nat, local: l as nat },
    )
}

/// The events of the first `n` units of invocation `k`, in order.
pub open spec fn rec_refs(r: Run, k: int, n: nat) -> Seq<EventRef>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        rec_refs(r, k, (n - 1) as nat) + unit_refs(r, k, n - 1)
    }
}

/// The events of the first `n` invocations, in order.
pub open spec fn run_refs(r: Run, n: nat) -> Seq<EventRef>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        run_refs(r, (n - 1) as nat) + rec_refs(r, n - 1, r.invocations[n - 1].units.len())
    }
}

/// The occurrences are listed in submission order.
pub open spec fn sorted_refs(s: Seq<EventRef>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> ref_lt(#[trigger] s[i], #[trigger] s[j])
}

/// Each event starts from the memory the one before it in the list ended in.
pub open spec fn ev_chained(r: Run, s: Seq<EventRef>) -> bool {
    forall|j: int|
        0 <= j < s.len() - 1 ==> recorded_event_of(r, #[trigger] s[j]).m1 == recorded_event_of(
            r,
            s[j + 1],
        ).m0
}

/// Two sorted lists, the first wholly before the second, join to a sorted list.
pub proof fn lemma_sorted_concat(a: Seq<EventRef>, b: Seq<EventRef>)
    requires
        sorted_refs(a),
        sorted_refs(b),
        forall|i: int, j: int|
            0 <= i < a.len() && 0 <= j < b.len() ==> ref_lt(#[trigger] a[i], #[trigger] b[j]),
    ensures
        sorted_refs(a + b),
{
    let s = a + b;
    assert forall|i: int, j: int| 0 <= i < j < s.len() implies ref_lt(
        #[trigger] s[i],
        #[trigger] s[j],
    ) by {
        if j < a.len() {
            assert(s[i] == a[i] && s[j] == a[j]);
        } else if i >= a.len() {
            assert(s[i] == b[i - a.len()] && s[j] == b[j - a.len()]);
        } else {
            assert(s[i] == a[i] && s[j] == b[j - a.len()]);
        }
    }
}

/// Two chained lists join to a chained list when the second starts where the first ends.
pub proof fn lemma_chained_concat(r: Run, a: Seq<EventRef>, b: Seq<EventRef>)
    requires
        ev_chained(r, a),
        ev_chained(r, b),
        a.len() > 0 && b.len() > 0 ==> recorded_event_of(r, a.last()).m1 == recorded_event_of(
            r,
            b[0],
        ).m0,
    ensures
        ev_chained(r, a + b),
{
    let s = a + b;
    assert forall|j: int| 0 <= j < s.len() - 1 implies recorded_event_of(r, #[trigger] s[j]).m1
        == recorded_event_of(r, s[j + 1]).m0 by {
        if j + 1 < a.len() {
            assert(s[j] == a[j] && s[j + 1] == a[j + 1]);
        } else if j >= a.len() {
            assert(s[j] == b[j - a.len()] && s[j + 1] == b[j + 1 - a.len()]);
        } else {
            assert(s[j] == a.last() && s[j + 1] == b[0]);
        }
    }
}

/// One unit's events: in order, chained, valid, from local 0 to the last.
pub proof fn lemma_unit_refs(r: Run, k: int, u: int)
    requires
        0 <= k < r.invocations.len(),
        0 <= u < r.invocations[k].units.len(),
        event_chain_ok(r.invocations[k].units[u]),
    ensures
        unit_refs(r, k, u).len() == r.invocations[k].units[u].events.len(),
        unit_refs(r, k, u).len() >= 1,
        sorted_refs(unit_refs(r, k, u)),
        ev_chained(r, unit_refs(r, k, u)),
        forall|x: int|
            0 <= x < unit_refs(r, k, u).len() ==> #[trigger] unit_refs(r, k, u)[x] == (EventRef {
                step: k as nat,
                unit: u as nat,
                local: x as nat,
            }),
{
    let s = unit_refs(r, k, u);
    let ev = r.invocations[k].units[u];
    assert forall|i: int, j: int| 0 <= i < j < s.len() implies ref_lt(
        #[trigger] s[i],
        #[trigger] s[j],
    ) by {}
    assert forall|j: int| 0 <= j < s.len() - 1 implies recorded_event_of(r, #[trigger] s[j]).m1
        == recorded_event_of(r, s[j + 1]).m0 by {
        assert(recorded_event_of(r, s[j]) == ev.events[j]);
        assert(recorded_event_of(r, s[j + 1]) == ev.events[j + 1]);
    }
}

/// The first `n` units of invocation `k`: its length and end points.
#[verifier::spinoff_prover]
pub proof fn lemma_rec_ends(d: Deployment, r: Run, k: int, n: nat)
    requires
        0 <= k < r.invocations.len(),
        n <= r.invocations[k].units.len(),
        invocation_shape_ok(d, r.invocations[k]),
    ensures
        n > 0 ==> rec_refs(r, k, n).len() > 0 && rec_refs(r, k, n)[0] == (EventRef {
            step: k as nat,
            unit: 0,
            local: 0,
        }) && rec_refs(r, k, n).last() == (EventRef {
            step: k as nat,
            unit: (n - 1) as nat,
            local: (r.invocations[k].units[n - 1].events.len() - 1) as nat,
        }),
    decreases n,
{
    if n > 0 {
        let u = n - 1;
        let a = rec_refs(r, k, (n - 1) as nat);
        let b = unit_refs(r, k, u);
        lemma_rec_ends(d, r, k, (n - 1) as nat);
        assert(event_chain_ok(r.invocations[k].units[u]));
        lemma_unit_refs(r, k, u);
        assert(rec_refs(r, k, n) == a + b);
        let s = a + b;
        if n - 1 == 0 {
            assert(a.len() == 0);
            assert(s[0] == b[0]);
        } else {
            assert(s[0] == a[0]);
        }
        assert(s.last() == b.last());
    }
}

/// The first `n` units of invocation `k`: every element is a valid event of invocation `k` in a
/// unit below `n`.
#[verifier::spinoff_prover]
pub proof fn lemma_rec_valid(d: Deployment, r: Run, k: int, n: nat)
    requires
        0 <= k < r.invocations.len(),
        n <= r.invocations[k].units.len(),
        invocation_shape_ok(d, r.invocations[k]),
    ensures
        forall|x: int|
            0 <= x < rec_refs(r, k, n).len() ==> (#[trigger] rec_refs(r, k, n)[x]).step == k
                && rec_refs(r, k, n)[x].unit < n && ref_valid(r, rec_refs(r, k, n)[x]),
    decreases n,
{
    if n > 0 {
        let u = n - 1;
        let a = rec_refs(r, k, (n - 1) as nat);
        let b = unit_refs(r, k, u);
        lemma_rec_valid(d, r, k, (n - 1) as nat);
        assert(event_chain_ok(r.invocations[k].units[u]));
        lemma_unit_refs(r, k, u);
        assert(rec_refs(r, k, n) == a + b);
        let s = a + b;
        assert forall|x: int| 0 <= x < s.len() implies (#[trigger] s[x]).step == k && s[x].unit < n
            && ref_valid(r, s[x]) by {
            if x < a.len() {
                assert(s[x] == a[x]);
            } else {
                assert(s[x] == b[x - a.len()]);
            }
        }
    }
}

/// The first `n` units of invocation `k` are in order.
#[verifier::spinoff_prover]
pub proof fn lemma_rec_sorted(d: Deployment, r: Run, k: int, n: nat)
    requires
        0 <= k < r.invocations.len(),
        n <= r.invocations[k].units.len(),
        invocation_shape_ok(d, r.invocations[k]),
    ensures
        sorted_refs(rec_refs(r, k, n)),
    decreases n,
{
    if n > 0 {
        let u = n - 1;
        let a = rec_refs(r, k, (n - 1) as nat);
        let b = unit_refs(r, k, u);
        lemma_rec_sorted(d, r, k, (n - 1) as nat);
        lemma_rec_valid(d, r, k, (n - 1) as nat);
        assert(event_chain_ok(r.invocations[k].units[u]));
        lemma_unit_refs(r, k, u);
        assert(rec_refs(r, k, n) == a + b);
        assert forall|i: int, j: int| 0 <= i < a.len() && 0 <= j < b.len() implies ref_lt(
            #[trigger] a[i],
            #[trigger] b[j],
        ) by {
            assert(a[i].unit < u && b[j].unit == u && a[i].step == b[j].step);
        }
        lemma_sorted_concat(a, b);
    }
}

/// The first `n` units of invocation `k` chain event to event.
#[verifier::spinoff_prover]
pub proof fn lemma_rec_chained(d: Deployment, r: Run, k: int, n: nat)
    requires
        0 <= k < r.invocations.len(),
        n <= r.invocations[k].units.len(),
        invocation_shape_ok(d, r.invocations[k]),
    ensures
        ev_chained(r, rec_refs(r, k, n)),
    decreases n,
{
    if n > 0 {
        let u = n - 1;
        let a = rec_refs(r, k, (n - 1) as nat);
        let b = unit_refs(r, k, u);
        lemma_rec_chained(d, r, k, (n - 1) as nat);
        lemma_rec_ends(d, r, k, (n - 1) as nat);
        assert(event_chain_ok(r.invocations[k].units[u]));
        lemma_unit_refs(r, k, u);
        assert(rec_refs(r, k, n) == a + b);
        if a.len() > 0 {
            assert(n - 1 > 0);
            assert(exit(r.invocations[k].units[u - 1]) == entry(r.invocations[k].units[u]));
            assert(recorded_event_of(r, a.last()) == r.invocations[k].units[u - 1].events.last());
            assert(recorded_event_of(r, b[0]) == r.invocations[k].units[u].events[0]);
        }
        lemma_chained_concat(r, a, b);
    }
}

/// The first `n` units of invocation `k` contain every event of those units.
#[verifier::spinoff_prover]
pub proof fn lemma_rec_complete(d: Deployment, r: Run, k: int, n: nat)
    requires
        0 <= k < r.invocations.len(),
        n <= r.invocations[k].units.len(),
        invocation_shape_ok(d, r.invocations[k]),
    ensures
        forall|e: EventRef|
            e.step == k && e.unit < n && e.local
                < r.invocations[k].units[e.unit as int].events.len() ==> #[trigger] rec_refs(
                r,
                k,
                n,
            ).contains(e),
    decreases n,
{
    if n > 0 {
        let u = n - 1;
        let a = rec_refs(r, k, (n - 1) as nat);
        let b = unit_refs(r, k, u);
        lemma_rec_complete(d, r, k, (n - 1) as nat);
        assert(event_chain_ok(r.invocations[k].units[u]));
        lemma_unit_refs(r, k, u);
        assert(rec_refs(r, k, n) == a + b);
        let s = a + b;
        assert forall|e: EventRef|
            e.step == k && e.unit < n && e.local
                < r.invocations[k].units[e.unit as int].events.len() implies #[trigger] s.contains(
            e,
        ) by {
            let l = e.local as int;
            if e.unit < u {
                assert(a.contains(e));
                let x = choose|x: int| 0 <= x < a.len() && a[x] == e;
                assert(s[x] == e);
            } else {
                assert(b[l] == e);
                assert(s[a.len() + l] == e);
            }
        }
    }
}

/// What the flattening needs of `invocations_ok`: every invocation is well shaped, and invocations
/// chain.
pub open spec fn rec_chain(d: Deployment, r: Run) -> bool {
    &&& forall|k: int|
        0 <= k < r.invocations.len() ==> invocation_shape_ok(d, #[trigger] r.invocations[k])
    &&& forall|k: int|
        0 <= k < r.invocations.len() - 1 ==> invocation_exit(#[trigger] r.invocations[k])
            == invocation_entry(r.invocations[k + 1])
}

/// Well-formed invocations are chained: each starts from the memory the one before it ended in.
pub proof fn lemma_rec_chain(d: Deployment, r: Run)
    requires
        invocations_ok(d, r),
    ensures
        rec_chain(d, r),
{
}

/// The first `n` invocations: length and end points.
#[verifier::spinoff_prover]
pub proof fn lemma_run_ends(d: Deployment, r: Run, n: nat)
    requires
        n <= r.invocations.len(),
        rec_chain(d, r),
    ensures
        n > 0 ==> run_refs(r, n).len() > 0 && run_refs(r, n)[0] == (EventRef {
            step: 0,
            unit: 0,
            local: 0,
        }) && run_refs(r, n).last() == (EventRef {
            step: (n - 1) as nat,
            unit: (r.invocations[n - 1].units.len() - 1) as nat,
            local: (r.invocations[n - 1].units.last().events.len() - 1) as nat,
        }),
    decreases n,
{
    if n > 0 {
        let k = n - 1;
        let a = run_refs(r, (n - 1) as nat);
        let nu = r.invocations[k].units.len();
        let b = rec_refs(r, k, nu);
        lemma_run_ends(d, r, (n - 1) as nat);
        assert(invocation_shape_ok(d, r.invocations[k]));
        lemma_rec_ends(d, r, k, nu);
        assert(run_refs(r, n) == a + b);
        let s = a + b;
        if k == 0 {
            assert(a.len() == 0);
            assert(s[0] == b[0]);
        } else {
            assert(s[0] == a[0]);
        }
        assert(s.last() == b.last());
        assert(r.invocations[k].units.last() == r.invocations[k].units[nu - 1]);
    }
}

/// The first `n` invocations: every element is a valid event of an invocation below `n`.
#[verifier::spinoff_prover]
pub proof fn lemma_run_valid(d: Deployment, r: Run, n: nat)
    requires
        n <= r.invocations.len(),
        rec_chain(d, r),
    ensures
        forall|x: int|
            0 <= x < run_refs(r, n).len() ==> (#[trigger] run_refs(r, n)[x]).step < n && ref_valid(
                r,
                run_refs(r, n)[x],
            ),
    decreases n,
{
    if n > 0 {
        let k = n - 1;
        let a = run_refs(r, (n - 1) as nat);
        let nu = r.invocations[k].units.len();
        let b = rec_refs(r, k, nu);
        lemma_run_valid(d, r, (n - 1) as nat);
        assert(invocation_shape_ok(d, r.invocations[k]));
        lemma_rec_valid(d, r, k, nu);
        assert(run_refs(r, n) == a + b);
        let s = a + b;
        assert forall|x: int| 0 <= x < s.len() implies (#[trigger] s[x]).step < n && ref_valid(
            r,
            s[x],
        ) by {
            if x < a.len() {
                assert(s[x] == a[x]);
            } else {
                assert(s[x] == b[x - a.len()]);
            }
        }
    }
}

/// The first `n` invocations are in order.
#[verifier::spinoff_prover]
pub proof fn lemma_run_sorted(d: Deployment, r: Run, n: nat)
    requires
        n <= r.invocations.len(),
        rec_chain(d, r),
    ensures
        sorted_refs(run_refs(r, n)),
    decreases n,
{
    if n > 0 {
        let k = n - 1;
        let a = run_refs(r, (n - 1) as nat);
        let nu = r.invocations[k].units.len();
        let b = rec_refs(r, k, nu);
        lemma_run_sorted(d, r, (n - 1) as nat);
        lemma_run_valid(d, r, (n - 1) as nat);
        assert(invocation_shape_ok(d, r.invocations[k]));
        lemma_rec_sorted(d, r, k, nu);
        lemma_rec_valid(d, r, k, nu);
        assert(run_refs(r, n) == a + b);
        assert forall|i: int, j: int| 0 <= i < a.len() && 0 <= j < b.len() implies ref_lt(
            #[trigger] a[i],
            #[trigger] b[j],
        ) by {
            assert(a[i].step < k && b[j].step == k);
        }
        lemma_sorted_concat(a, b);
    }
}

/// The first `n` invocations chain event to event.
#[verifier::spinoff_prover]
pub proof fn lemma_run_chained(d: Deployment, r: Run, n: nat)
    requires
        n <= r.invocations.len(),
        rec_chain(d, r),
    ensures
        ev_chained(r, run_refs(r, n)),
    decreases n,
{
    if n > 0 {
        let k = n - 1;
        let a = run_refs(r, (n - 1) as nat);
        let nu = r.invocations[k].units.len();
        let b = rec_refs(r, k, nu);
        lemma_run_chained(d, r, (n - 1) as nat);
        lemma_run_ends(d, r, (n - 1) as nat);
        assert(invocation_shape_ok(d, r.invocations[k]));
        lemma_rec_chained(d, r, k, nu);
        lemma_rec_ends(d, r, k, nu);
        assert(run_refs(r, n) == a + b);
        if a.len() > 0 {
            assert(k > 0);
            assert(invocation_shape_ok(d, r.invocations[k - 1]));
            assert(invocation_exit(r.invocations[k - 1]) == invocation_entry(r.invocations[k]));
            assert(recorded_event_of(r, a.last()) == r.invocations[k
                - 1].units.last().events.last());
            assert(recorded_event_of(r, b[0]) == r.invocations[k].units[0].events[0]);
        }
        lemma_chained_concat(r, a, b);
    }
}

/// The first `n` invocations contain every valid event of those invocations.
#[verifier::spinoff_prover]
pub proof fn lemma_run_complete(d: Deployment, r: Run, n: nat)
    requires
        n <= r.invocations.len(),
        rec_chain(d, r),
    ensures
        forall|e: EventRef| ref_valid(r, e) && e.step < n ==> #[trigger] run_refs(r, n).contains(e),
    decreases n,
{
    if n > 0 {
        let k = n - 1;
        let a = run_refs(r, (n - 1) as nat);
        let nu = r.invocations[k].units.len();
        let b = rec_refs(r, k, nu);
        lemma_run_complete(d, r, (n - 1) as nat);
        assert(invocation_shape_ok(d, r.invocations[k]));
        lemma_rec_complete(d, r, k, nu);
        assert(run_refs(r, n) == a + b);
        let s = a + b;
        assert forall|e: EventRef| ref_valid(r, e) && e.step < n implies #[trigger] s.contains(
            e,
        ) by {
            if e.step < k {
                assert(a.contains(e));
                let x = choose|x: int| 0 <= x < a.len() && a[x] == e;
                assert(s[x] == e);
            } else {
                assert(b.contains(e));
                let x = choose|x: int| 0 <= x < b.len() && b[x] == e;
                assert(s[a.len() + x] == e);
            }
        }
    }
}

/// All of the run's flattening properties at once (glue).
#[verifier::spinoff_prover]
pub proof fn lemma_run_refs(d: Deployment, r: Run, n: nat)
    requires
        n <= r.invocations.len(),
        rec_chain(d, r),
    ensures
        sorted_refs(run_refs(r, n)),
        ev_chained(r, run_refs(r, n)),
        forall|x: int|
            0 <= x < run_refs(r, n).len() ==> (#[trigger] run_refs(r, n)[x]).step < n && ref_valid(
                r,
                run_refs(r, n)[x],
            ),
        n > 0 ==> run_refs(r, n).len() > 0 && run_refs(r, n)[0] == (EventRef {
            step: 0,
            unit: 0,
            local: 0,
        }) && run_refs(r, n).last() == (EventRef {
            step: (n - 1) as nat,
            unit: (r.invocations[n - 1].units.len() - 1) as nat,
            local: (r.invocations[n - 1].units.last().events.len() - 1) as nat,
        }),
        forall|e: EventRef| ref_valid(r, e) && e.step < n ==> #[trigger] run_refs(r, n).contains(e),
{
    lemma_run_sorted(d, r, n);
    lemma_run_chained(d, r, n);
    lemma_run_valid(d, r, n);
    lemma_run_ends(d, r, n);
    lemma_run_complete(d, r, n);
}

/// The events the trace ops run, in trace order.
pub open spec fn op_refs(r: Run) -> Seq<EventRef> {
    r.trace.ops.map_values(|o: DeviceOp| op_ref(o))
}

/// The (first) trace op that runs event `e`, or -1 when none does.
pub open spec fn op_index(r: Run, e: EventRef) -> int {
    match op_refs(r).index_of_first(e) {
        Some(i) => i,
        None => -1,
    }
}

/// What `op_index` gives when some trace op runs `e`: one that does.
pub broadcast proof fn lemma_op_index(r: Run, e: EventRef)
    requires
        exists|i: int| 0 <= i < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e,
    ensures
        0 <= #[trigger] op_index(r, e) < r.trace.ops.len(),
        op_ref(r.trace.ops[op_index(r, e)]) == e,
{
    let i = choose|i: int| 0 <= i < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e;
    assert(op_refs(r)[i] == e);
    op_refs(r).index_of_first_ensures(e);
    assert(op_refs(r)[op_index(r, e)] == op_ref(r.trace.ops[op_index(r, e)]));
}

/// The serial permutation: the trace ops in invocation order.
pub open spec fn rec_perm(r: Run) -> Seq<nat> {
    run_refs(r, r.invocations.len()).map_values(|e: EventRef| op_index(r, e) as nat)
}

/// A duplicate-free sequence of values below `n` that contains every value below `n` has length
/// `n`.
pub proof fn lemma_perm_len(s: Seq<nat>, n: nat)
    requires
        s.no_duplicates(),
        forall|j: int| 0 <= j < s.len() ==> #[trigger] s[j] < n,
        forall|v: nat| v < n ==> #[trigger] s.contains(v),
    ensures
        s.len() == n,
{
    let si = s.map_values(|v: nat| v as int);
    assert(si.no_duplicates()) by {
        assert forall|i: int, j: int|
            0 <= i < si.len() && 0 <= j < si.len() && i != j implies #[trigger] si[i]
            != #[trigger] si[j] by {
            assert(s[i] != s[j]);
        }
    }
    si.unique_seq_to_set();
    si.to_set_ensures();
    vstd::set_lib::lemma_int_range(0, n as int);
    assert(si.to_set() =~= vstd::set_lib::set_int_range(0, n as int)) by {
        assert forall|x: int| si.to_set().contains(x) implies vstd::set_lib::set_int_range(
            0,
            n as int,
        ).contains(x) by {
            assert(si.contains(x));
            let j = choose|j: int| 0 <= j < si.len() && si[j] == x;
            assert(s[j] < n);
        }
        assert forall|x: int|
            vstd::set_lib::set_int_range(0, n as int).contains(x) implies si.to_set().contains(
            x,
        ) by {
            assert(s.contains(x as nat));
            let j = choose|j: int| 0 <= j < s.len() && s[j] == x as nat;
            assert(si[j] == x);
        }
    }
}

/// Position `j` of `rec_perm` is the op that runs the `j`-th event.
#[verifier::spinoff_prover]
pub proof fn lemma_perm_entry(d: Deployment, r: Run, j: int)
    requires
        rec_chain(d, r),
        device_trace_submits_ok(d, r),
        0 <= j < run_refs(r, r.invocations.len()).len(),
    ensures
        rec_perm(r).len() == run_refs(r, r.invocations.len()).len(),
        0 <= rec_perm(r)[j] < r.trace.ops.len(),
        op_ref(r.trace.ops[rec_perm(r)[j] as int]) == run_refs(r, r.invocations.len())[j],
{
    hide(rec_chain);
    let refs = run_refs(r, r.invocations.len());
    let ops = r.trace.ops;
    lemma_run_refs(d, r, r.invocations.len());
    let e = refs[j];
    assert(ref_valid(r, e));
    assert(recorded_event_of(r, e)
        == r.invocations[e.step as int].units[e.unit as int].events[e.local as int]);
    lemma_event_op(d, r, r.invocations.len() - 1, e.step as int, e.unit as int, e.local as int);
    assert(exists|i: int| 0 <= i < ops.len() && op_ref(ops[i]) == e) by {
        let w = choose|i: int|
            0 <= i < ops.len() && #[trigger] ops[i].step == e.step as int && ops[i].unit
                == e.unit as int && ops[i].local == e.local as int;
        assert(op_ref(ops[w]) == e);
    }
    lemma_op_index(r, e);
    assert(rec_perm(r)[j] == op_index(r, e) as nat);
}

/// Every trace op appears in `rec_perm`.
#[verifier::spinoff_prover]
pub proof fn lemma_perm_covers(d: Deployment, r: Run, i: int)
    requires
        rec_chain(d, r),
        device_trace_submits_ok(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        rec_perm(r).contains(i as nat),
{
    hide(rec_chain);
    lemma_ops_name_events(d, r);
    let refs = run_refs(r, r.invocations.len());
    let ops = r.trace.ops;
    let perm = rec_perm(r);
    lemma_run_refs(d, r, r.invocations.len());
    let e = op_ref(ops[i]);
    assert(ref_valid(r, e));
    assert(refs.contains(e));
    let j = choose|j: int| 0 <= j < refs.len() && refs[j] == e;
    lemma_perm_entry(d, r, j);
    let i2 = perm[j] as int;
    if i2 != i {
        if i < i2 {
            assert(ops[i].step != ops[i2].step || ops[i].unit != ops[i2].unit || ops[i].local
                != ops[i2].local);
        } else {
            assert(ops[i2].step != ops[i].step || ops[i2].unit != ops[i].unit || ops[i2].local
                != ops[i].local);
        }
    }
    assert(perm[j] == i as nat);
}

/// The invocations' events and the trace's ops correspond one to one in invocation order:
/// `rec_perm` is a serial permutation, and position `j`'s op runs the `j`-th event.
#[verifier::spinoff_prover]
pub proof fn lemma_rec_perm(d: Deployment, r: Run)
    requires
        rec_chain(d, r),
        device_trace_submits_ok(d, r),
    ensures
        serial_perm(r.trace, rec_perm(r)),
        rec_perm(r).len() == run_refs(r, r.invocations.len()).len(),
        forall|j: int|
            0 <= j < rec_perm(r).len() ==> op_ref(r.trace.ops[#[trigger] rec_perm(r)[j] as int])
                == run_refs(r, r.invocations.len())[j],
        forall|i: int| 0 <= i < r.trace.ops.len() ==> #[trigger] rec_perm(r).contains(i as nat),
{
    hide(rec_chain);
    hide(device_trace_submits_ok);
    let refs = run_refs(r, r.invocations.len());
    let perm = rec_perm(r);
    let ops = r.trace.ops;
    lemma_run_refs(d, r, r.invocations.len());
    assert(perm.len() == refs.len());
    assert forall|j: int| 0 <= j < perm.len() implies 0 <= #[trigger] perm[j] < ops.len() && op_ref(
        ops[perm[j] as int],
    ) == refs[j] by {
        lemma_perm_entry(d, r, j);
    }
    assert(perm.no_duplicates()) by {
        assert forall|j1: int, j2: int|
            0 <= j1 < perm.len() && 0 <= j2 < perm.len() && j1 != j2 implies #[trigger] perm[j1]
            != #[trigger] perm[j2] by {
            if j1 < j2 {
                assert(ref_lt(refs[j1], refs[j2]));
            } else {
                assert(ref_lt(refs[j2], refs[j1]));
            }
        }
    }
    assert forall|i: int| 0 <= i < ops.len() implies #[trigger] perm.contains(i as nat) by {
        lemma_perm_covers(d, r, i);
    }
    assert forall|v: nat| v < ops.len() implies #[trigger] perm.contains(v) by {
        lemma_perm_covers(d, r, v as int);
    }
    lemma_perm_len(perm, ops.len());
    assert forall|j: int| 0 <= j < perm.len() - 1 implies op_submitted_before(
        ops[(#[trigger] perm[j]) as int],
        ops[perm[j + 1] as int],
    ) by {
        assert(ref_lt(refs[j], refs[j + 1]));
    }
}

/// The invocations are the invocation-order replay of the trace: the `j`-th event starts in the
/// memory after the first `j` ops of `rec_perm`.
#[verifier::spinoff_prover]
pub proof fn lemma_invocations_are_replay(d: Deployment, r: Run, j: nat)
    requires
        rec_chain(d, r),
        invocations_replay(d, r),
        device_trace_submits_ok(d, r),
        j < rec_perm(r).len(),
    ensures
        recorded_event_of(r, run_refs(r, r.invocations.len())[j as int]).m0 == replay(
            r.trace.mem0,
            permute(r.trace.ops, rec_perm(r)),
            j,
        ),
    decreases j,
{
    hide(rec_chain);
    hide(device_trace_submits_ok);
    let refs = run_refs(r, r.invocations.len());
    let perm = rec_perm(r);
    let ops = r.trace.ops;
    lemma_run_refs(d, r, r.invocations.len());
    lemma_rec_perm(d, r);
    if j == 0 {
        assert(refs[0] == EventRef { step: 0, unit: 0, local: 0 });
        assert(invocation_entry(r.invocations[0]) == r.invocations[0].units[0].events[0].m0);
    } else {
        let p = (j - 1) as nat;
        lemma_invocations_are_replay(d, r, p);
        let i = perm[p as int] as int;
        assert(op_ref(ops[i]) == refs[p as int]);
        assert(recorded_event_of(r, refs[p as int]).m1 == recorded_event_of(r, refs[j as int]).m0);
        assert(recorded_event_of(r, refs[p as int])
            == r.invocations[ops[i].step as int].units[ops[i].unit as int].events[ops[i].local as int]);
        assert(permute(ops, perm)[p as int] == ops[i]);
    }
}

/// The plain facts that `lemma_la_core` needs, from premises of `lemma_physical_safety`.
pub proof fn lemma_la_facts(d: Deployment, r: Run)
    requires
        seal_physical(d),
        run_wf(d, r),
        device_trace_ok(d, r),
        invocations_args_ok(d, r),
    ensures
        plans_have_contracts(d),
        device_trace_ops_wf(d, r.trace),
        device_trace_wf(r.trace),
        hb_forward(d, run_fences(r)),
        rec_chain(d, r),
        invocations_replay(d, r),
        device_trace_submits_ok(d, r),
{
    lemma_hb_forward(d, r);
    lemma_rec_chain(d, r);
    lemma_device_trace_ops_wf(d, r);
    lemma_device_trace_wf(d, r);
}

/// The serialization half: race freedom and the forward order give `loads_agree`.
#[verifier::spinoff_prover]
pub proof fn lemma_la_core(d: Deployment, r: Run)
    requires
        plans_have_contracts(d),
        device_trace_ops_wf(d, r.trace),
        device_trace_wf(r.trace),
        race_free(d, run_fences(r), r.trace),
        hb_forward(d, run_fences(r)),
        rec_chain(d, r),
        invocations_replay(d, r),
        device_trace_submits_ok(d, r),
    ensures
        loads_agree(d, r),
{
    hide(rec_chain);
    hide(device_trace_submits_ok);
    hide(invocations_replay);
    hide(device_trace_ops_wf);
    hide(device_trace_wf);
    hide(hb_forward);
    hide(race_free);
    hide(plans_have_contracts);
    let ops = r.trace.ops;
    let perm = rec_perm(r);
    let refs = run_refs(r, r.invocations.len());
    lemma_rec_perm(d, r);
    theorem_serialization(d, run_fences(r), r.trace, perm);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < ops.len() && ops[i].step < r.invocations.len() && ops[i].unit
            < r.invocations[ops[i].step as int].units.len() && ops[i].local
            < r.invocations[ops[i].step as int].units[ops[i].unit as int].events.len() implies agree_on(

        r.invocations[ops[i].step as int].units[ops[i].unit as int].events[ops[i].local as int].m0,
        ops[i].event.m0,
        ops[i].event.loads,
    ) by {
        assert(perm.contains(i as nat));
        let j = choose|j: int| 0 <= j < perm.len() && perm[j] == i as nat;
        assert(op_ref(ops[i]) == refs[j]);
        lemma_invocations_are_replay(d, r, j as nat);
        assert(agree_on(
            replay(r.trace.mem0, permute(ops, perm), j as nat),
            ops[perm[j] as int].event.m0,
            ops[perm[j] as int].event.loads,
        ));
    }
}

/// The bridge: under the premises of `lemma_physical_safety`, every recorded event read the bytes
/// its op read on the device.
#[verifier::spinoff_prover]
pub proof fn lemma_loads_agree(d: Deployment, r: Run)
    requires
        seal_physical(d),
        run_wf(d, r),
        device_trace_ok(d, r),
        ops_in_events(d, r),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_ok(d, r),
        unordered_invocations_disjoint(d, r),
    ensures
        loads_agree(d, r),
{
    hide(seal_physical);
    hide(run_wf);
    hide(device_trace_ok);
    hide(startup_ints_ok);
    hide(invocations_args_ok);
    hide(int_carry_ok);
    hide(unordered_invocations_disjoint);
    hide(ints_hold);
    hide(views_defined);
    hide(frame_bytes);
    hide(same_outside);
    hide(race_free);
    hide(loads_agree);
    lemma_physical_safety(d, r);
    lemma_la_facts(d, r);
    lemma_la_core(d, r);
}

} // verus!
