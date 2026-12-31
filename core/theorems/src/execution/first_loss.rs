//! **The first loss of a run is a kernel's own** (`theorem_first_loss`), from `calls_ran` alone,
//! and under the claim a declared kernel's (`first_loss_of_a_claim`). A value is lost if the item
//! that computed it faulted or missed. Each loss goes back to an earlier one, or is the doing of
//! its own call; and a call that loses a value by its own doing is a kernel's or a copy's, never
//! the server's.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::right_contracts::lemma_read_calls;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, plan_unit, invocation_shape_ok, unit_host_built,
};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    body_value_id, entry, item_count, item_inputs, item_missed, item_tainted, numbers_stay,
    unit_misses, unit_taint,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{ancestor_closed, clean};
use coral_spec::model::eval::Sem;
use coral_spec::model::graph::ValueId;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{kernel_assumption, run_of, execution_assumptions};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::{
    call_ran, calls_ran, comes_first, missing_inputs_explained, tainted_before, tainted_by,
    reads_tainted_value,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contracts_declared, unit_engine_built, evaluation_context_of};
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// **Unit `u` of invocation `k` lost something by its own doing**: an item of it found all its
/// inputs, each a finite number, and what it stored is wrong, or is not finite. And its bytes are
/// not the server's. That its contract is a declared one the claim says of every unit
/// (`contracts_declared`), and `first_loss_of_a_claim` of this one.
#[verifier::opaque]
pub open spec fn own_loss(sem: Sem, d: Deployment, r: Run, k: int, u: int) -> bool {
    let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
    let c = contract_of(d, st.plan, u);
    &&& !unit_engine_built(d, r, k, u)
    &&& exists|i: int|
        0 <= i < item_count(entry(ev), ev.args, c) && item_inputs(
            sem.codecs,
            entry(ev),
            ev.args,
            c,
            i,
        ) is Some && #[trigger] item_tainted(sem, c, ev, i)
}

/// A call that lost a value whose item had all its inputs lost it by its own doing: what the server
/// made it makes right.
proof fn lemma_own(sem: Sem, d: Deployment, r: Run, k: int, u: int, ib: (int, int), id: ValueId)
    requires
        call_ran(sem, d, r, k, u),
        ({
            let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
            let c = contract_of(d, st.plan, u);
            &&& 0 <= ib.0 < item_count(entry(ev), ev.args, c) && 0 <= ib.1 < c.body.len()
            &&& item_tainted(sem, c, ev, ib.0) && item_inputs(
                sem.codecs,
                entry(ev),
                ev.args,
                c,
                ib.0,
            ) is Some
            &&& body_value_id(
                entry(ev),
                ev.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                ib.0,
                ib.1,
            ) == Some(id)
        }),
    ensures
        own_loss(sem, d, r, k, u),
{
    let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
    let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
    reveal(call_ran);
    if unit_engine_built(d, r, k, u) {
        assert(!item_missed(sem, c, ev, ib.0)) by {
            if item_missed(sem, c, ev, ib.0) {
                reveal(unit_misses);
                assert(unit_misses(sem, c, b, ev, st.names).contains(id));
            }
        }
        reveal(numbers_stay);
        reveal(item_tainted);
        assert(false);
    }
    reveal(own_loss);
}

/// A call that found an input missing stands after one that lost something.
proof fn lemma_one_before(sem: Sem, d: Deployment, r: Run, k: int, u: int, i: int) -> (at: (
    (int, int),
    ValueId,
))
    requires
        reads_tainted_value(sem, d, r, k, u, i),
    ensures
        0 <= at.0.0 && 0 <= at.0.1 < d.plans[r.invocations[at.0.0].plan as int].units.len()
            && comes_first(at.0, (k, u)),
        tainted_by(sem, d, r, at.0.0, at.0.1).contains(at.1),
{
    let (w, lost) = (evaluation_context_of(sem, d, r), tainted_before(sem, d, r, k, u));
    if forall|id: ValueId| !lost.contains(id) {
        // Then every value is clean of it, by the set of all values.
        assert forall|x: ValueId| clean(w, lost, x) by {
            let all = ISet::<ValueId>::full();
            assert(all.contains(x) && ancestor_closed(w, all));
        }
        reveal(reads_tainted_value);
        assert(false);
    }
    let id = choose|id: ValueId| lost.contains(id);
    reveal(tainted_before);
    let (k2, u2) = choose|k2: int, u2: int|
        0 <= k2 && 0 <= u2 < d.plans[r.invocations[k2].plan as int].units.len() && comes_first(
            (k2, u2),
            (k, u),
        ) && #[trigger] tainted_by(sem, d, r, k2, u2).contains(id);
    ((k2, u2), id)
}

/// **Nothing is lost in a run before a kernel lost something by its own doing**: if unit `u` of
/// invocation `k` lost a value, then it did so by its own doing, or a call before it did. So a run
/// in which every kernel stored right and finite results from the inputs that it found has no loss
/// at all, whatever the server did.
pub proof fn theorem_first_loss(
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    id: ValueId,
) -> (at: (int, int))
    requires
        calls_ran(sem, d, r),
        0 <= k < r.invocations.len() && 0 <= u < d.plans[r.invocations[k].plan as int].units.len(),
        tainted_by(sem, d, r, k, u).contains(id),
    ensures
        at == (k, u) || comes_first(at, (k, u)),
        0 <= at.0 && 0 <= at.1 < d.plans[r.invocations[at.0].plan as int].units.len(),
        own_loss(sem, d, r, at.0, at.1),
    decreases k, u,
{
    let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
    let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
    assert(call_ran(sem, d, r, k, u)) by {
        reveal(calls_ran);
    }
    let ib = {
        reveal(tainted_by);
        reveal(unit_taint);
        choose|ib: (int, int)|
            {
                let bad = item_tainted(sem, c, ev, ib.0);
                0 <= ib.0 < item_count(entry(ev), ev.args, c) && 0 <= ib.1 < c.body.len() && bad
                    && #[trigger] body_value_id(entry(ev), ev.args, st.names, b, ib.0, ib.1)
                    == Some(id)
            }
    };
    if item_inputs(sem.codecs, entry(ev), ev.args, c, ib.0) is Some {
        lemma_own(sem, d, r, k, u, ib, id);
        (k, u)
    } else {
        assert(reads_tainted_value(sem, d, r, k, u, ib.0)) by {
            reveal(call_ran);
            reveal(missing_inputs_explained);
        }
        let ((k2, u2), y) = lemma_one_before(sem, d, r, k, u, ib.0);
        theorem_first_loss(sem, d, r, k2, u2, y)
    }
}

/// The same of a claimed trace: under the claim's two conditions, of any run that the trace can be.
/// And the call that lost something by its own doing is one of a declared contract.
pub proof fn first_loss_of_a_claim(t: SessionTrace, w: Served, k: int, u: int, id: ValueId) -> (at:
    (int, int))
    requires
        release_claim(t) && run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(
            t,
            w.r,
        ),
        0 <= k < read_run(t, w).r.invocations.len() && 0 <= u < t.opened.d.plans[read_run(
            t,
            w,
        ).r.invocations[k].plan as int].units.len(),
        tainted_by(t.opened.sem, t.opened.d, read_run(t, w).r, k, u).contains(id),
    ensures
        at == (k, u) || comes_first(at, (k, u)),
        own_loss(t.opened.sem, t.opened.d, read_run(t, w).r, at.0, at.1),
        ({
            let p = read_run(t, w).r.invocations[at.0].plan;
            t.opened.declared.contains((p, plan_unit(t.opened.d, p, at.1).contract))
        }),
{
    let (d, r) = (t.opened.d, read_run(t, w).r);
    assert(run_serves(t, w) && contracts_declared(d, t.opened.declared)) by {
        reveal(release_claim);
    }
    reveal(run_serves);
    let at = theorem_first_loss(t.opened.sem, d, r, k, u, id);
    lemma_read_calls(t, w);
    assert(invocation_shape_ok(d, r.invocations[at.0]));
    assert(!unit_host_built(d, r.invocations[at.0].plan, at.1)) by {
        reveal(own_loss);
    }
    assert(t.opened.declared.contains(
        (r.invocations[at.0].plan, d.plans[r.invocations[at.0].plan as int].units[at.1].contract),
    )) by {
        reveal(contracts_declared);
    }
    at
}

} // verus!
