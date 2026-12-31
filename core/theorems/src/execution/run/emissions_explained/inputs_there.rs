//! `inputs_named` and `missing_inputs_explained` of a served run: each call computed from what the
//! graph says, and found an input missing only where it comes from a value that was lost before.
//! They follow from the proof in which a miss stands by name: each unit was given what the
//! valuation of the calls before it says.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::env_facts::*;
#[cfg(verus_keep_ghost)]
use super::named_holds::{has_unit, ran_at, run_judged_once, run_marks};
#[cfg(verus_keep_ghost)]
use super::pre::*;
#[cfg(verus_keep_ghost)]
use super::serve_proof::{lemma_serve_invariant_after_invocations, lemma_unit_ran_ok};
#[cfg(verus_keep_ghost)]
use super::serve_step::*;
#[cfg(verus_keep_ghost)]
use super::window::lemma_clean_ok_named;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::named::{
    lemma_fault_has_a_cause, lemma_lost_item, lemma_sets_are_mains, ran_ok,
};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::{
    comes_first, inputs_named, missing_inputs_explained, tainted_before, tainted_by,
    reads_tainted_value,
};
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **Each call computed from what the graph says.** The binding check has it.
pub proof fn lemma_inputs_named(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        serve_premises(pe, sem, d, r),
        has_unit(r, k, u),
    ensures
        inputs_named(sem, d, r, k, u),
{
    lemma_unit_ran_ok(pe, sem, d, r, k, u);
    let x = ran_at(d, r, k, u);
    assert(binding_ok(
        evaluation_context_of(sem, d, r),
        x.k,
        x.u.binding,
        x.ev.args,
        x.names,
        entry(x.ev),
    )) by {
        reveal(ran_ok);
    }
    reveal(inputs_named);
}

// ---------------------------------------------------------------- The valuation before a call
/// What is named when unit `u` of invocation `k` starts: the leaves, and the values of all calls
/// before it.
#[verifier::opaque]
spec fn env_before(sem: Sem, d: Deployment, r: Run, k: int, u: int) -> Env {
    fold_env(
        evaluation_context_of(sem, d, r),
        d,
        r.invocations[k],
        run_env(sem, d, r, k as nat),
        u as nat,
    )
}

/// It explains the graph, and the call was given what it says.
proof fn lemma_given_before(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        serve_premises(pe, sem, d, r),
        has_unit(r, k, u),
    ensures
        explains_named(
            evaluation_context_of(sem, d, r),
            run_marks(sem, d, r),
            env_before(sem, d, r, k, u),
        ),
        given_as(sem.codecs, ran_at(d, r, k, u), env_before(sem, d, r, k, u)),
{
    let (w, mk, st, env0) = (
        evaluation_context_of(sem, d, r),
        run_marks(sem, d, r),
        r.invocations[k],
        run_env(sem, d, r, k as nat),
    );
    lemma_serve_invariant_after_invocations(pe, sem, d, r, k as nat);
    lemma_compose_ready(pe, sem, d, r, k as nat);
    lemma_run_env_pads(pe, sem, d, r, k as nat);
    lemma_world_fields(sem, d, r);
    lemma_compose_units(w, d, st, mk, env0);
    reveal(env_before);
    let e = fold_env(w, d, st, env0, u as nat);
    assert(st.units[u].args == st.args);
    assert(inputs_hold(
        w.codecs,
        entry(st.units[u]),
        st.args,
        st.names,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        e,
    ));
    assert(explains_named(w, mk, e));
}

/// A value that a call defines was judged by one of its items.
proof fn lemma_defined_is_judged(x: RanUnit, id: ValueId) -> (ib: (int, int))
    requires
        defines(x.k, x.u.binding, x.ev, x.names, id),
    ensures
        judges(x, ib, id),
{
    lemma_item_and_body_index_of(x.k, x.u.binding, x.ev, x.names, id);
    item_and_body_index_of(x.k, x.u.binding, x.ev, x.names, id)
}

/// Call `at` lost `id`, and `id` is named before call `to`: then `at` stands before `to`. A named
/// value is a leaf, which no call makes, or was made by an earlier call; and each value is made
/// once.
proof fn lemma_named_was_made_before(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    at: (int, int),
    to: (int, int),
    id: ValueId,
)
    requires
        serve_premises(pe, sem, d, r) && run_judged_once(d, r),
        has_unit(r, at.0, at.1) && has_unit(r, to.0, to.1),
        lost_in(sem, ran_at(d, r, at.0, at.1)).contains(id),
        env_before(sem, d, r, to.0, to.1).contains_key(id),
    ensures
        comes_first(at, to),
{
    let (x, k, st) = (ran_at(d, r, at.0, at.1), to.0, r.invocations[to.0]);
    let ib = lemma_lost_item(sem, x, id);
    assert(defines(x.k, x.u.binding, x.ev, x.names, id)) by {
        assert(body_value_id(entry(x.ev), x.ev.args, x.names, x.u.binding, ib.0, ib.1) == Some(id));
    }
    lemma_defined_in_invocation(pe, sem, d, r, at.0, at.1, id);
    reveal(env_before);
    let env0 = run_env(sem, d, r, k as nat);
    lemma_fold_env_dom(evaluation_context_of(sem, d, r), d, st, env0, to.1 as nat, id);
    if env0.contains_key(id) {
        lemma_serve_invariant_after_invocations(pe, sem, d, r, k as nat);
        lemma_inv_dom(sem, d, r, k as nat, id);
        let j = choose|j: int| 0 <= j < k && #[trigger] in_invocation(r, j, id.step);
        lemma_pre_unique(pe, sem, d, r, j, at.0, id.step);
    } else {
        let u2 = choose|u2: int|
            0 <= u2 < to.1 && #[trigger] defines(
                contract_of(d, st.plan, u2),
                plan_unit(d, st.plan, u2).binding,
                st.units[u2],
                st.names,
                id,
            );
        let y = ran_at(d, r, k, u2);
        let jb = lemma_defined_is_judged(y, id);
        assert(has_unit(r, k, u2));
        reveal(run_judged_once);
        assert(judges(x, ib, id) && judges(y, jb, id));
    }
}

/// So of the values named before a call, those that the run marks as lost were lost before it.
proof fn lemma_marked_was_lost_before(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    id: ValueId,
)
    requires
        serve_premises(pe, sem, d, r) && run_judged_once(d, r),
        has_unit(r, k, u),
        env_before(sem, d, r, k, u).contains_key(id),
        run_marks(sem, d, r).faults.contains(id),
    ensures
        tainted_before(sem, d, r, k, u).contains(id),
{
    let (a, b) = {
        reveal(run_marks);
        choose|a: int, b: int|
            has_unit(r, a, b) && #[trigger] lost_in(sem, ran_at(d, r, a, b)).contains(id)
    };
    lemma_named_was_made_before(pe, sem, d, r, (a, b), (k, u), id);
    lemma_pre_invocation(pe, sem, d, r, a);
    assert(tainted_by(sem, d, r, a, b).contains(id)) by {
        lemma_sets_are_mains(sem, ran_at(d, r, a, b));
        assert(lost_in(sem, ran_at(d, r, a, b)).union(misses_in(sem, ran_at(d, r, a, b))).contains(
            id,
        ));
        reveal(tainted_by);
    }
    reveal(tainted_before);
}

/// A value that is clean of what was lost before the call, and named by then, has a number.
proof fn lemma_clean_has_number(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    id: ValueId,
)
    requires
        serve_premises(pe, sem, d, r) && run_judged_once(d, r),
        has_unit(r, k, u),
        same_step_acyclic(optimized_graph(d)),
        explains_named(
            evaluation_context_of(sem, d, r),
            run_marks(sem, d, r),
            env_before(sem, d, r, k, u),
        ),
        clean(evaluation_context_of(sem, d, r), tainted_before(sem, d, r, k, u), id),
        env_before(sem, d, r, k, u).contains_key(id),
    ensures
        env_before(sem, d, r, k, u)[id] is Ok,
{
    let (w, mk, lost, env) = (
        evaluation_context_of(sem, d, r),
        run_marks(sem, d, r),
        tainted_before(sem, d, r, k, u),
        env_before(sem, d, r, k, u),
    );
    let s = choose|s: ISet<ValueId>|
        s.contains(id) && ancestor_closed(w, s) && forall|x: ValueId| #[trigger]
            s.contains(x) ==> !lost.contains(x);
    let order = choose|order: spec_fn(GraphNodeId) -> nat| #[trigger]
        ranked_by(optimized_graph(d), order);
    assert forall|x: ValueId| #[trigger]
        s.contains(x) && env.contains_key(x) implies !mk.faults.contains(x) by {
        if mk.faults.contains(x) {
            lemma_marked_was_lost_before(pe, sem, d, r, k, u, x);
        }
    }
    lemma_clean_ok_named(w, mk, env, s, order, id);
}

// ---------------------------------------------------------------- One item
/// A port of unit `u` names for item `i` a value that is `Fault` in `env`.
#[verifier::opaque]
spec fn names_a_fault(d: Deployment, r: Run, env: Env, k: int, u: int, i: int) -> bool {
    let x = ran_at(d, r, k, u);
    exists|p: int, j: int|
        0 <= p < x.k.inputs.len() && 0 <= j < member_count(entry(x.ev), x.ev.args, x.k.inputs[p], i)
            && (#[trigger] member_id(
            entry(x.ev),
            x.ev.args,
            x.names,
            x.u.binding.inputs[p],
            i,
            j,
        ) matches Some(id) && env.contains_key(id) && env[id] is Fault)
}

/// The same of one port, as `lemma_fault_has_a_cause` gives it.
proof fn lemma_port_names_a_fault(d: Deployment, r: Run, env: Env, k: int, u: int, i: int, p: int)
    requires
        0 <= p < ran_at(d, r, k, u).k.inputs.len(),
        input_has_fault(
            entry(ran_at(d, r, k, u).ev),
            ran_at(d, r, k, u).ev.args,
            ran_at(d, r, k, u).names,
            ran_at(d, r, k, u).k,
            ran_at(d, r, k, u).u.binding,
            env,
            i,
            p,
        ),
    ensures
        names_a_fault(d, r, env, k, u, i),
{
    reveal(names_a_fault);
}

/// The call was given what the valuation says; so an item that found an input missing names a value
/// that is `Fault` there.
proof fn lemma_missing_names_a_fault(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    at: (int, int, int),
)
    requires
        serve_premises(pe, sem, d, r),
        has_unit(r, at.0, at.1),
        0 <= at.2 < item_count(
            entry(r.invocations[at.0].units[at.1]),
            r.invocations[at.0].units[at.1].args,
            contract_of(d, r.invocations[at.0].plan, at.1),
        ),
        item_inputs(
            sem.codecs,
            entry(r.invocations[at.0].units[at.1]),
            r.invocations[at.0].units[at.1].args,
            contract_of(d, r.invocations[at.0].plan, at.1),
            at.2,
        ) is None,
    ensures
        names_a_fault(d, r, env_before(sem, d, r, at.0, at.1), at.0, at.1, at.2),
{
    let (k, u, i) = at;
    let (x, env) = (ran_at(d, r, k, u), env_before(sem, d, r, k, u));
    lemma_unit_ran_ok(pe, sem, d, r, k, u);
    lemma_given_before(pe, sem, d, r, k, u);
    lemma_fault_has_a_cause(evaluation_context_of(sem, d, r), x, env, i);
    let p = choose|p: int|
        0 <= p < x.k.inputs.len() && #[trigger] input_has_fault(
            entry(x.ev),
            x.ev.args,
            x.names,
            x.k,
            x.u.binding,
            env,
            i,
            p,
        );
    lemma_port_names_a_fault(d, r, env, k, u, i, p);
}

/// Such a value rests on one that was lost before the call.
proof fn lemma_fault_is_lost(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    i: int,
)
    requires
        serve_premises(pe, sem, d, r) && run_judged_once(d, r),
        has_unit(r, k, u),
        same_step_acyclic(optimized_graph(d)),
        explains_named(
            evaluation_context_of(sem, d, r),
            run_marks(sem, d, r),
            env_before(sem, d, r, k, u),
        ),
        names_a_fault(d, r, env_before(sem, d, r, k, u), k, u, i),
    ensures
        reads_tainted_value(sem, d, r, k, u, i),
{
    reveal(names_a_fault);
    reveal(reads_tainted_value);
    let env = env_before(sem, d, r, k, u);
    let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
    let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
    let (p, j) = choose|p: int, j: int|
        0 <= p < c.inputs.len() && 0 <= j < member_count(entry(ev), ev.args, c.inputs[p], i) && (
        #[trigger] member_id(entry(ev), ev.args, st.names, b.inputs[p], i, j) matches Some(id)
            && env.contains_key(id) && env[id] is Fault);
    let id = member_id(entry(ev), ev.args, st.names, b.inputs[p], i, j)->Some_0;
    if clean(evaluation_context_of(sem, d, r), tainted_before(sem, d, r, k, u), id) {
        lemma_clean_has_number(pe, sem, d, r, k, u, id);
    }
}

/// **An item that found an input missing names a value that rests on one lost before.**
pub proof fn lemma_inputs_there(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        serve_premises(pe, sem, d, r),
        run_judged_once(d, r),
        has_unit(r, k, u),
    ensures
        missing_inputs_explained(sem, d, r, k, u),
{
    lemma_pre_rank(pe, sem, d, r);
    reveal(missing_inputs_explained);
    let (ev, c) = (r.invocations[k].units[u], contract_of(d, r.invocations[k].plan, u));
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, c) && #[trigger] item_inputs(
            sem.codecs,
            entry(ev),
            ev.args,
            c,
            i,
        ) is None implies reads_tainted_value(sem, d, r, k, u, i) by {
        lemma_given_before(pe, sem, d, r, k, u);
        lemma_missing_names_a_fault(pe, sem, d, r, (k, u, i));
        lemma_fault_is_lost(pe, sem, d, r, k, u, i);
    }
}

} // verus!
