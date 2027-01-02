//! **What the claim says when a kernel keeps the items of one call apart**
//! (`theorem_release_items_isolated`). By the measure `item_isolation_accepts` (coral-spec,
//! `item_isolation`) a number that hangs on what a neighbour's item holds is a miss, unless it is
//! the exact one, and the claim holds by it with no condition, as it does by every relation that
//! fits. If each kernel keeps the items apart (item isolation: `kernel_items_isolated`,
//! `kernel_results_allowed`), no number that a kernel of the run computed is lost by it: it accepts
//! just what the run's own measure accepts.
//!
//! It says nothing of how right a kernel is, and nothing if the pinned code were said to give
//! everything (`control_gives_everything`). That an item goes on from another request's is refused
//! by the binding, with no word on kernels (`lemma_goes_on_in_own_past`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::any_relation::lemma_same_runs;
#[cfg(verus_keep_ghost)]
use crate::execution::right_contracts::lemma_read_calls;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::piece::{comes_after, lemma_run_own_steps};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::starts_here;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::explains_output;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{
    claimed_by_any, computation, computed_in, fits, host_unit_computes, item_chain_whole,
    judged_by, run_accepts, sem_with, server_computes, uses_served_relation,
};
use coral_spec::serving::any_relation::{Accepts, ExplanationCase};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, bases_aligned, contract_of, plan_unit, unit_host_built, writes_apart,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::{is_answer_so_far, answered_by_any};
use coral_spec::execution::kernel_contract::{Binding, ContractId, KernelContract, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{binding_ok, entry, item_count, item_step};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{all_ok, explains, node_ok, ok_value, ok_values};
use coral_spec::model::eval::{CodecEnv, EvaluationContext, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::derive;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{input_ids, is_pad};
use coral_spec::model::graph::{OpId, ValueId};
use coral_spec::execution::memory::{Args, Mem, Names};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::agree_on;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{one_client, reference_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{kernel_assumption, run_of, execution_assumptions};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::serving::session::ItemV;
use coral_spec::execution::session::{PinnedStartup, SessionTrace};
use coral_spec::serving::request::{ReqId, Served};
use coral_spec::execution::item_isolation::{CallItem, Gives};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    computed_independently, contract_at, contract_items_isolated, first_item_of_chain, gave_at,
    gives_some, in_item_chain, invocation_addresses_apart, item_continues_previous,
    item_isolation_accepts, item_vals, kernel_items_isolated, kernel_may_compute,
    kernel_results_allowed, launch_digests_of, needs, pinned_gives, placing_of, plan_runs,
    result_independent_at, run_can_call, same_for_item, stays,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::{call_ran, calls_ran, entry_int_pre_holds};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::device_assumptions::kernel_units_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contracts_declared, unit_engine_built};
use vstd::prelude::*;

mod chain;
mod controls;
mod overflow_before;
pub mod own_inputs;

verus! {

// ---------------------------------------------------------------- The claim by this measure
/// The assumptions about devices, host and kernels hold of run `w`, which the trace can be, and
/// each call of it gave what its code may give.
#[verifier::opaque]
pub open spec fn run_meets_assumptions(t: SessionTrace, w: Served) -> bool {
    &&& run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
    &&& kernel_results_allowed(t, w)
}

/// The measure fits, whatever the kernels do.
proof fn lemma_item_isolation_accepts_is_substitutable(t: SessionTrace, w: Served)
    ensures
        fits(t, item_isolation_accepts(t, w)),
{
    reveal(fits);
    reveal(item_isolation_accepts);
}

/// The plan of a unit runs the unit's contract.
proof fn lemma_unit_runs(d: Deployment, of: (nat, ContractId), u: int)
    requires
        0 <= u < d.plans[of.0 as int].units.len() && plan_unit(d, of.0, u).contract == of.1,
    ensures
        plan_runs(d, of),
{
    reveal(plan_runs);
}

/// The law of one contract, used on one item of one call of it.
pub(super) proof fn lemma_apart_used(
    t: SessionTrace,
    of: (nat, ContractId),
    r: CallItem,
    vals: IMap<(int, int), Tensor>,
)
    requires
        contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(of)
            && contract_items_isolated(t, of) && r.c == t.opened.d.contracts[of.1],
        kernel_may_compute(r.c, r.args, r.m, r.i, vals) && run_can_call(
            t.opened.d,
            of,
            r.args,
            r.m,
            r.i,
        ),
    ensures
        stays(
            t.opened.sem.codecs,
            pinned_gives(launch_digests_of(r.c)),
            placing_of(t.opened, of),
            r,
            vals,
        ),
{
    reveal(contract_items_isolated);
    let c = t.opened.d.contracts[of.1];
    assert(kernel_may_compute(c, r.args, r.m, r.i, vals));
    assert(r == CallItem { c, args: r.args, m: r.m, i: r.i });
}

/// **What is given for an item is the item's own**: take two memories that are the same for item
/// `r.i` of a call, each as far as the other's item may see it, and from both of which the code
/// gives something for it. Then it may give the same results from both. So over all finite numbers
/// that the other items may hold there is one set of results for this item, and no number in it
/// says what they hold. Whether the item fails can hang on them, and how often each of several such
/// results comes.
pub proof fn lemma_given_is_the_items_own(
    t: SessionTrace,
    of: (nat, ContractId),
    r: CallItem,
    m2: Mem,
    vals: IMap<(int, int), Tensor>,
)
    requires
        contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(of)
            && contract_items_isolated(t, of) && r.c == t.opened.d.contracts[of.1] && run_can_call(
            t.opened.d,
            of,
            r.args,
            r.m,
            r.i,
        ),
        same_for_item(t.opened.sem.codecs, r.c, r.args, r.m, m2, placing_of(t.opened, of), r.i)
            && same_for_item(
            t.opened.sem.codecs,
            r.c,
            r.args,
            m2,
            r.m,
            placing_of(t.opened, of),
            r.i,
        ),
        gives_some(pinned_gives(launch_digests_of(r.c)), r.c, r.args, r.m, r.i) && gives_some(
            pinned_gives(launch_digests_of(r.c)),
            r.c,
            r.args,
            m2,
            r.i,
        ),
    ensures
        kernel_may_compute(r.c, r.args, r.m, r.i, vals) == kernel_may_compute(
            r.c,
            r.args,
            m2,
            r.i,
            vals,
        ),
{
    let r2 = CallItem { m: m2, ..r };
    assert(run_can_call(t.opened.d, of, r2.args, r2.m, r2.i)) by {
        reveal(run_can_call);
        reveal(same_for_item);
    }
    if kernel_may_compute(r.c, r.args, r.m, r.i, vals) {
        lemma_apart_used(t, of, r, vals);
    }
    if kernel_may_compute(r.c, r.args, m2, r.i, vals) {
        lemma_apart_used(t, of, r2, vals);
    }
    reveal(stays);
    reveal(kernel_may_compute);
}

/// **A number that a kernel of the run computed, it could have given whatever its other items held,
/// or it would have given nothing for the item** (`stays`), if the contract of that call keeps
/// items apart. Of no other contract is anything asked: one that mixes its items costs its own
/// numbers alone.
pub proof fn lemma_run_stays(t: SessionTrace, w: Served, at: (int, int, int, int))
    requires
        release_claim(t) && run_meets_assumptions(t, w),
        contract_items_isolated(t, contract_at(t, w, at)),
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) matches Some(c)
            && !uses_served_relation(t, c.0),
    ensures
        result_independent_at(t, w, at),
{
    let (k, u, i, b) = at;
    let (d, r) = (t.opened.d, read_run(t, w).r);
    let st = r.invocations[k];
    let (c, ev, q) = (contract_of(d, st.plan, u), st.units[u], plan_unit(d, st.plan, u).contract);
    reveal(run_meets_assumptions);
    reveal(computation);
    lemma_read_calls(t, w);
    lemma_computed_declared(t, w, at);
    assert(contracts_declared(d, t.opened.declared)) by {
        reveal(release_claim);
    }
    assert(!unit_engine_built(d, r, k, u)) by {
        if unit_engine_built(d, r, k, u) {
            assert(host_unit_computes(d, r, k, u, b, c.body[b].op));
            reveal(server_computes);
        }
    }
    assert(call_ran(t.opened.sem, d, r, k, u)) by {
        reveal(calls_ran);
    }
    assert(entry_int_pre_holds(c, ev.args, entry(ev)) && ev.events.len() == c.events.len()) by {
        reveal(call_ran);
    }
    assert(kernel_may_compute(c, ev.args, entry(ev), i, item_vals(c, ev, i))) by {
        reveal(kernel_results_allowed);
        assert(gave_at(t, w, (k, u, i)));
        reveal(gave_at);
    }
    assert(c == d.contracts[q] && ev.args == st.args && args_ok(d, st.plan, ev.args)
        && writes_apart(d, st.plan, ev.args) && bases_aligned(
        ev.args,
        d.plans[st.plan as int].frame,
        d.devices,
    ) && invocation_addresses_apart(d, st.plan, ev.args));
    assert(contract_at(t, w, at) == (st.plan, q));
    lemma_unit_runs(d, (st.plan, q), u);
    assert(run_can_call(d, (st.plan, q), ev.args, entry(ev), i)) by {
        reveal(run_can_call);
    }
    lemma_apart_used(
        t,
        (st.plan, q),
        CallItem { c, args: ev.args, m: entry(ev), i },
        item_vals(c, ev, i),
    );
    reveal(result_independent_at);
}

/// **A contract that mixes its items costs its own numbers, and no others**: what the call at `at`
/// computed is accepted item by item if the contract of that very call keeps its items apart,
/// whatever the other contracts of the session do.
pub proof fn theorem_one_contract_apart(t: SessionTrace, w: Served, at: (int, int, int, int))
    requires
        release_claim(t) && run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(
            t,
            w.r,
        ) && kernel_results_allowed(t, w),
        contract_items_isolated(t, contract_at(t, w, at)),
    ensures
        match computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) {
            Some(c) => !uses_served_relation(t, c.0) ==> item_isolation_accepts(t, w)(
                c.0,
                c.1,
                c.2,
            ),
            None => true,
        },
{
    if let Some(c) = computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) {
        if !uses_served_relation(t, c.0) {
            assert(run_meets_assumptions(t, w)) by {
                reveal(run_meets_assumptions);
            }
            lemma_run_stays(t, w, at);
            assert(computed_independently(t, w, c.0, c.1, c.2)) by {
                reveal(computed_independently);
            }
            reveal(item_isolation_accepts);
        }
    }
}

/// **The release claim, item by item.** Of any trace that the claim holds of by every measure that
/// fits, it holds by this one, by which a number that hangs on what a neighbour's item holds is a
/// miss, unless it is the exact one: that asks nothing of the kernels. If they keep the items of a
/// call apart, this measure accepts at each operator of a kernel just what the run's own one
/// accepts: so no word that is clean by the run's own measure is lost.
///
/// **For a client**: wherever a kernel gives results for an item, it may give the same ones
/// whatever finite numbers the other items hold (`lemma_given_is_the_items_own`). Whether it gives
/// any may hang on them: then the item faults, and the claim says nothing of a word that was
/// computed from it. Where the NaN reaches the scores of a word the request ends with an error
/// (`docs/guarantee/50d-non-finite-values.md`); before that nothing marks it
/// (`docs/guarantee/05i-wrong-numbers.md`). The law does not say that a result is right, nor that
/// an item does not fail beside others.
///
/// The second half asks it of each contract that verified startup found declared;
/// `theorem_one_contract_apart` asks it of one, for the numbers of that one.
///
/// What the second half is worth hangs on two things that are trusted with the premise.
/// `pinned_gives` is meant to be what the pinned code gives. And the ports whose cells place other
/// items: what stands there may move this item's number. The kernel's own declaration names them
/// (`placing_of`; trust assumption `kernel-contracts`), a plan has no word in it, and most kernels
/// have none; with every port among them a neighbour's number would be let through.
pub proof fn theorem_release_items_isolated(t: SessionTrace, w: Served)
    requires
        claimed_by_any(t) && release_claim(t),
    ensures
        fits(t, item_isolation_accepts(t, w)) && release_claim(
            judged_by(t, item_isolation_accepts(t, w)),
        ),
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
            && kernel_items_isolated(t) && kernel_results_allowed(t, w) ==> forall|
            op: OpId,
            ins: Seq<Seq<Tensor>>,
            x: Tensor,
        |
            !uses_served_relation(t, op) ==> #[trigger] item_isolation_accepts(t, w)(op, ins, x)
                == run_accepts(t, w)(op, ins, x),
{
    lemma_item_isolation_accepts_is_substitutable(t, w);
    assert(release_claim(judged_by(t, item_isolation_accepts(t, w)))) by {
        reveal(claimed_by_any);
    }
    if run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
        && kernel_items_isolated(t) && kernel_results_allowed(t, w) {
        assert(run_meets_assumptions(t, w)) by {
            reveal(run_meets_assumptions);
        }
        assert forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
            !uses_served_relation(t, op) implies #[trigger] item_isolation_accepts(t, w)(op, ins, x)
            == run_accepts(t, w)(op, ins, x) by {
            lemma_same_measure(t, w, (op, ins, x));
        }
    }
}

/// The contract of a call that computed the result of a kernel's operator is declared: the claim
/// says it of each unit that is no work of the host, and at such an operator the host computes
/// nothing.
proof fn lemma_computed_declared(t: SessionTrace, w: Served, at: (int, int, int, int))
    requires
        release_claim(t) && run_meets_assumptions(t, w),
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) matches Some(c)
            && !uses_served_relation(t, c.0),
    ensures
        t.opened.declared.contains(contract_at(t, w, at)),
{
    let (k, u, _, b) = at;
    let (d, r) = (t.opened.d, read_run(t, w).r);
    let (c, st) = (contract_of(d, r.invocations[k].plan, u), r.invocations[k]);
    reveal(run_meets_assumptions);
    reveal(computation);
    lemma_read_calls(t, w);
    assert(!unit_engine_built(d, r, k, u)) by {
        if unit_engine_built(d, r, k, u) {
            assert(host_unit_computes(d, r, k, u, b, c.body[b].op));
            reveal(server_computes);
        }
    }
    assert(contracts_declared(d, t.opened.declared)) by {
        reveal(release_claim);
    }
    reveal(contracts_declared);
    assert(!unit_host_built(d, st.plan, u));
    assert(t.opened.declared.contains((st.plan, d.plans[st.plan as int].units[u].contract)));
}

/// At one result of a kernel's operator the two measures say the same.
proof fn lemma_same_measure(t: SessionTrace, w: Served, c: (OpId, Seq<Seq<Tensor>>, Tensor))
    requires
        release_claim(t) && run_meets_assumptions(t, w) && kernel_items_isolated(t)
            && !uses_served_relation(t, c.0),
    ensures
        item_isolation_accepts(t, w)(c.0, c.1, c.2) == run_accepts(t, w)(c.0, c.1, c.2),
{
    let (cx, d, r) = (t.opened.sem.codecs, t.opened.d, read_run(t, w).r);
    assert(computed_independently(t, w, c.0, c.1, c.2) == computed_in(t, w, c.0, c.1, c.2)) by {
        reveal(computed_independently);
        reveal(computed_in);
        if computed_in(t, w, c.0, c.1, c.2) {
            let at = choose|at: (int, int, int, int)| #[trigger]
                computation(cx, d, r, at) == Some(c);
            lemma_computed_declared(t, w, at);
            reveal(kernel_items_isolated);
            lemma_run_stays(t, w, at);
        }
    }
    reveal(item_isolation_accepts);
    reveal(run_accepts);
}

/// **Each number that a clean word was computed from, item by item.** `v`: a value that the output
/// was computed from, of an operator of the graph that the plan runs. Its inputs are the values
/// that the graph names for it. At a decision and at an operator that the server computes the
/// library accepts it or it is the exact one. Every other number is the exact one, or one that a
/// kernel of this run computed from exactly those values, and could have computed whatever numbers
/// the other items of its call held, at the same tables, sizes, addresses and inputs that the
/// kernel's declaration names as placing other items, or would have given nothing for the item. So
/// for the kernels that sort tokens by expert, nothing is said when other tokens choose other
/// experts.
pub proof fn lemma_each_number_alone(t: SessionTrace, w: Served, e: ExplanationCase, v: ValueId)
    requires
        explains_output(
            reference_of(judged_by(t, item_isolation_accepts(t, w)).opened),
            e.rule,
            e.q,
            e.y,
            e.i,
            e.x,
        ),
        e.x.env.contains_key(v),
        ({
            let n = derive(t.opened.d.reference_graph, t.opened.d.cert);
            let op = n.nodes[v.node].op;
            !is_pad(n, e.x.step_graph, v.step) && !(n.kinds[op] is ClientInput) && !(
            n.kinds[op] is Weight)
        }),
    ensures
        ({
            let n = derive(t.opened.d.reference_graph, t.opened.d.cert);
            let (op, ids) = (n.nodes[v.node].op, input_ids(n, e.x.step_graph, v));
            let (ins, z) = (ok_values(e.x.env, ids), ok_value(e.x.env[v]));
            &&& forall|a: int, j: int|
                0 <= a < ids.len() && 0 <= j < ids[a].len() ==> e.x.env.contains_key(
                    #[trigger] ids[a][j],
                ) && e.x.env[ids[a][j]] is Ok
            &&& (t.opened.sem.policy.exact)(op, ins) == Some(z) || if uses_served_relation(t, op) {
                (t.opened.sem.policy.rel)(op, ins, z)
            } else {
                computed_independently(t, w, op, ins, z)
            }
        }),
{
    let m = reference_of(judged_by(t, item_isolation_accepts(t, w)).opened);
    let n = derive(m.graph, m.cert);
    let world = EvaluationContext {
        operator_graph: n,
        step_graph: e.x.step_graph,
        policy: m.sem.policy,
        codecs: m.sem.codecs,
        ingress: e.x.ingress,
        weights: m.weights,
    };
    let ids = input_ids(n, e.x.step_graph, v);
    assert(explains(world, ISet::empty(), e.x.env) && forall|v: ValueId| #[trigger]
        e.x.env.contains_key(v) ==> e.x.env[v] is Ok) by {
        reveal(explains_output);
    }
    assert(node_ok(world, ISet::empty(), e.x.env, v));
    assert forall|a: int, j: int|
        0 <= a < ids.len() && 0 <= j < ids[a].len() implies e.x.env.contains_key(
        #[trigger] ids[a][j],
    ) && e.x.env[ids[a][j]] is Ok by {
        assert(e.x.env.contains_key(ids[a][j]));
    }
    assert(all_ok(e.x.env, ids));
    assert((m.sem.policy.rel)(n.nodes[v.node].op, ok_values(e.x.env, ids), ok_value(e.x.env[v])));
    reveal(item_isolation_accepts);
}

/// **What a client read is its answer by this measure**, in this very run: so each output that is
/// clean by it has an explanation by it, of which `lemma_each_number_alone` speaks.
pub proof fn theorem_client_item_by_item(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>)
    requires
        answered_by_any(t, q, items) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
    ensures
        one_client(
            judged_by(t, item_isolation_accepts(t, w)),
            Served { sem: sem_with(t.opened.sem, item_isolation_accepts(t, w)), ..w },
            q,
            items,
        ),
{
    let rel = item_isolation_accepts(t, w);
    let (t2, w2) = (judged_by(t, rel), Served { sem: sem_with(t.opened.sem, rel), ..w });
    lemma_item_isolation_accepts_is_substitutable(t, w);
    lemma_same_runs(t, rel, w);
    assert(kernel_assumption(t2, w2.r)) by {
        reveal(kernel_units_ok);
    }
    assert(is_answer_so_far(t2, q, items)) by {
        reveal(answered_by_any);
    }
    reveal(is_answer_so_far);
}

// ---------------------------------------------------------------- The items that one goes on from
/// From the first of its run up to an item, each goes on.
proof fn lemma_run_goes_on(c: KernelContract, args: Args, m: Mem, i: int)
    requires
        i >= 0,
    ensures
        0 <= first_item_of_chain(c, args, m, i) <= i,
        forall|h: int|
            first_item_of_chain(c, args, m, i) < h <= i ==> #[trigger] item_continues_previous(
                c,
                args,
                m,
                h,
            ),
    decreases i,
{
    if i > 0 && item_continues_previous(c, args, m, i) {
        lemma_run_goes_on(c, args, m, i - 1);
    }
}

/// **The items that an item goes on from are steps of its own past**, by the binding alone and with
/// no word on what a kernel does: so what an item needs beside its own inputs is never another
/// request's.
pub proof fn lemma_goes_on_in_own_past(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    i: int,
    j: int,
)
    requires
        binding_ok(w, k, b, ev.args, names, entry(ev)),
        0 <= i < item_count(entry(ev), ev.args, k) && in_item_chain(k, ev.args, entry(ev), i, j),
        item_step(entry(ev), ev.args, names, b, i) is Some,
    ensures
        item_step(entry(ev), ev.args, names, b, j) matches Some(s) && comes_after(
            w.step_graph,
            item_step(entry(ev), ev.args, names, b, i)->Some_0,
            s,
        ),
{
    lemma_run_goes_on(k, ev.args, entry(ev), i);
    assert forall|h: int| j < h <= i implies !#[trigger] starts_here(k, ev, h) by {
        assert(item_continues_previous(k, ev.args, entry(ev), h));
        reveal(item_continues_previous);
        reveal(starts_here);
    }
    lemma_run_own_steps(w, k, b, ev, names, j, i);
}

// ---------------------------------------------------------------- Unified two-parameter S4
/// A backend's premise giver: for a declared contract `c` as plan `at.0` runs it, the set-valued
/// `Gives` relation of what its launches may compute for an item (together with the items it goes
/// on from). On GPUs this is `pinned_giver()` (`pinned_gives(launch_digests_of(c))`); on compiled
/// devices it is defined from the checked program text (plus pinned kernels where used).
pub type Giver = spec_fn((nat, ContractId), KernelContract) -> Gives;

/// The ports whose cells place other items in a call of contract `at.1` as plan `at.0` runs it. On
/// GPUs this is `gpu_placing(t.opened)`; on compiled devices with no placing ports this is
/// `empty_placing()`.
pub type Placing = spec_fn((nat, ContractId)) -> ISet<int>;

/// The GPU digest-keyed giver: what the pinned code of contract `c`'s launch digests may give.
#[verifier::opaque]
pub open spec fn pinned_giver() -> Giver {
    |_at: (nat, ContractId), c: KernelContract| pinned_gives(launch_digests_of(c))
}

/// No port places other items (for compiled devices and kernels without placing ports).
#[verifier::opaque]
pub open spec fn empty_placing() -> Placing {
    |_at: (nat, ContractId)| ISet::empty()
}

/// The GPU placing ports from the opened session's kernel declarations.
#[verifier::opaque]
pub open spec fn gpu_placing(o: PinnedStartup) -> Placing {
    |at: (nat, ContractId)| placing_of(o, at)
}

/// A set-valued `Gives` built from a per-item set function (allowing e.g. `{+0.0, -0.0}` and
/// rounding sets on compiled devices).
#[verifier::opaque]
pub open spec fn set_gives(
    f: spec_fn(KernelContract, Args, Mem, int) -> ISet<IMap<(int, int), Tensor>>,
) -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        f(c, args, m, i).contains(vals)
}

/// A singleton `Gives` built from a deterministic partial function (e.g. checked program text with
/// a single finite result per item, or `None` on fault).
#[verifier::opaque]
pub open spec fn singleton_gives(
    f: spec_fn(KernelContract, Args, Mem, int) -> Option<IMap<(int, int), Tensor>>,
) -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        f(c, args, m, i) == Some(vals)
}

/// Stronger separation without neighbour-induced drop: for every memory `m2` that is the same for
/// item `r.i`, the giver still gives `vals` (it may not drop to `!gives_some` whenever a neighbour
/// changes). Implies `stays`, and refuses givers that hide a neighbour dependence behind failure.
#[verifier::opaque]
pub open spec fn stays_without_drop(
    cx: CodecEnv,
    g: Gives,
    places: ISet<int>,
    r: CallItem,
    vals: IMap<(int, int), Tensor>,
) -> bool {
    &&& r.c.events.len() > 0
    &&& entry_int_pre_holds(r.c, r.args, r.m)
    &&& forall|m2: Mem| #[trigger]
        same_for_item(cx, r.c, r.args, r.m, m2, places, r.i) ==> g(r.c, r.args, m2, r.i, vals)
}

/// **Unified two-parameter S4 per contract**: contract `at.1`, as plan `at.0` runs it, keeps the
/// items of a call apart under premise giver `giver` and placing ports `places`.
#[verifier::opaque]
pub open spec fn contract_items_isolated_by(
    t: SessionTrace,
    giver: Giver,
    places: Placing,
    at: (nat, ContractId),
) -> bool {
    let c = t.opened.d.contracts[at.1];
    let g = giver(at, c);
    contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(at) ==> forall|
        args: Args,
        m: Mem,
        i: int,
        vals: IMap<(int, int), Tensor>,
    | #[trigger]
        g(c, args, m, i, vals) && run_can_call(t.opened.d, at, args, m, i) ==> stays(
            t.opened.sem.codecs,
            g,
            places(at),
            CallItem { c, args, m, i },
            vals,
        )
}

/// **Unified two-parameter S4, the contracts' half**: each declared contract keeps the items of a
/// call apart under `(giver, places)`.
#[verifier::opaque]
pub open spec fn items_isolated_by(t: SessionTrace, giver: Giver, places: Placing) -> bool {
    forall|at: (nat, ContractId)| #[trigger]
        t.opened.declared.contains(at) ==> contract_items_isolated_by(t, giver, places, at)
}

/// Unified two-parameter S4, one item of the run: item `at.2` of unit `at.1` of invocation `at.0`,
/// if computed on a device and whole with each item that it goes on from, is allowed by `giver`.
#[verifier::opaque]
pub open spec fn gave_at_by(t: SessionTrace, w: Served, giver: Giver, at: (int, int, int)) -> bool {
    let (k, u, i) = at;
    let r = read_run(t, w).r;
    let st = r.invocations[k];
    let q = plan_unit(t.opened.d, st.plan, u).contract;
    let (c, ev) = (contract_of(t.opened.d, st.plan, u), st.units[u]);
    0 <= k < r.invocations.len() && 0 <= u < st.units.len() && !unit_engine_built(
        t.opened.d,
        r,
        k,
        u,
    ) && 0 <= i < item_count(entry(ev), ev.args, c) && item_chain_whole(
        t.opened.sem.codecs,
        c,
        ev,
        i,
    ) ==> giver((st.plan, q), c)(c, ev.args, entry(ev), i, item_vals(c, ev, i))
}

/// **Unified two-parameter S4, the run's half**: each device call in the run gave, for each of its
/// items whose chain is whole, a value allowed by `giver`.
#[verifier::opaque]
pub open spec fn results_allowed_by(t: SessionTrace, w: Served, giver: Giver) -> bool {
    contracts_declared(t.opened.d, t.opened.declared) ==> forall|at: (int, int, int)| #[trigger]
        gave_at_by(t, w, giver, at)
}

/// Unified two-parameter S4 at one call of the run: what the call at `at` computed for its item
/// stays under `(giver, places)`.
#[verifier::opaque]
pub open spec fn result_independent_at_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
    at: (int, int, int, int),
) -> bool {
    let (k, u, i, _) = at;
    let r = read_run(t, w).r;
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    let of = contract_at(t, w, at);
    stays(
        t.opened.sem.codecs,
        giver(of, c),
        places(of),
        CallItem { c, args: ev.args, m: entry(ev), i },
        item_vals(c, ev, i),
    )
}

/// Unified two-parameter S4 witness for an operator value: some call of the run computed `x` for
/// `op` from `ins` and satisfies `result_independent_at_by(t, w, giver, places, at)`.
#[verifier::opaque]
pub open spec fn computed_independently_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
) -> bool {
    exists|at: (int, int, int, int)| #[trigger]
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) == Some((op, ins, x))
            && result_independent_at_by(t, w, giver, places, at)
}

/// **The unified run's own measure, item by item**: parameterized by `(giver, places)`, preserving
/// the exact semantics of [`item_isolation_accepts`].
#[verifier::opaque]
pub open spec fn item_isolation_accepts_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
) -> Accepts {
    |op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
        if uses_served_relation(t, op) {
            (t.opened.sem.policy.exact)(op, ins) == Some(x) || (t.opened.sem.policy.rel)(op, ins, x)
        } else {
            (t.opened.sem.policy.exact)(op, ins) == Some(x) || computed_independently_by(
                t,
                w,
                giver,
                places,
                op,
                ins,
                x,
            )
        }
}

/// The assumptions about devices, host and kernels hold of run `w` under a backend-supplied giver.
#[verifier::opaque]
pub open spec fn run_meets_assumptions_by(t: SessionTrace, w: Served, giver: Giver) -> bool {
    &&& run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
    &&& results_allowed_by(t, w, giver)
}

/// Stronger drop-free separation implies `stays`.
pub proof fn lemma_stays_without_drop_implies_stays(
    cx: CodecEnv,
    g: Gives,
    places: ISet<int>,
    r: CallItem,
    vals: IMap<(int, int), Tensor>,
)
    requires
        stays_without_drop(cx, g, places, r, vals),
    ensures
        stays(cx, g, places, r, vals),
{
    reveal(stays_without_drop);
    reveal(stays);
}

/// Any giver whose output set for item `i` depends only on the bytes in `needs(c, args, m, places,
/// i)` (such as a compiled-device program text, or a sorted-experts kernel reading own hidden
/// inputs plus all items' chosen-expert placing cells) satisfies `stays_without_drop` and `stays`.
pub proof fn lemma_set_text_gives_stays(
    cx: CodecEnv,
    f: spec_fn(KernelContract, Args, Mem, int) -> ISet<IMap<(int, int), Tensor>>,
    places: ISet<int>,
    r: CallItem,
    vals: IMap<(int, int), Tensor>,
)
    requires
        r.c.events.len() > 0 && entry_int_pre_holds(r.c, r.args, r.m),
        set_gives(f)(r.c, r.args, r.m, r.i, vals),
        forall|m2: Mem|
            m2.bytes.dom() == r.m.bytes.dom() && agree_on(
                r.m,
                m2,
                needs(r.c, r.args, r.m, places, r.i),
            ) ==> #[trigger] f(r.c, r.args, m2, r.i) == f(r.c, r.args, r.m, r.i),
    ensures
        stays_without_drop(cx, set_gives(f), places, r, vals),
        stays(cx, set_gives(f), places, r, vals),
{
    reveal(set_gives);
    let g = set_gives(f);
    assert(stays_without_drop(cx, g, places, r, vals)) by {
        reveal(stays_without_drop);
        assert forall|m2: Mem| #[trigger]
            same_for_item(cx, r.c, r.args, r.m, m2, places, r.i) implies g(
            r.c,
            r.args,
            m2,
            r.i,
            vals,
        ) by {
            reveal(same_for_item);
            assert(f(r.c, r.args, m2, r.i) == f(r.c, r.args, r.m, r.i));
        }
    }
    lemma_stays_without_drop_implies_stays(cx, g, places, r, vals);
}

/// Singleton-function corollary of [`lemma_set_text_gives_stays`]: for exact per-item compiled
/// program text returning `Some(vals)` depending only on `needs`.
pub proof fn lemma_singleton_text_gives_stays(
    cx: CodecEnv,
    f: spec_fn(KernelContract, Args, Mem, int) -> Option<IMap<(int, int), Tensor>>,
    places: ISet<int>,
    r: CallItem,
    vals: IMap<(int, int), Tensor>,
)
    requires
        r.c.events.len() > 0 && entry_int_pre_holds(r.c, r.args, r.m),
        singleton_gives(f)(r.c, r.args, r.m, r.i, vals),
        forall|m2: Mem|
            m2.bytes.dom() == r.m.bytes.dom() && agree_on(
                r.m,
                m2,
                needs(r.c, r.args, r.m, places, r.i),
            ) ==> #[trigger] f(r.c, r.args, m2, r.i) == f(r.c, r.args, r.m, r.i),
    ensures
        stays_without_drop(cx, singleton_gives(f), places, r, vals),
        stays(cx, singleton_gives(f), places, r, vals),
{
    reveal(singleton_gives);
    let g = singleton_gives(f);
    assert(stays_without_drop(cx, g, places, r, vals)) by {
        reveal(stays_without_drop);
        assert forall|m2: Mem| #[trigger]
            same_for_item(cx, r.c, r.args, r.m, m2, places, r.i) implies g(
            r.c,
            r.args,
            m2,
            r.i,
            vals,
        ) by {
            reveal(same_for_item);
            assert(f(r.c, r.args, m2, r.i) == f(r.c, r.args, r.m, r.i));
        }
    }
    lemma_stays_without_drop_implies_stays(cx, g, places, r, vals);
}

/// The unified measure fits for any `(giver, places)`, whatever the device launches do.
proof fn lemma_item_isolation_accepts_by_is_substitutable(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
)
    ensures
        fits(t, item_isolation_accepts_by(t, w, giver, places)),
{
    reveal(fits);
    reveal(item_isolation_accepts_by);
}

/// The unified law of one contract, used on one item of one call of it.
pub(super) proof fn lemma_apart_used_by(
    t: SessionTrace,
    giver: Giver,
    places: Placing,
    of: (nat, ContractId),
    r: CallItem,
    vals: IMap<(int, int), Tensor>,
)
    requires
        contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(of)
            && contract_items_isolated_by(t, giver, places, of) && r.c
            == t.opened.d.contracts[of.1],
        giver(of, r.c)(r.c, r.args, r.m, r.i, vals) && run_can_call(
            t.opened.d,
            of,
            r.args,
            r.m,
            r.i,
        ),
    ensures
        stays(t.opened.sem.codecs, giver(of, r.c), places(of), r, vals),
{
    reveal(contract_items_isolated_by);
    let c = t.opened.d.contracts[of.1];
    assert(giver(of, c)(c, r.args, r.m, r.i, vals));
    assert(r == CallItem { c, args: r.args, m: r.m, i: r.i });
}

/// **What is given for an item is the item's own (unified)**: under any `(giver, places)`, two
/// memories that are the same for item `r.i` and from both of which `giver` gives something allow
/// the exact same set of results for item `r.i`.
pub proof fn lemma_given_is_the_items_own_by(
    t: SessionTrace,
    giver: Giver,
    places: Placing,
    of: (nat, ContractId),
    r: CallItem,
    m2: Mem,
    vals: IMap<(int, int), Tensor>,
)
    requires
        contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(of)
            && contract_items_isolated_by(t, giver, places, of) && r.c == t.opened.d.contracts[of.1]
            && run_can_call(t.opened.d, of, r.args, r.m, r.i),
        same_for_item(t.opened.sem.codecs, r.c, r.args, r.m, m2, places(of), r.i) && same_for_item(
            t.opened.sem.codecs,
            r.c,
            r.args,
            m2,
            r.m,
            places(of),
            r.i,
        ),
        gives_some(giver(of, r.c), r.c, r.args, r.m, r.i) && gives_some(
            giver(of, r.c),
            r.c,
            r.args,
            m2,
            r.i,
        ),
    ensures
        giver(of, r.c)(r.c, r.args, r.m, r.i, vals) == giver(of, r.c)(r.c, r.args, m2, r.i, vals),
{
    let r2 = CallItem { m: m2, ..r };
    assert(run_can_call(t.opened.d, of, r2.args, r2.m, r2.i)) by {
        reveal(run_can_call);
        reveal(same_for_item);
    }
    if giver(of, r.c)(r.c, r.args, r.m, r.i, vals) {
        lemma_apart_used_by(t, giver, places, of, r, vals);
    }
    if giver(of, r.c)(r.c, r.args, m2, r.i, vals) {
        lemma_apart_used_by(t, giver, places, of, r2, vals);
    }
    reveal(stays);
}

/// The contract of a call that computed a kernel's operator is declared (under any giver).
proof fn lemma_computed_declared_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    at: (int, int, int, int),
)
    requires
        release_claim(t) && run_meets_assumptions_by(t, w, giver),
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) matches Some(c)
            && !uses_served_relation(t, c.0),
    ensures
        t.opened.declared.contains(contract_at(t, w, at)),
{
    let (k, u, _, b) = at;
    let (d, r) = (t.opened.d, read_run(t, w).r);
    let (c, st) = (contract_of(d, r.invocations[k].plan, u), r.invocations[k]);
    reveal(run_meets_assumptions_by);
    reveal(computation);
    lemma_read_calls(t, w);
    assert(!unit_engine_built(d, r, k, u)) by {
        if unit_engine_built(d, r, k, u) {
            assert(host_unit_computes(d, r, k, u, b, c.body[b].op));
            reveal(server_computes);
        }
    }
    assert(contracts_declared(d, t.opened.declared)) by {
        reveal(release_claim);
    }
    reveal(contracts_declared);
    assert(!unit_host_built(d, st.plan, u));
    assert(t.opened.declared.contains((st.plan, d.plans[st.plan as int].units[u].contract)));
}

/// **Unified per-launch `stays`**: every kernel-computed result satisfies
/// `result_independent_at_by(t, w, giver, places, at)`.
pub proof fn lemma_run_stays_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
    at: (int, int, int, int),
)
    requires
        release_claim(t) && run_meets_assumptions_by(t, w, giver),
        contract_items_isolated_by(t, giver, places, contract_at(t, w, at)),
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) matches Some(c)
            && !uses_served_relation(t, c.0),
    ensures
        result_independent_at_by(t, w, giver, places, at),
{
    let (k, u, i, b) = at;
    let (d, r) = (t.opened.d, read_run(t, w).r);
    let st = r.invocations[k];
    let (c, ev, q) = (contract_of(d, st.plan, u), st.units[u], plan_unit(d, st.plan, u).contract);
    reveal(run_meets_assumptions_by);
    reveal(computation);
    lemma_read_calls(t, w);
    lemma_computed_declared_by(t, w, giver, at);
    assert(contracts_declared(d, t.opened.declared)) by {
        reveal(release_claim);
    }
    assert(!unit_engine_built(d, r, k, u)) by {
        if unit_engine_built(d, r, k, u) {
            assert(host_unit_computes(d, r, k, u, b, c.body[b].op));
            reveal(server_computes);
        }
    }
    assert(call_ran(t.opened.sem, d, r, k, u)) by {
        reveal(calls_ran);
    }
    assert(entry_int_pre_holds(c, ev.args, entry(ev)) && ev.events.len() == c.events.len()) by {
        reveal(call_ran);
    }
    assert(giver((st.plan, q), c)(c, ev.args, entry(ev), i, item_vals(c, ev, i))) by {
        reveal(results_allowed_by);
        assert(gave_at_by(t, w, giver, (k, u, i)));
        reveal(gave_at_by);
    }
    assert(c == d.contracts[q] && ev.args == st.args && args_ok(d, st.plan, ev.args)
        && writes_apart(d, st.plan, ev.args) && bases_aligned(
        ev.args,
        d.plans[st.plan as int].frame,
        d.devices,
    ) && invocation_addresses_apart(d, st.plan, ev.args));
    assert(contract_at(t, w, at) == (st.plan, q));
    lemma_unit_runs(d, (st.plan, q), u);
    assert(run_can_call(d, (st.plan, q), ev.args, entry(ev), i)) by {
        reveal(run_can_call);
    }
    lemma_apart_used_by(
        t,
        giver,
        places,
        (st.plan, q),
        CallItem { c, args: ev.args, m: entry(ev), i },
        item_vals(c, ev, i),
    );
    reveal(result_independent_at_by);
}

/// **Unified one-contract isolation (baseline semantics)**: what the call at `at` computed is
/// accepted by `item_isolation_accepts_by` if that contract alone isolates items under
/// `(giver, places)`.
pub proof fn theorem_one_contract_apart_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
    at: (int, int, int, int),
)
    requires
        release_claim(t) && run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(
            t,
            w.r,
        ) && results_allowed_by(t, w, giver),
        contract_items_isolated_by(t, giver, places, contract_at(t, w, at)),
    ensures
        match computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) {
            Some(c) => !uses_served_relation(t, c.0) ==> item_isolation_accepts_by(
                t,
                w,
                giver,
                places,
            )(c.0, c.1, c.2),
            None => true,
        },
{
    if let Some(c) = computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) {
        if !uses_served_relation(t, c.0) {
            assert(run_meets_assumptions_by(t, w, giver)) by {
                reveal(run_meets_assumptions_by);
            }
            lemma_run_stays_by(t, w, giver, places, at);
            assert(computed_independently_by(t, w, giver, places, c.0, c.1, c.2)) by {
                reveal(computed_independently_by);
            }
            reveal(item_isolation_accepts_by);
        }
    }
}

/// At one non-`Discrete` device operator, the unified isolation measure matches `run_accepts`.
proof fn lemma_same_measure_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
    c: (OpId, Seq<Seq<Tensor>>, Tensor),
)
    requires
        release_claim(t) && run_meets_assumptions_by(t, w, giver) && items_isolated_by(
            t,
            giver,
            places,
        ) && !uses_served_relation(t, c.0),
    ensures
        item_isolation_accepts_by(t, w, giver, places)(c.0, c.1, c.2) == run_accepts(t, w)(
            c.0,
            c.1,
            c.2,
        ),
{
    let (cx, d, r) = (t.opened.sem.codecs, t.opened.d, read_run(t, w).r);
    assert(computed_independently_by(t, w, giver, places, c.0, c.1, c.2) == computed_in(
        t,
        w,
        c.0,
        c.1,
        c.2,
    )) by {
        reveal(computed_independently_by);
        reveal(computed_in);
        if computed_in(t, w, c.0, c.1, c.2) {
            let at = choose|at: (int, int, int, int)| #[trigger]
                computation(cx, d, r, at) == Some(c);
            lemma_computed_declared_by(t, w, giver, at);
            reveal(items_isolated_by);
            lemma_run_stays_by(t, w, giver, places, at);
        }
    }
    reveal(item_isolation_accepts_by);
    reveal(run_accepts);
}

/// **The unified two-parameter S4 release theorem (baseline semantics)**: equates
/// `item_isolation_accepts_by` with `run_accepts` on non-served-relation operators of run `w`
/// under any backend-supplied `(giver, places)` (GPU digest-based `pinned_giver()` with
/// `gpu_placing`, or compiled-device checked-text giver with `empty_placing()` or sorted-expert
/// placing), preserving the exact semantics of [`theorem_release_items_isolated`]. For what a
/// client read under this measure, see [`theorem_client_item_by_item_by`].
pub proof fn theorem_release_items_isolated_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
)
    requires
        claimed_by_any(t) && release_claim(t),
    ensures
        fits(t, item_isolation_accepts_by(t, w, giver, places)) && release_claim(
            judged_by(t, item_isolation_accepts_by(t, w, giver, places)),
        ),
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
            && items_isolated_by(t, giver, places) && results_allowed_by(t, w, giver) ==> forall|
            op: OpId,
            ins: Seq<Seq<Tensor>>,
            x: Tensor,
        |
            !uses_served_relation(t, op) ==> #[trigger] item_isolation_accepts_by(
                t,
                w,
                giver,
                places,
            )(op, ins, x) == run_accepts(t, w)(op, ins, x),
{
    lemma_item_isolation_accepts_by_is_substitutable(t, w, giver, places);
    assert(release_claim(judged_by(t, item_isolation_accepts_by(t, w, giver, places)))) by {
        reveal(claimed_by_any);
    }
    if run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
        && items_isolated_by(t, giver, places) && results_allowed_by(t, w, giver) {
        assert(run_meets_assumptions_by(t, w, giver)) by {
            reveal(run_meets_assumptions_by);
        }
        assert forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
            !uses_served_relation(t, op) implies #[trigger] item_isolation_accepts_by(
            t,
            w,
            giver,
            places,
        )(op, ins, x) == run_accepts(t, w)(op, ins, x) by {
            lemma_same_measure_by(t, w, giver, places, (op, ins, x));
        }
    }
}

/// **Each number that a clean word was computed from, unified across backends (baseline
/// semantics).**
pub proof fn lemma_each_number_alone_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
    e: ExplanationCase,
    v: ValueId,
)
    requires
        explains_output(
            reference_of(judged_by(t, item_isolation_accepts_by(t, w, giver, places)).opened),
            e.rule,
            e.q,
            e.y,
            e.i,
            e.x,
        ),
        e.x.env.contains_key(v),
        ({
            let n = derive(t.opened.d.reference_graph, t.opened.d.cert);
            let op = n.nodes[v.node].op;
            !is_pad(n, e.x.step_graph, v.step) && !(n.kinds[op] is ClientInput) && !(
            n.kinds[op] is Weight)
        }),
    ensures
        ({
            let n = derive(t.opened.d.reference_graph, t.opened.d.cert);
            let (op, ids) = (n.nodes[v.node].op, input_ids(n, e.x.step_graph, v));
            let (ins, z) = (ok_values(e.x.env, ids), ok_value(e.x.env[v]));
            &&& forall|a: int, j: int|
                0 <= a < ids.len() && 0 <= j < ids[a].len() ==> e.x.env.contains_key(
                    #[trigger] ids[a][j],
                ) && e.x.env[ids[a][j]] is Ok
            &&& (t.opened.sem.policy.exact)(op, ins) == Some(z) || if uses_served_relation(t, op) {
                (t.opened.sem.policy.rel)(op, ins, z)
            } else {
                computed_independently_by(t, w, giver, places, op, ins, z)
            }
        }),
{
    let m = reference_of(judged_by(t, item_isolation_accepts_by(t, w, giver, places)).opened);
    let n = derive(m.graph, m.cert);
    let world = EvaluationContext {
        operator_graph: n,
        step_graph: e.x.step_graph,
        policy: m.sem.policy,
        codecs: m.sem.codecs,
        ingress: e.x.ingress,
        weights: m.weights,
    };
    let ids = input_ids(n, e.x.step_graph, v);
    assert(explains(world, ISet::empty(), e.x.env) && forall|v: ValueId| #[trigger]
        e.x.env.contains_key(v) ==> e.x.env[v] is Ok) by {
        reveal(explains_output);
    }
    assert(node_ok(world, ISet::empty(), e.x.env, v));
    assert forall|a: int, j: int|
        0 <= a < ids.len() && 0 <= j < ids[a].len() implies e.x.env.contains_key(
        #[trigger] ids[a][j],
    ) && e.x.env[ids[a][j]] is Ok by {
        assert(e.x.env.contains_key(ids[a][j]));
    }
    assert(all_ok(e.x.env, ids));
    assert((m.sem.policy.rel)(n.nodes[v.node].op, ok_values(e.x.env, ids), ok_value(e.x.env[v])));
    reveal(item_isolation_accepts_by);
}

/// **What a client read is its answer by the unified S4 measure (baseline semantics)**, in this
/// very run: so each output that is clean by it has an explanation by it, of which
/// `lemma_each_number_alone_by` speaks.
pub proof fn theorem_client_item_by_item_by(
    t: SessionTrace,
    w: Served,
    giver: Giver,
    places: Placing,
    q: ReqId,
    items: Seq<ItemV>,
)
    requires
        answered_by_any(t, q, items) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
    ensures
        one_client(
            judged_by(t, item_isolation_accepts_by(t, w, giver, places)),
            Served {
                sem: sem_with(t.opened.sem, item_isolation_accepts_by(t, w, giver, places)),
                ..w
            },
            q,
            items,
        ),
{
    let rel = item_isolation_accepts_by(t, w, giver, places);
    let (t2, w2) = (judged_by(t, rel), Served { sem: sem_with(t.opened.sem, rel), ..w });
    lemma_item_isolation_accepts_by_is_substitutable(t, w, giver, places);
    lemma_same_runs(t, rel, w);
    assert(kernel_assumption(t2, w2.r)) by {
        reveal(kernel_units_ok);
    }
    assert(is_answer_so_far(t2, q, items)) by {
        reveal(answered_by_any);
    }
    reveal(is_answer_so_far);
}

/// **GPU item isolation is the exact `(pinned_giver(), gpu_placing(t.opened))` instance of unified
/// S4**: every predicate and the induced acceptance measure coincide identically.
pub proof fn lemma_gpu_is_unified_s4(
    t: SessionTrace,
    w: Served,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
)
    ensures
        kernel_items_isolated(t) == items_isolated_by(t, pinned_giver(), gpu_placing(t.opened)),
        kernel_results_allowed(t, w) == results_allowed_by(t, w, pinned_giver()),
        item_isolation_accepts(t, w)(op, ins, x) == item_isolation_accepts_by(
            t,
            w,
            pinned_giver(),
            gpu_placing(t.opened),
        )(op, ins, x),
{
    let g = pinned_giver();
    let p = gpu_placing(t.opened);
    assert(kernel_items_isolated(t) == items_isolated_by(t, g, p)) by {
        reveal(kernel_items_isolated);
        reveal(items_isolated_by);
        assert forall|at: (nat, ContractId)| #[trigger]
            t.opened.declared.contains(at) implies contract_items_isolated(t, at)
            == contract_items_isolated_by(t, g, p, at) by {
            reveal(contract_items_isolated);
            reveal(contract_items_isolated_by);
            reveal(pinned_giver);
            reveal(gpu_placing);
            if contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(at) {
                let c = t.opened.d.contracts[at.1];
                assert(g(at, c) == pinned_gives(launch_digests_of(c)));
                assert(p(at) == placing_of(t.opened, at));
                if contract_items_isolated(t, at) {
                    assert forall|args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
                     #[trigger]
                        g(at, c)(c, args, m, i, vals) && run_can_call(
                            t.opened.d,
                            at,
                            args,
                            m,
                            i,
                        ) implies stays(
                        t.opened.sem.codecs,
                        g(at, c),
                        p(at),
                        CallItem { c, args, m, i },
                        vals,
                    ) by {
                        assert(kernel_may_compute(c, args, m, i, vals)) by {
                            reveal(kernel_may_compute);
                        }
                    }
                }
                if contract_items_isolated_by(t, g, p, at) {
                    assert forall|args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
                     #[trigger]
                        kernel_may_compute(c, args, m, i, vals) && run_can_call(
                            t.opened.d,
                            at,
                            args,
                            m,
                            i,
                        ) implies stays(
                        t.opened.sem.codecs,
                        pinned_gives(launch_digests_of(c)),
                        placing_of(t.opened, at),
                        CallItem { c, args, m, i },
                        vals,
                    ) by {
                        assert(g(at, c)(c, args, m, i, vals)) by {
                            reveal(kernel_may_compute);
                        }
                    }
                }
            }
        }
    }
    assert(kernel_results_allowed(t, w) == results_allowed_by(t, w, g)) by {
        reveal(kernel_results_allowed);
        reveal(results_allowed_by);
        assert forall|at: (int, int, int)|
            #![trigger gave_at(t, w, at)]
            #![trigger gave_at_by(t, w, g, at)]
            gave_at(t, w, at) == gave_at_by(t, w, g, at) by {
            reveal(gave_at);
            reveal(gave_at_by);
            reveal(kernel_may_compute);
            reveal(pinned_giver);
        }
        if kernel_results_allowed(t, w) && contracts_declared(t.opened.d, t.opened.declared) {
            assert forall|at: (int, int, int)| #[trigger] gave_at_by(t, w, g, at) by {
                assert(gave_at(t, w, at));
            }
        }
        if results_allowed_by(t, w, g) && contracts_declared(t.opened.d, t.opened.declared) {
            assert forall|at: (int, int, int)| #[trigger] gave_at(t, w, at) by {
                assert(gave_at_by(t, w, g, at));
            }
        }
    }
    assert(computed_independently(t, w, op, ins, x) == computed_independently_by(
        t,
        w,
        g,
        p,
        op,
        ins,
        x,
    )) by {
        reveal(computed_independently);
        reveal(computed_independently_by);
        assert forall|at: (int, int, int, int)|
            result_independent_at(t, w, at) == result_independent_at_by(t, w, g, p, at) by {
            reveal(result_independent_at);
            reveal(result_independent_at_by);
            reveal(pinned_giver);
            reveal(gpu_placing);
        }
    }
    reveal(item_isolation_accepts);
    reveal(item_isolation_accepts_by);
}

} // verus!
