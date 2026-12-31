//! `lemma_compose`, the part about presence: every value a unit reads is in the valuation when it
//! runs.
//!
//! - `lemma_entry_fresh`: no unit of the invocation defines a value the step's entry assertions
//!   name. An entry `Stores` puts the value it names in the entry valuation, and the units define
//!   only values that are not in it (`invocation_fresh`).
//! - `lemma_inputs_of_stored`: a unit's stored ports give its whole `inputs_hold`. A stored member
//!   is in the valuation because its `Stores` names it; a padding member has no stored point, and
//!   is there because the entry valuation holds every padding value (`pads_present`).
//!
//! Both are stated over the core's own definitions, so they do not depend on how the induction
//! carries its invariant.
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use super::compose_induct::*;
#[cfg(verus_keep_ghost)]
use super::compose_reach::*;
use vstd::prelude::*;

verus! {

/// A value an entry `Stores` names at a point is in the entry valuation.
#[verifier::spinoff_prover]
proof fn lemma_entry_named(cx: CodecEnv, d: Deployment, st: PlanInvocation, env0: Env, id: ValueId)
    requires
        entry_holds(cx, d, st, env0),
        value_named_at_entry(d, st, id),
    ensures
        env0.contains_key(id),
{
    hide(in_box);
    hide(guards_hold);
    hide(guards_defined);
    hide(target_id);
    hide(view_scalar);
    let plan = d.plans[st.plan as int];
    let m = invocation_entry(st);
    let (x, pt) = choose|x: int, pt: Point|
        #![trigger target_id(m, st.args, st.names, plan.entry[x]->Stores_target, pt)]
        0 <= x < plan.entry.len() && plan.entry[x] is Stores && in_box(
            st.args,
            pt,
            plan.entry[x]->Stores_view.rank,
            plan.entry[x]->Stores_view.bounds,
        ) && guards_hold(m, st.args, pt, plan.entry[x]->Stores_view.guards) && (match target_id(
            m,
            st.args,
            st.names,
            plan.entry[x]->Stores_target,
            pt,
        ) {
            Some((tid, _e)) => tid == id,
            None => false,
        });
    let a = plan.entry[x];
    let (view, target) = (a->Stores_view, a->Stores_target);
    assert(holds(cx, m, st.args, st.names, a, env0));
    assert(a == MemAssert::Stores { view, target });
    assert(in_box(st.args, pt, view.rank, view.bounds));
    assert(stores_at(cx, m, st.args, st.names, view, target, env0, pt));
}

/// **Entry freshness**: no unit of the invocation defines a value the step's entry names.
#[verifier::spinoff_prover]
pub proof fn lemma_entry_fresh(cx: CodecEnv, d: Deployment, st: PlanInvocation, env0: Env)
    requires
        invocation_fresh(d, st, env0),
        entry_holds(cx, d, st, env0),
    ensures
        entry_fresh(d, st),
{
    hide(value_named_at_entry);
    hide(entry_holds);
    assert forall|u: int, id: ValueId|
        0 <= u < st.units.len() && value_named_at_entry(d, st, id) implies !(#[trigger] defines(
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.units[u],
        st.names,
        id,
    )) by {
        lemma_entry_named(cx, d, st, env0, id);
    }
}

/// The padding members of unit `n` are in any valuation that extends the entry one.
#[verifier::spinoff_prover]
proof fn lemma_unit_pads(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env0: Env,
    env: Env,
    n: int,
)
    requires
        0 <= n < st.units.len(),
        invocation_names_ok(w, d, st),
        pads_present(w, env0),
        env0.submap_of(env),
    ensures
        pad_members_present(
            w,
            contract_of(d, st.plan, n),
            plan_unit(d, st.plan, n).binding,
            entry(st.units[n]),
            st.args,
            st.names,
            env,
        ),
{
    hide(instantiated);
    hide(is_pad);
    hide(member_id);
    hide(member_count);
    hide(item_count);
    hide(members_exact);
    hide(zeros_are_padding);
    hide(item_step);
    hide(defines);
    hide(body_value_id);
    let (k, b, m) = (
        contract_of(d, st.plan, n),
        plan_unit(d, st.plan, n).binding,
        entry(st.units[n]),
    );
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, st.args, st.names, b.inputs[p], i, j)]
        0 <= i < item_count(m, st.args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            st.args,
            k.inputs[p],
            i,
        ) implies match member_id(m, st.args, st.names, b.inputs[p], i, j) {
        Some(id) => is_pad(w.operator_graph, w.step_graph, id.step) ==> env.contains_key(id),
        None => true,
    } by {
        assert(member_id(
            entry(st.units[n]),
            st.args,
            st.names,
            plan_unit(d, st.plan, n).binding.inputs[p],
            i,
            j,
        ) is Some);
        let id = member_id(m, st.args, st.names, b.inputs[p], i, j).unwrap();
        assert(instantiated(w.operator_graph, w.step_graph, id));
        if is_pad(w.operator_graph, w.step_graph, id.step) {
            assert(env0.contains_key(id));
        }
    }
}

/// **A unit's stored ports give its `inputs_hold`**, in any valuation that extends the entry one.
#[verifier::spinoff_prover]
pub proof fn lemma_inputs_of_stored(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env0: Env,
    env: Env,
    n: int,
)
    requires
        0 <= n < st.units.len(),
        invocation_names_ok(w, d, st),
        pads_present(w, env0),
        env0.submap_of(env),
        binding_ok(
            w,
            contract_of(d, st.plan, n),
            plan_unit(d, st.plan, n).binding,
            st.args,
            st.names,
            entry(st.units[n]),
        ),
        unit_inputs_stored(w.codecs, d, st, env, n),
    ensures
        inputs_hold(
            w.codecs,
            entry(st.units[n]),
            st.args,
            st.names,
            contract_of(d, st.plan, n),
            plan_unit(d, st.plan, n).binding,
            env,
        ),
{
    lemma_unit_pads(w, d, st, env0, env, n);
    lemma_members_present(
        w,
        contract_of(d, st.plan, n),
        plan_unit(d, st.plan, n).binding,
        w.codecs,
        entry(st.units[n]),
        st.args,
        st.names,
        env,
    );
}

/// **The inputs of unit `n`**, over the valuation after the `n` units before it: seal's value half
/// gives the stored ports, and `pads_present` the padding members.
#[verifier::spinoff_prover]
pub proof fn lemma_inputs_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
    n: nat,
)
    requires
        reaching_values_ok(d),
        n < st.units.len(),
        reach_invocation(w, d, st),
        entry_holds(w.codecs, d, st, env0),
        pads_present(w, env0),
        compose_inv(w, d, st, mk, env0, n),
        binding_ok(
            w,
            contract_of(d, st.plan, n as int),
            plan_unit(d, st.plan, n as int).binding,
            st.args,
            st.names,
            entry(st.units[n as int]),
        ),
    ensures
        inputs_hold(
            w.codecs,
            entry(st.units[n as int]),
            st.args,
            st.names,
            contract_of(d, st.plan, n as int),
            plan_unit(d, st.plan, n as int).binding,
            fold_env(w, d, st, env0, n),
        ),
{
    lemma_inputs_stored_at(w, d, st, mk, env0, n);
    lemma_inputs_of_stored(w, d, st, env0, fold_env(w, d, st, env0, n), n as int);
}

/// **Control: without the padding values the inputs do not hold.** If a unit reads a padding value
/// that the valuation lacks, its `inputs_hold` is false, so `pads_present` is needed and not a
/// formality.
pub proof fn lemma_control_missing_pad(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    i: int,
    p: int,
    j: int,
    id: ValueId,
)
    requires
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ),
        member_id(m, args, names, b.inputs[p], i, j) == Some(id),
        is_pad(w.operator_graph, w.step_graph, id.step),
        !env.contains_key(id),
    ensures
        !inputs_hold(cx, m, args, names, k, b, env),
{
    if inputs_hold(cx, m, args, names, k, b, env) {
        assert(member_id(m, args, names, b.inputs[p], i, j) is Some);
    }
}

} // verus!
