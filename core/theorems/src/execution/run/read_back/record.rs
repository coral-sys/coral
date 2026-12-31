//! **One invocation over the seen run** (`lemma_seen_invocation`): `lemma_compose`'s induction over
//! the units, with the seen world in what explains the values and the leaves as memory holds them
//! in what memory holds. Each unit goes through `lemma_seen_unit`; the seal's facts about bindings,
//! inputs and exits are those of the run as it was.
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_holds::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_induct::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_present::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_reach::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_seal::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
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
use crate::execution::run::read_back::unit::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What an invocation asks before its first unit: it is an invocation of the run, and `env0`
/// explains the seen world and holds at the invocation's entry with the leaves as held.
#[verifier::opaque]
pub open spec fn invocation_ready(sn: ReadRun, j: int, taint: ISet<ValueId>, env0: Env) -> bool {
    let (w, st, held) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        sn.r.invocations[j],
        as_held(sn.d, sn.r, sn.a, env0),
    );
    &&& 0 <= j < sn.r.invocations.len() && seal(sn.sem.policy, sn.d) && step_graph_wf(
        sn.r.step_graph,
    )
    &&& invocation_shape_ok(sn.d, st) && invocation_args_ok(sn.d, st) && invocation_names_ok(
        w,
        sn.d,
        st,
    ) && invocation_framed(sn.sem, sn.d, st)
    &&& invocation_taint(sn.sem, sn.d, st).subset_of(taint)
    &&& explains(w, taint, leaf_env(sn.d, sn.r))
    &&& explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env0)
    &&& entry_holds(sn.sem.codecs, sn.d, st, held)
    &&& invocation_fresh(sn.d, st, env0)
    &&& pads_present(w, env0)
}

/// The invariant after `n` units.
#[verifier::opaque]
spec fn units_done(sn: ReadRun, j: int, taint: ISet<ValueId>, env0: Env, n: nat) -> bool {
    let (st, env) = (sn.r.invocations[j], seen_fold(sn, sn.r.invocations[j], env0, n));
    &&& env0.submap_of(env)
    &&& forall|id: ValueId| #[trigger]
        env.contains_key(id) <==> env0.contains_key(id) || defined_before(sn.d, st, n, id)
    &&& explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env)
    &&& outputs_before(sn.sem.codecs, sn.d, st, as_held(sn.d, sn.r, sn.a, env), n as int)
}

/// More values, more held values.
proof fn lemma_held_grows(d: Deployment, r: Run, a: TokenSources, env: Env, env1: Env)
    requires
        env.submap_of(env1),
    ensures
        as_held(d, r, a, env).submap_of(as_held(d, r, a, env1)),
{
    let (h, h1) = (as_held(d, r, a, env), as_held(d, r, a, env1));
    assert forall|id: ValueId| #[trigger] h.contains_key(id) implies h1.contains_key(id) && h1[id]
        == h[id] by {
        assert(env.dom().contains(id));
        assert(env1.dom().contains(id) && env1[id] == env[id]);
    }
}

/// Unit `n` finds in memory what it needs.
proof fn lemma_unit_ready_at(sn: ReadRun, j: int, taint: ISet<ValueId>, env0: Env, n: nat)
    requires
        invocation_ready(sn, j, taint, env0),
        units_done(sn, j, taint, env0, n),
        n < sn.r.invocations[j].units.len(),
    ensures
        unit_ready(sn, j, n as int, taint, seen_fold(sn, sn.r.invocations[j], env0, n)),
{
    reveal(invocation_ready);
    reveal(units_done);
    reveal(unit_ready);
    reveal(invocation_framed);
    let (w, st) = (evaluation_context_of(sn.sem, sn.d, sn.r), sn.r.invocations[j]);
    let env = seen_fold(sn, st, env0, n);
    let (held0, held) = (as_held(sn.d, sn.r, sn.a, env0), as_held(sn.d, sn.r, sn.a, env));
    let (k, b, ev) = (
        contract_of(sn.d, st.plan, n as int),
        plan_unit(sn.d, st.plan, n as int).binding,
        st.units[n as int],
    );
    assert(sem_of(w) == sn.sem);
    lemma_held_grows(sn.d, sn.r, sn.a, env0, env);
    lemma_seal_units(w, sn.d, st, held0);
    lemma_entry_fresh(sn.sem.codecs, sn.d, st, held0);
    lemma_entry_mono(sn.sem.codecs, sn.d, st, held0, held);
    lemma_seal_values(sn.sem.policy, sn.d);
    assert(reach_premises(sn.d, w, st, held));
    assert(unit_inputs_stored(sn.sem.codecs, sn.d, st, held, n as int)) by {
        assert(outputs_before(sn.sem.codecs, sn.d, st, held, n as int));
    }
    lemma_inputs_of_stored(w, sn.d, st, held0, held, n as int);
    lemma_faults_at(w, sn.d, st, taint, n);
    assert(ev.args == st.args && event_chain_ok(ev) && meets_frame(k, sn.sem.codecs, ev));
    assert forall|id: ValueId| #[trigger] defines(k, b, ev, st.names, id) implies !env.contains_key(
        id,
    ) by {
        lemma_defined_once(w, sn.d, st, n, id);
    }
}

/// No earlier unit of the invocation defines a value that unit `n` defines.
proof fn lemma_defined_once(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    n: nat,
    id: ValueId,
)
    requires
        invocation_names_ok(w, d, st),
        n < st.units.len(),
        defines(
            contract_of(d, st.plan, n as int),
            plan_unit(d, st.plan, n as int).binding,
            st.units[n as int],
            st.names,
            id,
        ),
    ensures
        !defined_before(d, st, n, id),
{
    if defined_before(d, st, n, id) {
        let u = choose|u: int|
            0 <= u < n && #[trigger] defines(
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
                st.names,
                id,
            );
        assert(u != n as int);
    }
}

/// The invariant after each unit.
proof fn lemma_units_done(sn: ReadRun, j: int, taint: ISet<ValueId>, env0: Env, n: nat)
    requires
        join_right(sn.sem, sn.d, sn.a) && join_placed(sn.d, sn.a) && join_apart(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a) && joins_took_words(sn.sem, sn.d, sn.r, sn.a, sn.rd)
            && words_sized(sn.d, sn.r, sn.a, sn.rd),
        invocation_ready(sn, j, taint, env0),
        n <= sn.r.invocations[j].units.len(),
    ensures
        units_done(sn, j, taint, env0, n),
    decreases n,
{
    let st = sn.r.invocations[j];
    if n == 0 {
        reveal(units_done);
        assert(explains(
            evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
            taint,
            env0,
        )) by {
            reveal(invocation_ready);
        }
        assert forall|id: ValueId| !#[trigger] defined_before(sn.d, st, 0, id) by {}
    } else {
        let m = (n - 1) as nat;
        lemma_units_done(sn, j, taint, env0, m);
        lemma_unit_ready_at(sn, j, taint, env0, m);
        let (env, env1) = (seen_fold(sn, st, env0, m), seen_fold(sn, st, env0, n));
        lemma_seen_unit(sn, j, m as int, taint, env);
        assert(env1 == seen_extend(sn, st, m as int, env));
        assert(st.units[m as int].args == st.args) by {
            reveal(invocation_ready);
        }
        reveal(unit_gives);
        reveal(units_done);
        lemma_domain_step(sn.d, st, env0, env, env1, m);
        lemma_held_grows(sn.d, sn.r, sn.a, env, env1);
        lemma_outputs_step(
            sn.sem.codecs,
            sn.d,
            st,
            as_held(sn.d, sn.r, sn.a, env),
            as_held(sn.d, sn.r, sn.a, env1),
            m,
        );
    }
}

/// **One invocation over the seen run**: the values of its units join the valuation, the seen world
/// explains them, and the invocation's exit holds with the leaves as held.
pub proof fn lemma_seen_invocation(sn: ReadRun, j: int, taint: ISet<ValueId>, env0: Env)
    requires
        join_right(sn.sem, sn.d, sn.a) && join_placed(sn.d, sn.a) && join_apart(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a) && joins_took_words(sn.sem, sn.d, sn.r, sn.a, sn.rd)
            && words_sized(sn.d, sn.r, sn.a, sn.rd),
        invocation_ready(sn, j, taint, env0),
    ensures
        ({
            let (st, n) = (sn.r.invocations[j], sn.r.invocations[j].units.len());
            let env1 = seen_fold(sn, st, env0, n);
            &&& env0.submap_of(env1)
            &&& forall|id: ValueId| #[trigger]
                env1.contains_key(id) <==> env0.contains_key(id) || defined_before(sn.d, st, n, id)
            &&& explains(
                evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
                taint,
                env1,
            )
            &&& exit_holds(sn.sem.codecs, sn.d, st, as_held(sn.d, sn.r, sn.a, env1))
        }),
{
    let (w, st) = (evaluation_context_of(sn.sem, sn.d, sn.r), sn.r.invocations[j]);
    let n = st.units.len();
    let env1 = seen_fold(sn, st, env0, n);
    let (held0, held) = (as_held(sn.d, sn.r, sn.a, env0), as_held(sn.d, sn.r, sn.a, env1));
    lemma_units_done(sn, j, taint, env0, n);
    reveal(units_done);
    reveal(invocation_ready);
    assert(sem_of(w) == sn.sem);
    lemma_held_grows(sn.d, sn.r, sn.a, env0, env1);
    lemma_entry_fresh(sn.sem.codecs, sn.d, st, held0);
    lemma_entry_mono(sn.sem.codecs, sn.d, st, held0, held);
    lemma_seal_values(sn.sem.policy, sn.d);
    assert(reach_premises(sn.d, w, st, held));
    assert(outputs_before(sn.sem.codecs, sn.d, st, held, n as int));
}

} // verus!
