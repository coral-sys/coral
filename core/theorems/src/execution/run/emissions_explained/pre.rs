//! The premises of `lemma_serve_holds` behind one opaque predicate, with one small elimination
//! lemma per fact the proof uses (the open `reachable` tree is unfolded only inside these lemmas).
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use super::env_facts::*;
#[cfg(verus_keep_ghost)]
use super::loads_agree::*;
use vstd::prelude::*;

verus! {

/// The premises of `lemma_serve_holds`: those of `theorem_serve` but for the declared contracts.
#[verifier::opaque]
pub open spec fn serve_premises(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run) -> bool {
    &&& seal_data(d, pe)
    &&& policy_env_ok(pe)
    &&& env_matches(pe, sem)
    &&& reachable(sem, d, r)
}

/// The run's invocations are well formed.
proof fn lemma_pre_invocations(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        invocations_ok(d, r),
{
    reveal(serve_premises);
    reveal(reachable);
}

/// The first invocation's integer facts hold.
proof fn lemma_pre_startup_ints(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        startup_ints_ok(d, r),
{
    reveal(serve_premises);
    reveal(reachable);
}

/// `serve_premises` from the serving theorem's premises.
pub proof fn lemma_pre_intro(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        seal_data(d, pe),
        policy_env_ok(pe),
        env_matches(pe, sem),
        reachable(sem, d, r),
    ensures
        serve_premises(pe, sem, d, r),
{
    reveal(serve_premises);
    reveal(reachable);
}

/// The world-level premises of `lemma_compose`.
pub proof fn lemma_pre_world(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        seal(evaluation_context_of(sem, d, r).policy, d),
        evaluation_context_of(sem, d, r).operator_graph == optimized_graph(d),
        step_graph_wf(evaluation_context_of(sem, d, r).step_graph),
        sem_of(evaluation_context_of(sem, d, r)) == sem,
        evaluation_context_of(sem, d, r).codecs == sem.codecs,
{
    reveal(serve_premises);
    reveal(reachable);
    lemma_seal_split(pe, d);
}

/// The premise `int_carry_ok` of `lemma_physical_safety`: a non-`Stores` entry fact of a later
/// invocation is never ingress (ingress facts are `Stores`), so `entry_sourced` makes it carried.
pub proof fn lemma_pre_int_carry(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        int_carry_ok(d, r),
{
    reveal(serve_premises);
    lemma_reachable_int_carry(sem, d, r);
}

/// Every recorded event read the bytes its op read (`lemma_loads_agree`).
#[verifier::spinoff_prover]
pub proof fn lemma_pre_loads(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        loads_agree(d, r),
{
    lemma_pre_int_carry(pe, sem, d, r);
    reveal(serve_premises);
    reveal(reachable);
    lemma_loads_agree(d, r);
}

/// Every unit of every invocation kept to its bytes and copied exactly: `device_ok` for kernel
/// units, `host_built_ok` for host-built ones, both read from `reachable` in their own small
/// context.
pub proof fn lemma_reachable_meets(sem: Sem, d: Deployment, r: Run)
    requires
        reachable(sem, d, r),
        seal_physical(d),
        loads_agree(d, r),
    ensures
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_framed(sem, d, #[trigger] r.invocations[k]),
{
    reveal(reachable);
    lemma_submission_prefix_rules(d, r);
    lemma_steps_meet(sem, d, r);
}

/// Invocation `k`'s premises of `lemma_compose`.
#[verifier::spinoff_prover]
pub proof fn lemma_pre_invocation(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int)
    requires
        serve_premises(pe, sem, d, r),
        0 <= k < r.invocations.len(),
    ensures
        invocation_shape_ok(d, r.invocations[k]),
        invocation_args_ok(d, r.invocations[k]),
        invocation_names_ok(evaluation_context_of(sem, d, r), d, r.invocations[k]),
        invocation_framed(sem, d, r.invocations[k]),
{
    lemma_pre_loads(pe, sem, d, r);
    reveal(serve_premises);
    lemma_reachable_meets(sem, d, r);
    reveal(reachable);
    assert(invocation_names_ok(
        EvaluationContext {
            operator_graph: optimized_graph(d),
            step_graph: r.step_graph,
            policy: arbitrary(),
            codecs: sem.codecs,
            ingress: r.ingress,
            weights: r.weights,
        },
        d,
        r.invocations[k],
    ));
    lemma_names_world(
        EvaluationContext {
            operator_graph: optimized_graph(d),
            step_graph: r.step_graph,
            policy: arbitrary(),
            codecs: sem.codecs,
            ingress: r.ingress,
            weights: r.weights,
        },
        evaluation_context_of(sem, d, r),
        d,
        r.invocations[k],
    );
}

/// A recorded step is never a padding step.
pub proof fn lemma_pre_not_pad(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, s: StepId)
    requires
        serve_premises(pe, sem, d, r),
        in_invocation(r, k, s),
    ensures
        !is_pad(optimized_graph(d), r.step_graph, s),
{
    lemma_pre_invocations(pe, sem, d, r);
}

/// No step is in two invocations.
pub proof fn lemma_pre_unique(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k1: int,
    k2: int,
    s: StepId,
)
    requires
        serve_premises(pe, sem, d, r),
        in_invocation(r, k1, s),
        in_invocation(r, k2, s),
    ensures
        k1 == k2,
{
    lemma_pre_invocations(pe, sem, d, r);
}

/// Every entry fact of every invocation has a source.
pub proof fn lemma_pre_sourced(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, x: int)
    requires
        serve_premises(pe, sem, d, r),
        0 <= k < r.invocations.len(),
        0 <= x < entry_of(d, r, k).len(),
    ensures
        entry_sourced(d, r, k, x),
{
    reveal(serve_premises);
    reveal(reachable);
}

/// `reachable`'s ingress half, opened in its own small context (`reachable`'s other conjuncts are
/// large).
pub proof fn lemma_reachable_ingress(sem: Sem, d: Deployment, r: Run)
    requires
        reachable(sem, d, r),
    ensures
        ingress_ok(sem.codecs, d, r),
{
    reveal(reachable);
}

/// `lemma_carry`'s run premises from `reachable`, opened in their own small context.
pub proof fn lemma_reachable_carry(sem: Sem, d: Deployment, r: Run)
    requires
        reachable(sem, d, r),
        seal_physical(d),
    ensures
        run_wf(d, r),
        device_trace_wf(r.trace),
        device_trace_submits_ok(d, r),
{
    reveal(reachable);
    lemma_device_trace_wf(d, r);
}

/// An input or weight fact that arrives at invocation `k` holds at its entry, under the leaf
/// values.
pub proof fn lemma_pre_ingress(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, x: int)
    requires
        serve_premises(pe, sem, d, r),
        0 <= k < r.invocations.len(),
        0 <= x < entry_of(d, r, k).len(),
        is_ingress_assert(d, entry_of(d, r, k)[x]),
        arrives(d, r, k, entry_of(d, r, k)[x]),
    ensures
        holds(
            sem.codecs,
            invocation_entry(r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            leaf_env(d, r),
        ),
{
    reveal(serve_premises);
    lemma_reachable_ingress(sem, d, r);
}

/// The first invocation's integer entry facts hold.
pub proof fn lemma_pre_startup(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, x: int)
    requires
        serve_premises(pe, sem, d, r),
        0 < r.invocations.len(),
        0 <= x < entry_of(d, r, 0).len(),
        !(entry_of(d, r, 0)[x] is Stores),
    ensures
        holds(
            no_codecs(),
            invocation_entry(r.invocations[0]),
            r.invocations[0].args,
            IMap::empty(),
            entry_of(d, r, 0)[x],
            IMap::empty(),
        ),
{
    lemma_pre_startup_ints(pe, sem, d, r);
}

/// The physical half of the seal out of `serve_premises`, in its own small context.
pub proof fn lemma_pre_seal(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        seal_physical(d),
{
    reveal(serve_premises);
}

/// `reachable` out of `serve_premises`, in its own small context.
pub proof fn lemma_pre_reachable(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        reachable(sem, d, r),
{
    reveal(serve_premises);
}

/// An exit fact of invocation `j` carried to an entry fact of invocation `k` still holds there.
#[verifier::spinoff_prover]
pub proof fn lemma_pre_carry(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    j: int,
    y: int,
    k: int,
    x: int,
    env: Env,
)
    requires
        serve_premises(pe, sem, d, r),
        0 <= j < k < r.invocations.len(),
        0 <= y < exit_of(d, r, j).len(),
        0 <= x < entry_of(d, r, k).len(),
        carried(d, r, j, y, k, x),
        holds(
            sem.codecs,
            invocation_exit(r.invocations[j]),
            r.invocations[j].args,
            r.invocations[j].names,
            exit_of(d, r, j)[y],
            env,
        ),
    ensures
        holds(
            sem.codecs,
            invocation_entry(r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            env,
        ),
{
    lemma_pre_reachable(pe, sem, d, r);
    lemma_pre_seal(pe, sem, d, r);
    lemma_reachable_carry(sem, d, r);
    lemma_carry(sem.codecs, d, r, j, y, k, x, env);
}

/// A stored entry fact sourced point by point holds at its invocation's entry, when every earlier
/// invocation's exit facts hold at that invocation's exit.
pub proof fn lemma_pre_points(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    x: int,
    env: Env,
)
    requires
        serve_premises(pe, sem, d, r),
        0 <= k < r.invocations.len(),
        0 <= x < entry_of(d, r, k).len(),
        coral_spec::execution::run::emissions_explained::points::points_sourced(d, r, k, x),
        forall|j: int, y: int|
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() ==> #[trigger] holds(
                sem.codecs,
                invocation_exit(r.invocations[j]),
                r.invocations[j].args,
                r.invocations[j].names,
                exit_of(d, r, j)[y],
                env,
            ),
    ensures
        holds(
            sem.codecs,
            invocation_entry(r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            env,
        ),
{
    lemma_pre_reachable(pe, sem, d, r);
    lemma_pre_seal(pe, sem, d, r);
    lemma_reachable_carry(sem, d, r);
    super::points::lemma_points_carry(sem.codecs, d, r, k, x, env);
}

/// Every emission is backed by an exit fact.
pub proof fn lemma_pre_emission(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, e: int)
    requires
        serve_premises(pe, sem, d, r),
        0 <= e < r.emitted.len(),
    ensures
        emission_backed(sem.codecs, d, r, r.emitted[e]),
{
    reveal(serve_premises);
    reveal(reachable);
}

/// The leaf values alone explain the graph.
pub proof fn lemma_pre_leaves(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        explains(evaluation_context_of(sem, d, r), run_taint(sem, d, r), leaf_env(d, r)),
{
    reveal(serve_premises);
    reveal(reachable);
    lemma_leaf_explains(sem, d, r, run_taint(sem, d, r));
}

/// The leaf values alone explain the graph, whatever is named: no leaf is computed, so none can
/// miss.
pub proof fn lemma_pre_leaves_named(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, mk: Marks)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        explains_named(evaluation_context_of(sem, d, r), mk, leaf_env(d, r)),
{
    reveal(explains_named);
    reveal(has_a_number);
    let (w, env) = (evaluation_context_of(sem, d, r), leaf_env(d, r));
    assert(explains(w, mk.faults, env)) by {
        reveal(serve_premises);
        reveal(reachable);
        lemma_leaf_explains(sem, d, r, mk.faults);
    }
    assert forall|id: ValueId| #[trigger] env.contains_key(id) implies node_ok_named(
        w,
        mk,
        env,
        id,
    ) by {
        assert(node_ok(w, mk.faults, env, id));
    }
}

/// Within one step, the rewritten graph has no cycle.
pub proof fn lemma_pre_rank(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        same_step_acyclic(optimized_graph(d)),
{
    reveal(serve_premises);
    reveal(reachable);
}

/// Unit `u` of invocation `k` ran with the invocation's arguments, kept to its bytes and copied
/// exactly.
#[verifier::spinoff_prover]
pub proof fn lemma_pre_unit(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        serve_premises(pe, sem, d, r),
        0 <= k < r.invocations.len(),
        0 <= u < r.invocations[k].units.len(),
    ensures
        r.invocations[k].units[u].args == r.invocations[k].args,
        meets_frame(
            contract_of(d, r.invocations[k].plan, u),
            sem.codecs,
            r.invocations[k].units[u],
        ),
{
    reveal(invocation_framed);
    lemma_pre_loads(pe, sem, d, r);
    reveal(serve_premises);
    lemma_reachable_meets(sem, d, r);
    reveal(reachable);
    assert(invocation_shape_ok(d, r.invocations[k]));
    assert(invocation_framed(sem, d, r.invocations[k]));
}

/// The events of unit `u` of invocation `k` follow each other.
pub proof fn lemma_pre_chain(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        serve_premises(pe, sem, d, r),
        0 <= k < r.invocations.len(),
        0 <= u < r.invocations[k].units.len(),
    ensures
        event_chain_ok(r.invocations[k].units[u]),
{
    lemma_pre_invocation(pe, sem, d, r, k);
}

/// No unit computes a client input or a weight.
pub proof fn lemma_pre_bodies(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        bodies_not_leaves(d),
{
    reveal(serve_premises);
    reveal(reachable);
}

} // verus!
