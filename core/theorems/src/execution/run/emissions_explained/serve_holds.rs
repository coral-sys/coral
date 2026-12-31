//! `theorem_serve`'s conclusion by name (`serve_holds`): one valuation explains the run and names
//! every emission's value, and an emission whose dependency cone holds no fault and no miss equals
//! its value there. `lemma_clean_by_set` shows that an emission is clean.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::execution::run::emissions_explained::serve_holds::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// `serve_holds` of a served run, for a proof below the claim: `theorem_serve` says it with the
/// declared contracts.
pub proof fn lemma_serve_holds(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        seal_data(d, pe),
        policy_env_ok(pe),
        env_matches(pe, sem),
        reachable(sem, d, r),
    ensures
        serve_holds(sem, d, r),
{
    reveal(serve_holds);
    super::serve_proof::theorem_serve_proof(pe, sem, d, r);
}

/// The conclusion read at one clean emission: one valuation explains the run and holds the emitted
/// value there.
pub proof fn lemma_serve_clean_value(sem: Sem, d: Deployment, r: Run, k: int)
    requires
        serve_holds(sem, d, r),
        0 <= k < r.emitted.len(),
        clean(evaluation_context_of(sem, d, r), run_taint(sem, d, r), r.emitted[k].value),
    ensures
        exists|env: Env| #[trigger]
            explains(evaluation_context_of(sem, d, r), run_taint(sem, d, r), env)
                && env.contains_key(r.emitted[k].value) && env[r.emitted[k].value] == Outcome::Ok(
                r.emitted[k].out,
            ),
{
    reveal(serve_holds);
}

/// **One valuation for two emissions**: what `serve_holds` says and a valuation for each emission
/// alone does not. A value that both were computed from, such as a shared prefix, is read in one
/// way.
pub proof fn lemma_serve_two_values(sem: Sem, d: Deployment, r: Run, k: int, k2: int)
    requires
        serve_holds(sem, d, r),
        0 <= k < r.emitted.len() && 0 <= k2 < r.emitted.len(),
        clean(evaluation_context_of(sem, d, r), run_taint(sem, d, r), r.emitted[k].value),
        clean(evaluation_context_of(sem, d, r), run_taint(sem, d, r), r.emitted[k2].value),
    ensures
        exists|env: Env| #[trigger]
            explains(evaluation_context_of(sem, d, r), run_taint(sem, d, r), env)
                && env.contains_key(r.emitted[k].value) && env[r.emitted[k].value] == Outcome::Ok(
                r.emitted[k].out,
            ) && env.contains_key(r.emitted[k2].value) && env[r.emitted[k2].value] == Outcome::Ok(
                r.emitted[k2].out,
            ),
{
    reveal(serve_holds);
}

/// A value of a set that holds every ancestor of its members and no fault is clean.
pub proof fn lemma_clean_by_set(
    w: EvaluationContext,
    faults: ISet<ValueId>,
    s: ISet<ValueId>,
    id: ValueId,
)
    requires
        s.contains(id),
        ancestor_closed(w, s),
        forall|x: ValueId| #[trigger] s.contains(x) ==> !faults.contains(x),
    ensures
        clean(w, faults, id),
{
}

} // verus!
