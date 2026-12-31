//! **What the serving theorem says when a miss is named** (`named_serve_holds`). A kernel result
//! that is not acceptable and can be read as one number (a readable miss, `crate::execution::miss`)
//! does not end the claim about values: it stands in the valuation with the number that memory
//! held, and by name as an exception. `serve_holds`, which says nothing of a value that was
//! computed from a miss, follows from it for every run.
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
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Unit `u` of invocation `k`, as a call.
// verus-lint: allow(no-new-open-spec-theorems): a name for one call of a run
pub open spec fn ran_at(d: Deployment, r: Run, k: int, u: int) -> RanUnit {
    RanUnit {
        u: plan_unit(d, r.invocations[k].plan, u),
        k: contract_of(d, r.invocations[k].plan, u),
        ev: r.invocations[k].units[u],
        names: r.invocations[k].names,
    }
}

/// Invocation `k` has unit `u`.
// verus-lint: allow(no-new-open-spec-theorems): two bounds
pub open spec fn has_unit(r: Run, k: int, u: int) -> bool {
    0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
}

/// **The marks of the run**, read off its invocations. The readable misses leave out the units that
/// the engine built: a wrong table of the host is the engine's fault and never a kernel's miss.
#[verifier::opaque]
pub open spec fn run_marks(sem: Sem, d: Deployment, r: Run) -> Marks {
    Marks {
        faults: ISet::new(
            |id: ValueId|
                exists|k: int, u: int|
                    has_unit(r, k, u) && #[trigger] lost_in(sem, ran_at(d, r, k, u)).contains(id),
        ),
        misses: ISet::new(
            |id: ValueId|
                exists|k: int, u: int|
                    has_unit(r, k, u) && !unit_engine_built(d, r, k, u) && #[trigger] misses_in(
                        sem,
                        ran_at(d, r, k, u),
                    ).contains(id),
        ),
    }
}

/// `invocation_matches_env` of invocation `j` of the run.
// verus-lint: allow(no-new-open-spec-theorems): `invocation_matches_env` of one invocation of a run
pub open spec fn run_invocation_matches_env(
    sem: Sem,
    d: Deployment,
    r: Run,
    j: int,
    env: Env,
) -> bool {
    invocation_matches_env(sem.codecs, d, r.invocations[j], env)
}

/// **Each value is judged once in the run**: by one item of one unit of one invocation. So no
/// second miss excuses a first call's wrong item.
#[verifier::opaque]
pub open spec fn run_judged_once(d: Deployment, r: Run) -> bool {
    forall|k: int, u: int, ib: (int, int), k2: int, u2: int, jb: (int, int), id: ValueId|
        has_unit(r, k, u) && has_unit(r, k2, u2) && #[trigger] judges(ran_at(d, r, k, u), ib, id)
            && #[trigger] judges(ran_at(d, r, k2, u2), jb, id) ==> k == k2 && u == u2 && ib == jb
}

/// What `id` was computed from, `id` included: the values that every input-closed set with `id` in
/// it has.
#[verifier::opaque]
pub open spec fn rests_on(w: EvaluationContext, id: ValueId) -> ISet<ValueId> {
    ISet::new(|x: ValueId| !clean(w, ISet::empty().insert(x), id))
}

/// **The exceptions that a word rests on**: the run's readable misses among the values it was
/// computed from. The set itself, so that "every item is an exception" is read off it.
// verus-lint: allow(no-new-open-spec-theorems): a word of the statement, read as it stands; it goes to core/spec with the claim that reads it
pub open spec fn exceptions_rested_on(w: EvaluationContext, mk: Marks, id: ValueId) -> ISet<
    ValueId,
> {
    rests_on(w, id).intersect(mk.misses)
}

/// **What is said of a value and of all that it was computed from**, when it rests on nothing lost:
/// each has a number, and each but the exceptions that stand here by name is an acceptable result
/// of its operation on its own inputs.
#[verifier::opaque]
pub open spec fn rests_right(w: EvaluationContext, mk: Marks, env: Env, id: ValueId) -> bool {
    clean(w, mk.faults, id) ==> forall|x: ValueId| #[trigger]
        rests_on(w, id).contains(x) && env.contains_key(x) ==> env[x] is Ok && (
        exceptions_rested_on(w, mk, id).contains(x) || node_ok(w, ISet::empty(), env, x))
}

/// What the statement says of one emission: the valuation names it; if it has a number there, that
/// is the word that was read; where it rests on nothing lost, it has one; and `rests_right`.
#[verifier::opaque]
pub open spec fn emission_said(w: EvaluationContext, mk: Marks, env: Env, o: Emission) -> bool {
    &&& env.contains_key(o.value)
    &&& env[o.value] is Ok ==> env[o.value] == Outcome::Ok(o.out)
    &&& clean(w, mk.faults, o.value) ==> env[o.value] is Ok
    &&& rests_right(w, mk, env, o.value)
}

/// **The claim about values with the misses named, for a run.** One valuation explains it with the
/// run's own readable misses named; every unit of every invocation was given, and stored, what the
/// valuation says; every emission is the valuation's, with its exceptions beside it; and each value
/// is judged once.
#[verifier::opaque]
pub open spec fn named_serve_holds(sem: Sem, d: Deployment, r: Run) -> bool {
    &&& run_judged_once(d, r)
    &&& exists|env: Env|
        {
            &&& #[trigger] explains_named(
                evaluation_context_of(sem, d, r),
                run_marks(sem, d, r),
                env,
            )
            &&& forall|j: int|
                0 <= j < r.invocations.len() ==> #[trigger] run_invocation_matches_env(
                    sem,
                    d,
                    r,
                    j,
                    env,
                )
            &&& forall|k: int|
                0 <= k < r.emitted.len() ==> emission_said(
                    evaluation_context_of(sem, d, r),
                    run_marks(sem, d, r),
                    env,
                    #[trigger] r.emitted[k],
                )
        }
}

} // verus!
