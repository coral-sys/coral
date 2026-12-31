//! **The run that the theorems are about, from the session's own** (`run_with_unseen_parts`). The
//! session writes down what the engine chose: the steps, plan, arguments and names of each record.
//! It does not know what the devices did, so its plan invocations have no units and its trace says
//! nothing. `run_with_unseen_parts` puts the world in (`RunWorld`), with the plan invocations that
//! the submitted records have over its trace (the core's `written`). No statement about an event is
//! useful for the session's bare run, since its records have no units. A lemma that takes a run
//! together with the session's state is about `run_with_unseen_parts`.
//!
//! No code here chooses the world. The producer lemma reads: for the trace that the devices made
//! and the values that the kernels computed, if the trusted premises about what ran hold for this
//! run, then the claim holds. For most traces those premises are false, and nothing follows. The
//! claim is about the last such run only. What the session said earlier, it said of every later
//! run, and this one is later.
//!
//! Two things do not belong to the world: the memory given is the handles' own list (`given_of`),
//! and the weights are the session's, set when it opens.
//!
//! The session keeps one fact for this: every record runs a plan of the deployment with arguments
//! that fit (`records_fit`), including a record that was only partly submitted. The plans give the
//! other: each runs something (`plans_work`).
#[cfg(verus_keep_ghost)]
use crate::session::neighbour_args::records_fit;
#[cfg(verus_keep_ghost)]
use crate::session::producer::{lemma_steps_written, steps_written};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::lemma_bounds_has_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::accesses_in_frame::contracts_safe;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::contract_check::contract_safe;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{readout_facts, VerifiedDeployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{SubmittedInvocation, plans_run, written};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
use coral_spec::execution::run::written::BodyValues;
use coral_spec::execution::run::DeviceTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What was fixed when each record of `r` was submitted.
pub closed spec fn subs_of(r: Run) -> Seq<SubmittedInvocation> {
    Seq::new(
        r.invocations.len(),
        |k: int|
            SubmittedInvocation {
                steps: r.invocations[k].steps,
                plan: r.invocations[k].plan,
                args: r.invocations[k].args,
                names: r.invocations[k].names,
            },
    )
}

/// What the session cannot know of its run.
pub ghost struct RunWorld {
    /// The ops that the devices and the host ran, in order.
    pub trace: DeviceTrace,
    /// What each kernel's inner nodes evaluated to.
    pub bodies: BodyValues,
}

/// Run `r` of the opened deployment `v` with the world `w` in it and the memory `given` that the
/// handles gave: it has `w`'s trace, and the plan invocations that the submitted records have over
/// it.
pub closed spec fn run_with_unseen_parts<L: SessionLibrary>(
    v: VerifiedDeployment<'_, L>,
    r: Run,
    given: Seq<(DeviceId, int, nat)>,
    w: RunWorld,
) -> Run {
    Run { trace: w.trace, invocations: written(v.d(), subs_of(r), w.trace, w.bodies), given, ..r }
}

/// Every plan has a unit, and every unit's contract has an event.
#[verifier::opaque]
pub closed spec fn plans_work(d: Deployment) -> bool {
    &&& forall|q: int| 0 <= q < d.plans.len() ==> (#[trigger] d.plans[q]).units.len() >= 1
    &&& forall|q: nat, u: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() ==> (#[trigger] contract_of(
            d,
            q,
            u,
        )).events.len() >= 1
}

/// **Every plan of an accepted deployment runs something**, which the plan verifier checks.
pub proof fn lemma_plans_work(data: DeploymentData)
    requires
        readout_facts(data),
    ensures
        plans_work(data.den()),
{
    reveal(plans_work);
    let d = data.den();
    assert forall|q: int| 0 <= q < d.plans.len() implies (#[trigger] d.plans[q]).units.len()
        >= 1 by {
        lemma_bounds_has_unit(data, q);
        reveal(PlanData::den);
    }
    assert forall|q: nat, u: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() implies (#[trigger] contract_of(
        d,
        q,
        u,
    )).events.len() >= 1 by {
        reveal(contracts_safe);
        reveal(contract_safe);
        assert(contract_safe(d, q, u as nat));
    }
}

/// **The plan invocations of the whole run are written** (`steps_written`), whatever the world did,
/// and the run is the session's in everything that the engine chose.
pub proof fn lemma_whole<L: SessionLibrary>(
    v: VerifiedDeployment<'_, L>,
    r: Run,
    given: Seq<(DeviceId, int, nat)>,
    w: RunWorld,
)
    requires
        records_fit(v.d(), r),
        plans_work(v.d()),
    ensures
        steps_written(v.d(), run_with_unseen_parts(v, r, given, w)),
        run_with_unseen_parts(v, r, given, w) == (Run {
            trace: w.trace,
            invocations: run_with_unseen_parts(v, r, given, w).invocations,
            given,
            ..r
        }),
        run_with_unseen_parts(v, r, given, w).invocations.len() == r.invocations.len(),
        forall|k: int|
            0 <= k < r.invocations.len() ==> {
                let st = #[trigger] run_with_unseen_parts(v, r, given, w).invocations[k];
                st.steps == r.invocations[k].steps && st.plan == r.invocations[k].plan && st.args
                    == r.invocations[k].args && st.names == r.invocations[k].names
            },
{
    let d = v.d();
    let l = subs_of(r);
    assert(plans_run(d, l)) by {
        reveal(plans_run);
        reveal(records_fit);
        reveal(plans_work);
        assert forall|k: int| 0 <= k < l.len() implies (#[trigger] l[k]).plan < d.plans.len()
            && d.plans[l[k].plan as int].units.len() >= 1 by {
            assert(r.invocations[k].plan < d.plans.len());
        }
        assert forall|k: int, u: int|
            0 <= k < l.len() && 0 <= u < d.plans[l[k].plan as int].units.len() implies (
        #[trigger] contract_of(d, l[k].plan, u)).events.len() >= 1 by {
            assert(r.invocations[k].plan < d.plans.len());
        }
    }
    lemma_steps_written(d, run_with_unseen_parts(v, r, given, w), l, w.bodies);
    lemma_written_shape(d, l, w.trace, w.bodies);
}

/// `records_fit` reads only the plan invocations.
pub proof fn lemma_fit_same(d: Deployment, r0: Run, r1: Run)
    requires
        records_fit(d, r0),
        r1.invocations == r0.invocations,
    ensures
        records_fit(d, r1),
{
    reveal(records_fit);
}

/// `records_fit` stays when a record of a plan of the deployment is added with arguments that fit.
pub proof fn lemma_fit_added(d: Deployment, r0: Run, r1: Run)
    requires
        records_fit(d, r0),
        r1.invocations.len() == r0.invocations.len() + 1,
        r1.invocations.drop_last() == r0.invocations,
        r1.invocations.last().plan < d.plans.len(),
        args_ok(d, r1.invocations.last().plan, r1.invocations.last().args),
    ensures
        records_fit(d, r1),
{
    reveal(records_fit);
    assert forall|k: int| 0 <= k < r1.invocations.len() implies (#[trigger] r1.invocations[k]).plan
        < d.plans.len() && args_ok(d, r1.invocations[k].plan, r1.invocations[k].args) by {
        if k < r0.invocations.len() {
            assert(r1.invocations[k] == r1.invocations.drop_last()[k]);
            assert(r0.invocations[k].plan < d.plans.len());
        }
    }
}

/// `records_fit` holds for a run without records.
pub proof fn lemma_fit_none(d: Deployment, r: Run)
    requires
        r.invocations.len() == 0,
    ensures
        records_fit(d, r),
{
    reveal(records_fit);
}

} // verus!
