//! **Every plan's stages serve the records that the session runs with it** (`plans_serve`), checked
//! once when the session opens, after the plans were opened. The kind of a plan's records and where
//! its tables are come from `open_plans` (`PlanOpened`).
use super::served::{check_rounds_apart, check_stages, StageRefused, UseFault};
#[cfg(verus_keep_ghost)]
use super::served::{batched_requests_judged, stages_serve};
use crate::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::PlanOpened;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_plan_units::key_plans::KeyForms;
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use vstd::prelude::*;

verus! {

/// The refusal: the plan, and what a stage of it does not serve.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlanRefused {
    /// The plan, or the number of plans where none of them runs a stage (`UseFault::NoPlan`).
    pub plan: usize,
    /// Why.
    pub why: StageRefused,
}

/// The stages of opened plan `q` serve what its records name.
// verus-lint: allow(no-new-open-spec): the conjunction of an opaque fact and a comparison
pub open spec fn plan_serves<U>(ps: Seq<PlanOpened<U>>, f: KeyForms, l: LinksV, q: int) -> bool {
    &&& q < f.plans@.len() && stages_serve(
        f.plans@[q].stages@,
        l,
        ps[q].spec_plan_invocation_kind(),
    )
    &&& batched_requests_judged(
        f.plans@[q].stages@,
        l,
        ps[q].spec_plan_invocation_kind(),
        ps[q].spec_table_places().every_step,
    )
    // Only positions of an auxiliary input are computed together as a group, so under a rule
    // without a kind of auxiliary input no plan has groups.
    &&& l.aux_input_kinds.len() == 0 ==> !(ps[q].spec_table_places().aux_inputs matches Some(b)
        && b.groups is Some)
}

/// **`plan_serves` holds for every opened plan.**
#[verifier::opaque]
pub open spec fn plans_serve<U>(ps: Seq<PlanOpened<U>>, f: KeyForms, l: LinksV) -> bool {
    forall|q: int| 0 <= q < ps.len() ==> #[trigger] plan_serves(ps, f, l, q)
}

/// Decides `plans_serve` for the `n` opened plans. Refused: the first plan with a stage that does
/// not serve, and why.
pub fn check_plans<U>(o: &OpenedPlans<U>, n: usize, f: &KeyForms, l: &Links) -> (r: Result<
    (),
    PlanRefused,
>)
    requires
        n == o.spec_plans().len(),
    ensures
        r is Ok ==> plans_serve(o.spec_plans(), *f, l@),
{
    let mut q: usize = 0;
    while q < n
        invariant
            q <= n == o.spec_plans().len(),
            forall|x: int| 0 <= x < q ==> #[trigger] plan_serves(o.spec_plans(), *f, l@, x),
        decreases n - q,
    {
        let po = o.plan(q);
        let stages = if q < f.plans.len() {
            Some(&f.plans[q])
        } else {
            None
        };
        if let Err(why) = check_stages(
            stages,
            l,
            po.plan_invocation_kind(),
            po.table_places().every_step,
        ) {
            return Err(PlanRefused { plan: q, why });
        }
        let together = match &po.table_places().aux_inputs {
            Some(b) => b.groups.is_some(),
            None => false,
        };
        if together && l.aux_input_kinds.is_empty() {
            return Err(
                PlanRefused {
                    plan: q,
                    why: StageRefused { stage: l.input_stage, why: UseFault::Together },
                },
            );
        }
        assert(plan_serves(o.spec_plans(), *f, l@, q as int));
        q += 1;
    }
    if let Some(stage) = find_stage_without_plan(o, n, f, l) {
        return Err(PlanRefused { plan: n, why: StageRefused { stage, why: UseFault::NoPlan } });
    }
    proof {
        reveal(plans_serve);
    }
    Ok(())
}

/// Whether opened plan `q` runs steps of stage `s`: it serves the stage for its batch tokens, or
/// its records take a request's input and `s` is the input stage.
fn runs_stage<U>(o: &OpenedPlans<U>, q: usize, f: &KeyForms, l: &Links, s: u64) -> bool
    requires
        q < o.spec_plans().len(),
{
    match o.plan(q).plan_invocation_kind() {
        InvocationKind::Tokens => q < f.plans.len() && s < f.plans[q].stages.len() as u64
            && f.plans[q].stages[s as usize].batch_token,
        InvocationKind::TakesInput => s == l.input_stage,
        InvocationKind::RunsStep => s == l.first_stage || s == l.stage,
        _ => false,
    }
}

/// A stage of the rule that no opened plan runs, under a rule whose rounds go on beside the input
/// (`served::rounds_apart`). There one plan may serve the input and another the rounds, so a
/// missing one is not seen at either. It is refused for the user's sake: every step of such a stage
/// would be refused as it is sent.
fn find_stage_without_plan<U>(o: &OpenedPlans<U>, n: usize, f: &KeyForms, l: &Links) -> Option<u64>
    requires
        n == o.spec_plans().len(),
{
    if !check_rounds_apart(l) {
        return None;
    }
    let mut k: usize = 0;
    while k < 3
        invariant
            n == o.spec_plans().len(),
        decreases 3 - k,
    {
        let s = if k == 0 {
            l.input_stage
        } else if k == 1 {
            l.first_stage
        } else {
            l.stage
        };
        let mut q: usize = 0;
        while q < n && !runs_stage(o, q, f, l, s)
            invariant
                n == o.spec_plans().len(),
            decreases n - q,
        {
            q += 1;
        }
        if q == n {
            return Some(s);
        }
        k += 1;
    }
    None
}

/// Case: a plan that has groups is refused under a rule without auxiliary inputs.
proof fn control_groups_without_a_kind<U>(ps: Seq<PlanOpened<U>>, f: KeyForms, l: LinksV, q: int)
    requires
        l.aux_input_kinds.len() == 0,
        ps[q].spec_table_places().aux_inputs is Some
            && ps[q].spec_table_places().aux_inputs->0.groups is Some,
    ensures
        !plan_serves(ps, f, l, q),
{
}

} // verus!
