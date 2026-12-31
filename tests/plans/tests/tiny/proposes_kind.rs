//! The kind that verified startup gives a plan whose calls only propose (`proposes.rs` makes one),
//! and that every other plan keeps its own.
use super::proposes::{with_proposing, STORE};
use coral_runtime_execution::session::names::plan_takes::open_kind;
use coral_runtime_table_checks::frame_names::kind::{runs_last_step, InvocationKind};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_plans::check_key_forms;
use coral_test_plans::tiny::paged::build_paged;

/// **Verified startup gives such a plan a kind of its own**, and every other plan the kind that it
/// had: the serving plans, the load plan and the updates of the page table beside it. Controls: the
/// plan with one value stated at its start is of the other kind that runs no step, and the load
/// plan's number says `Load` whatever the plan is.
#[test]
fn a_plan_that_only_proposes_is_a_kind_of_its_own() {
    let mut d = with_proposing(STORE, true);
    let q = d.plans.len() - 1;
    let before = build_paged().expect("plans");
    let load = before
        .plans
        .iter()
        .position(|p| matches!(p.role, PlanRole::Load))
        .expect("a load plan");
    let kind = |d: &DeploymentData, q: usize, load: usize| {
        let (ns, t) =
            derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plan's own graph");
        let parts = check_key_forms(d, &ns, &t, &mut 0)
            .expect("known keys")
            .parts;
        open_kind(
            d,
            &parts,
            q,
            load,
            runs_last_step(&d.plans[q]).expect("one names map"),
        )
    };
    assert_eq!(kind(&d, q, load), Ok(InvocationKind::Proposes));
    for (x, plan) in before.plans.iter().enumerate() {
        let want = match plan.role {
            PlanRole::Load => InvocationKind::Load,
            PlanRole::Update { .. } => InvocationKind::Update,
            PlanRole::Serving(_) | PlanRole::Value(_) | PlanRole::Using(_) => {
                InvocationKind::Tokens
            }
            PlanRole::Proposes { .. } => InvocationKind::Proposes,
            ref other => panic!("no such plan was asked for: {other:?}"),
        };
        assert_eq!(kind(&d, x, load), Ok(want), "plan {x}");
    }
    assert_eq!(kind(&d, q, q), Ok(InvocationKind::Load));
    let weight = |f: &&AssertData| matches!(f, AssertData::Stores { target, .. } if target.group.linear.constant == -1);
    let value = d.plans[load]
        .exit
        .iter()
        .find(weight)
        .expect("a weight")
        .clone();
    d.plans[q].entry.push(value);
    assert_eq!(kind(&d, q, load), Ok(InvocationKind::Update));
}
