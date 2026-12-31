//! The value check on the plans of the real Llama 3.1 8B, on one and on two MI210s, that serve no
//! request: the plan that loads the weights and those that update a persistent table. Many weights
//! share a buffer, each written by its own unit of the load plan, so a weight's exit fact holds
//! only because the other units write other bytes.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_ir::each_part::Sequential;
use std::sync::Arc;
use crate::plans;
use coral_planner_lm::plan::{run_lengths, PlanRole};
use coral_graph_rewrites::derived::NodesData;
use coral_plan_dataflow::values_src::check_value_sources;
use coral_test_plans::read::ReadPlans;

/// Checks each plan that serves no request, alone.
fn check(p: &ReadPlans) {
    let mut d = p.deployment.clone();
    let plans = std::mem::take(&mut d.plans);
    let mut checked = 0;
    for (plan, info) in plans.into_iter().zip(&p.plans) {
        if matches!(info.role, PlanRole::Serving(_)) {
            continue;
        }
        d.plans = vec![plan];
        assert_eq!(
            check_value_sources(
                &d,
                &Arc::new(NodesData { expansions: vec![] }),
                &Sequential,
                &mut 0
            ),
            Ok(()),
            "plan {checked} that serves no request"
        );
        checked += 1;
    }
    assert_eq!(
        checked,
        1 + run_lengths(32).len(),
        "the load plan and an update plan for each length of a run"
    );
}

#[test]
fn every_value_of_the_load_and_update_plans_has_its_source() {
    check(plans(1).expect("one device"));
    check(plans(2).expect("two devices"));
}
