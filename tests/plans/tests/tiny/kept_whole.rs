//! The tiny models' plans state each weight whole, and their load plans state every one.
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::data::DeploymentData;
use coral_plan_dataflow::kept_whole::{check_kept_whole, check_load_states};
use coral_test_plans::lasting::count;
use coral_test_plans::tiny::{embed, paged::build_paged};

fn whole(name: &str, d: &DeploymentData, load: usize) {
    let n = count(d, load);
    println!("{name}: {} plans, {n:?}", d.plans.len());
    assert!(n.all_judged(), "{name}");
    assert_eq!(
        (
            check_kept_whole(d, &Sequential, &mut 0),
            check_load_states(d, load, &mut 0)
        ),
        (Ok(()), Ok(()))
    );
}

#[test]
fn the_weights_are_stated_whole() {
    let paged = build_paged().expect("plans");
    let load = paged
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .expect("a load plan");
    whole("paged", &paged.deployment, load);
    whole("embed", &embed::deployment().expect("plans").data, 1);
}

/// A load plan that does not exist states nothing: every weight that a plan reads on a device
/// counts as not loaded.
#[test]
fn a_load_plan_that_does_not_exist_loads_no_weight() {
    let d = build_paged().expect("plans").deployment;
    let n = count(&d, d.plans.len());
    assert!(
        n.unloaded > 0 && n.unloaded == n.lasting - n.files && !n.all_judged(),
        "{n:?}"
    );
}
