//! The plan verifier's check of each contract alone, for every unit of both plans.
use coral_plan_analysis::contract_check::check_contract;
use coral_plan_devices::launch_args::check_args;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::{PlanIx, UnitIx};
use coral_plan_ir::refusal::Site;
use coral_test_plans::tiny::embed::deployment;
use coral_test_plans::tiny::paged::build_paged;

/// The units the check refuses, each with its plan and the reason.
fn refused(d: &DeploymentData) -> Vec<String> {
    let units = d
        .plans
        .iter()
        .enumerate()
        .flat_map(|(p, plan)| (0..plan.units.len()).map(move |u| (p as u64, u as u64)));
    units
        .filter_map(|(p, u)| {
            let mut steps: u64 = 0;
            if let Err(e) = check_contract(d, PlanIx(p), UnitIx(u), &mut steps) {
                return Some(format!("plan {p}, unit {u}: {e:?}"));
            }
            let plan = &d.plans[p as usize];
            let c = plan.units[u as usize].contract;
            let site = Site {
                plan: Some(p),
                unit: Some(UnitIx(u)),
                contract: Some(c),
                ..Site::none()
            };
            check_args(
                &d.devices,
                &plan.frame,
                &d.contracts[c.0 as usize],
                site,
                &mut steps,
            )
            .err()
            .map(|e| format!("plan {p}, unit {u}: {e:?}"))
        })
        .collect()
}

#[test]
fn every_contract_of_the_small_plans_is_accepted() {
    let mut d = deployment().expect("plans").data;
    assert_eq!(refused(&d), Vec::<String>::new());
    // A kernel that reads one row more than its input's buffer holds is refused, and only its unit.
    let sampler = d.plans[0].units.len() - 3;
    let k = d.plans[0].units[sampler].contract.0 as usize;
    d.contracts[k].events[0].reads[0].bounds[0].constant += 1;
    assert_eq!(refused(&d).len(), 1, "{:?}", refused(&d));
}

#[test]
fn every_contract_of_the_paged_plans_is_accepted() {
    assert_eq!(
        refused(&build_paged().expect("plans").deployment),
        Vec::<String>::new()
    );
}
