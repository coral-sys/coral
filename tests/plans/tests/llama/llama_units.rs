//! Every unit of the real Llama 3.1 8B plans on one and on two MI210s, as the builder writes them,
//! passes the plan verifier's check of one unit: the serving plans, the load plan and the table
//! updates.
use crate::plans;
use coral_plan_devices::aligned::check_aligned;
use coral_plan_ir::data::{ContractData, DeploymentData, PortData};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::mirror::NAMES;
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_plan_units::unit::{check_unit, StartAnswers, UnitTables, OUTPUTS_TOUCH};
use std::collections::BTreeMap;

/// The plans on `gpus` GPUs, one or two: a copy of its own, which a control may change.
fn deployment(gpus: u64) -> DeploymentData {
    plans(gpus).expect("the plans").deployment.clone()
}

/// The verdict of each unit that `pick` takes, as (plan, unit, verdict).
fn verdicts(
    d: &DeploymentData,
    pick: impl Fn(&DeploymentData, usize) -> bool,
) -> Vec<(usize, usize, Result<(), Refusal>)> {
    let (nodes, lens) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the derived graph");
    let mut out = vec![];
    for (p, plan) in d.plans.iter().enumerate() {
        let tables = UnitTables {
            nodes: &nodes,
            kinds: &d.reference_graph.kinds,
            lens: &lens,
            frame: &plan.frame,
        };
        for (u, unit) in plan.units.iter().enumerate() {
            let c = unit.contract.0 as usize;
            if pick(d, c) {
                out.push((
                    p,
                    u,
                    check_unit(
                        &tables,
                        &d.contracts[c],
                        &unit.binding,
                        Site::none(),
                        &mut StartAnswers::new(),
                        &mut 0,
                    ),
                ));
            }
        }
    }
    out
}

fn every_unit_passes(d: &DeploymentData) {
    assert_eq!(
        check_aligned(d, &mut 0),
        Ok(()),
        "every device buffer starts at a multiple of 256"
    );
    let mut refused: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    let all = verdicts(d, |_, _| true);
    println!("{} units in {} plans", all.len(), d.plans.len());
    for (p, u, verdict) in &all {
        if let Err(e) = verdict {
            refused.entry(format!("{e:?}")).or_insert((*p, *u, 0)).2 += 1;
        }
    }
    assert!(
        refused.is_empty(),
        "{} units; refusals as (first plan, first unit, count): {refused:#?}",
        all.len()
    );
}

#[test]
fn every_unit_of_the_one_gpu_plans_passes() {
    every_unit_passes(&deployment(1));
}

#[test]
fn every_unit_of_the_two_gpu_plans_passes() {
    every_unit_passes(&deployment(2));
}

/// Control: a second port that mirrors the sampler's logits passes under their name, and is refused
/// when it is named as another step's. No served unit has a mirror, so the test plants one.
#[test]
fn a_mirror_of_another_value_is_refused() {
    let mut d = deployment(2);
    let samples = |k: &ContractData| {
        k.body
            .iter()
            .any(|n| d.policy.ops[n.op as usize].id == "coral/sample")
    };
    let c = d.contracts.iter().position(samples).expect("a sampler");
    let k = &mut d.contracts[c];
    let port = k.inputs.len();
    k.inputs.push(PortData {
        mirror: Some(0),
        ..k.inputs[0].clone()
    });
    for unit in d
        .plans
        .iter_mut()
        .flat_map(|p| p.units.iter_mut())
        .filter(|u| u.contract.0 as usize == c)
    {
        let logits = unit.binding.inputs[0].clone();
        unit.binding.inputs.push(logits);
    }
    assert!(
        verdicts(&d, |_, x| x == c).iter().all(|v| v.2 == Ok(())),
        "the planted mirror passes"
    );
    for unit in d
        .plans
        .iter_mut()
        .flat_map(|p| p.units.iter_mut())
        .filter(|u| u.contract.0 as usize == c)
    {
        unit.binding.inputs[port].index.linear.constant += 1;
    }
    let site = Site {
        port: Some(port as u64),
        ..Site::none()
    };
    let other = Refusal::Failed {
        rule: Rule::Bindings,
        cause: NAMES,
        site,
        values: vec![],
    };
    let all = verdicts(&d, |_, x| x == c);
    assert!(!all.is_empty());
    for (_, _, verdict) in all {
        assert_eq!(verdict, Err(other.clone()));
    }
}

/// Control: the keys and values of one layer lie in different parts of a page. Written to the same
/// part, they share every byte.
#[test]
fn two_paged_outputs_in_one_part_of_a_page_are_refused() {
    let mut d = deployment(1);
    let paged = |d: &DeploymentData, c: usize| {
        d.contracts[c].outputs.len() == 2 && d.contracts[c].outputs[0].view.rank == 5
    };
    let first = (0..d.contracts.len())
        .find(|&c| paged(&d, c))
        .expect("a key/value write");
    let keys = d.contracts[first].outputs[0].view.write_units[0]
        .offset
        .linear
        .constant;
    let values = &mut d.contracts[first].outputs[1].view;
    values.write_units[0].offset.linear.constant = keys;
    values.cells[0].offset.linear.constant = keys;
    let touch = Refusal::Failed {
        rule: Rule::Bindings,
        cause: OUTPUTS_TOUCH,
        site: Site::none(),
        values: vec![0, 1],
    };
    let all = verdicts(&d, |_, c| c == first);
    assert!(!all.is_empty());
    for (_, _, verdict) in all {
        assert_eq!(verdict, Err(touch.clone()));
    }
}
