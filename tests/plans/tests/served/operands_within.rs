//! **The start's check that an operand names rows of its step passes the plans of every served
//! target** (`check_operands_within`): each operand that takes values of other rows is bounded by
//! the facts that its own contract says of its own port's table. A unit that runs for several ranks
//! has such a table for each: how many a served one has is printed, and the merged plans of the
//! test program `merged` have several.
use crate::served_plans::as_started::{quick, TARGETS};
use crate::served_plans::{started_once, the};
use coral_plan_ir::data::{ContractData, OperandData};
use coral_plan_units::operands_within::check_operands_within;
use coral_plan_verifier::from_wire::deployment_of;
use std::collections::BTreeSet;

/// The ports from which operands of `k` go on, and the tables of first rows that their pins read.
fn starts(k: &ContractData) -> (usize, BTreeSet<(u64, i64)>) {
    let ports = k.body.iter().flat_map(|b| &b.args).filter_map(|a| match a {
        OperandData::Carry { init, .. } | OperandData::Extended { init, .. } => Some(*init),
        OperandData::Input(_) | OperandData::Body(_) => None,
    });
    let ports: Vec<_> = ports.collect();
    let pins = ports
        .iter()
        .filter_map(|p| k.inputs[*p as usize].pin.as_ref());
    let tables = pins.map(|p| {
        let first = &p.guards[0].words[0].1;
        (first.buffer.0, first.index.constant)
    });
    (ports.len(), tables.collect())
}

#[test]
fn every_operand_of_a_served_plan_is_bounded_by_its_own_contract() -> Result<(), String> {
    let (mut operands, mut refused) = (0, vec![]);
    for (target, config) in TARGETS {
        let once = started_once(the(target)?, &quick(config)?)?;
        let d = deployment_of(once.plans.deployment.clone());
        let of: Vec<_> = d.contracts.iter().map(starts).collect();
        let (all, most) = (
            of.iter().map(|x| x.0).sum::<usize>(),
            of.iter().map(|x| x.1.len()).max().unwrap_or(0),
        );
        let mut steps = 0;
        let got = check_operands_within(&d, &mut steps);
        println!(
            "WITHIN {}: {all} operands, {most} tables in one unit at most, {steps} steps: {got:?}",
            target.name
        );
        operands += all;
        if let Err(why) = got {
            refused.push((target.name, why));
        }
    }
    println!(
        "WITHIN: {} targets, {operands} operands, {} refused",
        TARGETS.len(),
        refused.len()
    );
    assert!(refused.is_empty(), "{refused:?}");
    assert!(operands > 0, "nothing is asked");
    Ok(())
}
