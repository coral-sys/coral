//! What the contracts of the served plans' collectives state (`check_joints_plain`, the rule
//! Contract): the plans of one GPU have none, the plans of two GPUs have some whose facts are for
//! names only, and every one passes. A false fact on one of them is refused by the plan verifier.
//! So is a collective that would not make one call on each GPU of its communicator
//! (`check_comms_whole`), and a plan that lacks one of its sums over the GPUs.
use crate::plans;
use coral_model_llama31::Llama31;
use coral_test_plans::libraries::LmLibrary;
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_devices::comms_whole::{check_comms_whole, CAUSE_COMM_OTHERS, CAUSE_COMM_TWICE};
use coral_graph_ir::data::{AxisData, RewriteData};
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, EventData, ProofHint, LinearData, PlanData, SrcData,
    UnitData, ValSrcData,
};
use coral_plan_ir::ids::{ContractIx, UnitIx};
use coral_plan_analysis::int_args::check_args_fact;
use coral_plan_devices::joints_plain::{check_joints_plain, CAUSE_JOINT_FACT};
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_plan_dataflow::values_src::CAUSE_NO_SOURCE;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::tiny::paged::build_paged;
use coral_test_plans::{block, config, read};

/// The collectives of the units of every plan: the plan, the unit, the contract and the event.
fn collectives(d: &DeploymentData) -> Vec<(usize, usize, usize, usize)> {
    let mut all = vec![];
    for (q, p) in d.plans.iter().enumerate() {
        for (u, unit) in p.units.iter().enumerate() {
            let c = unit.contract.0 as usize;
            let joint = |(_, e): &(usize, &EventData)| e.launches.len() > 1;
            all.extend(
                d.contracts[c]
                    .events
                    .iter()
                    .enumerate()
                    .filter(joint)
                    .map(|(j, _)| (q, u, c, j)),
            );
        }
    }
    all
}

/// The check passes. Returns how many collectives the plans run, and how many of their entry facts
/// are for names only.
fn passes(d: &DeploymentData) -> Result<(usize, usize), String> {
    check_input_bounds(d, &mut 0).map_err(|e| format!("bounds: {e:?}"))?;
    check_joints_plain(d, &mut 0).map_err(|e| format!("{e:?}"))?;
    check_comms_whole(d, &mut 0).map_err(|e| format!("{e:?}"))?;
    let all = collectives(d);
    let names = all.iter().flat_map(|&(q, _, c, j)| {
        d.contracts[c].events[j]
            .int_pre
            .iter()
            .filter(move |f| !check_args_fact(&d.plans[q].frame, f, &mut 0))
    });
    Ok((all.len(), names.count()))
}

#[test]
fn every_served_plan_passes() -> Result<(), String> {
    assert_eq!(passes(&plans(1)?.deployment)?, (0, 0), "Llama on one GPU");
    let (run, names) = passes(&plans(2)?.deployment)?;
    println!("Llama on two GPUs: {run} collectives, {names} facts for names only");
    assert!(
        run > 2 * 32 && names > 0,
        "{run} collectives, {names} facts for names only"
    );
    assert_eq!(
        passes(&build_paged()?.deployment)?,
        (0, 0),
        "the tiny model"
    );
    assert_eq!(
        passes(&block::plans(block::smallest())?.data)?,
        (0, 0),
        "the block model"
    );
    Ok(())
}

/// Control: the fact `-1 >= 0` on the last collective of the two-GPU plans is refused at its first
/// use, by the plan, the unit, the contract, the event and the fact.
#[test]
fn a_false_fact_on_a_collective_is_refused() -> Result<(), String> {
    let mut d = plans(2)?.deployment.clone();
    let &(_, _, c, j) = collectives(&d).last().ok_or("no collective")?;
    let (q, u, ..) = *collectives(&d).iter().find(|x| x.2 == c).ok_or("no use")?;
    let facts = &mut d.contracts[c].events[j].int_pre;
    let linear = LinearData {
        constant: -1,
        terms: vec![],
        stride_terms: vec![],
    };
    facts.push(AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear,
            words: vec![],
        },
    });
    let at = facts.len() as i64 - 1;
    // Its source, in every unit that runs the contract: the parameter ranges.
    for unit in d
        .plans
        .iter_mut()
        .flat_map(|p| &mut p.units)
        .filter(|x| x.contract.0 as usize == c)
    {
        unit.int_srcs[j].srcs.push(SrcData::Args);
    }
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    let why = verify_plan::<LmLibrary>(&model, &d)
        .err()
        .ok_or("the plan was accepted")?;
    let site = Site {
        plan: Some(q as u64),
        unit: Some(UnitIx(u as u64)),
        contract: Some(ContractIx(c as u64)),
        ..Site::none()
    };
    assert_eq!(
        why,
        Refusal::Failed {
            rule: Rule::Contract,
            cause: CAUSE_JOINT_FACT,
            site,
            values: vec![j as i64, at]
        }
    );
    Ok(())
}

/// The first two contracts of the two-GPU plans that hold a collective, each with its event.
fn first_two(d: &DeploymentData) -> Result<[(usize, usize); 2], String> {
    let mut found: Vec<(usize, usize)> =
        collectives(d).iter().map(|&(_, _, c, j)| (c, j)).collect();
    found.sort_unstable();
    found.dedup();
    let two = found.get(..2).ok_or("fewer than two collectives")?;
    Ok([two[0], two[1]])
}

/// Control: the first launch of a collective, handed to its GPU a second time, is refused: that
/// GPU's second call would be joined with the other GPU's call for the next collective.
#[test]
fn a_collective_twice_on_one_gpu_is_refused() -> Result<(), String> {
    let mut d = plans(2)?.deployment.clone();
    let [(c, j), _] = first_two(&d)?;
    let again = d.contracts[c].events[j].launches[0].clone();
    d.contracts[c].events[j].launches.push(again);
    let site = Site {
        contract: Some(ContractIx(c as u64)),
        ..Site::none()
    };
    let want = Refusal::Failed {
        rule: Rule::Contract,
        cause: CAUSE_COMM_TWICE,
        site,
        values: vec![j as i64, 2],
    };
    assert_eq!(check_comms_whole(&d, &mut 0), Err(want));
    Ok(())
}

/// Control: a collective on another device than the first one of its communicator is refused: that
/// device's first call would be joined with a call for an earlier collective.
#[test]
fn a_collective_on_another_gpu_is_refused() -> Result<(), String> {
    let mut d = plans(2)?.deployment.clone();
    let [(c0, j0), (c, j)] = first_two(&d)?;
    d.contracts[c].events[j].launches[1].device = 0;
    let site = Site {
        contract: Some(ContractIx(c as u64)),
        ..Site::none()
    };
    let want = Refusal::Failed {
        rule: Rule::Contract,
        cause: CAUSE_COMM_OTHERS,
        site,
        values: vec![j as i64, c0 as i64, j0 as i64],
    };
    assert_eq!(check_comms_whole(&d, &mut 0), Err(want));
    Ok(())
}

/// Takes unit `u` out of `p`, as a builder that never made it: the units after it move up by one,
/// and who waited for it waits for what it waited for and for the unit before it on its stream. No
/// integer fact may come from it.
fn left_out(p: &mut PlanData, u: usize) {
    let gone = p.units.remove(u);
    let number = |n: &mut u64| {
        assert_ne!(*n, u as u64, "a fact or a hint of the unit that is gone");
        *n -= u64::from(*n > u as u64);
    };
    let before = p.units[..u]
        .iter()
        .rposition(|x| x.stream.0 == gone.stream.0)
        .map(|x| UnitIx(x as u64));
    let post = |s: &mut SrcData| {
        if let SrcData::Post { unit, .. } = s {
            number(unit);
        }
    };
    for x in &mut p.units[u..] {
        if x.waits.iter().any(|w| w.0 == u as u64) {
            x.waits.retain(|w| w.0 != u as u64);
            for w in gone.waits.iter().chain(&before) {
                if x.waits.iter().all(|y| y.0 != w.0) {
                    x.waits.push(UnitIx(w.0));
                }
            }
        }
        // What it waited for, and the unit before it, are earlier than `u`: their numbers stay.
        x.waits.iter_mut().for_each(|w| number(&mut w.0));
        x.int_srcs
            .iter_mut()
            .flat_map(|e| &mut e.srcs)
            .for_each(post);
    }
    p.exit_srcs.iter_mut().for_each(post);
    // A hint about the value that is gone helps nobody.
    p.hints.retain(|h| {
        let ProofHint::Pieces { unit, pieces, .. } = h;
        let of = |s: &ValSrcData| matches!(s, ValSrcData::Out { unit, .. } if unit.0 == u as u64);
        unit.as_ref().is_none_or(|x| x.0 != u as u64) && !pieces.iter().any(|x| of(&x.src))
    });
    for h in &mut p.hints {
        let ProofHint::Pieces { unit, pieces, .. } = h;
        unit.iter_mut().for_each(|x| number(&mut x.0));
        for x in pieces {
            if let ValSrcData::Out { unit, .. } = &mut x.src {
                number(&mut unit.0);
            }
            x.facts.iter_mut().for_each(post);
        }
    }
}

/// Planted: each GPU has its part of a sum, and nobody adds the parts. **The plan is refused at the
/// first unit that reads the sum**: what lies in the buffer is one GPU's part, and no unit gave it
/// the name of the whole. The plans as they are pass the same check.
#[test]
fn a_sum_over_the_gpus_that_is_left_out_is_refused() -> Result<(), String> {
    let mut d = plans(2)?.deployment.clone();
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    assert_eq!(
        verify_plan::<LmLibrary>(&model, &d).err(),
        None,
        "the plans with every sum"
    );
    let summed = |d: &DeploymentData, q: usize, u: usize| {
        d.plans[q].units[u].binding.body_nodes.iter().any(|n| {
            n.sub == 0
                && matches!(
                    &d.cert[n.base.0 as usize],
                    RewriteData::Partition {
                        axis: AxisData::Reduction,
                        ..
                    }
                )
        })
    };
    let (q, u) = collectives(&d)
        .iter()
        .map(|&(q, u, ..)| (q, u))
        .find(|&(q, u)| summed(&d, q, u))
        .ok_or("no sum over the GPUs")?;
    let given: Vec<_> = d.plans[q].units[u]
        .binding
        .outputs
        .iter()
        .map(|o| (o.node.base.0, o.node.sub))
        .collect();
    left_out(&mut d.plans[q], u);
    let reads = |x: &UnitData| {
        x.binding
            .inputs
            .iter()
            .position(|i| given.contains(&(i.node.base.0, i.node.sub)))
    };
    let (reader, port) = (u..d.plans[q].units.len())
        .find_map(|x| reads(&d.plans[q].units[x]).map(|p| (x, p)))
        .ok_or("nobody reads the sum")?;
    let why = verify_plan::<LmLibrary>(&model, &d)
        .err()
        .ok_or("the plan was accepted")?;
    let Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        ..
    } = &why
    else {
        return Err(format!("{why:?}"));
    };
    let at = (site.plan, site.unit.as_ref().map(|x| x.0), site.port);
    assert_eq!(
        (*cause, at),
        (
            CAUSE_NO_SOURCE,
            (Some(q as u64), Some(reader as u64), Some(port as u64))
        ),
        "{why:?}"
    );
    Ok(())
}
