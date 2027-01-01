//! What verified startup asks of a word that a later step takes over the edge on the GPU
//! (`check_fed_outputs_promised`): the unit that computes it promises a number for it and stores it
//! once, and nothing that computes copies it. Llama's plans on one MI210 meet it, as its sampler
//! promises a range for each token; each of the four ways to miss it is refused by its name. The
//! tiny model's plans meet it too: the CPU's stand-in for the sampler promises the same, and is
//! refused once it does not.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the check returns them"
)]
use super::{cpu, cut, feed_ports, mi210, tiny, verified, DeviceSetup, CLASSES, SLOTS};
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::tiny::paged::state_ranges;
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{DeploymentData, OperandData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::UnitIx;
use coral_plan_ir::plugin::library::Library;
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_plan_dataflow::fed_outputs_promised::{
    check_fed_outputs_promised, CAUSE_FED_COPIED, CAUSE_FED_NOBODY, CAUSE_FED_TWICE,
    CAUSE_FED_UNPROMISED,
};

fn check(d: &DeploymentData, fed: &[NodeIdData]) -> Result<(), Refusal> {
    check_fed_outputs_promised::<<LmLibrary as Library>::Ops, <LmLibrary as Library>::Codecs>(
        d, fed, &mut 0,
    )
}

/// The refusal of output `o` of unit `u` of plan `q`.
fn refused(cause: &'static str, (q, u, o): OutputAt) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(q as u64),
        unit: Some(UnitIx(u as u64)),
        contract: None,
        buffer: None,
        port: Some(o as u64),
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values: vec![],
    })
}

/// The first output that is of node `n` and that its unit computes: plan, unit, output.
fn maker(d: &DeploymentData, n: &NodeIdData) -> Option<OutputAt> {
    let units = d
        .plans
        .iter()
        .enumerate()
        .flat_map(|(q, p)| p.units.iter().enumerate().map(move |(u, x)| (q, u, x)));
    units
        .filter(|(_, _, x)| !d.contracts[x.contract.0 as usize].body.is_empty())
        .find_map(|(q, u, x)| {
            let o = x
                .binding
                .outputs
                .iter()
                .position(|t| (t.node.base, t.node.sub) == (n.base, n.sub))?;
            Some((q, u, o))
        })
}

/// Plan, unit, output.
type OutputAt = (usize, usize, usize);

/// The node of the token that the first joining unit takes, and the output that it is.
fn fed(d: &DeploymentData) -> Result<([NodeIdData; 1], OutputAt), String> {
    let (q, u, p) = *feed_ports(d).first().ok_or("no port that feeds")?;
    let n = d.plans[q].units[u].binding.inputs[p].node.clone();
    let at = maker(d, &n).ok_or("nobody computes the fed word")?;
    Ok(([n], at))
}

#[test]
fn the_stand_in_is_refused_once_it_promises_nothing() -> Result<(), String> {
    let on = DeviceSetup {
        kernels: cpu::catalog(),
        kind: (cpu::TARGET, cpu::TARGET),
        gpus: 1,
        classes: CLASSES.to_vec(),
        slots: SLOTS,
        kept: SLOTS * 8,
    };
    let (_, mut d, _) = verified(&tiny()?, &on)?;
    let (n, at) = fed(&d)?;
    // A promise is for as many rows as the launch says that it has, and the stand-in's contract
    // leaves that to its declaration.
    assert_eq!(check(&d, &n), refused(CAUSE_FED_UNPROMISED, at));
    state_ranges(&mut d);
    assert_eq!(check(&d, &n), Ok(()));
    let k = d.plans[at.0].units[at.1].contract.0 as usize;
    d.contracts[k].events[0].int_post.clear();
    assert_eq!(check(&d, &n), refused(CAUSE_FED_UNPROMISED, at));
    Ok(())
}

#[test]
fn the_served_sampler_promises_the_fed_token() -> Result<(), String> {
    let mut on = mi210(1);
    // Three classes where each row gives a token, and one with prompt rows, whose sampler is told
    // which rows to pick.
    let mixed = on
        .classes
        .iter()
        .find(|c| c.tokens > c.requests)
        .copied()
        .ok_or("no class with prompt rows")?;
    on.classes.truncate(3);
    on.classes.push(mixed);
    let (_, d, _) = verified(&cut(true)?, &on)?;
    let (fed, at) = fed(&d)?;
    assert_eq!(check(&d, &fed), Ok(()));
    let k = d.plans[at.0].units[at.1].contract.0 as usize;
    let with = |change: &dyn Fn(&mut DeploymentData)| {
        let mut x = d.clone();
        change(&mut x);
        check(&x, &fed)
    };
    assert_eq!(
        with(&|x| x.contracts[k].outputs[at.2].source = OperandData::Input(0)),
        refused(CAUSE_FED_COPIED, at)
    );
    let silent = |x: &mut DeploymentData| {
        x.contracts[k]
            .events
            .iter_mut()
            .for_each(|e| e.int_post.clear())
    };
    assert_eq!(with(&silent), refused(CAUSE_FED_UNPROMISED, at));
    let twice = |x: &mut DeploymentData| {
        let one = x.contracts[k].outputs[at.2].clone();
        x.contracts[k].outputs.push(one);
        for t in x
            .plans
            .iter_mut()
            .flat_map(|p| &mut p.units)
            .filter(|t| t.contract.0 as usize == k)
        {
            let one = t.binding.outputs[at.2].clone();
            t.binding.outputs.push(one);
        }
    };
    assert_eq!(with(&twice), refused(CAUSE_FED_TWICE, at));
    let nobody = [NodeIdData {
        base: NodeIx(u64::MAX),
        sub: 0,
    }];
    assert_eq!(check(&d, &nobody), refused(CAUSE_FED_NOBODY, (0, 0, 0)));
    Ok(())
}
