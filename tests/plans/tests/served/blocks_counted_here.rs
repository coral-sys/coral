//! **By what each read of closed blocks finds its end.** The theorem of these reads
//! (`lemma_live_writes` of `coral-runtime-session`) speaks of both kinds. A port that shows the
//! blocks which the record closes too has their number from an earlier unit's kernel, and the plan
//! names the unit that stores them. A port with the older blocks alone (`counts_before`) ends by
//! its own guards. Every read of a server here is of the first kind, so each is asked for both.
use crate::served_plans::as_started::{quick, TARGETS};
use crate::served_plans::{started_once, the};
use coral_plan_ir::data::{AffineData, DeploymentData, LinearData, PortData, VarData};
use coral_plan_units::before_record::find_member_block;
use coral_plan_units::key_forms::check_by_blocks;
use coral_plan_verifier::from_wire::deployment_of;

/// Every port of the plans that names its members by the ends of blocks.
fn block_reads(d: &DeploymentData) -> Vec<&PortData> {
    let units = d.plans.iter().flat_map(|p| &p.units);
    let ports = units.flat_map(|u| {
        let k = &d.contracts[u.contract.0 as usize];
        u.binding.inputs.iter().zip(&k.inputs)
    });
    let of_blocks = ports.filter(|(t, _)| check_by_blocks(&t.index));
    of_blocks.map(|(_, port)| port).collect()
}

fn has_older_alone(port: &PortData) -> bool {
    find_member_block(&port.view, &port.members).is_some()
}

#[test]
fn every_served_read_of_blocks_has_its_number_from_a_kernel() {
    let (mut all, mut with) = (0, 0);
    for (target, text) in TARGETS {
        let text = quick(text).expect("a config.json");
        let once = started_once(the(target).expect("a target"), &text).expect("plans");
        let d = deployment_of(once.plans.deployment.clone());
        let reads = block_reads(&d);
        let older = reads.iter().filter(|p| has_older_alone(p)).count();
        println!(
            "{} on {}: {} of {} reads of blocks have their number from a kernel",
            target.name,
            target.config.world.devices,
            reads.len() - older,
            reads.len()
        );
        assert_eq!(older, 0, "{}", target.name);
        all += reads.len();
        with += usize::from(!reads.is_empty());
    }
    println!(
        "{all} reads of blocks in {with} of {} targets",
        TARGETS.len()
    );
    assert!(with >= 2, "V4's two targets have such reads");
}

/// The test above sees such a port: the first read of a V4 plan, ended by the sum before the
/// record, is one that has the older blocks alone.
#[test]
fn a_read_with_the_older_blocks_alone_is_told() {
    let (target, text) = TARGETS
        .iter()
        .find(|(t, _)| t.name == "h100-deepseek4")
        .expect("V4 is served");
    let once = started_once(
        the(target).expect("a target"),
        &quick(text).expect("a config.json"),
    )
    .expect("plans");
    let d = deployment_of(once.plans.deployment.clone());
    let reads = block_reads(&d);
    let mut port = (*reads.first().expect("a read of blocks")).clone();
    assert!(!has_older_alone(&port));
    let word = port.members.words[0].clone();
    let line = |constant, terms| LinearData {
        constant,
        terms,
        stride_terms: vec![],
    };
    port.view.guards[2] = AffineData {
        linear: line(-4, vec![(-4, VarData::Dim(1))]),
        words: vec![word.clone(), word.clone(), word],
    };
    assert!(has_older_alone(&port));
}
