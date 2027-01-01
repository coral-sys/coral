//! **No served plan cuts an attention over one key head by its query heads.** The law that every
//! server has (`coral/partition`) takes that cut
//! (`std/rewrites/dense/src/partition/attention_one_key.rs`), and no served target asks for it. A
//! plan that begins to use it is told here. A target that is still being built
//! (`coral_cli::UNFINISHED`) is not asked: it may have the cut, and is asked once it is served.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use crate::served_plans::{served, ServedPlans};
use coral_graph_ir::plugin::specs::{check_parts, GraphSpecs};
use coral_plan_schema::data::{AxisWire, DeploymentWire, OpKindWire, PartUseWire, RegisteredSpecWire};
use coral_test_plans::libraries::{LmHeld, LmLaws, LmOperators};
use coral_test_plans::read::checked;
use std::collections::BTreeSet;

/// The attentions that the law cuts by heads.
const ATTENTIONS: [&str; 2] = ["coral/attention", "coral/attention-scaled"];

/// Whether `u` is such a cut, as the law tells it (`cuts_one_key`): of an attention with one key
/// head, into several units of its heads. The cut by rows of the queries has parts of another
/// operator.
fn over_one_key(u: &PartUseWire, ops: &[RegisteredSpecWire]) -> bool {
    let of = |op: u64| &ops[op as usize];
    let whole = of(u.op);
    ATTENTIONS.contains(&&whole.id[..])
        && u.axis == AxisWire::Output
        && u.extent > 1
        && whole.attributes[2] == 1
        && u.ops.iter().all(|part| of(*part).id == whole.id)
}

/// How many cuts of `d` are such ones.
fn found(d: &DeploymentWire) -> usize {
    let parts = d.reference_graph.parts.iter();
    parts.filter(|u| over_one_key(u, &d.policy.ops)).count()
}

/// The plan `d` with one more cut in its table, which the law takes: an attention that it cuts by
/// key heads, here with one key head that every part reads whole. `None`: it cuts no attention.
fn planted(d: &DeploymentWire) -> Option<DeploymentWire> {
    let ops = &d.policy.ops;
    let is = |u: &&PartUseWire| {
        ATTENTIONS.contains(&&ops[u.op as usize].id[..])
            && u.ops
                .iter()
                .all(|part| ops[*part as usize].id == ops[u.op as usize].id)
    };
    let at = d.reference_graph.parts.iter().position(|u| is(&u))?;
    let mut d = d.clone();
    let mut cut = d.reference_graph.parts[at].clone();
    let mut with_one_key = |op: u64| {
        let mut spec = d.policy.ops[op as usize].clone();
        spec.attributes[2] = 1;
        d.policy.ops.push(spec);
        d.reference_graph.kinds.push(OpKindWire::Continuous);
        d.policy.ops.len() as u64 - 1
    };
    cut.op = with_one_key(cut.op);
    cut.ops.iter_mut().for_each(|op| *op = with_one_key(*op));
    for i in [1, 2] {
        (cut.in_axes[i], cut.in_slices[i]) = (None, None);
    }
    d.reference_graph.parts.push(cut);
    let law = d.policy.parts[at].clone();
    d.policy.parts.push(law);
    Some(d)
}

/// What the servers' law says of the cuts of `d`.
fn judged(d: &DeploymentWire) -> Result<(), String> {
    let c = checked(d);
    let specs = GraphSpecs {
        ops: &c.policy.ops,
        laws: &c.policy.laws,
        parts: &c.policy.parts,
    };
    check_parts::<LmOperators, LmLaws<LmHeld>>(&specs, &c.reference_graph)
        .map_err(|e| format!("{e:?}"))
}

#[test]
fn no_served_plan_cuts_an_attention_over_one_key_head() {
    let listed: BTreeSet<&str> = (coral_cli::SERVED.iter().chain(coral_cli::WITHDRAWN))
        .map(|t| t.name())
        .collect();
    let all = served(|t| listed.contains(t.name)).unwrap_or_else(|e| panic!("{e}"));
    let names: BTreeSet<&str> = all.iter().map(|p| p.target.name).collect();
    assert_eq!(names, listed, "every target that is served or withdrawn");
    let with: Vec<String> = (all.iter().filter(|p| found(&p.built.deployment) > 0))
        .map(|p| p.name())
        .collect();
    let cuts: usize = (all.iter())
        .map(|p| p.built.deployment.reference_graph.parts.len())
        .sum();
    let asked: Vec<String> = all.iter().map(|p| p.name()).collect();
    println!(
        "ONE KEY: {} of {} plans asked, of {} targets, {cuts} cuts; {with:?} have the new one: {asked:?}",
        asked.len(),
        all.len(),
        names.len()
    );
    assert_eq!(with, Vec::<String>::new());
    // Planted: the same search finds the cut in a served plan that has one more, and the law that
    // every server has takes it.
    let of = |p: &&std::sync::Arc<ServedPlans>| p.target.name == "mi210" && p.gpus == 2;
    let two = all.iter().find(of).expect("Llama on two GPUs");
    let bad = planted(&two.built.deployment).expect("a cut of an attention");
    assert_eq!(found(&bad), 1);
    assert_eq!(judged(&two.built.deployment), Ok(()));
    assert_eq!(judged(&bad), Ok(()));
}
