//! **DeepSeek-V4's whole step as plans for an H100** ([`coral_test_plans::v4_slice`]): the builder
//! makes them, the plan verifier judges them, on a CPU. Here every step has a stand-in for a
//! kernel. The target's own plans, by our contracts alone, are asked by `v4_four_checked`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_test_plans::libraries::V4Library;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::Refusal;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::{ArgWire, ContractWire};
use coral_test_plans::contracts::runs_kernel;
use coral_test_plans::passed::{unsaid, Unsaid};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::v4_slice::{
    first_layers, layer_kinds, one_card, plans_of, stand_ins, LayerMake, SliceForm, SliceFrame,
    CLASSES,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

type Made = LazyLock<Result<SliceFrame, String>>;

/// The plans with a stand-in for every step. Built once: a control that needs a wrong plan changes
/// a copy.
static FLOATS: Made = LazyLock::new(|| plans_of(SliceForm::Floats, &stand_ins(&one_card())));
static STORED: Made = LazyLock::new(|| plans_of(SliceForm::AsStored, &stand_ins(&one_card())));

fn frame(of: &'static Made) -> &'static SliceFrame {
    of.as_ref().unwrap_or_else(|e| panic!("{e}"))
}

/// What the plan verifier says against `d`, plans of `model`.
fn refusal_of(model: &ModelData, d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<V4Library>(model, d).err()
}

/// Fails if the plan verifier refuses the plans of `f`. For a refusal that names a unit, it first
/// prints what that unit is.
fn accepted(f: &SliceFrame) {
    let d = &f.plans.deployment;
    let Some(refused) = refusal_of(&f.model, d) else {
        return;
    };
    if let Refusal::Failed { site, .. } = &refused {
        if let (Some(plan), Some(unit)) = (site.plan, site.unit) {
            let u = &d.plans[plan as usize].units[unit.0 as usize];
            let c = &f.plans.built.deployment.contracts[u.contract.0 as usize];
            let nodes: Vec<_> = u
                .binding
                .body_nodes
                .iter()
                .map(|n| (n.base.0, op(d, n.base.0)))
                .collect();
            let kept: Vec<_> = u
                .binding
                .outputs
                .iter()
                .map(|t| (t.node.base.0, op(d, t.node.base.0)))
                .collect();
            let homes = &f.plans.plans[plan as usize].homes;
            let home: Vec<_> = homes
                .iter()
                .filter(|(_, _, b)| Some(*b) == site.buffer)
                .collect();
            println!("unit computes {nodes:?}, gives {kept:?}, buffer {home:?}");
            c.inputs
                .iter()
                .for_each(|p| println!("port {:?} codec {}", p.view.cells, p.view.codec));
            c.outputs
                .iter()
                .for_each(|o| println!("output {:?} codec {}", o.view.cells, o.view.codec));
        }
    }
    panic!("{refused:?}");
}

/// The operator of node `n`, without the `coral/` in front.
fn op(d: &DeploymentData, n: u64) -> &str {
    d.policy.ops[d.reference_graph.nodes[n as usize].op as usize]
        .id
        .trim_start_matches("coral/")
}

/// Each buffer that a contract of the plans names and no launch is given, or no event reads
/// ([`unsaid`]): once for each kernel entry, by what the plan keeps in it.
fn all_unsaid(p: &ReadPlans) -> Vec<String> {
    let mut all = BTreeSet::new();
    for (plan, read) in p.deployment.plans.iter().zip(&p.plans) {
        let ours = |c: u64| runs_kernel(&p.deployment, &p.deployment.contracts[c as usize]);
        let units = plan.units.iter().map(|u| u.contract.0).filter(|c| ours(*c));
        for (contract, entry) in units.zip(&read.kernels) {
            let what = |b: u64| match read.homes.iter().find(|(_, _, home)| home.0 == b) {
                Some((_, home, _)) => format!("{home:?}"),
                None => format!("buffer {b}"),
            };
            all.extend(
                unsaid(&p.built.deployment.contracts[contract as usize])
                    .into_iter()
                    .map(|u| match u {
                        Unsaid::NotPassed(event, b) => {
                            format!(
                                "{entry}: event {event} names {}, which no launch of it is given",
                                what(b.0)
                            )
                        }
                        Unsaid::NotRead(b) => {
                            format!("{entry}: names {}, which no event of it reads", what(b.0))
                        }
                    }),
            );
        }
    }
    all.into_iter().collect()
}

/// Every node of the graph that reads another is computed in each plan of a step, and no node
/// twice.
fn computed(p: &ReadPlans) {
    let d = &p.deployment;
    let reads: Vec<u64> = (0u64..)
        .zip(&d.reference_graph.nodes)
        .filter(|(_, n)| !n.inputs.is_empty())
        .map(|(i, _)| i)
        .collect();
    let mut classes = 0;
    for (built, plan) in p.plans.iter().zip(&d.plans) {
        let PlanRole::Serving(class) = built.role else {
            continue;
        };
        let mut made: BTreeMap<u64, usize> = BTreeMap::new();
        plan.units
            .iter()
            .flat_map(|u| &u.binding.body_nodes)
            .for_each(|n| *made.entry(n.base.0).or_default() += 1);
        let right = |n: &u64| made.get(n).is_some_and(|times| *times == 1);
        let wrong = reads.iter().filter(|n| !right(n));
        let wrong: Vec<_> = wrong.map(|n| (*n, op(d, *n), made.get(n))).collect();
        assert!(wrong.is_empty(), "{class:?}: {wrong:?}");
        classes += 1;
    }
    assert_eq!(classes, CLASSES.len());
}

/// **The step in 32-bit floats**: each node is computed once, and the plan verifier takes the
/// plans.
#[test]
fn the_frame_in_floats_is_taken() {
    let f = frame(&FLOATS);
    computed(&f.plans);
    accepted(f);
}

/// **The step with the numbers as stored**, whose plans a contract of the GPU can go into: the same
/// two things.
#[test]
fn the_frame_as_stored_is_taken() {
    let f = frame(&STORED);
    computed(&f.plans);
    accepted(f);
}

/// The two rules on buffers: no stand-in breaks one, and one whose launch is given nothing, or
/// whose event reads nothing, is named with each buffer.
#[test]
fn a_buffer_that_nothing_hands_over_is_named() {
    let p = &frame(&STORED).plans;
    assert_eq!(all_unsaid(p), Vec::<String>::new());
    let reads = |c: &&ContractWire| {
        c.events.len() == 1 && !c.events[0].reads.is_empty() && !c.inputs.is_empty()
    };
    let right = p
        .built
        .deployment
        .contracts
        .iter()
        .find(reads)
        .expect("a contract of one launch that reads");
    let (mut unpassed, mut unread) = (right.clone(), right.clone());
    unpassed.events[0].launches[0]
        .args
        .iter_mut()
        .for_each(|a| *a = ArgWire::Null);
    unread.events[0].reads.clear();
    assert!(unsaid(&unpassed)
        .iter()
        .any(|u| matches!(u, Unsaid::NotPassed(0, _))));
    assert!(
        unsaid(&unread)
            .iter()
            .all(|u| matches!(u, Unsaid::NotRead(_)))
            && !unsaid(&unread).is_empty()
    );
}

/// A stand-in whose event leaves out one of its reads is refused: for six operators, the first
/// contract that computes each, without its first read.
#[test]
fn a_stand_in_that_leaves_out_a_read_is_refused() {
    let f = frame(&STORED);
    let d = &f.plans.deployment;
    let mut seen: Vec<&str> = vec![];
    for (c, contract) in d.contracts.iter().enumerate() {
        let Some(first) = contract.body.first() else {
            continue;
        };
        let id = d.policy.ops[first.op as usize].id.as_str();
        if !runs_kernel(d, contract) || seen.contains(&id) || seen.len() == 6 {
            continue;
        }
        seen.push(id);
        let mut wrong = d.clone();
        let event = wrong.contracts[c].events.last_mut().expect("an event");
        assert!(!event.reads.is_empty(), "{id} reads nothing");
        event.reads.remove(0);
        let said = refusal_of(&f.model, &wrong)
            .unwrap_or_else(|| panic!("{id} without its first read was taken"));
        println!("refused: {id} without its first read: {said:?}");
    }
    assert_eq!(seen.len(), 6, "{seen:?}");
}

/// With all 43 layers the cut configuration is the published one: the same layers, and so the
/// served plans. More than it has, or too few for the drafter, are refused.
#[test]
fn the_first_43_layers_are_the_whole_model() {
    let whole = layer_kinds(&first_layers(43).expect("the whole model")).expect("its layers");
    assert_eq!(whole.len(), 43);
    let ten = layer_kinds(&first_layers(10).expect("ten layers")).expect("their layers");
    let parts = |l: &LayerMake| (l.sight, l.by_table);
    assert!(
        ten.iter().map(parts).eq(whole[..10].iter().map(parts)),
        "{ten:?}"
    );
    assert!(first_layers(44).is_err() && first_layers(2).is_err());
}
