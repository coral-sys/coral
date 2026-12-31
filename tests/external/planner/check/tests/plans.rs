//! The outside planner's plans before Coral's verifier: two orders and two streams are accepted for
//! one model, graphs drawn by a seed too, and a plan with one thing broken is refused by its rule,
//! place and cause. What is said of an accepted plan is read from the very data that the verifier
//! accepted.
#![allow(
    clippy::result_large_err,
    reason = "a test asks once a plan, so the size of a refusal costs nothing"
)]

use coral_plan_ir::data::{DeploymentData, PlanData};
use coral_plan_ir::ids::{ContractIx, UnitIx};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::data::{DeploymentWire, ProofHintWire, OpKindWire};
use coral_plan_schema::model::ReferenceModelWire;
use external_planner::model::{branches, grown, Branches};
use external_planner::plan::write;
use external_planner::planned;
use external_planner::schedule::{choose, output, Order, Schedule, Strategy};
use external_planner_check::{check, Library, PlanCheckRefusal};
use std::collections::BTreeSet;

const DEPTH: Strategy = Strategy {
    order: Order::DepthFirst,
    streams: 1,
};
const BREADTH: Strategy = Strategy {
    order: Order::BreadthFirst,
    streams: 1,
};
const TWO_STREAMS: Strategy = Strategy {
    order: Order::DepthFirst,
    streams: 2,
};

/// The plan that serves, of the two in a deployment.
const SERVING: usize = 0;
/// Units before the first kernel: a fill and an upload for each of the client's three inputs.
const UPLOADS: u64 = 6;

/// The node with the token that a step gives.
fn token(model: &ReferenceModelWire) -> u64 {
    output(&model.data.graph).expect("the model gives one token")
}

/// The client's answer to a plan: whether it is one of the model and gives the model's token.
fn answer(model: &ModelData, token: u64, plan: &DeploymentData) -> Result<(), PlanCheckRefusal> {
    check::<Library>(model, plan, SERVING, token).map(|_| ())
}

/// The plans of `model` by `strategies`, as data that the verifier accepted, each for the same
/// value of the model.
fn accepted<const N: usize>(
    model: &ReferenceModelWire,
    strategies: [Strategy; N],
) -> [DeploymentData; N] {
    let asked = model_of(model.data.clone());
    strategies.map(|strategy| {
        let plan = deployment_of(planned(model, strategy).expect("a plan"));
        assert_eq!(answer(&asked, token(model), &plan), Ok(()), "{strategy:?}");
        plan
    })
}

/// The nodes that the serving plan computes, in the order of its units. Each has a unit of its own.
fn computed(plan: &DeploymentData) -> Vec<u64> {
    let units = &plan.plans[SERVING].units;
    assert!(
        units.iter().all(|u| u.binding.body_nodes.len() <= 1),
        "a unit computes several nodes"
    );
    units
        .iter()
        .flat_map(|u| &u.binding.body_nodes)
        .map(|n| n.base.0)
        .collect()
}

/// The nodes of the model that a step has to compute.
fn to_compute(model: &ReferenceModelWire) -> Vec<u64> {
    let graph = &model.data.graph;
    let is_computed = |op: u64| {
        matches!(
            graph.kinds[op as usize],
            OpKindWire::Continuous | OpKindWire::Discrete
        )
    };
    (0..)
        .zip(&graph.nodes)
        .filter(|(_, n)| is_computed(n.op))
        .map(|(n, _)| n)
        .collect()
}

/// The plan computes every node of the model once, and nothing else.
fn assert_computes_the_model(plan: &DeploymentData, model: &ReferenceModelWire) {
    let mut nodes = computed(plan);
    nodes.sort_unstable();
    assert_eq!(nodes, to_compute(model));
}

/// The bytes that the serving plan keeps for what its kernels store, the token's own place left
/// out: each allocation once, however many values lie in it.
fn working_memory(plan: &DeploymentData) -> i64 {
    let serving = &plan.plans[SERVING];
    let token = plan.reference_graph.stages[0].outputs[0];
    let mut allocs = BTreeSet::new();
    for unit in serving
        .units
        .iter()
        .filter(|u| u.binding.body_nodes.iter().any(|n| n.base.0 != token))
    {
        for output in &plan.contracts[unit.contract.0 as usize].outputs {
            allocs.insert(serving.frame.buffers[output.view.cells[0].buffer.0 as usize].alloc);
        }
    }
    allocs
        .iter()
        .map(|a| serving.frame.allocs[*a as usize].tiles[0].constant)
        .sum()
}

/// The units that the plan orders before unit `u`: the one ahead of it on its stream, those that it
/// waits for, and what is before these.
fn before(plan: &PlanData, u: u64) -> BTreeSet<u64> {
    let unit = &plan.units[u as usize];
    let ahead = (0..u)
        .rev()
        .find(|v| plan.units[*v as usize].stream == unit.stream);
    let mut all = BTreeSet::new();
    for v in ahead.into_iter().chain(unit.waits.iter().map(|w| w.0)) {
        all.insert(v);
        all.extend(before(plan, v));
    }
    all
}

/// The unit that computes `node`.
fn unit_of(plan: &PlanData, node: u64) -> u64 {
    let at = plan
        .units
        .iter()
        .position(|u| u.binding.body_nodes.iter().any(|n| n.base.0 == node));
    at.expect("a unit computes the node") as u64
}

#[test]
fn two_orders_of_one_model_are_accepted() {
    let Branches {
        model,
        start,
        wide,
        narrow,
        sum,
    } = branches(2).expect("the graph");
    let [depth, breadth] = accepted(&model, [DEPTH, BREADTH]);
    // Each branch to its end, or the two side by side; then the sum, the logits and the token.
    let last = [sum, sum + 2, sum + 3];
    assert_eq!(
        computed(&depth),
        [&[start, wide[0], narrow[0], wide[1], narrow[1]][..], &last].concat()
    );
    assert_eq!(
        computed(&breadth),
        [&[start, wide[0], wide[1], narrow[0], narrow[1]][..], &last].concat()
    );
    assert_computes_the_model(&depth, &model);
    assert_computes_the_model(&breadth, &model);
    // Side by side, both wide values are there at once.
    assert_eq!(
        (working_memory(&depth), working_memory(&breadth)),
        (1_536, 2_304)
    );
}

#[test]
fn branches_on_two_streams_are_accepted() {
    let Branches {
        model,
        start,
        wide,
        narrow,
        sum,
    } = branches(2).expect("the graph");
    let [plan] = accepted(&model, [TWO_STREAMS]);
    assert_computes_the_model(&plan, &model);
    let serving = &plan.plans[SERVING];
    let of = |n: u64| unit_of(serving, n);
    let stream = |u: u64| serving.units[u as usize].stream.0;
    let (first, second) = ([of(wide[0]), of(narrow[0])], [of(wide[1]), of(narrow[1])]);
    assert_eq!(first.map(stream), [0, 0]);
    // Streams 1 and 2 are the hosts'.
    assert_eq!(second.map(stream), [3, 3]);
    // No unit of one branch is ordered against one of the other, so they may run at the same time;
    // the sum comes after both.
    let ahead_of_sum = before(serving, of(sum));
    for one in first {
        for other in second {
            assert!(
                !before(serving, one).contains(&other) && !before(serving, other).contains(&one)
            );
            assert!(ahead_of_sum.contains(&one) && ahead_of_sum.contains(&other));
        }
    }
    // The second branch waits for what both read, and the sum for the second branch. No other
    // kernel waits for one of another stream.
    let kernels = to_compute(&model)
        .into_iter()
        .map(of)
        .collect::<BTreeSet<_>>();
    let mut waits = vec![];
    for reader in &kernels {
        for maker in serving.units[*reader as usize]
            .waits
            .iter()
            .map(|w| w.0)
            .filter(|w| kernels.contains(w))
        {
            waits.push((maker, *reader));
        }
    }
    assert_eq!(waits, [(of(start), of(wide[1])), (of(narrow[1]), of(sum))]);
    // A value of one branch takes no place of the other's: that costs memory.
    assert_eq!(working_memory(&plan), 2_816);
}

#[test]
fn graphs_drawn_by_a_seed_are_accepted_in_every_way() {
    let mut memories = BTreeSet::new();
    for seed in 1..=12 {
        let model = grown(seed, 8).expect("the graph");
        let plans = accepted(&model, [DEPTH, BREADTH, TWO_STREAMS]);
        for plan in &plans {
            assert_computes_the_model(plan, &model);
            memories.insert(working_memory(plan));
        }
        assert_ne!(computed(&plans[0]), computed(&plans[1]), "seed {seed}");
    }
    assert!(
        memories.len() > 12,
        "the planner does not follow the graph: {memories:?}"
    );
}

/// A deployment that only loads the weights is sound, and the client does not take it: nothing
/// hands the token over.
#[test]
fn a_plan_that_gives_no_token_is_not_taken() {
    let model = branches(2).expect("the graph").model;
    let whole = planned(&model, DEPTH).expect("a plan");
    let mut no_serving = whole.clone();
    no_serving.plans.remove(SERVING);
    let asked = model_of(model.data.clone());
    let answers =
        [whole, no_serving].map(|plan| answer(&asked, token(&model), &deployment_of(plan)));
    assert_eq!(answers, [Ok(()), Err(PlanCheckRefusal::NoValue)]);
}

/// The model of two branches, and its plan by `strategy`.
fn sound(strategy: Strategy) -> (Branches, Schedule, DeploymentWire) {
    let b = branches(2).expect("the graph");
    let schedule = choose(&b.model.data.graph, strategy).expect("a schedule");
    let plan = write(&b.model, &schedule).expect("a plan");
    (b, schedule, plan)
}

/// The accepted plan is taken, and the one with a fault is refused as `refused` says, both for one
/// value of the model.
fn assert_refused(b: &Branches, plan: DeploymentWire, broken: DeploymentWire, refused: Refusal) {
    let asked = model_of(b.model.data.clone());
    let answers = [plan, broken].map(|p| answer(&asked, token(&b.model), &deployment_of(p)));
    assert_eq!(answers, [Ok(()), Err(PlanCheckRefusal::Plan(refused))]);
}

const MADE_LATER: &str = "a unit at or after the reader computes the node the input port reads (a kernel that writes and reads the same node in one unit is refused)";

/// Two units of an accepted plan exchanged: the sum goes before the second branch has made what it
/// reads.
#[test]
fn a_launch_before_its_input_is_refused() {
    let (b, schedule, plan) = sound(DEPTH);
    assert_eq!(
        (schedule.launches[4].node, schedule.launches[5].node),
        (b.narrow[1], b.sum)
    );
    let (reader, maker) = (UPLOADS + 4, UPLOADS + 5);
    let mut broken = plan.clone();
    let serving = &mut broken.plans[SERVING];
    serving.units.swap(reader as usize, maker as usize);
    // The verifier's hint for the weight of the exchanged product goes with its unit.
    for ProofHintWire::Pieces { unit, .. } in &mut serving.hints {
        if let Some(u) = unit.as_mut().filter(|u| u.0 == reader) {
            u.0 = maker;
        }
    }
    let refused = Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: MADE_LATER,
        // The sum's contract kept its number.
        site: Site {
            plan: Some(0),
            unit: Some(UnitIx(reader)),
            contract: Some(ContractIx(maker)),
            port: Some(1),
            ..Site::none()
        },
        values: vec![maker as i64, 0],
    };
    assert_refused(&b, plan, broken, refused);
}

/// One wait less: nothing says any more that the sum, on the first stream, comes after the second
/// branch.
#[test]
fn a_missing_wait_is_refused() {
    let (b, schedule, plan) = sound(TWO_STREAMS);
    assert_eq!(
        (schedule.launches[4].node, schedule.launches[5].node),
        (b.narrow[1], b.sum)
    );
    let (maker, reader) = (UPLOADS + 4, UPLOADS + 5);
    let mut broken = plan.clone();
    let waits = &mut broken.plans[SERVING].units[reader as usize].waits;
    assert_eq!(waits.iter().map(|w| w.0).collect::<Vec<_>>(), [maker]);
    waits.clear();
    // The place of the second branch's result: six weights, three inputs and the token come before
    // the slots, and it has the fifth.
    let place = 6 + 3 + 1 + 4;
    let refused = Refusal::Failed {
        rule: Rule::Conflicts,
        cause: "two units the plan leaves unordered touch one tile, one of them writing it",
        site: Site {
            plan: Some(0),
            unit: Some(UnitIx(reader)),
            ..Site::none()
        },
        values: vec![0, maker as i64, reader as i64, place],
    };
    assert_refused(&b, plan, broken, refused);
}

/// One value in another slot: on one stream, the first branch's result is written over what the
/// second branch has still to read.
#[test]
fn a_place_taken_too_early_is_refused() {
    let (b, mut schedule, plan) = sound(DEPTH);
    let taken = schedule.place[&b.start];
    assert_ne!(schedule.place.insert(b.narrow[0], taken), Some(taken));
    let mut broken = write(&b.model, &schedule).expect("a plan");
    // The verifier gets the accepted plan's hints, none made for the fault.
    broken.plans[SERVING].hints = plan.plans[SERVING].hints.clone();
    let (writer, reader) = (UPLOADS + 2, UPLOADS + 3);
    let refused = Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: "a unit between the source and the reader writes a buffer the read uses",
        site: Site {
            plan: Some(0),
            unit: Some(UnitIx(reader)),
            port: Some(0),
            ..Site::none()
        },
        values: vec![writer as i64, 0],
    };
    assert_refused(&b, plan, broken, refused);
}
