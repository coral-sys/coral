//! The plans of a small network that proposes tokens, as the builder makes them behind the
//! two-layer model's: the plan verifier takes them as plans that only propose, refuses what such a
//! plan may not do, and on the simulated device their tokens are those of a separate program. Its
//! records are written twice: by this file, and by the server's own writer
//! (`coral_server_startup::drafts`).
use crate::reference::{last_rows, layer_from, normed, sum, times, token_row, Row};
use crate::token_engine::{Engine, Part, ENTRIES, TABLE_ROWS};
use coral_decode_rules::token::rule::token_links_exec;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::halves::SLICE;
use coral_plan_schema::token_step::PassLayout;
use coral_planner_lm::plan::proposes::check_handed;
use coral_planner_lm::plan::{BuildError, PlanOut, PlanRole, Plans};
use coral_plan_ir::data::{AssertData, DeploymentData, SrcData};
use coral_plan_ir::ids::{BufferIx, UnitIx};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::proposals::{proposes_x, CAUSE_PROPOSAL_WRITES};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::steps::lines;
use coral_plan_schema::token_step::{Proposer, ProposerPart, ProposingPlanLayout, TokenRule};
use coral_test_plans::start::{check_placement, step_sizes};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::drafter::{drafted, windowed, Apart, Drafted, PASSES};
use coral_test_plans::tiny::model;
use coral_test_plans::tiny::plan::DEVICE;
use coral_test_plans::tiny::paged::{Linked, CLASSES, PAGES, PAGE_ROWS};
use coral_test_plans::tiny::PROMPTS;
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::record_check::plain::{
    build_plain, PlainFault, ProposingInvocation,
};
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::{PassPositions, PassInputs};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_uploads::{open_uploads, BlockUploads};
use coral_runtime_table_checks::staged_facts::record_writer::plain::{
    check_facts_placed, open_plain_writer, PlainRun,
};
use coral_runtime_table_checks::staged_facts::table_words::TableShape;
use coral_runtime_table_checks::staged_facts::FactScratch;
use coral_server_worker::wire::{
    InvocationIdWire, IntKind, PassPositionsWire, PassWire, PassValue, BatchIndex,
};
use coral_server_worker::{Drafter, DraftOutput, DraftBatch, DraftRequest};
use coral_test_plans::start::drafter;
use coral_spec::model::value::WordKindData;
use std::num::NonZeroU64;
use std::sync::Arc;
use vstd::prelude::Ghost;

fn network() -> Drafted {
    drafted().expect("the model and its network")
}

/// A class with several passes after it takes no prompts, as the server's writer asks.
fn plans(d: &Drafted) -> ReadPlans {
    let mut p = d.plans(&d.proposer(), [PASSES; 3]).expect("plans");
    p.plans.iter_mut().for_each(|o| o.takes_prompts = false);
    p.into()
}

pub(crate) fn refusal(m: &Drafted, d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<Linked>(&model_of(m.reference.data.clone()), d).err()
}

/// The draft plans, in the order of the classes they stand behind.
pub(crate) fn draft_plans(p: &ReadPlans) -> Vec<usize> {
    (0..p.plans.len())
        .filter(|q| matches!(p.plans[*q].role, PlanRole::Proposes { .. }))
        .collect()
}

fn buffer(p: &ReadPlans, q: usize, home: &Home) -> BufferIx {
    p.plans[q]
        .homes
        .iter()
        .find(|(_, h, _)| h == home)
        .map(|(_, _, b)| *b)
        .expect("a home of the plan")
}

/// One plan after each class, all of the kind that proposes, and no other plan is; the serving
/// plans pass the network's weights on.
#[test]
fn the_verifier_takes_a_plan_that_drafts_behind_each_class() {
    let m = network();
    let p = plans(&m);
    assert_eq!(refusal(&m, &p.deployment), None);
    let kinds: Vec<usize> = (0..p.plans.len())
        .filter(|q| proposes_x(&p.deployment, *q, &mut 0))
        .collect();
    assert_eq!(kinds, draft_plans(&p));
    let passes_by_class: Vec<_> = kinds
        .iter()
        .map(|q| match &p.plans[*q].role {
            PlanRole::Proposes {
                after_class,
                passes,
            } => (*after_class, passes.len() as u64),
            role => panic!("{role:?}"),
        })
        .collect();
    assert_eq!(passes_by_class, CLASSES.map(|c| (c, PASSES)));
}

/// **A part of a weight that only the network reads is a node of the model's graph, which the load
/// step computes.** The plan verifier takes the plans, and the load plan makes the node from the
/// weight. Here the cut keeps the whole weight, so the network's kernels read what they read
/// before.
#[test]
fn the_network_reads_what_the_load_step_makes_of_a_weight() {
    let mut m = network();
    // A weight that the model itself does not read.
    let read = |g: &ModelGraph, n: NodeIxWire| {
        g.nodes
            .iter()
            .any(|x| x.inputs.iter().any(|(s, _)| *s == n))
    };
    let at = m
        .weights
        .iter()
        .position(|(_, held)| !read(&m.model.graph, *held))
        .expect("a weight of its own");
    let held = m.weights[at].1;
    let n = m.model.graph.nodes[held.0 as usize].len;
    let row = m
        .model
        .graph
        .op_index(SLICE, &[1, n, 0, n], Kind::Continuous)
        .expect("a row");
    let part = m
        .model
        .graph
        .add_loaded_node(row, held, n)
        .expect("a node of the load step");
    m.weights[at].1 = part;
    m.reference.data.graph = m.model.graph_data().expect("a graph");
    m.reference.data.ops = m.model.graph.registered_specs();
    let p = plans(&m);
    assert_eq!(refusal(&m, &p.deployment), None);
    let load = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Load))
        .expect("a load plan");
    let makes = p.deployment.plans[load]
        .units
        .iter()
        .any(|u| u.binding.body_nodes.iter().any(|b| b.base.0 == part.0));
    assert!(makes, "the load plan does not compute node {}", part.0);
    // Planted: the node stands with those of a step.
    let stages = &mut m.reference.data.graph.stages;
    let load_stage = stages.len() - 1;
    stages[load_stage].nodes.retain(|x| *x != part.0);
    stages[0].nodes.push(part.0);
    assert!(refusal(&m, &p.deployment).is_some());
}

/// Each kernel's contract with its results stands in the list too, run by no unit: the same call
/// word for word, and something for a test to judge. A copy and the host's own work have none. Its
/// operators have rows of their own, which no node of the graph has.
#[test]
fn the_usual_contract_of_each_kernel_stands_in_the_list() {
    let m = network();
    let p = plans(&m);
    let d = &p.built.deployment;
    let run: Vec<u64> = d
        .plans
        .iter()
        .flat_map(|p| &p.units)
        .map(|u| u.contract.0)
        .collect();
    let idle: Vec<_> = (0..)
        .zip(&d.contracts)
        .filter(|(at, _)| !run.contains(at))
        .map(|(_, k)| k)
        .collect();
    let mut kernels = 0;
    for q in draft_plans(&p) {
        for u in &d.plans[q].units {
            let k = &d.contracts[u.contract.0 as usize];
            let l = &k.events[0].launches[0];
            let kernel = l.peer.is_none() && l.device == DEVICE;
            assert_eq!(
                idle.iter().any(|f| f.events == k.events),
                kernel,
                "plan {q}"
            );
            kernels += usize::from(kernel);
        }
    }
    assert!(kernels > 0 && kernels == idle.len());
    let (rows, known) = (d.policy.ops.len() as u64, m.reference.data.ops.len() as u64);
    assert!(idle
        .iter()
        .all(|k| !k.outputs.is_empty() && k.body.iter().all(|b| b.op < rows)));
    assert!(
        d.reference_graph.kinds.len() as u64 == rows
            && rows > known
            && d.reference_graph.nodes.iter().all(|n| n.op < known)
    );
}

/// A class may have fewer draft tokens behind it, or none: the prompts' one pass alone, which fills
/// the network's cache, and no plan behind the middle class. The numbers of a pass's nodes are the
/// same in every plan.
#[test]
fn a_class_has_as_many_draft_tokens_behind_it_as_the_target_says() {
    let m = network();
    let p: ReadPlans = m
        .plans(&m.proposer(), [1, 0, PASSES])
        .expect("plans")
        .into();
    assert_eq!(refusal(&m, &p.deployment), None);
    let made: Vec<_> = draft_plans(&p)
        .iter()
        .map(|q| match &p.plans[*q].role {
            PlanRole::Proposes {
                after_class,
                passes,
            } => (*after_class, passes.clone()),
            role => panic!("{role:?}"),
        })
        .collect();
    assert_eq!(
        made.iter()
            .map(|(b, w)| (*b, w.len() as u64))
            .collect::<Vec<_>>(),
        [(CLASSES[0], 1), (CLASSES[2], PASSES)]
    );
    assert_eq!(made[0].1[0], made[1].1[0]);
}

/// **A class may have two plans behind it**: that of several passes, and one of the first pass
/// alone. The verifier takes both. Refused: marks that are not one a class.
#[test]
fn a_class_may_have_a_plan_of_the_first_pass_beside_that_of_several() {
    let m = network();
    let plans = |alone: &[bool]| {
        m.plans_alone(
            &m.proposer(),
            &CLASSES,
            (&[PASSES, 1, PASSES], alone),
            NonZeroU64::MIN,
        )
    };
    let p: ReadPlans = plans(&[true, false, false]).expect("plans").into();
    assert_eq!(refusal(&m, &p.deployment), None);
    let made: Vec<_> = draft_plans(&p)
        .iter()
        .map(|q| match &p.plans[*q].role {
            PlanRole::Proposes {
                after_class,
                passes,
            } => (*after_class, passes.clone()),
            role => panic!("{role:?}"),
        })
        .collect();
    assert_eq!(
        made.iter()
            .map(|(b, w)| (*b, w.len() as u64))
            .collect::<Vec<_>>(),
        [
            (CLASSES[0], PASSES),
            (CLASSES[1], 1),
            (CLASSES[2], PASSES),
            (CLASSES[0], 1)
        ]
    );
    assert_eq!(made[0].1[0], made[3].1[0]);
    // Who sends a record asks by its own plan. Each of the two gives draft tokens, and a pass
    // writes as far behind a request as the one of more passes does.
    let p = plans(&[true, false, true]).expect("plans");
    let steps = p
        .plans
        .iter()
        .filter(|o| matches!(o.role, PlanRole::Serving(_)))
        .count() as u32;
    let drafter = drafter(&p)
        .expect("the writer takes them")
        .expect("a drafter")
        .0;
    assert!(
        steps as usize == CLASSES.len() && (0..steps).all(|q| drafter.proposes_draft_tokens(q))
    );
    assert_eq!(drafter.past(PASSES as u32), PASSES as u32 - 1);
    assert!(matches!(plans(&[true]), Err(BuildError::Proposer(_))));
}

/// **The model is the one that it was**: its graph without the leaves after is the reference graph
/// node for node, and no node reads one of them.
#[test]
fn no_step_of_the_model_reads_a_weight_of_the_network() {
    let (with, alone) = (network().reference.data, model().expect("model").data);
    let nodes = alone.graph.nodes.len();
    assert_eq!(with.graph.nodes[..nodes], alone.graph.nodes);
    assert_eq!(with.weights[..alone.weights.len()], alone.weights);
    let own: Vec<u64> = with.weights[alone.weights.len()..]
        .iter()
        .map(|w| w.node.0)
        .collect();
    assert_eq!(
        own,
        (nodes as u64..with.graph.nodes.len() as u64).collect::<Vec<_>>()
    );
    let reads = |g: &coral_plan_schema::data::GraphWire| {
        g.nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .any(|i| own.contains(&i.source.base.0))
    };
    assert!(!reads(&with.graph));
    // The one step that reads one is seen.
    let mut planted = with.graph;
    let last = planted.nodes[..nodes]
        .iter_mut()
        .rev()
        .find(|n| !n.inputs.is_empty())
        .expect("a step");
    last.inputs[0].source.base.0 = own[0];
    assert!(reads(&planted));
}

/// A network that does not fit the model is refused by the builder: no pass, a weight that the
/// model has not got or has in another length, and a row that is not the model's in length.
#[test]
fn a_network_that_does_not_fit_the_model_is_refused() {
    let m = network();
    let refused = |change: &dyn Fn(&mut Proposer)| {
        let mut p = m.proposer();
        change(&mut p);
        match m.plans(&p, [PASSES; 3]) {
            Err(BuildError::Proposer(why)) => why,
            Err(other) => panic!("{other:?}"),
            Ok(_) => panic!("built"),
        }
    };
    let none = m.plans(&m.proposer(), [0; 3]).err();
    assert!(
        matches!(&none, Some(BuildError::Proposer(why)) if why.starts_with("no pass")),
        "{none:?}"
    );
    assert!(refused(&|p| p.parts.clear()).ends_with("has no part"));
    // Each part names its own nodes: a fault in either is seen.
    let refused_in =
        |k: usize, change: &dyn Fn(&mut ProposerPart)| refused(&|p| change(&mut p.parts[k]));
    for k in [0, 1] {
        assert!(refused_in(k, &|p| p.weights.truncate(1)).ends_with("is no leaf of the model"));
        assert!(refused_in(k, &|p| p.weights[1].1 = p.weights[0].1)
            .contains("does not hold weight leaf"));
        assert!(refused_in(k, &|p| p.token = p.input_node).ends_with("a node is not there"));
        assert!(
            refused_in(k, &|p| p.position = Some(p.weights[0].0)).ends_with("a node is not there")
        );
        let far = |p: &mut ProposerPart| {
            p.pick
                .iter_mut()
                .for_each(|x| x.proposed_token = NodeIxWire(9_999))
        };
        assert!(refused_in(k, &far).ends_with("a node is not there"));
        assert!(
            refused_in(k, &|p| p.output_node = NodeIxWire(9_999)).ends_with("a node is not there")
        );
    }
    // What the last part makes is what it goes on from when it runs again.
    assert!(refused_in(1, &|p| p.output_node = m.step.logits).ends_with("differ in length"));
    assert!(refused(&|p| p.start_node = m.model.logits).ends_with("differ in length"));
    // A norm's weight is as long as the row, and no device computes it.
    let norm = m.model.graph.nodes[m.proposer().start_node.0 as usize]
        .inputs
        .iter()
        .map(|i| i.0)
        .find(|n| m.model.graph.kind(*n) == Kind::Weight)
        .expect("the row is made by a norm");
    assert!(refused(&|p| p.start_node = norm).ends_with("is not computed whole on each card"));
    // The sum before the last norm has the row's length, and nothing brings its rows together for
    // the next pass.
    let before = m.graph.nodes[m.made.0 as usize].inputs[0].0;
    assert!(refused_in(0, &|p| p.output_node = before).ends_with("it is not brought together"));
    // The first pass has every row, so that the cache has no hole, and no other has.
    for rows in [TokenRule::Every, TokenRule::One] {
        assert!(
            refused(&|p| p.parts.iter_mut().for_each(|p| p.tokens = rows))
                .contains("and no other, has every row")
        );
    }
    assert!(refused(&|p| p.parts.truncate(1)).contains("and no other, has every row"));
}

/// The network's rows in the model's own pages: refused, for the plan that writes there.
#[test]
fn a_network_that_writes_the_models_pages_is_refused() {
    let m = network();
    let mut p = m.proposer();
    p.parts
        .iter_mut()
        .flat_map(|p| &mut p.region_by_node)
        .flatten()
        .for_each(|r| *r = 0);
    let d: ReadPlans = m.plans(&p, [PASSES; 3]).expect("plans").into();
    let refused = refusal(&m, &d.deployment);
    assert!(
        matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                cause: CAUSE_PROPOSAL_WRITES,
                ..
            })
        ),
        "{refused:?}"
    );
}

/// The last row of the first pass lies where a weight of the network does, which every serving plan
/// finds there: refused.
#[test]
fn a_pass_that_writes_over_a_weight_is_refused() {
    let m = network();
    let mut p = plans(&m);
    let q = draft_plans(&p)[1];
    let own = m
        .reference
        .data
        .weights
        .iter()
        .filter(|w| w.tensors[0].name.starts_with("mtp."))
        .max_by_key(|w| w.tensors[0].shape.iter().product::<u64>());
    let weight = buffer(&p, q, &Home::Value(own.expect("a weight").node.0, 0));
    let row = written_row(&m, &p, q);
    let frame = &mut p.deployment.plans[q].frame;
    frame.buffers[row.0 as usize] = frame.buffers[weight.0 as usize].clone();
    let refused = refusal(&m, &p.deployment);
    assert!(
        matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                cause: CAUSE_PROPOSAL_WRITES,
                ..
            })
        ),
        "{refused:?}"
    );
}

/// The buffer of the row that the first pass of plan `q` makes for the next one.
fn written_row(m: &Drafted, p: &ReadPlans, q: usize) -> BufferIx {
    let PlanRole::Proposes { passes, .. } = &p.plans[q].role else {
        panic!("a draft plan")
    };
    // A pass's nodes stand in the network's order, from its word on, without the leaves that are
    // the model's.
    let kinds = |n: &u64| m.graph.kind(NodeIxWire(*n)) != coral_plan_schema::graph::Kind::Weight;
    let before = (0..m.made.0).filter(|n| kinds(n) && *n != m.row.0).count() as u64;
    buffer(
        p,
        q,
        &Home::Value(passes[0].token.expect("it reads tokens") + before, 0),
    )
}

/// The further passes look up the token that the pass before chose. A GPU's kernel asks that it is
/// a token of the vocabulary, for it reads the table at that row without a look; the CPU's asks
/// nothing, so the demand is put in here. The kernel that hands the draft token on states it, and
/// the plan is taken; without that statement nothing does, and it is refused.
#[test]
fn a_draft_token_that_nobody_holds_against_the_vocabulary_is_refused() {
    let m = network();
    let mut p = plans(&m);
    let q = draft_plans(&p)[1];
    let d = &mut p.deployment;
    let contract = |d: &DeploymentData, u: usize| d.plans[q].units[u].contract.0 as usize;
    // The kernels that hand a draft token on: on the device, beside the copies, they are the ones
    // that state that a token is 0 or more. A sampler states a fact of its token too, but that one
    // may be the word below 0 for logits that are not finite.
    let states = |d: &DeploymentData, u: usize| {
        let e = &d.contracts[contract(d, u)].events[0];
        let at_least_0 = |f: &AssertData| matches!(f, AssertData::AllHold { conclusion, .. } if conclusion.linear.constant == 0);
        e.int_post.first().is_some_and(at_least_0)
            && e.launches.iter().all(|l| l.peer.is_none() && l.device != 0)
    };
    let hands: Vec<usize> = (0..d.plans[q].units.len())
        .filter(|u| states(d, *u))
        .collect();
    assert_eq!(hands.len() as u64, PASSES - 1);
    for u in &hands {
        let (from, to) = (contract(d, *u), contract(d, u + 1));
        let asked = d.contracts[from].events[0].int_post.clone();
        let unit = *u as u64;
        let srcs = (0..asked.len() as u64).map(|index| SrcData::Post {
            unit,
            event: 0,
            index,
        });
        d.plans[q].units[u + 1].int_srcs[0].srcs.extend(srcs);
        d.contracts[to].events[0].int_pre.extend(asked);
    }
    assert_eq!(refusal(&m, d), None);
    let last = contract(d, hands[1]);
    d.contracts[last].events[0].int_post.clear();
    let refused = refusal(&m, d);
    // At the kernel that asks, the one after.
    let asks = Some(UnitIx(hands[1] as u64 + 1));
    let Some(Refusal::Failed {
        rule: Rule::ReachingDefs,
        site,
        ..
    }) = &refused
    else {
        panic!("{refused:?}")
    };
    assert_eq!(
        (site.plan, site.unit),
        (Some(q as u64), asks),
        "{refused:?}"
    );
}

/// The model's row has an allocation of its own, and the model's last norm is the last that writes
/// there. The builder refuses a pass that writes there, and a serving plan with a unit after the
/// norm that does; the plan verifier takes the first, since no value is stated of what the pass
/// reads. A unit before the norm may write there, as where a norm works in place, and does not
/// stand for the norm.
#[test]
fn the_row_that_the_model_hands_over_is_written_last_by_its_norm() {
    let m = network();
    let p = plans(&m);
    let built = &p.built;
    let from = m.model.norm_out;
    let check = |d: &coral_plan_schema::data::DeploymentWire| {
        check_handed(&d.plans, &d.contracts, &built.plans, (from, &[0]))
    };
    assert_eq!(check(&built.deployment), Ok(()));
    // The deployment with buffer `other` of plan `q` in the row's place.
    let over = |q: usize, other: BufferIx| {
        let mut d = built.deployment.clone();
        let row = buffer(&p, q, &Home::Value(from.0, 0));
        let frame = &mut d.plans[q].frame;
        frame.buffers[other.0 as usize] = frame.buffers[row.0 as usize].clone();
        d
    };
    let value = |n: NodeIxWire| buffer(&p, 1, &Home::Value(n.0, 0));
    for (q, other) in [
        (draft_plans(&p)[1], written_row(&m, &p, draft_plans(&p)[1])),
        (1, value(m.model.logits)),
    ] {
        let refused = check(&over(q, other));
        assert!(
            matches!(refused, Err(BuildError::HandedToken { plan, unit: Some(_) }) if plan == q),
            "{refused:?}"
        );
    }
    let mut before = over(1, value(m.model.embed));
    assert_eq!(check(&before), Ok(()));
    before.plans[1]
        .units
        .retain(|u| u.binding.outputs.iter().all(|t| t.node.base != from));
    assert_eq!(
        check(&before),
        Err(BuildError::HandedToken {
            plan: 1,
            unit: None
        })
    );
    // A plan that has the row in another allocation than the model writes, and a serving plan that
    // does not make it.
    let q = draft_plans(&p)[1];
    let mut d = built.deployment.clone();
    let (row, table) = (
        buffer(&p, q, &Home::Value(from.0, 0)),
        buffer(&p, q, &Home::Value(m.model.weights[0].0, 0)),
    );
    let frame = &mut d.plans[q].frame;
    frame.buffers[row.0 as usize] = frame.buffers[table.0 as usize].clone();
    assert_eq!(
        check(&d),
        Err(BuildError::HandedToken {
            plan: q,
            unit: None
        })
    );
    let mut d = built.deployment.clone();
    d.plans[1]
        .units
        .retain(|u| u.binding.outputs.iter().all(|t| t.node.base != from));
    assert_eq!(
        check(&d),
        Err(BuildError::HandedToken {
            plan: 1,
            unit: None
        })
    );
}

/// **The start refuses plans of which one has other memory for what a pass finds of earlier
/// batches**: the model's row, or the network's own pages. The session keeps both only where every
/// plan has them alike. Otherwise each token would still be right, and no draft token would ever be
/// kept.
#[test]
fn the_start_refuses_a_plan_with_another_place_for_what_a_pass_finds() {
    let m = network();
    let judged = |built: &Plans| {
        let load = built
            .plans
            .iter()
            .position(|o| o.role == PlanRole::Load)
            .expect("a load plan");
        let least = built.deployment.plans[load]
            .frame
            .params
            .iter()
            .map(|(least, _)| *least)
            .collect::<Vec<_>>();
        check_placement(built, &least, DEVICE, u64::MAX)
    };
    let mut p = plans(&m);
    let said = judged(&p.built).expect("the builder's own plans").report;
    assert!(
        said.iter()
            .any(|l| l.starts_with("kept for the draft plans")),
        "{said:?}"
    );
    let own = m.proposer().parts[0]
        .region_by_node
        .iter()
        .flatten()
        .copied()
        .next()
        .expect("a region of the network");
    for (home, what) in [
        (Home::Value(m.model.norm_out.0, 0), "the row"),
        (Home::Pool(own), "the pages"),
    ] {
        let at = buffer(&p, 0, &home);
        let frame = &mut p.built.deployment.plans[0].frame;
        let alloc = frame.buffers[at.0 as usize].alloc as usize;
        frame.allocs[alloc].tiles[0].constant += 256;
        let refused = judged(&p.built).expect_err(what);
        assert!(
            refused.contains("of earlier batches") && refused.contains(&format!("{home:?}")),
            "{what}: {refused}"
        );
        p.built.deployment.plans[0].frame.allocs[alloc].tiles[0].constant -= 256;
    }
    assert!(judged(&p.built).is_ok());
}

/// Each draft plan is a captured graph, so it has a line among the step plans, with the size of the
/// class that it stands behind. The start refuses one without.
#[test]
fn a_captured_plan_that_drafts_has_a_line_among_the_step_plans() {
    let p = plans(&network());
    let mut sizes: Vec<_> = step_sizes(&p.built);
    let listed = |sizes: &[_]| lines(&p.built.deployment, sizes, |_| [0; 32]);
    assert_eq!(
        listed(&sizes)
            .expect("the lines")
            .iter()
            .filter(|l| l.captured)
            .count(),
        2 * CLASSES.len()
    );
    let q = draft_plans(&p)[0];
    assert_eq!(sizes[q], Some((CLASSES[0].requests, CLASSES[0].tokens)));
    sizes[q] = None;
    let refused = listed(&sizes).expect_err("a refusal");
    assert!(
        refused.contains(&format!("plan {q} is captured")),
        "{refused}"
    );
}

/// The network's last row and its draft token behind the inputs `rows`: the token after each place,
/// and the row of the place. With them, how far the draft token stands before the next best token.
/// The last row attends to the places from `from` on.
fn draft_token(w: &[Row], own: &[Row], rows: &[(u32, Row)], from: usize) -> (Row, u32, f64) {
    let mut h: Vec<Row> = rows
        .iter()
        .map(|(t, row)| sum(&normed(&token_row(w, *t), &own[10]), &normed(row, &own[11])))
        .collect();
    layer_from(own, &mut h, [false; 2], from);
    let made = normed(&h[h.len() - 1], &own[9]);
    let l = times(&w[20], &made);
    let mut order: Vec<usize> = (0..l.len()).collect();
    order.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
    (made, order[0] as u32, l[order[0]] - l[order[1]])
}

/// The three draft tokens behind `tokens`, whose last token the model has given and not read yet.
/// `two`: those of the network in two parts.
fn draft_tokens(w: &[Row], own: &[Row], tokens: &[u32], two: bool) -> Vec<u32> {
    let (mut behind, mut hidden) = (
        tokens[1..].to_vec(),
        last_rows(w, &tokens[..tokens.len() - 1], None),
    );
    if two {
        behind.extend(tokens.last());
        hidden.extend(hidden.last().cloned());
    }
    let sure = drafts_from(w, own, behind, hidden);
    assert_eq!(sure.len() as u64, PASSES, "two words are too close");
    sure
}

/// The tokens behind the rows of `tokens`, all but the last, as a server tells them to the network:
/// 0 behind a row at a page's last place, for the token there stands in the next page.
pub(crate) fn told_behind(tokens: &[u32]) -> Vec<u32> {
    let behind = |at: usize| {
        if at.is_multiple_of(PAGE_ROWS as usize) {
            0
        } else {
            tokens[at]
        }
    };
    (1..tokens.len()).map(behind).collect()
}

/// Whether the last of those rows is at a page's last place, so that a server proposes nothing
/// behind it if the network's first draft token comes from that row.
pub(crate) fn ends_a_page(tokens: &[u32]) -> bool {
    (tokens.len() - 1).is_multiple_of(PAGE_ROWS as usize)
}

/// The draft tokens after the rows `hidden` that the model has made of all tokens but the last,
/// where the network is told that `behind` stand behind them, up to the first at which two tokens
/// are too close to say which one a kernel's rounding takes.
pub(crate) fn drafts_from(w: &[Row], own: &[Row], behind: Vec<u32>, hidden: Vec<Row>) -> Vec<u32> {
    drafts_over(w, own, (behind, hidden), 0)
}

/// [`drafts_from`] where the network attends to the places from `from` on.
pub(crate) fn drafts_over(
    w: &[Row],
    own: &[Row],
    (behind, hidden): (Vec<u32>, Vec<Row>),
    from: usize,
) -> Vec<u32> {
    let mut rows: Vec<(u32, Row)> = behind.into_iter().zip(hidden).collect();
    let mut out = vec![];
    for _ in 0..PASSES {
        let (made, token, apart) = draft_token(w, own, &rows, from);
        if apart <= 1e-3 {
            break;
        }
        out.push(token);
        rows.push((token, made));
    }
    out
}

/// One request in a record with draft tokens.
pub(crate) struct Asked<'a> {
    pub(crate) pages: &'a [i32],
    /// Its places before the model's record.
    pub(crate) old: usize,
    /// The token behind each row of the model's record. Behind the last that counts any token of
    /// the vocabulary.
    pub(crate) tokens: Vec<u32>,
    /// The rows that count.
    pub(crate) counts: usize,
}

/// Runs the record of plan `q` behind the model's last one, and gives each request's draft tokens.
fn drafts_of_plan(
    e: &mut Engine<'_>,
    p: &ReadPlans,
    q: usize,
    asked: &[Asked<'_>],
) -> Vec<Vec<u32>> {
    let PlanRole::Proposes {
        after_class,
        passes,
    } = &p.plans[q].role
    else {
        panic!("a draft plan")
    };
    // A pass: each request's places before it, and the places and tokens of its rows.
    let first: Vec<(usize, Vec<u32>)> = asked.iter().map(|a| (a.old, a.tokens.clone())).collect();
    let further = (0..PASSES as usize - 1).map(|k| {
        asked
            .iter()
            .map(|a| (a.old + a.counts + k, vec![0]))
            .collect()
    });
    let runs: Vec<Vec<(usize, Vec<u32>)>> = std::iter::once(first).chain(further).collect();
    let i32s = |x: Vec<i32>| -> Vec<u8> { x.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let i64s = |x: Vec<i64>| -> Vec<u8> { x.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut filled = 0;
    for (_, home, inbox, at) in &p.plans[q].staged {
        // Which pass, and what of it.
        let (k, what) = match home {
            Home::Shared(name) => {
                let (role, k) = name.split_once(", pass ").unwrap_or((name, "1"));
                (k.parse::<usize>().expect("a pass") - 1, role.to_string())
            }
            Home::Value(n, _) | Home::Gathered(n) => {
                let is = |w: &PassLayout| {
                    [w.token, w.place, w.settings]
                        .iter()
                        .position(|x| *x == Some(*n))
                };
                let (k, leaf) = passes
                    .iter()
                    .enumerate()
                    .find_map(|(k, w)| Some((k, is(w)?)))
                    .expect("a leaf of a pass");
                (k, ["word", "place", "settings"][leaf].to_string())
            }
            other => panic!("{other:?}"),
        };
        let rows = &runs[k];
        let requests = after_class.requests as usize;
        let steps = if k == 0 {
            after_class.tokens
        } else {
            after_class.requests
        } as usize;
        let ends: Vec<usize> = rows
            .iter()
            .scan(0, |n, (_, w)| {
                *n += w.len();
                Some(*n)
            })
            .collect();
        let live = *ends.last().expect("a request");
        let places: Vec<(usize, usize)> = rows
            .iter()
            .enumerate()
            .flat_map(|(s, (old, w))| (0..w.len()).map(move |i| (s, old + i)))
            .collect();
        let chosen: Vec<usize> = if k == 0 {
            asked
                .iter()
                .zip(&ends)
                .map(|(a, end)| end - a.tokens.len() + a.counts - 1)
                .collect()
        } else {
            (0..live).collect()
        };
        let picked = matches!(home, Home::Gathered(_));
        let bytes = match what.as_str() {
            "word" => i32s(rows.iter().flat_map(|(_, w)| w).map(|w| *w as i32).collect()),
            "place" if picked => i64s(chosen.iter().map(|t| places[*t].1 as i64).collect()),
            "place" => i64s(places.iter().map(|(_, p)| *p as i64).collect()),
            "settings" => vec![0; 28 * if picked { chosen.len() } else { live }],
            "lens" => i32s((0..requests).map(|s| rows.get(s).map_or(0, |(old, w)| old + w.len()) as i32).collect()),
            "starts" => i32s(
                (0..=requests)
                    .map(|s| if s == 0 { 0 } else { ends.get(s - 1).copied().unwrap_or(live) } as i32)
                    .collect(),
            ),
            // Every row of the network is the request's own here.
            "first_row" => i32s(vec![0; requests]),
            "slots" => {
                let page = PAGE_ROWS as usize;
                let slot =
                    |(s, at): &(usize, usize)| asked[*s].pages[at / page] as i64 * page as i64 + (at % page) as i64;
                i64s(places.iter().map(slot).chain(std::iter::repeat(-1)).take(steps).collect())
            }
            "pick_rows" => i32s(chosen.iter().map(|t| *t as i32).collect()),
            "has" => i32s(vec![1; live]),
            "src" => i32s((0..live as i32).collect()),
            other => panic!("no word for {other}"),
        };
        e.device.write_at(q, *inbox, *at, &bytes);
        filled += 1;
    }
    assert!(filled > 3 * PASSES);
    let (rows, requests) = (
        runs[0].iter().map(|r| r.1.len()).sum::<usize>(),
        asked.len(),
    );
    e.device.params = vec![
        e.device.params[0],
        rows as i64,
        requests as i64,
        requests as i64,
        TABLE_ROWS as i64,
    ];
    e.device.run(q);
    let back = p.plans[q]
        .homes
        .iter()
        .find(|(_, h, _)| matches!(h, Home::Outbox(_)))
        .expect("what the host reads")
        .2;
    let first = |w: &PassLayout| w.proposed_tokens.expect("a draft pass") as usize / 8;
    let word = |w: &PassLayout, r: usize| e.device.word(q, back, first(w) + r) as u32;
    (0..requests)
        .map(|r| passes.iter().map(|w| word(w, r)).collect())
        .collect()
}

/// The server's writer over the plans.
pub(crate) fn writer(p: &ReadPlans) -> Arc<dyn Drafter> {
    drafter(&p.built)
        .expect("every table is known")
        .expect("draft plans")
        .0
}

/// The batch that `asked` is, as the scheduler says it. `wants`: which of the requests want draft
/// tokens.
pub(crate) fn batch_of(asked: &[Asked<'_>], wants: impl Fn(usize) -> bool) -> DraftBatch {
    let row = |(s, a): (usize, &Asked<'_>)| DraftRequest {
        batch_index: BatchIndex(s as u32),
        first: a.old as u32,
        step_inputs: a
            .tokens
            .iter()
            .map(|w| PassValue::Number(i64::from(*w)))
            .collect(),
        resume_step: wants(s).then_some(a.counts as u32 - 1),
        resume_token: PassValue::Number(i64::from(a.tokens[a.counts - 1])),
    };
    DraftBatch {
        invocation: InvocationIdWire(5),
        requests: asked.iter().enumerate().map(row).collect(),
    }
}

/// Runs the record of `pass`, word for word as the session puts it together.
pub(crate) fn write(e: &mut Engine<'_>, p: &ReadPlans, pass: &PassWire, asked: &[Asked<'_>]) {
    let q = pass.plan as usize;
    // The block is whole, and each run lies in the part of its buffer, as verified startup has
    // them.
    let parts = open_places(&p.deployment, q, &mut 0).expect("places").parts;
    let mut at = 0;
    for run in &pass.runs {
        let part = parts
            .iter()
            .find(|x| x.start <= at && at < x.end)
            .expect("a part");
        assert_eq!(part.buffer.0, run.buffer);
        for w in &run.words {
            let n = match *w {
                PassValue::Number(n) => n,
                PassValue::HeldLength { to, .. } => to.into(),
                PassValue::OwnFirst { .. } => 0,
                PassValue::Cell {
                    batch_index: BatchIndex(row),
                    at,
                } => {
                    let page = PAGE_ROWS as usize;
                    asked[row as usize].pages[at as usize / page] as i64 * page as i64
                        + (at as usize % page) as i64
                }
                other => panic!("{other:?}"),
            };
            let bytes = match run.kind {
                IntKind::I64 => n.to_le_bytes().to_vec(),
                IntKind::I32 | IntKind::U32 => {
                    i32::try_from(n).expect("32 bits").to_le_bytes().to_vec()
                }
                other => panic!("{other:?}"),
            };
            e.device
                .write_at(q, part.buffer, (at - part.start) as u64, &bytes);
            at += bytes.len();
        }
        assert!(at <= part.end);
    }
    assert_eq!(at, parts.last().expect("a part").end, "the block is whole");
    let pages = e.device.params[0];
    e.device.params = pass.params.clone();
    e.device.params[0] = pages;
    e.device.run(q);
}

/// Runs it and gives what the host reads then.
pub(crate) fn run_pass(
    e: &mut Engine<'_>,
    p: &ReadPlans,
    pass: &PassWire,
    asked: &[Asked<'_>],
) -> Vec<u8> {
    write(e, p, pass, asked);
    let q = pass.plan as usize;
    let back = p.plans[q]
        .homes
        .iter()
        .find(|(_, h, _)| matches!(h, Home::Outbox(_)))
        .expect("what the host reads")
        .2;
    let PlanRole::Proposes {
        after_class,
        passes,
    } = &p.plans[q].role
    else {
        panic!("a draft plan")
    };
    let last = passes
        .iter()
        .filter_map(|w| w.proposed_tokens)
        .next_back()
        .expect("a draft pass");
    let words = last as usize / 8 + after_class.requests as usize;
    (0..words)
        .flat_map(|i| e.device.word(q, back, i).to_le_bytes())
        .collect()
}

/// The draft tokens for each request by the server's writer, which are none for one that wants
/// none.
fn by_the_writer(
    e: &mut Engine<'_>,
    p: &ReadPlans,
    serving: u32,
    asked: &[Asked<'_>],
    wants: impl Fn(usize) -> bool,
) -> Vec<Vec<u32>> {
    let (w, batch) = (writer(p), batch_of(asked, wants));
    let pass = w
        .prepare_draft_pass(serving, &batch)
        .expect("it fits")
        .expect("a pass behind this class");
    // The session counts no position of the first stage that a later stage writes again, and a
    // later pass reads none before the last one that does not count.
    for later in pass.stages.iter().skip(1) {
        for (a, r) in asked.iter().zip(&later.requests) {
            assert!(
                r.count == 0 || r.old as usize >= a.old + a.counts,
                "a later stage writes over a position that counts: {r:?}, of {} and {}",
                a.old,
                a.counts
            );
        }
    }
    let left = run_pass(e, p, &pass, asked);
    let mut all = vec![vec![]; asked.len()];
    w.read_draft_outputs(serving, &batch, &left, &mut |i, g| {
        let i = i.index();
        if batch.requests[i].resume_step.is_some() {
            all[i] = g.token_ids;
        }
    });
    all
}

/// **A pass is written over the last one, in the same memory**: whatever stood there, it is word
/// for word the one that a new writer makes.
#[test]
fn a_kept_pass_is_a_new_one_in_the_same_memory() {
    let m = network();
    let p = plans(&m);
    let w = writer(&p);
    let pages = [1, 2, 3, 4];
    let of = |rows: &[(usize, usize, usize)]| -> Vec<Asked<'_>> {
        let row = |&(old, n, counts): &(usize, usize, usize)| Asked {
            pages: &pages,
            old,
            tokens: vec![7; n],
            counts,
        };
        rows.iter().map(row).collect()
    };
    let memory =
        |pass: &PassWire| -> Vec<_> { pass.runs.iter().map(|r| r.words.as_ptr()).collect() };
    let mut there = None;
    // Long ones and short ones in turn: what a long one left after a short one's rows would be read
    // as rows.
    for (rows, wants) in [
        (of(&[(0, 2, 2), (3, 2, 1)]), 2),
        (of(&[(5, 1, 1)]), 1),
        (of(&[(1, 1, 1), (2, 3, 2)]), 1),
        (of(&[(0, 1, 1), (9, 1, 1)]), 2),
        (of(&[(2, 1, 1)]), 1),
    ] {
        let batch = batch_of(&rows, |s| s < wants);
        let pass = w
            .prepare_draft_pass(0, &batch)
            .expect("it fits")
            .expect("a pass");
        let new = writer(&p);
        assert_eq!(
            *pass,
            *new.prepare_draft_pass(0, &batch)
                .expect("it fits")
                .expect("a pass"),
            "{batch:?}"
        );
        assert_eq!(
            memory(&pass),
            *there.get_or_insert_with(|| memory(&pass)),
            "{batch:?}"
        );
    }
}

/// **The draft tokens are the network's**, over three rounds of two requests: behind the prompts,
/// behind a record in which each request has rows that did not count, and after one of a row each.
/// The cache holds over the rounds, and a row that did not count is written over.
#[test]
fn the_draft_tokens_are_those_of_a_separate_program() {
    let m = network();
    same_draft_tokens(&m, &plans(&m), (false, true));
}

/// **The same of the network in two parts**: a first pass that makes the key and value of every row
/// and proposes nothing, and one row a request from there on. Its first draft token comes from the
/// last of those rows once more, at the place behind it.
#[test]
fn a_network_that_keeps_first_and_drafts_then_gives_the_same_tokens() {
    let m = network();
    let mut p = m
        .plans(&m.proposer_in_two().expect("two parts"), [PASSES + 1; 3])
        .expect("plans");
    p.plans.iter_mut().for_each(|o| o.takes_prompts = false);
    let p: ReadPlans = p.into();
    assert_eq!(refusal(&m, &p.deployment), None);
    for q in draft_plans(&p) {
        let PlanRole::Proposes { passes, .. } = &p.plans[q].role else {
            panic!("a draft plan")
        };
        let proposes: Vec<bool> = passes.iter().map(|w| w.proposed_tokens.is_some()).collect();
        assert_eq!(proposes, [false, true, true, true]);
        assert_eq!(ahead(passes), [0, 1, 2, 3], "each stores a further row");
        assert_eq!(passes[0].tokens, TokenRule::Every);
        assert!(passes[1..].iter().all(|w| w.tokens == TokenRule::One));
    }
    assert_eq!(
        writer(&p).past(PASSES as u32),
        PASSES as u32,
        "the places behind the last kept one"
    );
    same_draft_tokens(&m, &p, (true, false));
}

/// **The network's rows may lie in a further store, one that gives old pages back**, beside the
/// rows of the model's layer that sees a window: its passes get the same tables with the same words
/// as where all rows lie in the one store that keeps every page, and its slots are of that further
/// store. A plan whose passes find rows in both stores is refused.
#[test]
fn the_rows_of_a_network_may_lie_in_a_store_that_gives_pages_back() {
    let of = |m: Drafted| {
        m.plans(&m.proposer_in_two().expect("two parts"), [PASSES + 1; 3])
            .expect("plans")
    };
    let mut own = of(windowed(Apart {
        steps: 8,
        pages: 23,
    })
    .expect("the model and its network"));
    let beside = of(network());
    // The tables of a plan stand in another order where they have other names.
    let words = |p: &Plans| -> Vec<Vec<String>> {
        let layouts = p
            .uses()
            .expect("what the plans are for")
            .proposing
            .expect("draft plans");
        let of = |l: &ProposingPlanLayout| {
            let mut all: Vec<_> = l
                .tables
                .iter()
                .map(|t| format!("{} {:?}", t.pass, t.words))
                .collect();
            all.sort();
            all
        };
        layouts.iter().map(of).collect()
    };
    let has_slots = |tables: &Vec<String>| tables.contains(&"0 Slots".to_string());
    assert!(words(&own).len() == 3 && words(&own).iter().all(has_slots));
    assert_eq!(words(&own), words(&beside));
    let stores = |p: &Plans| {
        p.stores
            .iter()
            .map(|s| (s.store, s.back))
            .collect::<Vec<_>>()
    };
    assert_eq!(stores(&beside), [(0, None)]);
    assert_eq!(stores(&own), [(0, None), (1, Some(8))]);

    let slots = |n: &str| Home::Shared(n.into());
    let drafts = |o: &PlanOut| matches!(o.role, PlanRole::Proposes { .. });
    let names = |p: &Plans, n: &str| {
        let of = |o: &PlanOut| o.staged.iter().any(|(_, h, ..)| *h == slots(n));
        p.plans
            .iter()
            .filter(|o| drafts(o))
            .filter(|o| of(o))
            .count()
    };
    assert_eq!(
        (names(&own, "slots.1"), names(&own, "slots.1, pass 2")),
        (3, 3)
    );
    assert_eq!((names(&own, "slots"), names(&own, "slots, pass 2")), (0, 0));
    for (_, home, ..) in own
        .plans
        .iter_mut()
        .filter(|o| drafts(o))
        .flat_map(|o| &mut o.staged)
    {
        if *home == slots("slots.1, pass 2") {
            *home = slots("slots, pass 2");
        }
    }
    let why = own.uses().expect_err("rows in two stores");
    assert!(why.contains("in the stores {0, 1}"), "{why}");
}

/// **A first pass that only keeps keys and values leads to the same draft tokens**, behind prompts,
/// behind a rejected draft token and behind one row, and the plan verifier takes its plans. Such a
/// pass gives no draft token, and beside each plan stands one of it alone.
#[test]
fn a_first_pass_that_only_keeps_leads_to_the_same_draft_tokens() {
    let m = network();
    let built = m
        .plans_that_keep_first(&m.proposer(), PASSES)
        .expect("plans");
    let p = ReadPlans::from(built);
    assert_eq!(refusal(&m, &p.deployment), None);
    let mut several = 0;
    for out in &p.plans {
        let PlanRole::Proposes { passes, .. } = &out.role else {
            continue;
        };
        several += usize::from(passes.len() as u64 == PASSES + 1);
        assert!(passes.len() == 1 || passes.len() as u64 == PASSES + 1);
        assert_eq!(passes[0].proposed_tokens, None);
        assert!(passes[1..]
            .iter()
            .all(|w| w.tokens == TokenRule::One && w.proposed_tokens.is_some()));
        assert_eq!(
            ahead(passes),
            [0, 0, 1, 2][..passes.len()],
            "the second computes the kept row again"
        );
    }
    assert_eq!((several, draft_plans(&p).len()), (3, 6));
    same_draft_tokens(&m, &p, (false, false));
}

/// **A pass that is said to compute a kept row again may store none**: it would write over the row
/// that the first pass made, and the rows behind it would count no more. The start refuses it.
#[test]
fn a_pass_that_stores_over_a_kept_row_is_refused() {
    let m = network();
    let mut p = m
        .plans(&m.proposer_in_two().expect("two parts"), [PASSES + 1; 3])
        .expect("plans");
    p.plans.iter_mut().for_each(|o| o.takes_prompts = false);
    assert_eq!(drafter(&p).err(), None);
    for out in &mut p.plans {
        if let PlanRole::Proposes { passes, .. } = &mut out.role {
            passes[1].ahead = 0;
        }
    }
    let Err(said) = drafter(&p) else {
        panic!("a pass that stores over a kept row was taken")
    };
    assert!(
        said.contains("pass 1 stores a row that an earlier one has stored"),
        "{said}"
    );
}

/// What the planner says of each pass: how far its row is ahead.
fn ahead(passes: &[PassLayout]) -> Vec<u64> {
    passes.iter().map(|w| w.ahead).collect()
}

/// The draft tokens of the plans `p` of `m`, by the server's writer. `two`: they are those of a
/// network in two parts. `by_hand`: also by the tables that this file writes, which know only a
/// first pass that gives a draft token.
fn same_draft_tokens(m: &Drafted, p: &ReadPlans, (two, by_hand): (bool, bool)) {
    let tensors = m.tensors().expect("tensors");
    let all: Vec<Row> = tensors
        .iter()
        .map(|t| t.values.iter().map(|x| f64::from(*x)).collect())
        .collect();
    // The model's twenty-two with the table of angles, then the network's twelve.
    let (w, own) = all.split_at(22);
    let mut e = Engine::with(p, &tensors, false, true);
    let of_drafter = draft_plans(p);
    let pages: [Vec<i32>; 2] = [vec![7, 3, 12, 9], vec![1, 20, 5, 2]];
    assert!(pages.iter().all(|p| p.len() <= ENTRIES));
    let mut told: Vec<Vec<u32>> = PROMPTS.iter().map(|x| x.prompt.to_vec()).collect();

    // The prompts, whole.
    let parts: Vec<Part<'_>> = told
        .iter()
        .zip(&pages)
        .map(|(t, pages)| Part {
            pages,
            start: 0,
            tokens: t,
        })
        .collect();
    let next = e.record(0, &parts);
    let lens: Vec<usize> = told.iter().map(Vec::len).collect();
    told.iter_mut().zip(&next).for_each(|(t, n)| t.push(*n));
    assert_eq!(next, PROMPTS.each_ref().map(|x| x.tokens[0]));
    let asked: Vec<Asked<'_>> = (0..2)
        .map(|s| Asked {
            pages: &pages[s],
            old: 0,
            tokens: told[s][1..].to_vec(),
            counts: lens[s],
        })
        .collect();
    let want: Vec<Vec<u32>> = told.iter().map(|t| draft_tokens(w, own, t, two)).collect();
    if by_hand {
        assert_eq!(
            drafts_of_plan(&mut e, p, of_drafter[0], &asked),
            want,
            "behind the prompts"
        );
    }
    assert_eq!(
        by_the_writer(&mut e, p, 0, &asked, |_| true),
        want,
        "behind the prompts, by the server's writer"
    );
    // One of them wants none: the other's are as before.
    let one = by_the_writer(&mut e, p, 0, &asked, |s| s == 1);
    assert_eq!(one, [vec![], want[1].clone()], "one of two");

    // Three rows a request: its last token, the right one after it, and a wrong one. Two rows
    // count.
    let right: Vec<[u32; 2]> = PROMPTS.iter().map(|x| [x.tokens[1], x.tokens[2]]).collect();
    let tokens: Vec<[u32; 3]> = (0..2)
        .map(|s| [next[s], right[s][0], (right[s][1] + 1) % 32])
        .collect();
    let parts: Vec<Part<'_>> = (0..2)
        .map(|s| Part {
            pages: &pages[s],
            start: lens[s],
            tokens: &tokens[s],
        })
        .collect();
    e.record(0, &parts);
    (0..2).for_each(|s| told[s].extend(right[s]));
    let asked: Vec<Asked<'_>> = (0..2)
        .map(|s| Asked {
            pages: &pages[s],
            old: lens[s],
            tokens: vec![right[s][0], right[s][1], 0],
            counts: 2,
        })
        .collect();
    let want: Vec<Vec<u32>> = told.iter().map(|t| draft_tokens(w, own, t, two)).collect();
    assert_eq!(
        by_the_writer(&mut e, p, 0, &asked, |_| true),
        want,
        "behind a rejected draft token, by the server's writer"
    );
    if by_hand {
        assert_eq!(
            drafts_of_plan(&mut e, p, of_drafter[0], &asked),
            want,
            "behind a rejected draft token"
        );
    }

    // One row a request, in the small class.
    let tokens: Vec<[u32; 1]> = told.iter().map(|t| [t[t.len() - 1]]).collect();
    let parts: Vec<Part<'_>> = (0..2)
        .map(|s| Part {
            pages: &pages[s],
            start: lens[s] + 2,
            tokens: &tokens[s],
        })
        .collect();
    let next = e.record(1, &parts);
    assert_eq!(next, PROMPTS.each_ref().map(|x| x.tokens[3]));
    told.iter_mut().zip(&next).for_each(|(t, n)| t.push(*n));
    let asked: Vec<Asked<'_>> = (0..2)
        .map(|s| Asked {
            pages: &pages[s],
            old: lens[s] + 2,
            tokens: vec![next[s]],
            counts: 1,
        })
        .collect();
    let want: Vec<Vec<u32>> = told.iter().map(|t| draft_tokens(w, own, t, two)).collect();
    if by_hand {
        assert_eq!(
            drafts_of_plan(&mut e, p, of_drafter[1], &asked),
            want,
            "behind one row"
        );
    }
    assert_eq!(
        by_the_writer(&mut e, p, 1, &asked, |_| true),
        want,
        "behind one row, by the server's writer"
    );
}

/// What the engine says of the block of `pass` before it sends one: every integer fact that the
/// plan's copies state of the words, and the rows of each pass by the engine's own block table. The
/// table is that after a step of one request, which has page 0.
pub(crate) fn judged(p: &ReadPlans, pass: &PassWire) -> Result<usize, PlainFault> {
    let (d, q) = (&p.deployment, pass.plan as usize);
    let places = open_places(d, q, &mut 0).expect("places");
    let uploads =
        open_uploads(d, q, &places, &mut CopyChains::of_plan(d, q), &mut 0).expect("uploads");
    let writer = open_plain_writer(
        d,
        q,
        &places,
        &uploads,
        token_links_exec(&d.policy.decode[0].attributes).input_node,
        false,
        &mut 0,
    )
    .expect("a plan that only proposes");
    let table =
        BlockTable::after_step(PAGES as u32, TABLE_ROWS as usize, ENTRIES, &[&[0]], vec![0])
            .expect("the table");
    let shape = TableShape {
        buffers: vec![buffer(p, q, &Home::Shared("table".into()))],
        rows: TABLE_ROWS as usize,
        width: ENTRIES,
    };
    check_facts_placed(&uploads, &shape).expect("the cache is found by the engine's table");
    let number = |w: &PassValue| match *w {
        PassValue::Number(n) => n,
        PassValue::Cell {
            batch_index: BatchIndex(0),
            at,
        } if u64::from(at) < PAGE_ROWS => i64::from(at),
        // A new chat: all that its pages hold of the network's is its own.
        PassValue::HeldLength { to, .. } => to.into(),
        PassValue::OwnFirst { .. } => 0,
        other => panic!("{other:?}"),
    };
    let words: Vec<Vec<i64>> = pass
        .runs
        .iter()
        .map(|r| r.words.iter().map(number).collect())
        .collect();
    let kind = |k: IntKind| match k {
        IntKind::I32 => WordKindData::I32,
        IntKind::U32 => WordKindData::U32,
        IntKind::I64 => WordKindData::I64,
        other => panic!("{other:?}"),
    };
    let runs: Vec<PlainRun<'_>> = pass
        .runs
        .iter()
        .zip(&words)
        .map(|(r, words)| PlainRun {
            buffer: BufferIx(r.buffer),
            kind: kind(r.kind),
            words,
        })
        .collect();
    let row = |r: &PassPositionsWire| PassPositions {
        old: r.old,
        count: r.count,
    };
    let stages: Vec<Vec<PassPositions>> = pass
        .stages
        .iter()
        .map(|s| s.requests.iter().map(row).collect())
        .collect();
    let passes: Vec<&[PassPositions]> = stages.iter().map(Vec::as_slice).collect();
    let first = vec![0; stages.first().map_or(0, Vec::len)];
    let rows = ProposingInvocation {
        writer: &writer,
        uploads: BlockUploads {
            contracts: &d.contracts,
            list: &uploads,
        },
        ranges: &d.plans[q].frame.params,
        params: &pass.params,
        runs: &runs,
        pass: Some(PassInputs {
            passes: &passes,
            table: &table,
            first: &first,
        }),
    };
    build_plain(
        &rows,
        Ghost::assume_new(),
        Vec::new(),
        &mut FactScratch::new(),
    )
    .map(|b| b.bytes().len())
    .map_err(|(e, _)| e)
}

/// **The engine takes the block that the server's writer makes, and refuses it with one number
/// changed**: the rows of any of its passes, as they are said beside the block, a slot, a length,
/// and the counts of the record. The three passes have other rows each, so a copy that stated their
/// facts in another order would be refused too.
#[test]
fn the_engine_takes_the_writers_block_and_no_changed_one() {
    let m = network();
    let p = plans(&m);
    let w = writer(&p);
    let pages = [0, 0, 0, 0];
    // Two rows, of which the first counts: the next pass writes over the other.
    let asked = [Asked {
        pages: &pages,
        old: 0,
        tokens: vec![5, 0],
        counts: 1,
    }];
    let right = w
        .prepare_draft_pass(0, &batch_of(&asked, |_| true))
        .expect("it fits")
        .expect("a pass");
    let said: Vec<Vec<(u32, u32)>> = right
        .stages
        .iter()
        .map(|s| s.requests.iter().map(|r| (r.old, r.count)).collect())
        .collect();
    assert_eq!(said, [[(0, 2)], [(1, 1)], [(2, 1)]]);
    assert!(judged(&p, &right).is_ok(), "{:?}", judged(&p, &right).err());
    for k in 0..PASSES as usize {
        for change in [
            |r: &mut PassPositionsWire| r.old += 1,
            |r: &mut PassPositionsWire| r.count += 1,
            |r: &mut PassPositionsWire| r.count = 0,
        ] {
            let mut wrong = right.clone();
            change(&mut wrong.stages[k].requests[0]);
            assert!(
                judged(&p, &wrong).is_err(),
                "pass {k}: {:?}",
                wrong.stages[k]
            );
        }
    }
    let mut cells = 0;
    for (r, run) in right.runs.iter().enumerate() {
        for i in (0..run.words.len()).filter(|i| matches!(run.words[*i], PassValue::Cell { .. })) {
            let mut wrong = right.clone();
            let PassValue::Cell { at, .. } = &mut wrong.runs[r].words[i] else {
                unreachable!()
            };
            *at += 1;
            assert!(judged(&p, &wrong).is_err(), "run {r}, slot {i}");
            cells += 1;
        }
    }
    assert_eq!(cells, 4, "a slot for each row of the three passes");
    // A request more than there is, a row less, and no request to draft for.
    for (at, more) in [(2, 1), (1, -1), (3, -1)] {
        let mut wrong = right.clone();
        wrong.params[at] += more;
        assert!(judged(&p, &wrong).is_err(), "parameter {at}");
    }
}

/// A deployment without a drafter has no writer. A round that is larger than its class, or of
/// nobody, has no pass; behind the class with one pass alone there is one also where nobody wants a
/// draft token, since it fills the cache.
#[test]
fn the_writer_says_where_there_is_no_pass() {
    let m = network();
    let alone = coral_test_plans::tiny::paged::build_paged().expect("plans");
    assert!(drafter(&alone.built).expect("no table").is_none());
    let mut plans = m.plans(&m.proposer(), [1, 0, PASSES]).expect("plans");
    let refused = drafter(&plans).expect_err("several passes behind a class that takes prompts");
    assert!(
        refused.contains("3 passes behind") && refused.ends_with("which takes prompts"),
        "{refused}"
    );
    plans.plans[2].takes_prompts = false;
    let refused =
        drafter(&plans).expect_err("no pass behind the middle class, which takes prompts");
    assert!(
        refused.contains("no plan of one pass drafts behind it"),
        "{refused}"
    );
    plans.plans[1].takes_prompts = false;
    let p: ReadPlans = plans.into();
    let w = writer(&p);
    let pages = [1, 2, 3, 4];
    let asked = |n: usize, tokens: usize| -> Vec<Asked<'_>> {
        (0..n)
            .map(|_| Asked {
                pages: &pages,
                old: 0,
                tokens: vec![1; tokens],
                counts: 1,
            })
            .collect()
    };
    let pass = |plan: u32, n: usize, tokens: usize, wants: bool| {
        w.prepare_draft_pass(plan, &batch_of(&asked(n, tokens), |_| wants))
            .expect("what there is fits")
            .map(drop)
    };
    assert!(pass(0, 1, 2, true).is_some() && pass(0, 1, 2, false).is_some());
    assert!(
        pass(1, 1, 1, true).is_none(),
        "no plan behind the middle class"
    );
    let last = 2;
    assert!(pass(last, 1, 1, true).is_some());
    for (class, plan) in [(CLASSES[0], 0), (CLASSES[2], last)] {
        assert!(
            pass(plan, class.requests as usize + 1, 1, true).is_none(),
            "too many requests"
        );
        assert!(
            pass(plan, 1, class.tokens as usize + 1, true).is_none(),
            "too many rows"
        );
        assert!(pass(plan, 0, 0, true).is_none(), "nobody");
    }
    // Without a pick table each row gives a draft token, so a request may have one row alone.
    assert!(pass(last, 2, 1, true).is_some() && pass(last, 1, 2, true).is_none());
    // What the pass left is short, or holds no token: no draft token.
    let batch = batch_of(&asked(1, 2), |_| true);
    let read = |left: &[u8]| {
        let mut said = None;
        w.read_draft_outputs(0, &batch, left, &mut |BatchIndex(i), g| {
            said = said.take().or((i == 0).then_some(g))
        });
        said.expect("the row's draft tokens")
    };
    assert_eq!(read(&[0; 7]), DraftOutput::default());
    assert_eq!(read(&(-1i64).to_le_bytes()), DraftOutput::default());
    assert_eq!(
        read(&9i64.to_le_bytes()),
        DraftOutput {
            token_ids: vec![9],
            has_invalid_output: false
        }
    );
    // What a sampler gives for a row with a number that is not finite.
    let broken = DraftOutput {
        token_ids: vec![],
        has_invalid_output: true,
    };
    assert_eq!(read(&(-2i64).to_le_bytes()), broken);
    // Without a pick table it says so of every row, also where nobody wants a draft token: with a
    // table no such row is picked, unless the class takes prompts.
    let mut said = Vec::new();
    let left = [9i64, -2, -2].map(i64::to_le_bytes).concat();
    w.read_draft_outputs(
        last,
        &batch_of(&asked(3, 1), |s| s < 2),
        &left,
        &mut |BatchIndex(i), g| said.push((i, g)),
    );
    assert_eq!(
        said,
        [
            (
                0,
                DraftOutput {
                    token_ids: vec![9],
                    has_invalid_output: false
                }
            ),
            (1, broken.clone()),
            (2, broken)
        ]
    );
}
