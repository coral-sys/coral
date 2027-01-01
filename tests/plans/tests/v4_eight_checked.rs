//! **DeepSeek-V4's step of 32 rows over eight chips that are one device, before the plan
//! verifier**, with stand-ins for its contracts: those of the CPU's kernels in the number formats
//! of the model (`coral_test_plans::v4_slice`). So this asks the form of the plan and nothing of a
//! kernel: that every value which a chip computes for itself is a node of that chip, that each chip
//! searches its part of a text in its own copy of the index, and that one unit can do all of it.
//! One layer of each kind.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_model_deepseek4::graph::own;
use coral_plan_schema::data::OperandWire;
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::{PlanRole, Plans};
use std::collections::BTreeMap;

#[path = "support/v4_eight_plan.rs"]
mod v4_eight_plan;
use v4_eight_plan::{model, placement, plans_of, refused, told, CHIPS, LONG, STEP};
#[path = "support/v4_eight_stand_ins.rs"]
mod v4_eight_stand_ins;
use v4_eight_stand_ins::{catalog, whole_steps};

/// The plans with a stand-in for every need, a unit an operator.
fn plans(m: &TokenModel) -> Plans {
    let at = placement();
    plans_of(m, &at, &catalog(&at, &[STEP]))
}

/// How many units make each node of the graph `g` in the first serving plan, by operator.
fn makers(g: &ModelGraph, p: &Plans) -> BTreeMap<String, Vec<usize>> {
    let at = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)))
        .expect("a serving plan");
    let mut of: BTreeMap<u64, usize> = BTreeMap::new();
    for u in &p.deployment.plans[at].units {
        let k = &p.deployment.contracts[u.contract.0 as usize];
        // A unit that only stores a value computes it once more: a store is no second maker.
        let stores = k
            .outputs
            .iter()
            .any(|o| o.view.cells.iter().any(|c| !c.offset.words.is_empty()));
        for (n, _) in u.binding.body_nodes.iter().zip(&k.body).filter(|_| !stores) {
            *of.entry(n.base.0).or_default() += 1;
        }
    }
    let mut by: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (n, count) in of {
        let id = g.ops[g.nodes[NodeIxWire(n).0 as usize].op].id.clone();
        by.entry(id).or_default().push(count);
    }
    by
}

/// **The plan verifier takes the form**: eight copies or parts of what the chips compute for
/// themselves; one sum, one choice of experts, one choice of the parts' best.
#[test]
fn the_plan_verifier_takes_a_node_a_chip() {
    let m = model();
    let p = plans(&m);
    told("a unit an operator", &p);
    let by = makers(&m.graph, &p);
    for (id, counts) in &by {
        println!("MADE {id}: {counts:?}");
    }
    let once = [
        own::ROUTED_CHOICE,
        own::CHOICE_BY_SCORES,
        own::BLOCK_SCORES,
        own::ENTRIES_OF_PART,
    ];
    for id in once {
        assert!(by[id].iter().all(|n| *n == 1), "{id}: {:?}", by[id]);
    }
    assert_eq!(by[own::BLOCK_SCORES].len() as u64, CHIPS);
    assert_eq!(by[own::ENTRIES_OF_PART].len() as u64, CHIPS);
    // No unit reads a copy of a port: each chip's node names that chip's own value.
    let contracts = &p.deployment.contracts;
    let copies = contracts
        .iter()
        .flat_map(|k| &k.inputs)
        .filter(|i| i.mirror.is_some());
    assert_eq!(copies.count(), 0);
    let said = refused(&m, &p);
    println!("VERIFIER {said:?}");
    assert_eq!(said.map(|e| format!("{e:?}")), None);
}

/// **A chip's part of the search that reads another chip's index is a true contract too, but one
/// chip's list left out of the choice is refused.**
#[test]
fn a_choice_without_one_chips_list_is_refused() {
    let m = model();
    let mut p = plans(&m);
    let of = |id: &str| {
        let ops = &m.graph.ops;
        ops.iter().position(|o| o.id == id).expect("an operator") as u64
    };
    let choice = of(own::CHOICE_BY_SCORES);
    let mut changed = 0;
    for k in &mut p.deployment.contracts {
        for b in k.body.iter_mut().filter(|b| b.op == choice) {
            assert_eq!(b.args.len() as u64, CHIPS);
            b.args[3] = OperandWire::Input(2);
            changed += 1;
        }
    }
    assert!(changed > 0);
    let said = refused(&m, &p);
    println!("PLANTED {said:?}");
    assert!(said.is_some());
}

/// **As one unit, as far as the merge goes with the stand-ins**: what it leaves apart is printed,
/// and the verifier takes the merged plan.
#[test]
fn the_plan_verifier_takes_the_merged_plan() {
    let m = model();
    let one = plans(&m);
    let single = told("a unit an operator", &one);
    let p = whole_steps(one).plans;
    let merged = told("merged", &p);
    for (plan, o) in p.deployment.plans.iter().zip(&p.plans) {
        if !matches!(o.role, PlanRole::Serving(_)) {
            continue;
        }
        for u in &plan.units {
            let k = &p.deployment.contracts[u.contract.0 as usize];
            let ends = |b: Option<&coral_plan_schema::data::BodyNodeWire>| {
                b.map(|b| m.graph.ops.get(b.op as usize).map(|o| o.id.clone()))
            };
            println!(
                "UNIT {} operators, from {:?} to {:?}",
                k.body.len(),
                ends(k.body.first()),
                ends(k.body.last())
            );
        }
    }
    assert!(merged < single);
    let said = refused(&m, &p);
    println!("VERIFIER {said:?}");
    assert_eq!(said.map(|e| format!("{e:?}")), None);
}

/// **A step with prompts, of 1,024 rows, is taken too**, a unit an operator and merged. The rows
/// that give a token are picked by a table, behind the last layer.
#[test]
fn the_plan_verifier_takes_a_step_with_prompts() {
    let m = model();
    let at = placement();
    let one = plans_of(&m, &at, &catalog(&at, &[LONG]));
    let alone = refused(&m, &one);
    println!("VERIFIER of 1,024 rows {alone:?}");
    let merged = whole_steps(one).plans;
    told("of 1,024 rows, merged", &merged);
    let together = refused(&m, &merged);
    println!("VERIFIER of 1,024 rows, merged {together:?}");
    let said = [alone, together].map(|r| r.map(|e| format!("{e:?}")));
    assert_eq!(said, [None, None]);
}
