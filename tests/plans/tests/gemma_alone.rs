//! **A merged step without a picture in a model that has them.** The graph of
//! such a model reads whole groups at each attention, so that the places of a picture see one
//! another. A plan for steps without a picture has the text's own ports, which are right for rows
//! that are each alone in their group, and says so by naming no row by its place. Asked is that a
//! start's check takes these plans merged to a program a step, all 62 layers of Gemma 3 27B over
//! eight ranks, each step size, and that it takes nothing else.
//!
//! The plans are the text's, whose attention is turned to groups here as the model with pictures
//! turns it. **Not asked**: the first operator of that model, and that its layers with a window
//! have other words for their operator.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "merged/cpu_open.rs"]
#[allow(dead_code, unused_imports, reason = "nothing runs here")]
mod cpu_open;
#[path = "mesh/gemma_on_mesh.rs"]
mod gemma_on_mesh;
#[path = "merged/stand_in.rs"]
#[allow(dead_code, reason = "nothing runs here")]
mod stand_in;

use coral_gemma3_tpu::STEP_SIZES;
use coral_graph_rewrites::derived::derive_expansions;
use coral_model_gemma3::graph::gemma_ops::ATTENTION_SCALED;
use coral_plan_ir::ids::UnitIx;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_schema::data::*;
use coral_plan_schema::graph::Reach;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::TokenModel;
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_verifier::model_wire::model_of;
use coral_planner_lm::merge::{Merged, Merging};
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::made_up::{refusal, Kernels};
use coral_test_plans::read::checked;
use stand_in::{is_join, joins, merged_as, Join};
use std::time::Instant;

/// The model whose attention reads whole groups, as `coral_model_gemma3::pictures` makes it.
fn by_groups() -> TokenModel {
    let mut m = gemma_on_mesh::model();
    let mut turned = 0;
    for n in 0..m.graph.nodes.len() {
        if m.graph.ops[m.graph.nodes[n].op].id != ATTENTION_SCALED {
            continue;
        }
        for (a, (_, reach)) in m.graph.nodes[n].inputs.iter_mut().enumerate() {
            let back = match *reach {
                Reach::Prefix => None,
                Reach::Last(back) => Some(back),
                _ => continue,
            };
            *reach = Reach::Grouped(back);
            let said = &mut m.reference.data.graph.nodes[n].inputs[a];
            assert_eq!((said.edge, said.lo, said.hi), (0, 0, back));
            said.pick = PickWire::Group;
            turned += 1;
        }
    }
    assert_eq!(turned, 2 * 62, "the keys and the values of each layer");
    m
}

fn whole(model: &TokenModel, sizes: &[BatchBucketWire]) -> (DeploymentWire, Merged) {
    let plans = gemma_on_mesh::plans_of(model, sizes);
    let old = plans.deployment.clone();
    (old, merged_as(plans, Merging::WholeStep))
}

/// What the plan verifier refuses of `d`, its kernels taken as declared.
fn refused(model: &ReferenceModelWire, d: &DeploymentWire) -> Option<Refusal> {
    let began = Instant::now();
    let model = model_of(model.data.clone());
    let said = refusal::<LmLibrary<Kernels>>(&model, &checked(d)).expect("origins");
    println!("ALONE asked in {:?}: {said:?}", began.elapsed());
    said
}

/// How many operands of `k` go on with the unit's own rows.
fn go_on(k: &ContractWire) -> usize {
    let args = k.body.iter().flat_map(|n| &n.args);
    args.filter(|a| matches!(a, OperandWire::Extended { .. }))
        .count()
}

/// The plan and the unit that has all layers of a step.
fn unit_of_all_layers(d: &DeploymentWire) -> (usize, usize) {
    let mut all = (0..d.plans.len()).flat_map(|p| (0..d.plans[p].units.len()).map(move |u| (p, u)));
    let has = |(p, u): &(usize, usize)| {
        go_on(&d.contracts[d.plans[*p].units[*u].contract.0 as usize]) == 992
    };
    all.find(has).expect("a unit of all layers")
}

#[test]
fn whole_steps_without_a_picture_are_taken_at_each_size() {
    let model = by_groups();
    let (old, m) = whole(&model, STEP_SIZES);
    let all = joins(&old, &m);
    let layers: Vec<&Join> = all.iter().filter(|j| go_on(&j.contract) == 992).collect();
    let right = std::thread::scope(|s| {
        let asked: Vec<_> = layers
            .iter()
            .map(|j| s.spawn(|| is_join(j, &j.contract)))
            .collect();
        let each = asked.into_iter().map(|a| a.join().expect("an answer"));
        each.filter(Result::is_ok).count()
    });
    println!(
        "ALONE {right} of {} units of all layers are the join of their parts, {} step sizes",
        layers.len(),
        STEP_SIZES.len()
    );
    let apart = refused(&model.reference, &old);
    let merged = refused(&model.reference, &m.plans.deployment);
    assert_eq!((right, layers.len()), (STEP_SIZES.len(), STEP_SIZES.len()));
    assert!(apart.is_none(), "a unit an operator: {apart:?}");
    assert!(merged.is_none(), "merged: {merged:?}");
}

/// The rule of a refusal that names the unit `at`, and its words.
fn why(said: Option<Refusal>, at: (usize, usize)) -> (Rule, &'static str) {
    match said {
        Some(Refusal::Failed {
            rule, cause, site, ..
        }) if (site.plan, site.unit) == (Some(at.0 as u64), Some(UnitIx(at.1 as u64))) => {
            (rule, cause)
        }
        other => panic!("{at:?}: {other:?}"),
    }
}

/// **What no yes may take**, each one change in a deployment that is taken: a unit that
/// names a row by its place, as one with a picture does; a graph that reads its groups over another
/// window than the ports; and a group of more rows than one passed off as single rows.
#[test]
fn what_is_no_step_of_single_rows_is_refused() {
    let model = by_groups();
    let (old, m) = whole(&model, &STEP_SIZES[..1]);
    let d = &m.plans.deployment;
    assert!(refused(&model.reference, d).is_none(), "nothing planted");
    let at = unit_of_all_layers(d);

    // The row's own step, named by two words of the row: its request and its position.
    let mut by_place = d.clone();
    let k = d.plans[at.0].units[at.1].contract.0 as usize;
    let slid = d.contracts[k].inputs.iter().map(|p| &p.members);
    let low = slid
        .filter_map(|m| m.words.get(3))
        .next()
        .expect("low")
        .1
        .clone();
    let word = AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![(1, low)],
    };
    let b = &mut by_place.plans[at.0].units[at.1].binding;
    let own = |t: &&mut TargetWire| t.group == b.item_group && t.index == b.item_index;
    let t = b
        .inputs
        .iter_mut()
        .find(own)
        .expect("a port of the row's own step");
    (t.group, t.index) = (word.clone(), word);
    // The start asks the values first, and nothing has stored what this port reads. That the unit
    // is none for single rows any more is the key rule's to say, asked by itself.
    let said = why(refused(&model.reference, &by_place), at);
    println!("ALONE PLANT a row named by its place, the start: {said:?}");
    let keys = |d: &DeploymentWire| {
        let d = checked(d);
        let (ns, t) = derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("a graph");
        check_key_forms(&d, &ns, &t, &mut 0).err()
    };
    assert!(keys(d).is_none(), "the key rule takes what is right");
    let said = why(keys(&by_place), at);
    println!("ALONE PLANT a row named by its place, the key rule: {said:?}");
    assert_eq!(said.0, Rule::KeyForms, "{said:?}");

    // The graph's window is a step shorter than what the ports have.
    let shorter = |nodes: &mut [NodeWire]| {
        let mut n = 0;
        for i in nodes.iter_mut().flat_map(|n| &mut n.inputs) {
            if i.pick == PickWire::Group && i.hi == Some(1_024) {
                i.hi = Some(1_023);
                n += 1;
            }
        }
        n
    };
    let (mut other, mut reference) = (d.clone(), model.reference.clone());
    let changed = (
        shorter(&mut reference.data.graph.nodes),
        shorter(&mut other.reference_graph.nodes),
    );
    assert_eq!(changed, (2 * 52, 2 * 52), "each layer with a window");
    let said = why(refused(&reference, &other), at);
    println!("ALONE PLANT a group over another window: {said:?}");
    assert_eq!(said.0, Rule::KeyForms);

    // A part reads up to the end of a group: its count is a word of the row less `low`.
    let mut all = joins(&old, &m);
    let j = all
        .iter_mut()
        .find(|j| go_on(&j.contract) == 992)
        .expect("a unit of all layers");
    assert_eq!(is_join(j, &j.contract), Ok(()));
    let mut ports = j.parts.iter_mut().flat_map(|k| &mut k.inputs);
    let port = ports
        .find(|p| p.pin.is_some() && p.members.words.len() == 3)
        .expect("a port through a window");
    let low = port.members.words[2].clone();
    let mut high = low.1.clone();
    high.index.constant += 4_096;
    let to_the_end = |constant, terms| AffineWire {
        linear: LinearWire {
            constant,
            terms,
            stride_terms: vec![],
        },
        words: vec![(1, high.clone()), low.clone()],
    };
    port.members = to_the_end(0, vec![]);
    port.view.guards[2] = to_the_end(-1, vec![(-1, VarWire::Dim(1))]);
    let said = is_join(j, &j.contract);
    println!("ALONE PLANT a read up to the end of a group: {said:?}");
    assert!(said.is_err());
}

/// **How long a start's check takes over the merged plans**, of the text's graph and of the one
/// that reads groups, by turns in one process: a step size alone, then all.
#[test]
#[ignore = "it measures and holds nothing"]
fn how_long_the_check_of_each_takes() {
    let models = [gemma_on_mesh::model(), by_groups()];
    let asked = |sizes: &[BatchBucketWire], turns: &[usize]| {
        let made = models.each_ref().map(|m| {
            let (_, merged) = whole(m, sizes);
            (
                model_of(m.reference.data.clone()),
                checked(&merged.plans.deployment),
            )
        });
        for t in turns {
            let (model, d) = &made[*t];
            let began = Instant::now();
            let said = refusal::<LmLibrary<Kernels>>(model, d).expect("origins");
            let what = ["the text", "by groups"][*t];
            println!("TIME {} sizes, {what}: {:?}", sizes.len(), began.elapsed());
            assert!(said.is_none(), "{what}: {said:?}");
        }
    };
    asked(&STEP_SIZES[..1], &[0, 1, 1, 0]);
    asked(STEP_SIZES, &[0, 1, 1, 0]);
}
