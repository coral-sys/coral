//! Which names map a plan's records need (`coral_runtime_table_checks::frame_names::kind`), over
//! every plan there is: the serving plans of Llama 3.1 8B on one GPU and on two, the tiny paged
//! model's and the tiny block-diffusion model's.
use crate::plans;
use coral_runtime_table_checks::frame_names::kind::runs_last_step;
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_plan_ir::data::{AssertData, DeploymentData, LinearData, PlanData, TargetData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_test_plans::tiny::paged::build_paged;
use coral_test_plans::block;
use coral_spec::model::value::WordKindData;

pub(crate) fn llama_8b_deployment(two: bool) -> Result<DeploymentData, String> {
    Ok(plans(if two { 2 } else { 1 })?.deployment.clone())
}

pub(crate) fn blocks() -> Result<DeploymentData, String> {
    block::plans(block::config(6))
        .map(|b| b.data)
        .map_err(|e| format!("{e:?}"))
}

#[test]
fn the_token_models_plans_are_of_token_rows() {
    let paged = build_paged().expect("plans").deployment;
    let small = coral_test_plans::tiny::embed::deployment()
        .expect("plans")
        .data;
    let mut n = 0;
    for d in [
        llama_8b_deployment(false).expect("one GPU"),
        llama_8b_deployment(true).expect("two GPUs"),
        paged,
        small,
    ] {
        for (p, plan) in d.plans.iter().enumerate() {
            assert_eq!(runs_last_step(plan), Some(false), "plan {p}");
            n += 1;
        }
    }
    assert!(n > 41, "{n}");
}

#[test]
fn the_block_models_records_are_of_a_request() {
    let d = blocks().expect("plans");
    let kind = |p: usize| runs_last_step(&d.plans[p]);
    assert_eq!(
        [INPUT_PLAN, ROUND_PLAN, LOAD_PLAN].map(kind),
        [Some(true), Some(true), Some(false)]
    );
}

/// Leaves out the targets of `plan` that `out` names, in the ports, the facts at the start and
/// those at the end.
fn without(
    plan: usize,
    places: (bool, bool, bool),
    out: impl Fn(&TargetData) -> bool,
) -> Result<PlanData, String> {
    let mut p = blocks()?.plans.swap_remove(plan);
    if places.0 {
        for u in &mut p.units {
            u.binding.inputs.retain(|t| !out(t));
            u.binding.outputs.retain(|t| !out(t));
        }
    }
    let other = |a: &AssertData| !matches!(a, AssertData::Stores { target, .. } if out(target));
    if places.1 {
        p.entry.retain(other);
    }
    if places.2 {
        p.exit.retain(other);
    }
    Ok(p)
}

fn group(t: &TargetData, g: i64) -> bool {
    t.group.linear.terms.is_empty() && t.group.linear.constant == g
}

#[test]
fn the_step_before_decides_and_so_do_positions_where_nothing_is_computed() {
    // A round names the step before in a port and in a fact at its start: each alone is enough.
    for places in [(true, false, false), (false, true, false)] {
        assert_eq!(
            runs_last_step(&without(ROUND_PLAN, places, |t| group(t, -3)).expect("plans")),
            Some(true),
            "{places:?}"
        );
    }
    // Without it, the round names positions and computes, as a token model's plan for one request
    // does.
    assert_eq!(
        runs_last_step(&without(ROUND_PLAN, (true, true, true), |t| group(t, -3)).expect("plans")),
        Some(false)
    );
    // The input record names positions in its ports and at both ends: each alone is enough.
    for places in [
        (false, true, true),
        (true, false, true),
        (true, true, false),
    ] {
        assert_eq!(
            runs_last_step(&without(INPUT_PLAN, places, |t| group(t, 0)).expect("plans")),
            Some(true),
            "{places:?}"
        );
    }
}

/// A state in a slot is the step before of each batched request: a word of the record finds the
/// slot. It makes no plan one of one request.
#[test]
fn a_step_before_that_a_word_finds_is_a_token_rows() {
    let mut round = blocks().expect("plans").plans.swap_remove(ROUND_PLAN);
    let table = WordData {
        buffer: BufferIx(0),
        index: LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        kind: WordKindData::I32,
    };
    let mut slots = 0;
    for a in round.entry.iter_mut().chain(&mut round.exit) {
        if let AssertData::Stores { view, target } = a {
            if group(target, -3) {
                view.cells[0].offset.words.push((1, table.clone()));
                slots += 1;
            }
        }
    }
    assert_eq!((slots, runs_last_step(&round)), (1, Some(false)));
}

/// A plan with both, a state in a slot and a step before that no word finds, is one of a request's
/// single steps: the second decides.
#[test]
fn a_step_before_that_no_word_finds_decides_beside_a_slot() {
    let mut round = blocks().expect("plans").plans.swap_remove(ROUND_PLAN);
    let own = |a: &AssertData| matches!(a, AssertData::Stores { target, .. } if group(target, -3));
    let mut slot = round
        .entry
        .iter()
        .chain(&round.exit)
        .find(|a| own(a))
        .expect("the step before")
        .clone();
    let AssertData::Stores { view, .. } = &mut slot else {
        panic!("a stored fact")
    };
    let index = LinearData {
        constant: 0,
        terms: vec![],
        stride_terms: vec![],
    };
    view.cells[0].offset.words.push((
        1,
        WordData {
            buffer: BufferIx(0),
            index,
            kind: WordKindData::I32,
        },
    ));
    round.entry.push(slot);
    assert_eq!(runs_last_step(&round), Some(true));
    // Control: without the fact that no word finds, the slot's is a token row's.
    let last = round.entry.len() - 1;
    let mut at = 0;
    round.entry.retain(|a| {
        at += 1;
        at - 1 == last || !own(a)
    });
    round.exit.retain(|a| !own(a));
    assert_eq!(runs_last_step(&round), Some(false));
}

#[test]
fn a_plan_with_keys_of_both_kinds_is_refused() {
    let mut round = blocks().expect("plans").plans.swap_remove(ROUND_PLAN);
    let paged = build_paged().expect("plans").deployment;
    let varies = |a: &&AssertData| matches!(a, AssertData::Stores { target, .. } if !target.group.linear.terms.is_empty());
    let row = paged
        .plans
        .iter()
        .flat_map(|p| &p.entry)
        .find(varies)
        .expect("a kept value's fact");
    round.entry.push(row.clone());
    assert_eq!(runs_last_step(&round), None);
    // Nor has one with a second token row.
    let mut round = blocks().expect("plans").plans.swap_remove(ROUND_PLAN);
    let own =
        |a: &&mut AssertData| matches!(a, AssertData::Stores { target, .. } if group(target, -2));
    match round.exit.iter_mut().find(own) {
        Some(AssertData::Stores { target, .. }) => target.index.linear.constant = 1,
        _ => panic!("a round's own block"),
    }
    assert_eq!(runs_last_step(&round), None);
}
