//! **The engine's record writer writes the records of Llama 3.1 8B's plans, and verified startup
//! takes the plans**: each application of `engines` that serves the model, on each number of GPUs
//! that it has an entry for, with the kernels, pages and states that a start gives it
//! (`support/asks.rs`). No GPU runs. That every target is in one of these programs is asked by
//! `written_targets.rs`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
#[path = "support/asks.rs"]
#[macro_use]
mod asks;
#[path = "support/copy_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod copy_plans;
#[path = "support/opens.rs"]
mod opens;
#[path = "support/own_queue.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod own_queue;
#[path = "support/reserved_pages.rs"]
mod reserved_pages;
#[path = "support/verified_parts.rs"]
mod verified_parts;
#[path = "support/written.rs"]
mod written;

use coral_test_plans::libraries::{LmCodecs, LmLibrary, LmRule};
use coral_cli::{LLAMA_ON_TPU, LLAMA_ON_TPU_V6E};
use coral_llama31_h100::{H100, H100_TWO};
use coral_llama31_mi210::{drafter::MI210_DRAFTER, MI210, MI210_TWO};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, SrcData};
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::config;
use coral_test_plans::llama::{EIGHT_B, EIGHT_B_EAGLE3};
use coral_test_plans::read::checked;
use verified_parts::{verified_check_by_check, verified_in};

/// The targets that serve Llama 3.1 8B.
const TARGETS: &[asks::Asked] = &[
    asked_of!(LmLibrary, LmCodecs, LmRule, &MI210, EIGHT_B),
    asked_of!(LmLibrary, LmCodecs, LmRule, &MI210_TWO, EIGHT_B),
    asked_of!(LmLibrary, LmCodecs, LmRule, &H100, EIGHT_B),
    asked_of!(LmLibrary, LmCodecs, LmRule, &LLAMA_ON_TPU, EIGHT_B),
    asked_of!(LmLibrary, LmCodecs, LmRule, &LLAMA_ON_TPU_V6E, EIGHT_B),
    asked_of!(LmLibrary, LmCodecs, LmRule, &H100_TWO, EIGHT_B),
    asked_of!(LmLibrary, LmCodecs, LmRule, &MI210_DRAFTER, EIGHT_B_EAGLE3),
];

asked! {
    TARGETS;
    mi210_on_1: "mi210", 1, asks::PAGES;
    mi210_on_2: "mi210", 2, asks::PAGES;
    h100_on_1: "h100", 1, asks::PAGES;
    tpu_on_1: "tpu", 1, asks::PAGES;
    tpu_v6e_on_1: "tpu-v6e", 1, asks::PAGES;
    h100_two_on_2: "h100-two", 2, asks::PAGES;
    mi210_drafter_on_2: "mi210-drafter", 2, asks::PAGES;
}

/// **The copies of Llama on one H100 have a queue of their own**, as those of FP8 have
/// (`written_qwen36_fp8.rs`).
#[test]
fn the_copies_of_llama_have_their_own_queue() -> Result<(), String> {
    assert_eq!(
        asks::stays::<LmLibrary>(&H100, EIGHT_B)?,
        Vec::<String>::new()
    );
    Ok(())
}

/// **Those of Llama on one MI210 too, though its steps take draft tokens**: these come from the
/// text, and no plan of it only proposes.
#[test]
fn draft_tokens_from_the_text_leave_the_copies_their_own_queue() -> Result<(), String> {
    assert_eq!(
        asks::stays::<LmLibrary>(&MI210, EIGHT_B)?,
        Vec::<String>::new()
    );
    Ok(())
}

/// **On two GPUs the copies stay on the steps' queue.**
#[test]
fn on_two_gpus_the_copies_stay_with_the_steps() -> Result<(), String> {
    let why = asks::stays::<LmLibrary>(&H100_TWO, EIGHT_B)?;
    assert!(
        why.iter().any(|w| w == "there is more than one GPU"),
        "{why:?}"
    );
    Ok(())
}

/// **Two of the questions see a plan that copies**: it is counted, and it names rows of a chat,
/// unlike the load.
#[test]
fn a_plan_that_copies_is_seen() -> Result<(), String> {
    let (target, text) = (TARGETS[0].target, (TARGETS[0].text)()?);
    let p = asks::plans(target, &text)?;
    assert!(asks::copies(&p) >= 2);
    let said = asks::named(&p, &checked(&p.deployment), |r| {
        matches!(r, PlanRole::MovesPages { .. })
    });
    assert!(!said.is_empty() && said.iter().all(|n| *n), "{said:?}");
    Ok(())
}

/// **What holds across plans is asked across them**, planted: of the plans that run steps the first
/// says one fact more at its start and carries it to its end: one that it carries already, in other
/// words. By itself each of the plans is right, so the verifier takes each. All at once the other
/// plans do not carry the fact, and that is refused, by the check whose rule it is.
#[test]
fn a_fault_between_two_plans_is_seen() -> Result<(), String> {
    let target = &MI210;
    let p = asks::plans(target, EIGHT_B)?;
    let model = target
        .model
        .read(config(EIGHT_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let model = model_of(model.reference.data);
    let mut d = checked(&p.deployment);
    let serves = |q: &usize| matches!(p.plans[*q].role, PlanRole::Serving(_));
    d.plans = (0..d.plans.len())
        .filter(serves)
        .map(|q| d.plans[q].clone())
        .collect();
    assert!(d.plans.len() > 2, "{} plans", d.plans.len());
    verified_check_by_check::<LmLibrary>(&model, &d)?;

    let plan = &mut d.plans[0];
    // The same fact with one condition more, that always holds: true wherever the first is, and no
    // plan's own words for it.
    let holds = || AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let otherwise = |a: &AssertData| {
        let mut a = a.clone();
        match &mut a {
            AssertData::AllHold { guards, .. } | AssertData::Distinct { guards, .. } => {
                guards.push(holds())
            }
            AssertData::Apart { left, .. } => left.guards.push(holds()),
            AssertData::Stores { .. } => return None,
        }
        Some(a)
    };
    let carried = plan.exit_srcs.iter().filter_map(|s| match s {
        SrcData::Entry(x) => plan.entry.get(*x as usize),
        _ => None,
    });
    let (many, fact) = (carried.clone().count(), carried.clone().find_map(otherwise));
    let fact = fact.ok_or_else(|| {
        format!("none of the {many} facts that the plan carries is one of numbers")
    })?;
    plan.exit.push(fact.clone());
    plan.exit_srcs.push(SrcData::Entry(plan.entry.len() as u64));
    plan.entry.push(fact);
    let each: Vec<Vec<usize>> = (0..d.plans.len()).map(|q| vec![q]).collect();
    verified_in::<LmLibrary>(&model, &d, &each)?;
    let why = verified_check_by_check::<LmLibrary>(&model, &d)
        .err()
        .ok_or("nobody sees it")?;
    assert!(
        why.starts_with("all plans at once: ") && why.contains("check_entries_carried"),
        "{why}"
    );
    Ok(())
}
