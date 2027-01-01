//! **The plans of DeepSeek-V2-Lite are written in place by the writer's theorem, and verified
//! startup takes them**: each application of `engines` that serves the model, on each number of
//! GPUs that it has an entry for, with the kernels, pages and states that a start gives it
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
use coral_cli::DEEPSEEK2_ON_TPU;
use coral_deepseek2_h100::{drafter::H100_DEEPSEEK_DRAFTER, H100_DEEPSEEK};
use coral_test_plans::deepseek::LITE_EAGLE;
use coral_test_plans::read::ReadPlans;

const DEEPSEEK_V2_LITE_CONFIG: &str =
    include_str!("../../../std/models/configs/deepseek_v2_lite.config.json");

/// The target that serves DeepSeek-V2-Lite, the one with its trained draft head, and the one on
/// eight TPU chips, which no command knows yet.
const TARGETS: &[asks::Asked] = &[
    asked_of!(
        LmLibrary,
        LmCodecs,
        LmRule,
        &H100_DEEPSEEK,
        DEEPSEEK_V2_LITE_CONFIG
    ),
    asked_of!(
        LmLibrary,
        LmCodecs,
        LmRule,
        &H100_DEEPSEEK_DRAFTER,
        LITE_EAGLE
    ),
    asked_of!(
        LmLibrary,
        LmCodecs,
        LmRule,
        &DEEPSEEK2_ON_TPU,
        DEEPSEEK_V2_LITE_CONFIG
    ),
];

asked! {
    TARGETS;
    h100_deepseek_v2_on_1: "h100-deepseek-v2", 1, asks::PAGES;
    h100_deepseek_v2_drafter_on_1: "h100-deepseek-v2-drafter", 1, asks::PAGES;
    tpu_deepseek2_on_1: "tpu-deepseek2", 1, asks::PAGES;
}

/// **The copies of DeepSeek-V2-Lite on one H100 have a queue of their own**, as those of FP8 have
/// (`written_qwen36_fp8.rs`).
#[test]
fn the_copies_of_deepseek_have_their_own_queue() -> Result<(), String> {
    assert_eq!(
        asks::stays::<LmLibrary>(&H100_DEEPSEEK, DEEPSEEK_V2_LITE_CONFIG)?,
        Vec::<String>::new()
    );
    Ok(())
}

/// **Verified startup's checks see a rule that the plans are not for**, planted: the step rule of a
/// text model names a kind of value of a row of the codec table, which no stage, leaf or plan is
/// for. It is refused by its format, by its leaf's length and by the stages of its plans. That they
/// refuse no plan of a target is asked of each ([`asks::ask`]).
#[test]
fn a_rule_with_a_strange_kind_of_value_does_not_open() -> Result<(), String> {
    let p = ReadPlans::from(asks::plans(&H100_DEEPSEEK, DEEPSEEK_V2_LITE_CONFIG)?);
    let mut d = p.deployment.clone();
    // Edge 9, stage 9, leaf 0; row 0 of the codec table; one dimension of 3; for the whole request.
    // It stands before the last word, the steps of a record.
    let words = &mut d.policy.decode[0].attributes;
    let steps = words.pop().ok_or("a rule without words")?;
    words.extend([9, 9, 0, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, steps]);
    let said = (TARGETS[0].startup)(&p, &d)?;
    assert_eq!(
        said.first().map(String::as_str),
        Some("the deployment, formats: 0"),
        "{said:?}"
    );
    assert!(
        said.iter()
            .any(|w| w.starts_with("the deployment, leaf lengths: LeafLength")),
        "{said:?}"
    );
    let stages = said
        .iter()
        .filter(|w| w.contains(", stages: ") && w.contains("NoStage"))
        .count();
    assert!(stages > 0, "{said:?}");
    Ok(())
}

/// **Verified startup sees a plan that reads the block table in another form than the engine writes
/// it**, planted in the first fact of a launch that loads the table by a row and a place: the place
/// a sum of two, the coordinate and one more. The words are the same kind, inside the table, and
/// the plan verifier takes such a fact.
#[test]
fn a_word_of_the_block_table_at_a_sum_does_not_open() -> Result<(), String> {
    use coral_plan_ir::data::{AssertData, WordData};
    let p = ReadPlans::from(asks::plans(&H100_DEEPSEEK, DEEPSEEK_V2_LITE_CONFIG)?);
    assert_eq!(
        (TARGETS[0].startup)(&p, &p.deployment)?,
        Vec::<String>::new()
    );
    let slots = (H100_DEEPSEEK.card.root.constants)().max_requests;
    let width =
        i64::try_from(p.built.stores[0].table_bytes / (4 * slots)).map_err(|e| e.to_string())?;
    let mut d = p.deployment.clone();
    let facts = d
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.int_pre);
    let loaded = facts.filter_map(|a| match a {
        AssertData::AllHold { conclusion, .. } => Some(&mut conclusion.words),
        _ => None,
    });
    let by_row =
        |w: &WordData| w.index.terms.len() == 2 && w.index.terms.iter().any(|(by, _)| *by == width);
    let word = loaded
        .flatten()
        .map(|(_, w)| w)
        .find(|w| by_row(w))
        .ok_or("no fact loads the table")?;
    word.index.constant += 1;
    let said = (TARGETS[0].startup)(&p, &d)?;
    assert!(
        said.iter()
            .any(|w| w.contains("block table") && w.contains("why: Width")),
        "{said:?}"
    );
    Ok(())
}
