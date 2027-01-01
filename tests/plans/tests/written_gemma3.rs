//! **The engine's record writer writes the records of Gemma 3 27B's plans, text alone and with
//! pictures, and verified startup takes the plans**: each application of `engines` that serves the
//! model, on each number of GPUs that it has an entry for, with the kernels, pages and states that
//! a start gives it (`support/asks.rs`), over two layers of the published width, one behind a
//! window and one without: more layers repeat these two, and cost minutes of a processor each time.
//! All 62 are asked once a day ([`WHOLE`]). No GPU runs. That every target is in one of these
//! programs is asked by `written_targets.rs`.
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
use coral_cli::{GEMMA_ON_TPU, GEMMA_PICTURES_ON_TPU};
use coral_gemma3_mi210::{MI210_GEMMA3, MI210_GEMMA3_PICTURES};
use coral_planner_lm::plan::{PlanOut, PlanRole};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_server_startup::{Application, BootConfig, WorldConfig};
use coral_test_plans::start::check_points;
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::two_layers;
use coral_test_plans::read::checked;

const GEMMA3_27B_CONFIG: &str = include_str!("../../../std/models/configs/gemma3_27b.config.json");

/// The target of text alone with the pages that its start counts for the whole model
/// (`engines/gemma3/mi210/src/gemma3.rs`): 41,646 over both GPUs. With two layers a page is small,
/// and the start would count 964,122 of them. The kernel of the attention over all tokens takes up
/// to 65,535 (`coral_kernel_mi210::pools`), and the plan verifier refuses the plans of a pool with
/// more.
const TEXT: Application = Application {
    config: BootConfig {
        world: WorldConfig {
            max_pages: Some(41_646 / 2),
            ..MI210_GEMMA3.config.world
        },
        ..MI210_GEMMA3.config
    },
    ..MI210_GEMMA3
};

/// The targets that serve Gemma 3 27B on GPUs, over two of its layers.
const TARGETS: &[asks::Asked] = &[
    asked_of!(LmLibrary, LmCodecs, LmRule, &TEXT, two_layers()?),
    asked_of!(
        LmLibrary,
        LmCodecs,
        LmRule,
        &MI210_GEMMA3_PICTURES,
        two_layers()?
    ),
];

/// The same over the whole model, and the targets on the TPU, whose programs are of whole steps:
/// there are none for two layers.
const WHOLE: &[asks::Asked] = &[
    asked_of!(
        LmLibrary,
        LmCodecs,
        LmRule,
        &MI210_GEMMA3,
        GEMMA3_27B_CONFIG
    ),
    asked_of!(
        LmLibrary,
        LmCodecs,
        LmRule,
        &MI210_GEMMA3_PICTURES,
        GEMMA3_27B_CONFIG
    ),
    asked_of!(
        LmLibrary,
        LmCodecs,
        LmRule,
        &GEMMA_ON_TPU,
        GEMMA3_27B_CONFIG
    ),
    asked_of!(
        LmLibrary,
        LmCodecs,
        LmRule,
        &GEMMA_PICTURES_ON_TPU,
        GEMMA3_27B_CONFIG
    ),
];

asked! {
    TARGETS;
    mi210_gemma3_on_2: "mi210-gemma3", 2, asks::TWO_STORES;
    mi210_gemma3_pictures_on_2: "mi210-gemma3-pictures", 2, asks::TWO_STORES;
}

/// The first target's plans over all 62 layers.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn mi210_gemma3_whole_on_2() -> Result<(), String> {
    asks::ask(WHOLE, "mi210-gemma3", 2, asks::TWO_STORES)
}

/// The same with pictures.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn mi210_gemma3_pictures_whole_on_2() -> Result<(), String> {
    asks::ask(WHOLE, "mi210-gemma3-pictures", 2, asks::TWO_STORES)
}

/// The target on the TPU, text alone. Its programs are of whole steps, so there is no quick form of
/// two layers, and the bar has half a minute for a file: these two are asked once a day.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn tpu_gemma3_whole_on_1() -> Result<(), String> {
    asks::ask(WHOLE, "tpu-gemma3", 1, asks::TWO_STORES)
}

/// The same with pictures.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn tpu_gemma3_pictures_whole_on_1() -> Result<(), String> {
    asks::ask(WHOLE, "tpu-gemma3-pictures", 1, asks::TWO_STORES)
}

/// **The plans of the target with pictures all at once**, with those that copy: its tests above ask
/// them check by check ([`verified_parts::verified_check_by_check`]), which is the shorter way
/// round to the same answer. Here nothing is left to that argument.
#[test]
#[ignore = "over a minute: coral-main-daily runs it"]
fn the_plans_with_pictures_are_verified_all_at_once() -> Result<(), String> {
    let target = &MI210_GEMMA3_PICTURES;
    let mut p = asks::plans(target, GEMMA3_27B_CONFIG)?;
    asks::copied(&mut p).map_err(|why| format!("{why:?}"))?;
    let model = target
        .model
        .read(config(GEMMA3_27B_CONFIG)?)
        .map_err(|e| format!("{e:?}"))?;
    let d = checked(&p.deployment);
    verify_plan::<LmLibrary>(&model_of(model.reference.data), &d)
        .map_err(|why| format!("{why:?}"))?;
    println!("all at once: {} plans", d.plans.len());
    Ok(())
}

/// **With pages in two stores, a window beside the whole texts, the copies stay on the steps'
/// queue**: each plan that runs steps has both.
#[test]
fn with_pages_in_two_stores_the_copies_stay_with_the_steps() -> Result<(), String> {
    let why = asks::stays::<LmLibrary>(&TEXT, &two_layers()?)?;
    assert!(
        why.iter()
            .any(|w| w.ends_with("the pages lie in more than one store")),
        "{why:?}"
    );
    Ok(())
}

/// **The points of a plan that proposes are counted**: how many times its dearest fact is
/// evaluated. Planted: a served plan of Gemma 3 27B is taken as one that proposes. It is refused
/// where a point less is allowed; as it stands it has none.
#[test]
fn a_plan_that_proposes_evaluates_facts() -> Result<(), String> {
    let mut p = asks::plans(&TEXT, &two_layers()?)?;
    assert_eq!(check_points(&p, 0)?, None);
    assert_eq!(
        coral_test_plans::start::points_allowed(&p),
        8_192,
        "its longest step has 2,048 rows"
    );
    // The plan of the widest class is planted as one that proposes behind another class, by no
    // pass: what it says of tokens and tables goes.
    let class = |o: &PlanOut| match &o.role {
        PlanRole::Serving(c) => Some(*c),
        _ => None,
    };
    let after_class = p
        .plans
        .iter()
        .filter_map(class)
        .rfind(|c| c.tokens < 2_048)
        .ok_or("no plan for fewer rows")?;
    let out = p
        .plans
        .iter_mut()
        .find(|o| class(o).is_some_and(|c| c.tokens == 2_048))
        .ok_or("no plan for 2,048 rows")?;
    (out.draft_tokens, out.staged) = (0, vec![]);
    out.role = PlanRole::Proposes {
        after_class,
        passes: vec![],
    };
    let dearest = check_points(&p, u64::MAX)?.ok_or("a plan that proposes evaluates some fact")?;
    println!("planted: {dearest:?}");
    let why = check_points(&p, dearest.points - 1)
        .err()
        .ok_or("a point less is taken too")?;
    assert!(
        why.contains(&format!(
            "fact {} at {} points each time",
            dearest.fact, dearest.points
        )),
        "{why}"
    );
    Ok(())
}
