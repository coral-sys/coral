//! **DeepSeek-V4's own target on eight chips, `tpu-deepseek4`**: the plans that it makes of its own
//! contracts, for both step sizes and with its three stores, as a start takes them. No program is
//! written for the contracts, so each merged unit has a made-up digest and nothing here is verified
//! of a program. One layer of each kind.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]

use coral_deepseek4_tpu::{catalog, plans, tpu_deepseek4, MODEL, PAGES, STEP_SIZES};
use coral_model_deepseek4::graph::own;
use coral_plan_schema::data::AssertWire;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::{CopyPages, Placement, PlanPurpose, PlannedDeployment};
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_server_startup::{check_uses, Application, Options};
use coral_test_plans::config;
use coral_test_plans::libraries::V4Library;
use coral_test_plans::read::checked;
use coral_test_plans::v4_slice::{cut, SliceForm};
use std::sync::LazyLock;

#[path = "support/v4_start.rs"]
mod v4_start;
use v4_start::{start, Program};
#[allow(
    dead_code,
    reason = "of the stand-ins only the merge and the library are asked for here"
)]
#[path = "support/v4_eight_stand_ins.rs"]
mod v4_eight_stand_ins;
use v4_eight_stand_ins::{whole_steps, V4MeshLibrary};

const TARGET: Application = tpu_deepseek4();
/// The published configuration, by which a start counts the pages.
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

fn model() -> TokenModel {
    let text = cut(SliceForm::AsStored).expect("the published file");
    MODEL
        .read(config(&text).expect("JSON"))
        .unwrap_or_else(|e| panic!("{e:?}"))
}

/// Where a start of the target puts its plans.
fn placed() -> Placement {
    let options = Options::default();
    let sizing = TARGET.sizing(FLASH.as_bytes(), &options, None);
    let sizing = sizing.unwrap_or_else(|e| panic!("no sizes: {e}"));
    let at = sizing.placement(PAGES[0], false);
    at.unwrap_or_else(|e| panic!("no place: {e}"))
}

/// The target's plans for `m` from its own catalog, each step merged as far as it goes, under a
/// digest of no program.
fn merged(m: &TokenModel, entries: &KernelCatalogWire, at: &Placement) -> Result<Plans, String> {
    let p = plans(m, entries, at)?;
    picks_told("unmerged", &p);
    let p = whole_steps(p).plans;
    picks_told("merged", &p);
    Ok(p)
}

/// Prints how many facts of each step speak of the picks: at its start, of those that the step
/// before left, and at its end, of its own.
fn picks_told(what: &str, p: &Plans) {
    for (plan, o) in p.deployment.plans.iter().zip(&p.plans) {
        let PlanRole::Serving(size) = o.role else {
            continue;
        };
        let of_picks = |a: &&AssertWire| matches!(a, AssertWire::Stores { target, .. } if target.group.linear.constant == -4);
        println!(
            "PICKS {what}, {} rows: {} facts at the start speak of the last step's, {} facts at the end in all",
            size.tokens,
            plan.entry.iter().filter(of_picks).count(),
            plan.exit.len()
        );
    }
}

/// They for both step sizes, where a start puts them.
static MERGED: LazyLock<Plans> = LazyLock::new(|| {
    let at = placed();
    let p = merged(&model(), &catalog(), &at).unwrap_or_else(|e| panic!("{e}"));
    for (plan, o) in p.deployment.plans.iter().zip(&p.plans) {
        if let PlanRole::Serving(size) = o.role {
            println!(
                "UNITS of a step of {} rows: {}",
                size.tokens,
                plan.units.len()
            );
        }
    }
    p
});

/// They as a start gets them.
static STARTED: LazyLock<PlannedDeployment> = LazyLock::new(|| {
    let at = placed();
    let p = merged(&model(), &catalog(), &at).unwrap_or_else(|e| panic!("{e}"));
    let told = p.planned(&CopyPages::default());
    told.unwrap_or_else(|e| panic!("{e}"))
});

/// **The plan verifier takes the target's own plans**, of both step sizes.
#[test]
fn the_plan_verifier_takes_both_step_sizes() {
    let of = model_of(model().reference.data);
    let said = verify_plan::<V4MeshLibrary>(&of, &checked(&MERGED.deployment)).err();
    println!("VERIFIER {said:?}");
    assert!(said.is_none(), "{said:?}");
}

/// Planted: **the H100's lists over the same plans**, which V4's root on the mesh had once. They
/// have no operator that gives a part's scores, so the plans are refused by its name, where the
/// mesh's lists know every operator.
#[test]
fn the_lists_of_the_h100_refuse_the_plans() {
    let of = model_of(model().reference.data);
    let said = verify_plan::<V4Library>(&of, &checked(&MERGED.deployment)).err();
    let why = format!("{said:?}");
    println!("H100'S LISTS {why}");
    assert!(
        why.contains("UnknownId(Op") && why.contains(own::BLOCK_SCORES),
        "{why}"
    );
}

/// **A start takes what the plans say of themselves**: two plans of steps; three
/// stores, of which two give their pages back; and no state.
#[test]
fn a_start_takes_what_the_plans_say() {
    let p = &*STARTED;
    let steps: Vec<_> = p
        .uses
        .plans
        .iter()
        .filter_map(|u| match u.purpose {
            PlanPurpose::Steps(l) => Some((l.requests, l.steps, l.takes_prompts)),
            _ => None,
        })
        .collect();
    println!("STEPS {steps:?}");
    let want: Vec<_> = STEP_SIZES.iter().map(|s| (s.requests, s.tokens)).collect();
    let is: Vec<_> = steps.iter().map(|s| (s.0, s.1)).collect();
    assert_eq!(is, want);
    assert!(steps.iter().any(|s| s.2), "a step that reads prompts");
    let stores: Vec<_> = p
        .uses
        .stores
        .iter()
        .map(|s| (s.units, s.cells, s.back))
        .collect();
    println!("STORES {stores:?}");
    assert_eq!(stores.len(), PAGES.len());
    let mut units: Vec<_> = stores.iter().map(|s| s.0).collect();
    units.sort_unstable_by_key(|n| std::cmp::Reverse(*n));
    assert_eq!(units, PAGES);
    assert_eq!(stores.iter().filter(|s| s.2.is_none()).count(), 1);
    check_uses(&p.deployment, &p.uses).unwrap_or_else(|e| panic!("{e}"));
}

/// **A start of the target goes through every check that is before the root**: the model, the
/// sizes, the plans, their uses, the memory of a chip and of the host. The root gets the three
/// stores and the steps in flight, and the start says first that nothing is verified.
#[test]
fn a_start_gets_to_the_root() -> Result<(), std::io::Error> {
    let config = cut(SliceForm::AsStored).expect("the published file");
    let small = Program { code: 1, inside: 1 };
    let said = start(&config, [small; 3])?;
    assert!(
        said.text
            .starts_with("UNVERIFIED TEST BUILD: nothing served is verified"),
        "{}",
        said.text
    );
    assert!(said.text.contains("stand-in: unverified: "));
    assert!(
        !said.text.contains("was not added up"),
        "a chip's memory: {}",
        said.text
    );
    assert!(
        said.given.iter().any(|g| g.starts_with("stores ")),
        "the root was not asked: {}",
        said.text
    );
    Ok(())
}
