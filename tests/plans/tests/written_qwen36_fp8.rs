//! **The plans of Qwen3.6 35B FP8 are written in place by the writer's theorem, and verified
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

use coral_runtime_execution::session::opened_plans::states_named_by_record::state_buffers;
use coral_runtime_execution::session::opened_plans::stays::CopyStreamRefusal;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_test_plans::libraries::{Fp8Codecs, Fp8Library, Fp8Rule};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_qwen36_h100_fp8::{H100_QWEN36_FP8, H100_QWEN36_FP8_SPECULATIVE};
use coral_test_plans::qwen36_h100::PUBLISHED_FP8;
use coral_test_plans::read::checked;
use std::sync::OnceLock;
use verified_parts::by_class;

/// The targets that serve Qwen3.6 35B FP8: one word a step, and the one with draft tokens.
const TARGETS: &[asks::Asked] = &[
    asked_of!(
        Fp8Library,
        Fp8Codecs,
        Fp8Rule,
        &H100_QWEN36_FP8,
        PUBLISHED_FP8
    ),
    asked_of!(
        Fp8Library,
        Fp8Codecs,
        Fp8Rule,
        &H100_QWEN36_FP8_SPECULATIVE,
        PUBLISHED_FP8
    ),
];

asked! {
    TARGETS;
    h100_qwen36_fp8_on_1: "h100-qwen36-fp8", 1, asks::STATES;
    h100_qwen36_fp8_mtp_on_1: "h100-qwen36-fp8-mtp", 1, asks::STATES;
}

/// **Each plan of a server that guesses stands in some run, beside each plan that is of no class
/// and each of its own class.** Those that copy are among the ones of no class.
#[test]
fn the_parts_of_a_server_that_guesses_have_every_plan() -> Result<(), String> {
    let mut p = asks::plans(&H100_QWEN36_FP8_SPECULATIVE, PUBLISHED_FP8)?;
    asks::copied(&mut p).map_err(|why| format!("{why:?}"))?;
    let runs = by_class(&p);
    let everywhere = |q: &usize| runs.iter().all(|run| run.contains(q));
    let (common, own): (Vec<usize>, Vec<usize>) = (0..p.plans.len()).partition(everywhere);
    assert!(
        own.iter()
            .all(|q| runs.iter().filter(|run| run.contains(q)).count() == 1),
        "a plan of a class in one run"
    );
    let of_none = |q: &usize| {
        let role = &p.plans[*q].role;
        matches!(
            role,
            PlanRole::Load
                | PlanRole::Update { .. }
                | PlanRole::MovesPages { .. }
                | PlanRole::MovesState { .. }
        )
    };
    assert!(common.iter().all(of_none) && !own.iter().any(of_none));
    assert!(
        asks::copies(&p) > 0
            && runs
                .iter()
                .all(|run| run.len() < common.len() + own.len() / 3),
        "{runs:?}"
    );
    Ok(())
}

/// **The copies of FP8 without draft tokens have a queue of their own**, with all the plans that a
/// start builds: every condition holds of each. Were one to fail, the server would start all the
/// same, and be as slow as with one queue.
#[test]
fn the_copies_of_fp8_have_their_own_queue() -> Result<(), String> {
    assert_eq!(
        asks::stays::<Fp8Library>(&H100_QWEN36_FP8, PUBLISHED_FP8)?,
        Vec::<String>::new()
    );
    Ok(())
}

/// **Control: with a unit told one byte short, or of a store that the plans do not have, FP8's
/// plans are refused**, each by the words of its states and by nothing else.
#[test]
fn a_state_told_by_another_unit_keeps_the_copies_with_the_steps() -> Result<(), String> {
    let mut p = asks::plans(&H100_QWEN36_FP8, PUBLISHED_FP8)?;
    asks::copied(&mut p).map_err(|why| format!("{why:?}"))?;
    let d = checked(&p.deployment);
    // One plan is enough for a planted fault.
    let one = |q| q == 0;
    assert!(
        matches!(p.plans[0].role, PlanRole::Serving(_)),
        "the first plan runs steps"
    );
    let short = own_queue::kept_with::<Fp8Library>(&p, &d, |b| b.bytes -= 1, one)?;
    let other = own_queue::kept_with::<Fp8Library>(&p, &d, |b| b.store += 1, one)?;
    for said in [short, other] {
        assert!(
            !said.is_empty() && said.iter().all(|w| w.ends_with("than by its own words")),
            "{said:?}"
        );
    }
    Ok(())
}

/// The served target with draft tokens on its first entry, with the plans that copy.
fn with_drafts() -> Result<Plans, String> {
    let mut p = asks::plans(&H100_QWEN36_FP8_SPECULATIVE, PUBLISHED_FP8)?;
    assert!(
        !p.unstated.is_empty(),
        "a drafter with rows of its own in the pages"
    );
    asks::copied(&mut p).map_err(|why| format!("{why:?}"))?;
    Ok(p)
}

/// Those of the served target as it is, built once for the tests here: that takes longer than most
/// of what they ask.
fn as_served() -> Result<&'static Plans, String> {
    static BUILT: OnceLock<Result<Plans, String>> = OnceLock::new();
    BUILT
        .get_or_init(with_drafts)
        .as_ref()
        .map_err(Clone::clone)
}

/// **Beside draft tokens the copies have a queue of their own too**, with all the plans that a
/// start builds: no pass reads a page that requests keep, each of a request's four words of states
/// is known, and no plan copies the drafter's rows. This asks the passes, and the test behind it
/// every other plan: together they take over the minute that a new test may have.
#[test]
fn beside_draft_tokens_the_copies_have_their_own_queue() -> Result<(), String> {
    let p = as_served()?;
    let passes = |q: usize| matches!(p.plans[q].role, PlanRole::Proposes { .. });
    assert!((0..p.plans.len()).any(passes), "no pass");
    let why = own_queue::kept_with::<Fp8Library>(p, &checked(&p.deployment), |_| {}, passes)?;
    assert_eq!(why, Vec::<String>::new());
    Ok(())
}

/// The same of every plan that is no pass.
#[test]
fn beside_draft_tokens_no_other_plan_keeps_the_copies_with_the_steps() -> Result<(), String> {
    let p = as_served()?;
    let others = |q: usize| !matches!(p.plans[q].role, PlanRole::Proposes { .. });
    let why = own_queue::kept_with::<Fp8Library>(p, &checked(&p.deployment), |_| {}, others)?;
    assert_eq!(why, Vec::<String>::new());
    Ok(())
}

/// **Planted: a copy of a page that no fact names keeps the copies with the steps**: each plan that
/// copies pages has lost what it says of one layer's buffer on the card. It is refused for that,
/// and no other plan for anything.
#[test]
fn a_copy_that_no_fact_names_keeps_the_copies_with_the_steps() -> Result<(), String> {
    let p = as_served()?;
    let mut d = checked(&p.deployment);
    let mut pages = 0;
    for (plan, o) in d.plans.iter_mut().zip(&p.plans) {
        if matches!(o.role, PlanRole::MovesPages { .. }) {
            let of_store = |a: &AssertData| match a {
                AssertData::Stores { view, .. } => view.cells.first().map(|c| c.buffer),
                _ => None,
            };
            let on_card = |b: &BufferIx| {
                let of = |(_, h, x): &(u64, Home, BufferIxWire)| {
                    x.0 == b.0 && matches!(h, Home::Pool(_))
                };
                o.homes.iter().any(of)
            };
            let one = plan
                .entry
                .iter()
                .chain(&plan.exit)
                .filter_map(of_store)
                .find(on_card)
                .ok_or("it copies nothing of the card")?;
            let kept = |a: &AssertData| of_store(a) != Some(one);
            plan.entry.retain(kept);
            plan.exit.retain(kept);
            pages += 1;
        }
    }
    let why = own_queue::kept_with::<Fp8Library>(p, &d, |_| {}, |_| false)?;
    assert!(
        why.len() == pages
            && why
                .iter()
                .all(|w| w.ends_with("copies no whole unit that a fact names")),
        "{why:?}"
    );
    Ok(())
}

/// **Planted: a pass that reads what requests keep is refused by its number**: one read of the
/// first pass is of the model's own pages, or of its states. Each is refused by its own words, and
/// without the fault that pass is refused by nothing.
#[test]
fn a_pass_that_reads_what_requests_keep_keeps_the_copies_with_the_steps() -> Result<(), String> {
    let p = as_served()?;
    let d = checked(&p.deployment);
    let q = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Proposes { .. }))
        .ok_or("no pass")?;
    let of =
        |d: &DeploymentData| own_queue::kept_with::<Fp8Library>(p, d, |_| {}, |plan| plan == q);
    assert_eq!(of(&d)?, Vec::<String>::new());
    let page = caches_of(&d, &mut 0)
        .map_err(|e| format!("{e:?}"))?
        .first()
        .ok_or("no pages")?
        .layout
        .pool;
    let state = state_buffers::<<Fp8Library as SessionLibrary>::Kinds>(&d, &mut 0)
        .ok_or("a state of no store")?;
    let state = state.first().ok_or("no state")?.buf;
    for (kept, words) in [
        (page, CopyStreamRefusal::Proposes { plan: q }.refusal_name()),
        (state, "than by its own words"),
    ] {
        let mut d = checked(&p.deployment);
        let of_pass: Vec<usize> = d.plans[q]
            .units
            .iter()
            .map(|u| u.contract.0 as usize)
            .collect();
        let with_a_read = |c: &&usize| {
            d.contracts[**c]
                .events
                .iter()
                .any(|e| e.reads.iter().any(|v| !v.cells.is_empty()))
        };
        let c = *of_pass
            .iter()
            .find(with_a_read)
            .ok_or("the pass reads nothing")?;
        let views = d.contracts[c].events.iter_mut().flat_map(|e| &mut e.reads);
        views
            .flat_map(|v| &mut v.cells)
            .next()
            .ok_or("no cell")?
            .buffer = kept;
        let why = of(&d)?;
        assert!(
            !why.is_empty(),
            "buffer {} was read and nobody heard it",
            kept.0
        );
        assert!(
            why.iter()
                .all(|w| w.starts_with(&format!("plan {q}, ")) && w.ends_with(words)),
            "{why:?}"
        );
    }
    Ok(())
}
