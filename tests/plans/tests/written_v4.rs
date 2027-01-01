//! **The plans of DeepSeek-V4's two servers are written in place by the writer's theorem, and
//! verified startup takes them**: what the programs beside it (`written_llama` and the others) ask
//! of every other target, for the two whose plans are of a cut model. The cut has one layer of each
//! kind that the published model has, since a check of all 43 takes minutes;
//! `every_layer_of_v4_is_of_a_kind_that_is_asked` holds it to the whole. No GPU runs.
//!
//! `every_target_is_asked` of `written_targets` reads in this file which targets are asked here:
//! the names that its tests give to [`ask`].
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_decode_rules::token::rule::token_links_exec;
use coral_deepseek4_h100::{H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS};
use coral_runtime_table_checks::frame_names::kind::names_batched_requests_x;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::kept_block::kept::BlockColumns;
use coral_runtime_table_checks::staged_facts::kept_block::step::late_input;
use coral_test_plans::libraries::{V4Codecs, V4Library, V4Rule};
use coral_plan_ir::data::DeploymentData;
use coral_planner_lm::plan::{add_moves, PlanRole};
use coral_server_startup::Application;
use coral_test_plans::start::check_points;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::v4_slice::{layer_kinds, one_of_each_kind, LayerMake};

#[path = "../support/as_started.rs"]
#[allow(
    dead_code,
    reason = "the list of targets, and the model beside the plans"
)]
mod as_started;
#[path = "support/reserved_pages.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod reserved_pages;
#[path = "support/opens.rs"]
mod opens;
#[path = "support/written.rs"]
mod written;

const V4_FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

/// The two servers, without guesses and with the model's own drafter.
const SERVERS: [&Application; 2] = [&H100_DEEPSEEK4, &H100_DEEPSEEK4_DRAFTS];

/// Why plan `q` of `p` is not written in place for a server with library `L`, or its records cannot
/// be made ahead of the words of the step before: nothing where it is and they can.
fn not_written<L: SessionLibrary>(p: &ReadPlans, q: usize) -> Result<Vec<String>, String> {
    let d = &p.deployment;
    let (writer, opened) = written::opened_by::<L, V4Codecs>(d, q)?;
    let refused = opened
        .err()
        .map(|e| format!("does not open: {}", written::told(d, q, &e)));
    let links = token_links_exec(&d.policy.decode[0].attributes);
    let late = match late_input(&writer, links.fed.then_some(links.input_node)) {
        _ if writer.feed_plan.is_some() => Some("it takes words on the GPU"),
        None => Some("nobody feeds the word"),
        Some(x) if BlockColumns::open(&writer).is_some_and(|mut c| c.take_late(x)) => None,
        Some(_) => Some("its words have no table of their own"),
    };
    let late = late.map(|why| format!("not ahead of its words: {why}"));
    Ok(refused
        .into_iter()
        .chain(written::has_no_columns(&writer))
        .chain(late)
        .collect())
}

/// Each plan of `p` that serves a record is written in place, and there is one.
fn written_in_place<L: SessionLibrary>(p: &ReadPlans) -> Result<(), String> {
    let (mut plans, mut faults) = (0, vec![]);
    for (q, plan) in p.plans.iter().enumerate() {
        let (PlanRole::Serving(c) | PlanRole::Using(c)) = &plan.role else {
            continue;
        };
        plans += 1;
        let why = not_written::<L>(p, q)?;
        faults.extend(why.into_iter().map(|w| {
            format!(
                "plan {q}, {} requests and {} rows: {w}",
                c.requests, c.tokens
            )
        }));
    }
    println!("{} faults in {plans} plans written in place", faults.len());
    assert!(plans > 0, "no plan serves");
    faults
        .is_empty()
        .then_some(())
        .ok_or_else(|| faults.join("\n"))
}

/// All that server `name` on `gpus` GPUs is asked. `refusals`: verified startup's own checks, for
/// the library and the step rule that its root opens a session with.
///
/// # Errors
/// The first question that it does not pass, or a server or a number of GPUs that is not there.
fn ask<L: SessionLibrary>(
    name: &str,
    gpus: usize,
    refusals: fn(&ReadPlans, &DeploymentData) -> Result<Vec<String>, String>,
) -> Result<(), String> {
    let target = SERVERS
        .iter()
        .find(|t| t.name == name)
        .ok_or("no such server")?;
    if target.config.world.devices != gpus {
        return Err("it has no entry for so many GPUs".into());
    }
    let p = ReadPlans::from(as_started::started(target, &one_of_each_kind()?)?.plans);
    std::thread::scope(|s| {
        let opens = s.spawn(|| refusals(&p, &p.deployment));
        written_in_place::<L>(&p)?;
        let refused = opens
            .join()
            .unwrap_or_else(|p| std::panic::resume_unwind(p))?;
        assert_eq!(refused, Vec::<String>::new(), "startup refuses a plan");
        Ok::<(), String>(())
    })?;
    let is = |of: fn(&PlanRole) -> bool| {
        p.built
            .plans
            .iter()
            .zip(&p.deployment.plans)
            .filter(move |(o, _)| of(&o.role))
    };
    let copies =
        is(|r| matches!(r, PlanRole::MovesPages { .. } | PlanRole::MovesState { .. })).count();
    assert_eq!(copies, 0, "a plan copies, and nobody asked for it");
    let loads: Vec<bool> = is(|r| *r == PlanRole::Load)
        .map(|(_, plan)| names_batched_requests_x(plan))
        .collect();
    assert_eq!(loads, [false], "a load plan names rows of a chat");
    // What a record still evaluates point by point: the facts of a plan that proposes words, within
    // what the longest step allows.
    let proposes = is(|r| matches!(r, PlanRole::Proposes { .. })).count();
    let dearest = check_points(&p.built, u64::MAX)?;
    println!("{proposes} plans that propose, their dearest fact {dearest:?}");
    assert_eq!(dearest.is_some(), proposes > 0);
    check_points(&p.built, coral_test_plans::start::points_allowed(&p.built))?;
    // The two stores of window rows and entries have readers that load the last row of page 0 for a
    // place without a row.
    reserved_pages::sets_aside(&p, &[1, 0, 1]);
    // Its chats cannot rest in the host's memory: it keeps one row for a block of words.
    let mut built = p.built;
    let why = add_moves(&mut built, &[1, 8, 32], &[1])
        .err()
        .map(|why| format!("{why:?}"));
    assert_eq!(
        why.as_deref(),
        Some(r#"Form { region: 6, why: "a row of it stands for several positions" }"#)
    );
    Ok(())
}

#[test]
fn h100_deepseek4_on_4() -> Result<(), String> {
    ask::<V4Library>("h100-deepseek4", 4, opens::refusals::<V4Library, V4Rule, _>)
}

#[test]
fn h100_deepseek4_drafts_on_4() -> Result<(), String> {
    ask::<V4Library>(
        "h100-deepseek4-drafts",
        4,
        opens::refusals::<V4Library, V4Rule, _>,
    )
}

/// **Each number of GPUs that a server has an entry for has a test above**, and none takes
/// pictures.
#[test]
fn every_number_of_gpus_is_asked() {
    let all: Vec<_> = SERVERS
        .iter()
        .map(|t| (t.name, t.config.world.devices))
        .collect();
    let names = ["h100-deepseek4", "h100-deepseek4-drafts"];
    assert_eq!(all, names.map(|name| (name, 4)));
    assert!(SERVERS.iter().all(|t| t.pictures.is_none()));
}

/// **Every layer of DeepSeek-V4 is of a kind that its two servers are asked with**, and the cut has
/// each kind once. Planted: a kind left out.
#[test]
fn every_layer_of_v4_is_of_a_kind_that_is_asked() -> Result<(), String> {
    let (whole, asked) = (layer_kinds(V4_FLASH)?, layer_kinds(&one_of_each_kind()?)?);
    let missing = |asked: &[LayerMake]| whole.iter().filter(|kind| !asked.contains(kind)).count();
    let twice = (1..asked.len()).any(|l| asked[..l].contains(&asked[l]));
    println!(
        "{} of {} layers are of the {} kinds asked: {asked:?}",
        whole.len() - missing(&asked),
        whole.len(),
        asked.len()
    );
    assert_eq!(
        (whole.len(), asked.len(), missing(&asked), twice),
        (43, 8, 0, false)
    );
    assert!(
        (0..asked.len()).all(|l| missing(&[&asked[..l], &asked[l + 1..]].concat()) > 0),
        "a kind is not needed"
    );
    Ok(())
}
