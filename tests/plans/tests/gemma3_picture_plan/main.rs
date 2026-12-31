//! **Gemma 3 27B with its picture encoder on two MI210s, by the contracts of the card's kernels**
//! (`coral_test_plans::picture_plan`): what the plan verifier says of the encoder's plan beside the
//! text's, the room that it takes, and that the text's plans do not change by it. Nothing runs on a
//! GPU.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_model_gemma3::graph::{Gemma3Window, HALVES};
use coral_planner_lm::plan::halves::{self, Parallelism};
use coral_planner_lm::plan::PlanRole;
use coral_plan_schema::token_step::TokenFamily as _;
use coral_test_plans::config;
use coral_plan_ir::data::DeploymentData;
use coral_test_plans::gemma3_27b::{placement, PAGES};
use coral_gemma3_mi210::kernels;
use coral_graph_ir::plugin::specs::LibraryRefusal;
use coral_plan_ir::refusal::Refusal;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::start::check_placement;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside, ONE};
use coral_test_plans::read::ReadPlans;

mod without_picture;
mod block;
mod block_time;
mod groups;
mod group_facts;
mod opened;
mod patches;
#[path = "../support/opens.rs"]
mod opens;
mod places;
mod planted;
#[path = "../support/records.rs"]
mod records;
mod room;
mod sweep;
mod tower;
mod twice;
mod value;
mod wide;

/// The checks that refuse, each with its cause.
type Causes = Vec<(&'static str, &'static str)>;

/// Two layers of the text and two of the encoder: the checks that refuse, each with its cause, how
/// many were asked, and what `verify_plan` says.
fn refused(reads: TextBeside, leaf: LeafNamed) -> Result<(Causes, usize, Option<Refusal>), String> {
    let m = model(&with_layers(2, 2)?, reads, leaf)?;
    let p = plans(&m, PAGES)?;
    let (at, own) = p
        .plans
        .iter()
        .enumerate()
        .find(|(_, o)| o.role == PlanRole::Value(ONE))
        .ok_or("no plan")?;
    println!(
        "{reads:?}: plan {at}, {} units, {} kernels",
        p.deployment.plans[at].units.len(),
        own.kernels.len()
    );
    for o in p
        .plans
        .iter()
        .filter(|o| matches!(o.role, PlanRole::Using(_)))
    {
        let own: Vec<_> = o
            .kernels
            .iter()
            .filter(|k| k.contains("attention_places") || k.contains("ind_a35afd45"))
            .collect();
        println!(
            "{reads:?}: {:?}: {} kernels, of them for pictures {own:?}",
            o.role,
            o.kernels.len()
        );
        assert_eq!(
            own.len(),
            6,
            "the first operator and the attention of two layers, on each card"
        );
    }
    let (refused, asked) = sweep::refusals::<LmLibrary>(&m.data(), &p.deployment);
    for (check, why) in &refused {
        println!("{reads:?}, {leaf:?}: REFUSED by {check}: {why:?}");
    }
    println!(
        "{reads:?}, {leaf:?}: {} of {asked} checks refuse",
        refused.len()
    );
    for (q, check, why) in sweep::by_plan(&p.deployment) {
        println!(
            "{reads:?}, {leaf:?}: plan {q} by itself, {:?}: REFUSED by {check}: {why:?}",
            p.plans[q].role
        );
    }
    let first = verify_plan::<LmLibrary>(&m.data(), &p.deployment).err();
    println!("{reads:?}, {leaf:?}: verify_plan: {first:?}");
    let cause = |why: &Refusal| match why {
        Refusal::Failed { cause, .. }
        | Refusal::Library(LibraryRefusal::DecodeMismatch(_, _, cause)) => Ok(*cause),
        other => Err(format!("{other:?}")),
    };
    let named = refused
        .iter()
        .map(|(check, why)| Ok((*check, cause(why)?)))
        .collect::<Result<_, String>>()?;
    Ok((named, asked, first))
}

/// **The encoder's plan is taken by every check, beside the plans of a text that does not read what
/// it makes**, once the step rule names the picture's leaf. With the served rule that leaf is what
/// is refused, and nothing else is.
#[test]
fn the_encoders_plan_stands_after_the_texts() -> Result<(), String> {
    let (causes, asked, first) = refused(TextBeside::Apart, LeafNamed::Named)?;
    assert_eq!((causes, asked), (vec![], sweep::CHECKS));
    assert!(first.is_none(), "{first:?}");
    let (causes, asked, _) = refused(TextBeside::Apart, LeafNamed::Unnamed)?;
    assert_eq!(
        (causes, asked),
        (vec![("library", NO_VALUE)], sweep::CHECKS)
    );
    Ok(())
}

/// What is said of a leaf that the rule's words do not name.
const NO_VALUE: &str = "the graph has an input leaf the rule gives no value";

/// **A text that reads the picture's rows is taken by every check too**, beside the encoder's plan.
#[test]
fn the_text_reads_the_pictures_rows() -> Result<(), String> {
    let (causes, asked, first) = refused(TextBeside::ReadsPictures, LeafNamed::Named)?;
    assert_eq!((causes, asked), (vec![], sweep::CHECKS));
    assert!(first.is_none(), "{first:?}");
    Ok(())
}

/// A text of 62 layers and an encoder of 27.
fn whole() -> Result<ReadPlans, String> {
    plans(
        &model(TWENTY_SEVEN_B, TextBeside::Apart, LeafNamed::Named)?,
        PAGES,
    )
}

/// The bytes of the encoder's weights, as the headers of the published files have them.
const WEIGHTS: u64 = 846_120_672;

/// The bytes that the plans of `d` take of each card, by the engine's own placement.
fn plans_on_gpus(d: &DeploymentData) -> Result<[u64; 2], String> {
    let (homes, _) = place_allocation_ranges(d).map_err(|e| format!("{e:?}"))?;
    Ok([1, 2].map(|card| {
        homes
            .iter()
            .filter(|h| h.device == card)
            .map(|h| h.size)
            .sum()
    }))
}

/// **What the picture part takes of a card**: its weights, and of what lives in one record alone
/// nothing, as long as the text's plans have more of it. The engine gives all plans one home a card
/// for that, as large as the largest (`place_allocation_ranges`).
#[test]
fn the_room_that_the_encoder_takes() -> Result<(), String> {
    // The text beside pictures is judged a row a request, so the same text by itself is too.
    let text = Gemma3Window
        .read(config(TWENTY_SEVEN_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let alone = halves::plans_on_gpus(
        &text,
        &Parallelism::of(&[2], &HALVES),
        &kernels::text(),
        &placement(PAGES),
    );
    let (with, without) = (
        whole()?,
        ReadPlans::from(alone.map_err(|e| format!("plan builder: {e:?}"))?),
    );
    let (engine, text) = (
        plans_on_gpus(&with.deployment)?,
        plans_on_gpus(&without.deployment)?,
    );
    println!("a card with the encoder {engine:?}, without {text:?}");
    let more = [0, 1].map(|c| engine[c] - text[c]);
    // The weights, the picture's bytes over those of a prompt's record, and the rows of the
    // pictures that are kept.
    println!("more a card: {more:?}");
    assert!(
        more.iter()
            .all(|n| (WEIGHTS..WEIGHTS + 6_000_000).contains(n)),
        "{more:?}"
    );

    // The server's early look counts the same bytes, with the encoder and without it.
    // As the server's start reads it: every parameter of the load plan at its least, which are the
    // pages and the request slots.
    let sizing = |p: &ReadPlans| -> Vec<i64> {
        let load = p
            .plans
            .iter()
            .position(|o| o.role == PlanRole::Load)
            .expect("a load plan");
        p.built.deployment.plans[load]
            .frame
            .params
            .iter()
            .map(|(least, _)| *least)
            .collect()
    };
    for (p, engine) in [(&with, engine), (&without, text)] {
        for (card, engine) in [1, 2].into_iter().zip(engine) {
            assert_eq!(
                check_placement(&p.built, &sizing(p), card, u64::MAX)?.bytes,
                engine,
                "card {card}"
            );
        }
    }
    Ok(())
}
