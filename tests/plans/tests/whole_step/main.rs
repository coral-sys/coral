//! **Whole steps through the whole verifier, right and wrong.** The step of the small Llama as one
//! program (`Merging::WholeStep`) is taken by `verify_deployment`. Each plan of [`FAULTS`] differs
//! from it in one thing that a merge could get wrong, and has the verdict that stands beside it.
//!
//! What is not shown: the kernels are made up from the plan itself, faults and all, so nothing here
//! says that a merged contract is the join of its parts. That is the check of declarations, which
//! `merged_mesh` asks of the same faults, with the mesh's own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
#[path = "../merged/cpu_open.rs"]
#[allow(dead_code, unused_imports, reason = "nothing runs here")]
mod cpu_open;
#[path = "../merged/stand_in.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod stand_in;
#[allow(dead_code, reason = "each target asks for its own verdict")]
mod plants;
#[path = "../mesh/gemma_on_mesh.rs"]
#[allow(dead_code, reason = "each target asks for its own step sizes")]
mod gemma_on_mesh;
mod window_cells;
mod window_losses;
mod window_points;
mod window_ranks;

use coral_plan_ir::refusal::Refusal;
use coral_plan_schema::data::{DeploymentWire, PortWire, WordWire};
use coral_planner_lm::merge::Merging;
use coral_runtime_execution::session::names::words::{check_words, WordsFault, WordsRefused};
use coral_runtime_table_checks::staged_facts::{copy_chains::CopyChains, record_open::open_places};
use coral_test_plans::read::checked;
use coral_test_plans::tiny::paged::build_paged;
use plants::{all, each_port, last_member, FAULTS};
use stand_in::{merged_as, refused};

/// The right plans.
fn whole() -> DeploymentWire {
    let plans = build_paged().expect("plans").built;
    merged_as(plans, Merging::WholeStep).plans.deployment
}

#[test]
fn the_right_step_is_taken_and_each_wrong_one_has_its_verdict() {
    let right = whole();
    println!("{} operands go on", all(&right).len());
    assert_eq!(refused(&right), None, "the right plans");
    let (mut wrong, mut taken) = (vec![], 0);
    for f in FAULTS {
        let mut d = right.clone();
        (f.plant)(&mut d);
        assert!(d != right, "{}: nothing is planted", f.name);
        let said = refused(&d);
        println!("FAULT {}: {said:?}", f.name);
        let as_told = match (&said, &f.verifier) {
            (None, None) => {
                taken += 1;
                true
            }
            (Some(Refusal::Failed { rule, cause, .. }), Some((by, words))) => {
                rule == by && cause.contains(words)
            }
            _ => false,
        };
        if !as_told {
            wrong.push(f.name);
        }
    }
    println!(
        "{} faults: {} refused by their reason, {taken} left to the check of declarations, {} otherwise",
        FAULTS.len(),
        FAULTS.len() - taken - wrong.len(),
        wrong.len()
    );
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// What the session's opening says of the words that the plans' names read.
fn opened(d: &DeploymentWire) -> Result<(), WordsRefused> {
    let d = checked(d);
    for q in 0..d.plans.len() {
        let places = open_places(&d, q, &mut 0).expect("places");
        check_words(&d, q, &places, &mut CopyChains::of_plan(&d, q))?;
    }
    Ok(())
}

/// **Whose tables end the old rows is asked when a session opens.** The plan verifier knows what a
/// plan's facts say of its tables and not which of them the session fills with the lengths. So the
/// port of the real step, with another table or entry in the sum that ends its members and in its
/// count, is refused there by `check_cut_over`, under its own name, whatever the verifier says of
/// it.
#[test]
fn old_rows_ended_by_another_table_open_no_session() {
    type Change = fn(&mut PortWire);
    fn of(p: &mut PortWire, change: fn(&mut [(i64, WordWire)])) {
        change(&mut last_member(p).words);
        change(&mut p.members.words);
    }
    let wrong: [(&str, Change); 4] = [
        ("the lengths out of the table of starts", |p| {
            of(p, |w| w[0].1 = w[2].1.clone())
        }),
        ("the starts out of the table of lengths", |p| {
            of(p, |w| w[2].1 = w[0].1.clone())
        }),
        ("the next request's length", |p| {
            of(p, |w| w[0].1.index.constant += 1)
        }),
        ("the next request's start", |p| {
            of(p, |w| w[2].1.index.constant += 1)
        }),
    ];
    let right = whole();
    assert_eq!(opened(&right), Ok(()), "the right plans");
    for (name, change) in wrong {
        let mut d = right.clone();
        each_port(&mut d, change);
        assert!(d != right, "{name}: nothing is planted");
        let said = opened(&d);
        println!("OPENED {name}: {said:?}; the verifier: {:?}", refused(&d));
        assert!(
            matches!(
                said,
                Err(WordsRefused {
                    why: WordsFault::OldRows,
                    ..
                })
            ),
            "{name}: {said:?}"
        );
    }
}
