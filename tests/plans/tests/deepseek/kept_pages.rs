//! `verify_plan` on plans that say something false of a page with two widths: from byte 0 on a page
//! holds the latents of its rows, from [`KEYS`] on their keys. Each of [`FAULTS`] changes what the
//! facts about the keys say, in every plan alike, and nothing else.
use coral_plan_ir::each_part::Sequential;
use coral_test_plans::listed::lists_of;
use coral_test_plans::libraries::LmLibrary;
use coral_plan_ir::data::{AssertData, DeploymentData, ViewData};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::kept_cells_check::{check_kept_cells, CAUSE_CELLS_LEFT};
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_dataflow::kept_cache_writes::{check_cache_writes, CAUSE_CACHE_WRITE};
use coral_plan_dataflow::reach_reindex::CAUSE_REINDEX_NEEDS;
use coral_plan_dataflow::values_pieces::CAUSE_NEW_ROWS_FORM;
use coral_plan_dataflow::values_src::CAUSE_WRITER_BETWEEN;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::deepseek::{plans, reference, CLASSES, LAYERS};
use coral_test_plans::read::facts_by_word;

/// Where the keys of a page begin: after 4 rows of 6 latent numbers, 4 bytes each.
const KEYS: i64 = 96;

/// The plans with `change` made to each fact about kept keys, at the entry (`true`) and at the
/// exit.
fn planted(change: fn(&mut ViewData, bool)) -> DeploymentData {
    let mut d = plans(LAYERS, &CLASSES).expect("plans").deployment;
    let mut changed = 0;
    for plan in &mut d.plans {
        for (entry, facts) in [(true, &mut plan.entry), (false, &mut plan.exit)] {
            for a in facts.iter_mut().filter(|a| paged_x(a)) {
                let AssertData::Stores { view, .. } = a else {
                    continue;
                };
                if view.cells[0].offset.linear.constant == KEYS {
                    change(view, entry);
                    changed += 1;
                }
            }
        }
    }
    assert!(
        changed >= 2 * LAYERS,
        "{changed} facts about keys, where every layer has one at each end"
    );
    d
}

/// Why `verify_plan` refuses `d`, if it does.
fn refusal(d: &DeploymentData) -> Option<Refusal> {
    let model = model_of(reference(LAYERS).expect("the model").data);
    verify_plan::<LmLibrary>(&model, d).err()
}

/// Nothing changed is accepted, so what refuses the others is the change.
#[test]
fn a_page_of_two_widths_is_accepted() {
    let d = planted(|_, _| ());
    assert_eq!(
        (
            refusal(&d),
            check_cache_writes(
                &d,
                &lists_of(&d),
                &coral_plan_ir::each_part::Sequential,
                &mut 0
            )
            .err()
        ),
        (None, None)
    );
}

#[test]
fn every_fact_that_a_word_finds_is_about_a_page() {
    let d = plans(LAYERS, &CLASSES).expect("plans").deployment;
    let found: Vec<_> = d.plans.iter().map(facts_by_word).collect();
    println!("facts that a word finds, and those about a page: {found:?}");
    assert!(
        found[0].0 > 0 && found.iter().all(|(words, pages)| words == pages),
        "{found:?}"
    );
}

/// A planted fault; the words by which `verify_plan` refuses it; and those of `check_cache_writes`
/// asked alone. `verify_plan` has other checks before that one, so its answer does not say that the
/// later one sees the fault.
type Fault = (
    &'static str,
    fn(&mut ViewData, bool),
    &'static str,
    Option<&'static str>,
);

const FAULTS: [Fault; 4] = [
    (
        "rows of 8 numbers every 24 bytes",
        |v, _| v.cells[0].offset.linear.terms[0].0 = 24,
        CAUSE_WRITER_BETWEEN,
        Some(CAUSE_CACHE_WRITE),
    ),
    (
        "at the exit alone the keys lie on the latents",
        |v, entry| {
            if !entry {
                v.cells[0].offset.linear.constant = 0;
            }
        },
        CAUSE_NEW_ROWS_FORM,
        // It reads what the entry says, which is right here.
        None,
    ),
    (
        "the keys begin among the latents",
        |v, _| v.cells[0].offset.linear.constant = KEYS / 2,
        CAUSE_WRITER_BETWEEN,
        Some(CAUSE_CACHE_WRITE),
    ),
    (
        "6 numbers of the 8",
        |v, _| v.bounds[1].constant = 6,
        // No unit writes between: the 6 numbers lie in the bytes of the honest fact, which every
        // unit spares. What is wrong is that 8 are read where 6 are said to be.
        CAUSE_REINDEX_NEEDS,
        Some(CAUSE_CACHE_WRITE),
    ),
];

/// The words of a refusal by rule `ReachingDefs`; any other refusal is told whole.
fn reaching_defs_cause(refused: Option<Refusal>) -> Option<String> {
    refused.map(|r| match r {
        Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            ..
        } => cause.to_string(),
        other => format!("{other:?}"),
    })
}

#[test]
fn a_false_word_about_the_wider_value_is_refused() {
    let mut other = vec![];
    for (what, change, whole, alone) in FAULTS {
        let d = planted(change);
        let said = (
            reaching_defs_cause(refusal(&d)),
            reaching_defs_cause(
                check_cache_writes(
                    &d,
                    &lists_of(&d),
                    &coral_plan_ir::each_part::Sequential,
                    &mut 0,
                )
                .err(),
            ),
        );
        if said != (Some(whole.to_string()), alone.map(str::to_string)) {
            other.push((what, said));
        }
    }
    assert!(other.is_empty(), "{other:#?}");
}

/// Planted: one plan says twice what it leaves of the latents. Both facts are true, and
/// `check_kept_cells`, asked alone, refuses the second. In `verify_plan` a check before it speaks
/// first, since the plan has no source for a fact more.
#[test]
fn a_kept_value_said_twice_at_the_exit_is_refused() {
    let mut d = plans(LAYERS, &CLASSES).expect("plans").deployment;
    let latent = |a: &&AssertData| matches!(a, AssertData::Stores { view, .. } if paged_x(a) && view.cells[0].offset.linear.constant == 0);
    let kept = d
        .plans
        .iter()
        .enumerate()
        .find_map(|(p, plan)| Some((p, plan.exit.iter().find(latent)?.clone())));
    let (p, fact) = kept.expect("a plan that keeps latents");
    d.plans[p].exit.push(fact);
    assert_eq!(
        reaching_defs_cause(check_kept_cells(&d, &Sequential, &mut 0).err()),
        Some(CAUSE_CELLS_LEFT.to_string())
    );
    assert_eq!(
        check_cache_writes(
            &d,
            &lists_of(&d),
            &coral_plan_ir::each_part::Sequential,
            &mut 0
        )
        .err(),
        None
    );
    assert!(refusal(&d).is_some());
}
