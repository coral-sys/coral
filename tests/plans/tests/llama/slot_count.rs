//! The slots, the rows of the block table, as a launch parameter of the real Llama 3.1 8B plans:
//! the table facts range over `8192 * slots` entries, and every plan gives `slots` the one
//! value 32. The plan verifier takes such a bound as it takes the number itself, and refuses, each
//! by name, a table that has not a row for each slot, a slot count that is not one value, and an
//! update plan that names the slot count by another number.
use crate::plans;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::libraries::LmLibrary;
use coral_kernel_mi210::pools;
use coral_plan_verifier::accesses_in_frame::check_accesses_in_frame;
use coral_plan_analysis::contract_check::LEAVES_BUFFER;
use coral_plan_ir::data::{AssertData, DeploymentData, LinearData, VarData};
use coral_plan_ir::ids::ParamIx;
use coral_plan_analysis::int_args::CAUSE_NOT_ARGS_FACT;
use coral_plan_verifier::int_carry::CAUSE_NOT_CARRIED;
use coral_plan_analysis::int_params::CAUSE_PARAM_NOT_FIXED;
use coral_plan_ir::refusal::Refusal;
use coral_plan_units::port_points::PORT_WRITTEN;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::config;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read::{self, ReadPlans};

/// The slot count's place among a plan's parameters, and its value.
const SLOTS: ParamIx = ParamIx(4);
const SERVED: i64 = 32;
/// The most rows of a table that a contract takes.
const MAX_SLOTS: i64 = pools::MAX_SLOTS as i64;
/// Bytes of one request's row of the table.
const ROW: i64 = 8192 * 4;

/// The conflict check's words for a fact that loads past its buffer.
const FACT_OUTSIDE: &str = "an event names a view, word or fact outside its buffer";

/// The plan verifier's refusal of `d`, by its cause.
fn refused(d: &DeploymentData) -> Result<Option<String>, String> {
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    let verdict = verify_plan::<LmLibrary>(&model, d).err().map(|e| match e {
        Refusal::Failed { cause, .. } => cause.to_string(),
        other => format!("{other:?}"),
    });
    Ok(verdict)
}

/// In each fact over the whole table, the bound of the side of its box that is counted by the slot
/// count.
fn table_bounds(facts: &mut [AssertData]) -> impl Iterator<Item = &mut LinearData> {
    facts.iter_mut().filter_map(|f| match f {
        AssertData::AllHold { bounds, .. } => bounds.iter_mut().find(|b| names_slots(b)),
        _ => None,
    })
}

fn names_slots(l: &LinearData) -> bool {
    l.terms
        .iter()
        .any(|(_, v)| matches!(v, VarData::Param(p) if p.0 == SLOTS.0))
}

/// `edit` on the bound of every fact over the whole table, of the contracts that plan `q` runs (all
/// plans' for `None`), its entry and its exit. The number of bounds met.
fn on_table_bounds(
    d: &mut DeploymentData,
    q: Option<usize>,
    edit: impl Fn(&mut LinearData),
) -> usize {
    let runs =
        |c: usize| q.is_none_or(|q| d.plans[q].units.iter().any(|u| u.contract.0 as usize == c));
    let mine: Vec<bool> = (0..d.contracts.len()).map(runs).collect();
    let mut met = 0;
    let mut each = |facts: &mut [AssertData]| {
        table_bounds(facts).for_each(|b| {
            edit(b);
            met += 1;
        });
    };
    for (c, _) in d.contracts.iter_mut().zip(&mine).filter(|(_, mine)| **mine) {
        for e in &mut c.events {
            each(&mut e.int_pre);
            each(&mut e.int_post);
        }
    }
    for (_, p) in d
        .plans
        .iter_mut()
        .enumerate()
        .filter(|(i, _)| q.is_none_or(|q| q == *i))
    {
        each(&mut p.entry);
        each(&mut p.exit);
    }
    met
}

/// Every plan's table, `rows` rows longer (shorter when negative).
fn grow_tables(d: &mut DeploymentData, p: &ReadPlans, rows: i64) -> Result<(), String> {
    for (plan, out) in d.plans.iter_mut().zip(&p.plans) {
        let tables: Vec<_> = out
            .homes
            .iter()
            .filter(|(_, h, _)| *h == Home::Shared("table".into()))
            .collect();
        assert!(!tables.is_empty(), "a plan without the table");
        for (_, _, b) in tables {
            let at = plan
                .frame
                .buffers
                .get(b.0 as usize)
                .ok_or("a home with no buffer")?
                .alloc;
            let tile = &mut plan.frame.allocs[at as usize].tiles[0];
            assert_eq!(tile.constant, SERVED * ROW, "the served table");
            tile.constant += rows * ROW;
        }
    }
    Ok(())
}

/// The served plans, whose bounds are `8192 * slots` entries, are accepted with the number itself
/// in every such bound, on one GPU and on two.
#[test]
fn a_table_bound_by_the_slots_is_taken_as_the_number_is() -> Result<(), String> {
    std::thread::scope(|s| {
        let runs = [1, 2].map(|gpus| s.spawn(move || accepted_by_the_number(gpus)));
        runs.into_iter()
            .try_for_each(|r| r.join().map_err(|_| "a verdict panicked".to_string())?)
    })
}

/// The served plans on `gpus` GPUs are accepted with every table bound put to the number itself.
fn accepted_by_the_number(gpus: u64) -> Result<(), String> {
    let d = &plans(gpus)?.deployment;
    assert!(
        d.plans
            .iter()
            .all(|p| p.frame.params[SLOTS.0 as usize] == (SERVED, SERVED)),
        "one slot count"
    );
    let mut d = d.clone();
    let met = on_table_bounds(&mut d, None, |b| {
        assert_eq!(
            (b.constant, b.terms.len()),
            (0, 1),
            "the bound is entries a row times the slots"
        );
        b.constant = b.terms[0].0 * SERVED;
        b.terms.clear();
    });
    assert!(met > 0, "no fact over the table");
    assert_eq!(refused(&d)?, None, "{gpus} GPU(s), by the number");
    Ok(())
}

/// `p`'s plans with every plan's slot count in this range.
fn with_slots(p: &ReadPlans, slots: (i64, i64)) -> DeploymentData {
    let mut d = p.deployment.clone();
    d.plans
        .iter_mut()
        .for_each(|q| q.frame.params[SLOTS.0 as usize] = slots);
    d
}

/// The controls, on one GPU, each with the check that refuses it.
#[test]
fn a_table_that_does_not_fit_its_slots_is_refused() -> Result<(), String> {
    let p = plans(1)?;
    // A row short of the slots, which a class of 32 requests reads. The whole check stops at a unit
    // that cannot show its page words apart from its writes, for they leave their buffer; the
    // buffer check by itself names that.
    let mut short = p.deployment.clone();
    grow_tables(&mut short, p, -1)?;
    assert_eq!(refused(&short)?.as_deref(), Some(PORT_WRITTEN));
    let Err(Refusal::Failed { cause, .. }) = check_accesses_in_frame(&short, &mut 0) else {
        return Err("the reads fit".into());
    };
    assert_eq!(cause, LEAVES_BUFFER);
    // One slot more than the table has rows, and as many as a range admits: the table facts then
    // speak of words past the table's end, though no launch reads them.
    for slots in [(SERVED + 1, SERVED + 1), (SERVED, MAX_SLOTS)] {
        assert_eq!(
            refused(&with_slots(p, slots))?.as_deref(),
            Some(FACT_OUTSIDE),
            "{slots:?}"
        );
    }
    // Fewer slots than the largest class has requests: no fact bounds the last request's page
    // words.
    assert_eq!(
        refused(&with_slots(p, (SERVED - 1, SERVED - 1)))?.as_deref(),
        Some(LEAVES_BUFFER)
    );
    // A range over a table with room for all of it: two records could still disagree on what the
    // table facts say.
    let mut open = with_slots(p, (SERVED, SERVED + 1));
    grow_tables(&mut open, p, 1)?;
    assert_eq!(refused(&open)?.as_deref(), Some(CAUSE_PARAM_NOT_FIXED));
    Ok(())
}

/// As many slots as the largest table that the kernels are tested at are taken, with room for them;
/// one more is refused by the kernels' own fact on the slot count.
#[test]
fn a_table_larger_than_any_tested_is_refused_by_name() -> Result<(), String> {
    let p = plans(1)?;
    for (slots, want) in [
        (MAX_SLOTS, None),
        (MAX_SLOTS + 1, Some(CAUSE_NOT_ARGS_FACT)),
    ] {
        let mut d = with_slots(p, (slots, slots));
        grow_tables(&mut d, p, slots - SERVED)?;
        assert_eq!(refused(&d)?.as_deref(), want, "{slots} slots");
    }
    Ok(())
}

/// An update plan that names the slot count by another number, with the same value, states other
/// facts than the records after it start from.
#[test]
fn an_update_plan_with_the_slots_at_another_number_is_refused() -> Result<(), String> {
    let p = plans(1)?;
    let mut d = p.deployment.clone();
    let role = PlanRole::Update {
        table: "table".into(),
        rows: 1,
    };
    let q = p
        .plans
        .iter()
        .position(|o| o.role == role)
        .ok_or("the update plan of one row")?;
    d.plans
        .iter_mut()
        .for_each(|x| x.frame.params.push((SERVED, SERVED)));
    assert_eq!(
        refused(&d)?,
        None,
        "a parameter that nothing names changes nothing"
    );
    let met = on_table_bounds(&mut d, Some(q), |b| {
        b.terms[0].1 = VarData::Param(ParamIx(SLOTS.0 + 1))
    });
    assert!(met > 0, "the update plan states no fact over the table");
    assert_eq!(refused(&d)?.as_deref(), Some(CAUSE_NOT_CARRIED));
    Ok(())
}
