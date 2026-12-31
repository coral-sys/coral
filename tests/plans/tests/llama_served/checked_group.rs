//! What a step sends, looked at before it goes out, on the real plan of Llama 3.1 8B on one MI210
//! for 32 requests: a step without a block table, with a page outside the pool, and with a word
//! that only the GPU has is refused. What one step after another sends of the block table is tested
//! in the engine (`record_group_tests`).
use crate::plans;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_execution::session::control::FedToken;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
use coral_runtime_table_checks::staged_facts::record_group::{StepInvocationsFault, TableState};
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::written::rows_give::StepFault;
use coral_planner_lm::plan::{run_lengths, PlanRole};
use coral_test_plans::llama::pages;
use coral_test_plans::read::ReadPlan;
use crate::records::{key_parts, listed, value, Given, PlanRecords, KNOWN};
use vstd::prelude::Ghost;

/// The pages of the pool.
const POOL: u32 = pages(1);
/// The rows of the block table and the entries of one, as the update plan's own table has them
/// (`the_table_is_the_plans`).
pub(crate) const ROWS: usize = 32;
const WIDTH: usize = 8192;

/// The plan for at most 32 requests and 32 steps a record.
pub(crate) fn open() -> Result<PlanRecords<'static>, String> {
    let p = plans(1)?;
    let of =
        |o: &ReadPlan| matches!(o.role, PlanRole::Serving(b) if (b.requests, b.tokens) == (32, 32));
    let q = p
        .plans
        .iter()
        .position(of)
        .ok_or("no plan of 32 rows and 32 steps")?;
    PlanRecords::open(
        &p.deployment,
        &key_parts(&p.deployment)?,
        q,
        InvocationKind::Tokens,
    )
}

/// The requests of one step: request `s` has `old` steps before it and runs `count`, on the pages
/// `pages[s]`.
pub(crate) struct Step {
    pub(crate) batch: Batch,
    pub(crate) pages: Vec<Vec<u32>>,
}

/// `n` requests, each with `old` steps before it and `count` to run, on pages of its own.
pub(crate) fn step(o: &PlanRecords<'_>, n: usize, old: usize, count: usize) -> Step {
    let cells = o.places.cells.first().map_or(1, |c| c.at.cells as usize);
    let each = (old + count).div_ceil(cells);
    // The requests' pages lie among each other's, as a pool gives them out.
    let pages = (0..n)
        .map(|s| (0..each).map(|j| (1 + s + j * n) as u32).collect())
        .collect();
    let row = |s: usize| BatchEntry {
        first: 10_000 * (s + 1),
        count,
        old,
        gives: OutputSteps::last(count, true),
        way: None,
        chain: Ghost::assume_new(),
    };
    Step {
        batch: Batch {
            requests: (0..n).map(row).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        },
        pages,
    }
}

/// The values of the step's leaves: each row's token, its position and its sampling settings.
pub(crate) fn leaf_values(s: &Step) -> Vec<LeafValue> {
    let mut out = vec![];
    for r in &s.batch.requests {
        for i in 0..r.count {
            for (k, elems) in [vec![100 + i as i64], vec![(r.old + i) as i64], vec![7; 7]]
                .into_iter()
                .enumerate()
            {
                out.push(value(r.first + i, k as u64, elems));
            }
        }
    }
    out
}

pub(crate) fn table_state() -> TableState {
    TableState::open(BlockTable::open(POOL, ROWS, WIDTH).into_iter().collect())
}

/// The table has an update plan for each length of a run, whose first word (the plan's second
/// parameter) is anywhere from which the run stays in the table.
#[test]
fn the_table_is_the_plans() -> Result<(), String> {
    let p = plans(1)?;
    for rows in run_lengths(ROWS as u64) {
        let role = PlanRole::Update {
            table: "table".into(),
            rows,
        };
        let update = p
            .plans
            .iter()
            .position(|o| o.role == role)
            .ok_or(format!("no update plan of {rows} rows"))?;
        let last = (ROWS - rows as usize) * WIDTH;
        assert_eq!(
            p.deployment.plans[update].frame.params[1],
            (0, last as i64),
            "{rows} rows"
        );
    }
    Ok(())
}

/// Why the step with the fed words `fed` is refused against `table_state`.
fn refused(
    o: &PlanRecords<'_>,
    s: &Step,
    fed: &[FedToken<'_>],
    table_state: &TableState,
) -> Option<StepInvocationsFault> {
    let g = Given {
        pages: &listed(ROWS, &s.pages),
        values: &leaf_values(s),
        fed,
        feed: None,
    };
    o.build(&InvocationKeys::Tokens(&s.batch), &g, vec![], table_state)
        .err()
        .map(|e| e.0)
}

/// The plan's kernels read the table on the GPU. Without one they would read what lies there.
#[test]
fn a_plan_that_reads_a_table_needs_one() -> Result<(), String> {
    let o = open()?;
    let s = step(&o, 3, 40, 1);
    assert_eq!(refused(&o, &s, KNOWN, &table_state()), None);
    assert_eq!(
        refused(&o, &s, KNOWN, &TableState::open(vec![])),
        Some(StepInvocationsFault::NoTable)
    );
    let small = TableState::open(BlockTable::open(3, ROWS, WIDTH).into_iter().collect());
    assert_eq!(
        refused(&o, &s, KNOWN, &small),
        Some(StepInvocationsFault::Pages(0)),
        "a page outside the pool"
    );
    Ok(())
}

/// A word that is still the output of an earlier step, on the GPU only, is no word for a plan
/// without a feed table.
#[test]
fn a_token_that_only_the_gpu_has_is_refused() -> Result<(), String> {
    let o = open()?;
    let s = step(&o, 3, 40, 1);
    let fed = [FedToken::Known(&[5, 0, 0, 0]), FedToken::FromStep(77)];
    assert_eq!(
        refused(&o, &s, &fed, &table_state()),
        Some(StepInvocationsFault::Unmet(StepFault::FromStep(77)))
    );
    Ok(())
}
