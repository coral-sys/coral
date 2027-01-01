//! **A step that does not meet its plan is refused by the question that said no**
//! (`written::block::ready`), with the batched request that is the reason where it is one row's: so
//! that request alone need end. Llama 3.1 8B on one GPU, its plan with pieces of prompts.
use crate::records::{
    back, in_one, key_parts, listed, value, Given, PlanRecords, KNOWN, PLACE, SETTINGS, TABLE_ROWS,
    TOKEN,
};
use coral_runtime_execution::session::control::FedToken;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilder;
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
use coral_runtime_table_checks::staged_facts::record_group::CheckedStep;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUploads;
use coral_runtime_table_checks::staged_facts::written::block::{open_written, ready, PlanBlockProof};
use coral_runtime_table_checks::staged_facts::written::rows_give::{PageMarks, StepFault};
use coral_plan_dataflow::block_table::NoTable;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::PluginBlockTable;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::llama::{pages, plans};
use vstd::prelude::Ghost;

/// A row: the steps that its request has, those of the record, and its pages. Its last step gives a
/// token.
type Row = (usize, usize, Vec<u32>);

/// What the plan says of a step of these rows.
fn asked(
    o: &PlanRecords<'_>,
    plan: &PlanBlockProof,
    marks: &mut PageMarks,
    rows: &[Row],
) -> Result<(), StepFault> {
    sized(
        o,
        plan,
        marks,
        rows,
        OwnedPages {
            cells: o.places.cells[0].at.cells,
            pages: pages(1),
            pages_may_leave: false,
        },
    )
}

/// The same, of rows whose pages lie in a store of this size.
fn sized(
    o: &PlanRecords<'_>,
    plan: &PlanBlockProof,
    marks: &mut PageMarks,
    rows: &[Row],
    store: OwnedPages,
) -> Result<(), StepFault> {
    let (mut batch, mut first) = (
        Batch {
            requests: vec![],
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        },
        1,
    );
    for (old, count, _) in rows {
        let gives = OutputSteps::last(*count, *count > 0);
        batch.requests.push(BatchEntry {
            first,
            count: *count,
            old: *old,
            gives,
            way: None,
            chain: Ghost::assume_new(),
        });
        first += count;
    }
    let lists: Vec<_> = rows.iter().map(|r| r.2.clone()).collect();
    let pages = listed(TABLE_ROWS, &lists);
    let g = Given {
        pages: &pages,
        values: &[],
        fed: KNOWN,
        feed: None,
    };
    o.within(o.ranges, &InvocationKeys::Tokens(&batch), &g, |x| {
        let params = x
            .params
            .of(x.keys, &x.most, x.buffer_part, 0)
            .expect("the rows give the plan its parameters");
        let x = CheckedStep {
            owned: OwnedStores {
                pages: &[store],
                units: 0,
            },
            ..*x
        };
        ready(plan, &o.writer, &x, &params, marks)
    })
}

#[test]
fn a_step_is_refused_by_name_and_by_its_row() -> Result<(), String> {
    let p = plans(1)?;
    let keys = key_parts(&p.deployment)?;
    let wide = |(q, x): (usize, &coral_test_plans::read::ReadPlan)| match &x.role {
        PlanRole::Serving(b) if b.tokens >= 2 * b.requests && b.requests >= 3 => Some(q),
        _ => None,
    };
    let q = p
        .plans
        .iter()
        .enumerate()
        .find_map(wide)
        .ok_or("a plan with pieces of prompts")?;
    let o = PlanRecords::open(&p.deployment, &keys, q, InvocationKind::Tokens)?;
    let uploads = BlockUploads {
        contracts: o.contracts,
        list: &o.uploads,
    };
    let names = (&o.params.names, o.params.base.len(), [].as_slice());
    let plan = open_written::<NoWriter>(
        &o.writer,
        &o.places,
        &o.leaves,
        o.entry,
        names,
        &o.at,
        (&uploads, None),
    );
    let plan = plan.map_err(|e| format!("plan {q}: {e:?}"))?;

    let cells = o.places.cells[0].at.cells as usize;
    let longest = usize::try_from(plan.asks.cells[0].most_len).map_err(|e| e.to_string())?;
    // Row 1 writes over the end of a page, row 2 is paused.
    let right: Vec<Row> = vec![
        (3, 1, vec![5]),
        (cells - 1, 2, vec![6, 7]),
        (4, 0, vec![8]),
        (0, 2, vec![9]),
    ];
    let with = |s: usize, row: Row| {
        let mut rows = right.clone();
        rows[s] = row;
        rows
    };
    let long = u32::try_from(longest.div_ceil(cells) + 1).map_err(|e| e.to_string())?;
    // The plan's own range for the count of steps begins at one.
    let none = StepFault::Range(usize::try_from(o.params.names.steps).map_err(|e| e.to_string())?);
    let mut marks = PageMarks::new();
    let planted: [(&str, Vec<Row>, StepFault); 3] = [
        (
            "a request too long",
            with(0, (longest, 1, (100..100 + long).collect())),
            StepFault::Pages {
                store: 0,
                batch_index: 0,
            },
        ),
        ("no row with a step", vec![(4, 0, vec![8])], none),
        ("no row", vec![], none),
    ];
    let mut other = vec![];
    for (what, rows, fault) in planted {
        assert_eq!(
            asked(&o, &plan, &mut marks, &right),
            Ok(()),
            "the right step before: {what}"
        );
        let said = asked(&o, &plan, &mut marks, &rows);
        if said != Err(fault) {
            other.push(format!("{what}: {said:?}, not {fault:?}"));
        }
    }
    assert!(other.is_empty(), "{}", other.join("\n"));
    assert_eq!(
        asked(&o, &plan, &mut marks, &right),
        Ok(()),
        "the right step behind them all"
    );
    // A store of another size than the plan was made for: a page of other cells, a pool with a page
    // more, and one whose old pages may leave.
    let made_for = OwnedPages {
        cells: o.places.cells[0].at.cells,
        pages: pages(1),
        pages_may_leave: false,
    };
    assert_eq!(
        sized(&o, &plan, &mut marks, &right, made_for),
        Ok(()),
        "the plan's own store"
    );
    for (what, other) in [
        (
            "cells",
            OwnedPages {
                cells: made_for.cells / 2,
                ..made_for
            },
        ),
        (
            "pages",
            OwnedPages {
                pages: made_for.pages + 1,
                ..made_for
            },
        ),
        (
            "window",
            OwnedPages {
                pages_may_leave: true,
                ..made_for
            },
        ),
    ] {
        assert_eq!(
            sized(&o, &plan, &mut marks, &right, other),
            Err(StepFault::Room),
            "{what}"
        );
    }
    // The row that is the reason is told where there is one.
    assert_eq!(
        (
            StepFault::Pages {
                store: 0,
                batch_index: 3
            }
            .batch_index(),
            StepFault::NoStep.batch_index()
        ),
        (Some(3), None)
    );
    Ok(())
}

/// A token outside the vocabulary is refused with the row that has it, on the writer's side that
/// the engine keeps (`BlockBuilder`). A token that is to come from a step on the GPU is refused by
/// a plan without a feed table. No block is written, and the next right step is.
#[test]
fn a_value_out_of_its_range_is_refused_with_its_row() -> Result<(), String> {
    let p = plans(1)?;
    let keys = key_parts(&p.deployment)?;
    let several = |(q, x): (usize, &coral_test_plans::read::ReadPlan)| {
        matches!(&x.role, PlanRole::Serving(b) if b.requests >= 3).then_some(q)
    };
    let q = p
        .plans
        .iter()
        .enumerate()
        .find_map(several)
        .ok_or("a plan of three rows")?;
    let o = PlanRecords::open(&p.deployment, &keys, q, InvocationKind::Tokens)?;
    let uploads = BlockUploads {
        contracts: o.contracts,
        list: &o.uploads,
    };
    let names = (&o.params.names, o.params.base.len(), [].as_slice());
    let side = BlockBuilder::open(
        &o.writer,
        &o.places,
        &o.leaves,
        o.entry,
        names,
        &o.at,
        (&uploads, None, None::<PluginBlockTable<NoTable>>),
    );
    let (mut side, mut marks) = (
        side.map_err(|e| format!("plan {q}: {e:?}"))?,
        PageMarks::new(),
    );
    let mut step = |tokens: [Option<i64>; 3], fed: &[FedToken<'_>]| {
        let row = |first| BatchEntry {
            first,
            count: 1,
            old: 0,
            gives: OutputSteps::last(1, true),
            way: None,
            chain: Ghost::assume_new(),
        };
        let batch = Batch {
            requests: vec![row(1), row(2), row(3)],
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        let mut values = vec![];
        for (s, token) in tokens.into_iter().enumerate() {
            values.extend(token.map(|t| value(s + 1, TOKEN, vec![t])));
            values.push(value(s + 1, PLACE, vec![0]));
            values.push(value(s + 1, SETTINGS, vec![0, 0, 1, 0, 0, 0, 0]));
        }
        let lists = [vec![1], vec![2], vec![3]];
        let pages = listed(TABLE_ROWS, &lists);
        let g = Given {
            pages: &pages,
            values: &values,
            fed,
            feed: None,
        };
        let made = o.within(o.ranges, &InvocationKeys::Tokens(&batch), &g, |x| {
            in_one(&mut side, &o.writer, x, &mut marks, q)
        });
        made.map(|c| back(&mut side, c.into_bytes()))
    };
    assert_eq!(step([Some(5), Some(6), Some(7)], KNOWN), Ok(()));
    let said = step([Some(5), Some(128_256), Some(7)], KNOWN);
    assert!(
        matches!(
            said,
            Err(StepFault::Value {
                batch_index: Some(1),
                ..
            })
        ),
        "{said:?}"
    );
    let said = step([Some(5), Some(6), Some(-1)], KNOWN);
    assert!(
        matches!(
            said,
            Err(StepFault::Value {
                batch_index: Some(2),
                ..
            })
        ),
        "{said:?}"
    );
    // A token that the host has not read yet: this plan has no feed table, which the GPU would read
    // it from.
    let said = step(
        [Some(5), Some(6), Some(7)],
        &[FedToken::Known(&[7, 0, 0, 0]), FedToken::FromStep(2)],
    );
    assert_eq!(said, Err(StepFault::FromStep(2)));
    assert_eq!(step([Some(5), Some(6), Some(7)], KNOWN), Ok(()));
    Ok(())
}
