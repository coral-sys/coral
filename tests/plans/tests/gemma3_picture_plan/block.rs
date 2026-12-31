//! **The encoder's plan opened as a session opens it, up to the writer of its records' blocks**, on
//! the plans alone: its parameters, its tables and the leaf that takes the picture, and how long
//! verified startup of the writer takes.
use crate::records::{key_parts, listed, table, value, Given, PlanRecords};
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::kept_block::kept::{BlockColumns, ReusedBlock};
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::kept_block::block::ColumnContent;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::kept_block::writer::PluginTableWriter;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_planner_lm::plan::{PlanRole, PARAMS};
use coral_plan_ir::data::AffineData;
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::picture_plan::{
    model, plans, with_layers, LeafNamed, TextBeside, ONE, WITH_PICTURES,
};
use std::collections::BTreeSet;
use coral_spec::model::value::WordKindData::U8;
use std::time::Instant;
use vstd::prelude::Ghost;

/// **A row's place stands in one table for both stores of pages**: the plans for a record with a
/// picture have two layers, one over each store, and on each card both name their queries by the
/// same two tables. A session writes one of each and refuses a plan with two.
#[test]
fn a_rows_place_stands_in_one_table_for_both_stores() -> Result<(), String> {
    let m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let p = plans(&m, PAGES)?;
    let mut asked = 0;
    for (q, _) in p
        .plans
        .iter()
        .enumerate()
        .filter(|(_, o)| matches!(o.role, PlanRole::Using(_)))
    {
        let ports = p.deployment.plans[q]
            .units
            .iter()
            .flat_map(|u| &u.binding.inputs);
        let word = |a: &AffineData| {
            if let [(1, w)] = &a.words[..] {
                Some((w.buffer.0, w.index.constant))
            } else {
                None
            }
        };
        let named: Vec<_> = ports
            .filter(|t| t.pin.is_none())
            .filter_map(|t| Some((word(&t.group)?, word(&t.index)?)))
            .collect();
        assert_eq!(named.len(), 4, "two layers on two cards: {named:?}");
        let tables: BTreeSet<_> = named.into_iter().collect();
        assert_eq!(tables.len(), 2, "one pair a card: {tables:?}");
        asked += 1;
    }
    assert_eq!(
        asked,
        WITH_PICTURES.len(),
        "the classes of a record with a picture"
    );
    Ok(())
}

/// The bytes of a picture.
const PIXELS: usize = 2_408_448;

#[test]
fn the_encoders_plan_has_a_writer() -> Result<(), String> {
    let m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let p = plans(&m, PAGES)?;
    let q = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Value(ONE))
        .ok_or("no plan")?;
    let keys = key_parts(&p.deployment)?;
    let start = Instant::now();
    let o = PlanRecords::open(&p.deployment, &keys, q, InvocationKind::TakesValue)?;
    println!(
        "the plan opens in {:?}; its parameters {:?}, its block {} bytes",
        start.elapsed(),
        o.params.names,
        o.writer.block_len
    );
    assert_eq!(
        o.params.names.buffer_part,
        PARAMS.len() as u64 + 1,
        "the unit"
    );
    let [leaf] = &o.writer.leaves_plan[..] else {
        return Err(format!("{} leaves", o.writer.leaves_plan.len()));
    };
    assert_eq!(
        (leaf.node.base.0, leaf.elem_count, leaf.elem_stride),
        (m.vision.picture.0, PIXELS, 1)
    );
    let start = Instant::now();
    let columns = BlockColumns::open(&o.writer).ok_or("a table that no column says")?;
    println!(
        "its {} columns in {:?}",
        columns.tables.len(),
        start.elapsed()
    );
    let start = Instant::now();
    let block = ReusedBlock::of(&columns, &None::<PluginTableWriter<NoWriter>>);
    println!(
        "its block of {} bytes in {:?}",
        block.bytes().len(),
        start.elapsed()
    );
    Ok(())
}

/// The batch of a value's record: one step, which gives nothing out.
fn one_step(first: usize) -> Batch {
    let request = BatchEntry {
        first,
        count: 1,
        old: 0,
        gives: OutputSteps::none(),
        way: None,
        chain: Ghost::assume_new(),
    };
    Batch {
        requests: vec![request],
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    }
}

/// **A record of the encoder's plan is built, and the picture's bytes stand in its block whole**,
/// by one column. A picture with one byte too few is no run of the leaf, and a record of two steps
/// is refused.
#[test]
fn a_picture_goes_into_the_encoders_block_whole() -> Result<(), String> {
    let m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let p = plans(&m, PAGES)?;
    let q = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Value(ONE))
        .ok_or("no plan")?;
    let keys = key_parts(&p.deployment)?;
    let o = PlanRecords::open(&p.deployment, &keys, q, InvocationKind::TakesValue)?;
    let columns = BlockColumns::open(&o.writer).ok_or("a table that no column says")?;
    assert_eq!(
        columns
            .tables
            .iter()
            .filter(|t| matches!(t.what, ColumnContent::Whole(0, PIXELS)))
            .count(),
        1
    );
    assert!(
        columns.tables.len() < 10,
        "{} columns",
        columns.tables.len()
    );
    let (state, none) = (table(1), listed(0, &[]));
    let of = |bytes: &[u8]| {
        [value(
            9,
            m.vision.picture.0,
            bytes.iter().map(|b| i64::from(*b)).collect(),
        )]
    };
    // Two pictures, one after the other: nothing of the first is left.
    for seed in [3u32, 11] {
        let pixels: Vec<u8> = (0..PIXELS as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed) >> 24) as u8)
            .collect();
        let (batch, values) = (one_step(9), of(&pixels));
        let given = Given {
            pages: &none,
            values: &values,
            fed: &[],
            feed: None,
        };
        let start = Instant::now();
        let block = o
            .written(&InvocationKeys::Tokens(&batch), &given, &state)
            .map_err(|e| format!("{e:?}"))?;
        println!("two records and their lists in {:?}", start.elapsed());
        let at = o.writer.leaves_plan[0].span_start;
        assert!(
            block[at..at + PIXELS] == pixels[..],
            "the picture's bytes, whole and in their order"
        );
        // Whoever gives the run asks it, as the session does before it builds: the writer takes a
        // run that fits.
        let kind = o.writer.leaves_plan[0].kind;
        assert!(
            RequestInputWords::Value(&pixels, U8).check_covers_and_fits(kind, 1, PIXELS),
            "the picture is a run of the leaf"
        );
        assert!(
            !RequestInputWords::Value(&pixels[1..], U8).check_covers_and_fits(kind, 1, PIXELS),
            "a byte too few"
        );
        let mut two = one_step(9);
        two.requests[0].count = 2;
        assert!(
            o.written(&InvocationKeys::Tokens(&two), &given, &state)
                .is_err(),
            "two steps"
        );
    }
    Ok(())
}
