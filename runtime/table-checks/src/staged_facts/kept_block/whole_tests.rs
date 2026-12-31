//! Tests that a value as large as an image goes into a record's block whole: by one column, from
//! the memory where the request keeps it.
use super::super::owned_rows::OwnedStores;
use super::super::record_states::UnitWordsByStore;
use super::super::record_write_runs::RunsWritePlan;
use super::super::record_writer::{ConstWriteSpec, LeafWriteSpec, PlanBlockWriter};
use super::super::rows_most::counted;
use super::block::ColumnContent;
use super::kept::{BlockColumns, ReusedBlock};
use super::listed::ListedBatch;
use super::room::has_room;
use super::rows::RequestInputWords;
use super::writer::PluginTableWriter;
use crate::batch::{Batch, BatchEntry, OutputSteps};
use coral_graph_ir::data::NodeIdData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_spec::model::value::WordKindData;
use coral_spec::model::value::WordKindData::{I32, U32, U8};
use std::time::Instant;
use vstd::prelude::Ghost;

/// The plan has no writer of its own.
const NO_WRITER: Option<PluginTableWriter<NoWriter>> = None;

/// The bytes of an image: 896 x 896 pixels of three colours.
const IMAGE: usize = 2_408_448;

/// A plan whose block is a constant word and one client input of `rows` rows with `n` elements of
/// `kind`.
fn writer(n: usize, kind: WordKindData, items: usize) -> PlanBlockWriter {
    let width = if matches!(kind, U8) { 1 } else { 4 };
    let item_bytes = n * width;
    let leaf = LeafWriteSpec {
        fact_index: 0,
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        part_start: 0,
        base_off: 0,
        row_stride: item_bytes,
        elem_stride: width,
        elem_count: n,
        kind,
        picked_only: false,
        span_start: 4,
        span_end: 4 + items * item_bytes,
    };
    PlanBlockWriter {
        block_len: 4 + items * item_bytes,
        part_starts: vec![],
        cells_plans: vec![],
        picks_plan: None,
        feed_plan: None,
        aux_inputs_plan: None,
        groups_plan: vec![],
        lens_before_plan: vec![],
        states_plan: vec![],
        beside_plan: vec![],
        runs_plan: RunsWritePlan {
            lists: vec![],
            tables: vec![],
        },
        leaves_plan: vec![leaf],
        windows_plan: vec![],
        consts_plan: vec![ConstWriteSpec {
            at: 0,
            kind: I32,
            value: -3,
        }],
    }
}

/// A record of one batched request with `steps` tokens.
fn batch(steps: usize) -> Batch {
    let request = BatchEntry {
        first: 9,
        count: steps,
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

/// Writes the block of a record of `steps` tokens whose input is `run`, over what `kept` has.
/// `false`: the step has no room.
fn write(
    w: &PlanBlockWriter,
    p: &BlockColumns,
    kept: &mut ReusedBlock,
    steps: usize,
    run: RequestInputWords<'_>,
) -> bool {
    let (b, words, runs) = (batch(steps), UnitWordsByStore::new(), [run]);
    let batch = ListedBatch::of(
        &b,
        &[],
        &words,
        (None, &[]),
        &w.leaves_plan,
        (&runs, None),
        Ghost::assume_new(),
    );
    let most = counted(&b.requests);
    let room = has_room(
        &batch,
        &p.tables,
        p.tables.len(),
        &most,
        &OwnedStores {
            pages: &[],
            units: 0,
        },
    );
    if room {
        kept.write_record(p, &NO_WRITER, &batch);
    }
    room
}

#[test]
fn an_image_goes_in_whole_by_one_column() {
    let w = writer(IMAGE, U8, 1);
    let start = Instant::now();
    let p = BlockColumns::open(&w).expect("the plan's tables");
    let opened = start.elapsed();
    assert_eq!(p.tables.len(), 2, "one column for the image, and the word");
    assert_eq!(
        p.tables
            .iter()
            .filter(|t| matches!(t.what, ColumnContent::Whole(0, IMAGE)))
            .count(),
        1
    );
    let mut kept = ReusedBlock::of(&p, &NO_WRITER);
    // Two images, one after the other: nothing of the first is left.
    for seed in [1u32, 7] {
        let image: Vec<u8> = (0..IMAGE as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed) >> 24) as u8)
            .collect();
        let start = Instant::now();
        let run = RequestInputWords::Value(&image, U8);
        assert!(run.check_covers_and_fits(U8, 1, IMAGE) && write(&w, &p, &mut kept, 1, run));
        println!(
            "{IMAGE} bytes: opened in {opened:?}, a record written in {:?}",
            start.elapsed()
        );
        assert_eq!(&kept.bytes()[..4], &(-3i32).to_le_bytes());
        assert!(
            kept.bytes()[4..] == image[..],
            "the bytes of the image, whole and in their order"
        );
    }
}

#[test]
fn a_value_that_is_not_the_inputs_is_no_run_of_it() {
    let bytes = [1u8; 64];
    assert!(
        RequestInputWords::Value(&bytes, U8).check_covers_and_fits(U8, 1, 64)
            && RequestInputWords::Value(&bytes, U32).check_covers_and_fits(U32, 1, 16)
    );
    assert!(
        !RequestInputWords::Value(&bytes, U8).check_covers_and_fits(U8, 1, 63),
        "one byte too many"
    );
    assert!(
        !RequestInputWords::Value(&bytes, U8).check_covers_and_fits(U8, 1, 65),
        "one too few"
    );
    assert!(
        !RequestInputWords::Value(&bytes, U8).check_covers_and_fits(U32, 1, 16),
        "of another number format"
    );
    assert!(
        !RequestInputWords::Value(&bytes[..63], U32).check_covers_and_fits(U32, 1, 15),
        "a word cut short"
    );
}

#[test]
fn a_whole_input_takes_one_step_alone() {
    let (w, bytes) = (writer(64, U8, 1), [5u8; 64]);
    let p = BlockColumns::open(&w).expect("the plan's tables");
    let mut kept = ReusedBlock::of(&p, &NO_WRITER);
    assert!(
        !write(&w, &p, &mut kept, 2, RequestInputWords::Value(&bytes, U8)),
        "two steps for the one row"
    );
    assert!(write(
        &w,
        &p,
        &mut kept,
        1,
        RequestInputWords::Value(&bytes, U8)
    ));
}

/// An input with few elements, such as a text plan's, has a column for each element, and so has an
/// input with several rows.
#[test]
fn any_other_input_has_a_column_an_element() {
    for (n, kind, items) in [
        (1, I32, 1),
        (1, I32, 512),
        (7, U32, 1),
        (7, U32, 16),
        (8, U32, 2),
    ] {
        let p = BlockColumns::open(&writer(n, kind, items)).expect("the plan's tables");
        assert_eq!(
            p.tables
                .iter()
                .filter(|t| matches!(t.what, ColumnContent::Leaf(0, false, _)))
                .count(),
            n
        );
        assert!(!p
            .tables
            .iter()
            .any(|t| matches!(t.what, ColumnContent::Whole(..))));
    }
}
