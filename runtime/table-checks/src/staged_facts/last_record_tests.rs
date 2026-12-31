//! Tests of the block of a record of one request: what is written for its input and for its one
//! step, and what is refused by name. Refused are a missing value, a plan whose places need a
//! batch, parts that do not cover the block, a wrong word, and a batch of tokens.
use super::cell_tests::{batch, plan, entry, BLOCK};
use super::elems::Elems;
use super::last_record::{check_one_request_record, write_block, InvocationInputs};
use super::leaves::LeafValue;
use super::opened::{open_plan, OpenedPlan};
use super::record_check::{InboxPart, InvocationFault, InvocationPlaces, StoreCells};
use super::record_keys::{OneRequestEntry, InvocationKeys};
use super::record_leaves::LeafInputs;
use super::record_states::{StoreTableSet, StoreTables, UnitWordsByStore};
use super::record_write_runs::RunsWritePlan;
use super::record_writer::{ConstWriteSpec, LeafWriteSpec, PlanBlockWriter, WriteFault};
use coral_collections::ragged::Ragged;
use coral_graph_ir::data::{GraphData, PaddingSpecData, NodeIdData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
use coral_spec::model::value::WordKindData::{I32, I64};
use vstd::prelude::Ghost;

/// A plan with no entry fact, opened: no client leaf to judge.
pub(super) fn no_leaves() -> OpenedPlan {
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let graph = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: hist,
    };
    open_plan(&[], &graph, &[], Ghost::assume_new()).expect("an empty entry opens")
}

/// The record that takes in an input of three rows as steps 40 to 42, or, without `takes_input`, a
/// record of the one step 40.
fn request(takes_input: bool) -> OneRequestEntry {
    OneRequestEntry {
        first: 40,
        input_tokens: 3,
        takes_input,
        back: None,
        den: Ghost::assume_new(),
        load: Ghost::assume_new(),
    }
}

fn node(base: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub: 0,
    }
}

fn value(step: usize, x: i64) -> LeafValue {
    LeafValue {
        step,
        node: node(5),
        elems: Elems::one(x),
    }
}

/// A leaf of `rows` rows of one 64-bit word, from the block's first byte on.
fn leaf(items: usize) -> LeafWriteSpec {
    LeafWriteSpec {
        fact_index: 5,
        node: node(5),
        part_start: 0,
        base_off: 0,
        row_stride: 8,
        elem_stride: 8,
        elem_count: 1,
        kind: I64,
        picked_only: false,
        span_start: 0,
        span_end: 8 * items,
    }
}

/// `n` bytes with the leaf `s` and, in the last word, the number 9.
fn written(
    n: usize,
    s: LeafWriteSpec,
    last: &OneRequestEntry,
    values: &[LeafValue],
) -> Result<Vec<u8>, WriteFault> {
    let w = PlanBlockWriter {
        block_len: n,
        part_starts: vec![],
        cells_plans: vec![],
        picks_plan: None,
        feed_plan: None,
        aux_inputs_plan: None,
        states_plan: vec![],
        runs_plan: RunsWritePlan {
            lists: vec![],
            tables: vec![],
        },
        beside_plan: vec![],
        leaves_plan: vec![s],
        windows_plan: vec![],
        groups_plan: vec![],
        lens_before_plan: vec![],
        consts_plan: vec![ConstWriteSpec {
            at: n - 4,
            kind: I32,
            value: 9,
        }],
    };
    let opened = no_leaves();
    let leaves = LeafInputs {
        facts: &[],
        opened: &opened,
        at: &[],
        runs: &[],
        late: &[],
        values,
        env: Ghost::assume_new(),
        cx: Ghost::assume_new(),
    };
    // What the buffer held before does not matter.
    write_block(last, &leaves, &w, vec![0xff; 3]).map_err(|e| e.0)
}

#[test]
fn the_input_or_the_one_step_is_written_and_the_constant_word() {
    let values = [value(40, -7), value(41, 8), value(42, 1 << 40)];
    let end = [0, 0, 0, 0, 9, 0, 0, 0];
    let input = written(40, leaf(4), &request(true), &values).expect("the input fits");
    assert_eq!(
        input,
        [
            [-7i64, 8, 1 << 40, 0].map(i64::to_le_bytes).concat(),
            end.to_vec()
        ]
        .concat()
    );
    let step = written(40, leaf(4), &request(false), &values).expect("the step fits");
    assert_eq!(
        step,
        [
            [-7i64, 0, 0, 0].map(i64::to_le_bytes).concat(),
            end.to_vec()
        ]
        .concat()
    );
    // The input gives no output, and the one step gives one.
    let picked = || LeafWriteSpec {
        picked_only: true,
        ..leaf(4)
    };
    assert_eq!(
        written(40, picked(), &request(true), &values).expect("no output")[..32],
        [0; 32]
    );
    assert_eq!(written(40, picked(), &request(false), &values), Ok(step));
}

#[test]
fn what_cannot_be_written_is_refused_at_its_row() {
    let values = |n: usize| (40..40 + n).map(|s| value(s, 1)).collect::<Vec<_>>();
    let run = |s, values: &[LeafValue]| written(40, s, &request(true), values).map(|_| ());
    assert_eq!(run(leaf(3), &values(3)), Ok(()));
    assert_eq!(
        run(leaf(3), &values(2)),
        Err(WriteFault::Value { fact: 5, item: 2 })
    );
    let mut long = values(3);
    long[1].elems = Elems::List(vec![1, 2]);
    assert_eq!(
        run(leaf(3), &long),
        Err(WriteFault::Value { fact: 5, item: 1 })
    );
    assert_eq!(
        run(
            LeafWriteSpec {
                node: node(6),
                ..leaf(3)
            },
            &values(3)
        ),
        Err(WriteFault::Value { fact: 5, item: 0 })
    );
    assert_eq!(
        run(leaf(2), &values(3)),
        Err(WriteFault::NoRoom),
        "a row more than the plan has room for"
    );
}

/// The places of a plan with nothing in its block but `parts`.
fn places(parts: Vec<InboxPart>) -> InvocationPlaces {
    InvocationPlaces {
        parts,
        cells: vec![],
        picks: None,
        gives: true,
        every_step: false,
        aux_inputs: None,
        requests_param: None,
        picks_param: None,
        feed: None,
        recurrent_states: vec![],
        copies: Ragged::new(),
    }
}

fn check(
    places: &InvocationPlaces,
    keys: &InvocationKeys<'_>,
    bytes: Vec<u8>,
) -> Result<(), InvocationFault> {
    let opened = no_leaves();
    let leaves = LeafInputs {
        facts: &[],
        opened: &opened,
        at: &[],
        runs: &[],
        late: &[],
        values: &[],
        env: Ghost::assume_new(),
        cx: Ghost::assume_new(),
    };
    let given = InvocationInputs {
        feed: None,
        recurrent_states: &UnitWordsByStore::new(),
        aux_inputs: &[],
    };
    check_one_request_record(places, keys, &[], given, bytes, &[], &leaves)
        .map(|_| ())
        .map_err(|e| e.0)
}

/// **A record of one request has no batch to compare a table with.** A plan with a table of pages,
/// or with a store that keeps a value for each request, refuses it. A store that the library lists
/// and the plan does not have asks nothing. A plan that hands each row to the host refuses a record
/// that gives no output.
#[test]
fn a_plan_whose_places_need_a_batch_is_refused() {
    let (input, step) = (request(true), request(false));
    let (input, step) = (InvocationKeys::Last(&input), InvocationKeys::Last(&step));
    assert_eq!(check(&places(vec![]), &input, vec![]), Ok(()));
    let cells = vec![StoreCells {
        at: plan(4, 12),
        blocks: vec![BufferIx(40)],
    }];
    assert_eq!(
        check(
            &InvocationPlaces {
                cells,
                ..places(vec![])
            },
            &input,
            vec![]
        ),
        Err(InvocationFault::Keys)
    );
    let every = InvocationPlaces {
        every_step: true,
        ..places(vec![])
    };
    assert_eq!(
        (check(&every, &input, vec![]), check(&every, &step, vec![])),
        (Err(InvocationFault::Keys), Ok(()))
    );
    let at = |at| TableAt { buf: BLOCK.0, at };
    let kind: WordKindData = I32;
    let inbox = StoreTableSet {
        from: at(0),
        to: at(4),
        has: at(8),
        cell: None,
        kind,
        has_kind: kind,
        requests: 4,
        keeps: 1,
        cut: None,
    };
    let tables = StoreTables {
        inbox,
        live: 0,
        starts: None,
        pieces: false,
    };
    let with = |recurrent_states| InvocationPlaces {
        recurrent_states,
        ..places(vec![])
    };
    assert_eq!(check(&with(vec![None, None]), &input, vec![]), Ok(()));
    assert_eq!(
        check(&with(vec![None, Some(tables)]), &input, vec![]),
        Err(InvocationFault::Keys)
    );
}

/// The block of a batch is written right and is not checked here.
#[test]
fn a_batch_of_token_rows_is_refused() {
    let given = batch(vec![entry(4, 1)]);
    assert_eq!(
        check(&places(vec![]), &InvocationKeys::Tokens(&given), vec![]),
        Err(InvocationFault::Keys)
    );
}

#[test]
fn parts_that_do_not_cover_the_block_and_a_part_that_nobody_reads_are_refused() {
    let last = request(true);
    let part = |buffer: u64, start: usize, end: usize| InboxPart {
        buffer: BufferIx(buffer),
        start,
        end,
    };
    for parts in [
        vec![],
        vec![part(1, 0, 15)],
        vec![part(1, 0, 17)],
        vec![part(1, 1, 16)],
        vec![part(1, 0, 8), part(2, 9, 16)],
        vec![part(1, 0, 9), part(2, 8, 16)],
        // Two parts of one buffer: each would lie at the buffer's first byte.
        vec![part(1, 0, 8), part(1, 8, 16)],
    ] {
        assert_eq!(
            check(&places(parts), &InvocationKeys::Last(&last), vec![0; 16]),
            Err(InvocationFault::Parts)
        );
    }
    let two = places(vec![part(1, 0, 8), part(2, 8, 16)]);
    assert_eq!(
        check(&two, &InvocationKeys::Last(&last), vec![0; 16]),
        Err(InvocationFault::Unjudged(0))
    );
}
