//! **What the batcher deals out by a plan's lists, the plan's writer has room for.** The batcher
//! keeps to the places of the groups' list (`keep_to_groups`), and the writer of the block counts
//! the entries again and refuses a step with more (`has_room`). Here the writer is asked of each
//! step, as it was dealt and as it was cut.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_requests::RowListsWire;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::staged_facts::kept_block::entries::EntryList;
use coral_runtime_table_checks::staged_facts::kept_block::kept::BlockColumns;
use coral_runtime_table_checks::staged_facts::kept_block::listed::ListedBatch;
use coral_runtime_table_checks::staged_facts::kept_block::room::{has_room, list_without_room};
use coral_runtime_table_checks::staged_facts::kept_block::step_words::StepWord;
use coral_runtime_table_checks::staged_facts::owned_rows::OwnedStores;
use coral_runtime_table_checks::staged_facts::record_numbers::{NumberWord, NumbersPlan};
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::record_write_runs::RunsWritePlan;
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_runtime_table_checks::staged_facts::row_lists::row_lists;
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use coral_server_scheduling_policy::active_requests::{keep_to_groups, RequestAsk};
use coral_server_scheduling_policy::Knobs;
use coral_spec::model::value::WordKindData::I32;
use vstd::prelude::Ghost;

/// The most rows and requests of V4's largest step.
const ROWS: u32 = 1_024;
const REQUESTS: u32 = 32;

/// The tables of V4's groups, and nothing else.
fn writer() -> PlanBlockWriter {
    let (rows, small, groups) = (256, 1, 6);
    let mut at = 0;
    let mut table = |words: u32, what| {
        let x = NumbersPlan {
            at,
            kind: I32,
            words,
            what,
        };
        at += 4 * words as usize;
        x
    };
    let numbers_plan = vec![
        table(groups, NumberWord::List(EntryList::Groups(rows, small))),
        table(REQUESTS, NumberWord::List(EntryList::Small(small))),
        table(ROWS, NumberWord::Step(StepWord::Seat(rows, small, groups))),
        table(ROWS, NumberWord::Step(StepWord::Front(rows, small))),
    ];
    PlanBlockWriter {
        block_len: at,
        part_starts: vec![],
        cells_plans: vec![],
        picks_plan: None,
        feed_plan: None,
        aux_inputs_plan: None,
        groups_plan: vec![],
        numbers_plan,
        states_plan: vec![],
        beside_plan: vec![],
        runs_plan: RunsWritePlan {
            lists: vec![],
            tables: vec![],
        },
        leaves_plan: vec![],
        windows_plan: vec![],
        consts_plan: vec![],
    }
}

/// The list that has too few places for a step of requests with so many rows, by its places.
/// `None`: the writer has room for the step.
fn short(tables: &BlockColumns, rows: &[u32]) -> Option<usize> {
    let entry = |count: &u32| BatchEntry {
        first: 70,
        count: *count as usize,
        old: 70,
        gives: OutputSteps::none(),
        way: None,
        chain: Ghost::assume_new(),
    };
    let batch = Batch {
        requests: rows.iter().filter(|n| **n > 0).map(entry).collect(),
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    };
    let mut most = BatchNumbers {
        requests: batch.requests.len(),
        ..BatchNumbers::none()
    };
    batch
        .requests
        .iter()
        .for_each(|r| most.add(r, Ghost::assume_new()));
    let words = UnitWordsByStore::new();
    let none = (None, [].as_slice());
    let listed = ListedBatch::of(
        &batch,
        &[],
        &words,
        none,
        &[],
        (&[], None),
        Ghost::assume_new(),
    );
    let stores = OwnedStores {
        pages: &[],
        units: 0,
    };
    let ts = &tables.tables;
    if has_room(&listed, ts, ts.len(), &most, &stores) {
        return None;
    }
    Some(list_without_room(&listed, ts, &most, &stores).expect("the list that is full"))
}

/// Steps of at most `ROWS` rows and `REQUESTS` requests: two that a batcher without the rule dealt
/// out, and many by dice.
fn steps() -> Vec<Vec<u32>> {
    let ones = |many: usize, rest: &[u32]| [&vec![1; many], rest].concat();
    let mut all = vec![
        ones(9, &[255, 55, 327, 1, 7, 281, 89]),
        ones(3, &[82, 19, 121, 799]),
        vec![ROWS],
        ones(31, &[993]),
        // At the edge: 32 requests of one row, six groups, and a seventh of two rows.
        ones(32, &[]),
        vec![2; 6],
        vec![2; 7],
        vec![257, 257, 257, 1],
        vec![257, 257, 257, 2],
    ];
    let mut dice = 7u32;
    let mut below = |n: u32| {
        dice = dice.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (dice >> 8) % n
    };
    for _ in 0..2_000 {
        let mut left = ROWS;
        let many = 1 + below(REQUESTS);
        let step = (0..many)
            .map(|s| {
                let room = left - (many - 1 - s);
                let most = [1, 2, 40, 300, room][below(5) as usize].min(room);
                let rows = 1 + below(most);
                left -= rows;
                rows
            })
            .collect();
        all.push(step);
    }
    all
}

/// What a batcher that goes by `l` makes of a step. Each request is in the middle of a long prompt.
fn cut(l: &RowListsWire, dealt: &[u32]) -> Vec<u32> {
    let knobs = Knobs {
        chunk: ROWS,
        page: 256,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 1,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 1 << 19,
        pages: 1 << 12,
        window: None,
    };
    let ask = |_: usize| RequestAsk {
        runs: true,
        at: 70,
        len: 40_000,
        ..RequestAsk::default()
    };
    let mut kept = dealt.to_vec();
    keep_to_groups(l, &mut kept, ask, knobs);
    kept
}

/// The plan's tables, and its lists as a session tells them to the batcher.
fn opened() -> (BlockColumns, RowListsWire) {
    let w = writer();
    let lists = row_lists(&w.numbers_plan)
        .expect("lists that go together")
        .expect("the groups");
    let told = RowListsWire {
        groups: lists.groups,
        rows: lists.rows,
        small: lists.small,
        small_requests: lists.small_requests,
    };
    (BlockColumns::open(&w).expect("the plan's tables"), told)
}

/// **The writer refuses no step that the batcher kept to the plan's lists**, and refuses those that
/// need a group more, by the groups' list, if they go as they were dealt.
#[test]
fn a_step_that_was_cut_to_the_lists_has_room() {
    let (tables, told) = opened();
    let (mut over, mut went) = (0, 0);
    for dealt in steps() {
        let kept = cut(&told, &dealt);
        assert_eq!(short(&tables, &kept), None, "{dealt:?} cut to {kept:?}");
        assert!(kept.iter().sum::<u32>() > 0);
        match short(&tables, &dealt) {
            Some(places) => {
                assert_eq!(places, 6, "the groups' list is the one that is full");
                assert_ne!(kept, dealt);
                over += 1;
            }
            None => {
                assert_eq!(kept, dealt, "a step with room is not cut");
                went += 1;
            }
        }
    }
    println!("STEPS {over} dealt with more groups than places, {went} with room");
    assert!(over > 100 && went > 100);
}

/// **A batcher that is told one place too many makes steps that the writer refuses**, by the
/// groups' list and its places. The writer asks for the room before it writes a word
/// (`BlockBuilder::open_block`), so such a step is never launched.
#[test]
fn a_batcher_told_one_place_too_many_is_refused_by_the_list() {
    let (tables, told) = opened();
    let wrong = RowListsWire {
        groups: told.groups + 1,
        ..told
    };
    let full: Vec<usize> = steps()
        .iter()
        .filter_map(|dealt| short(&tables, &cut(&wrong, dealt)))
        .collect();
    println!("STEPS {} refused", full.len());
    assert!(full.len() > 100 && full.iter().all(|places| *places == 6));
    assert_eq!(
        short(&tables, &cut(&wrong, &[2; 7])),
        Some(6),
        "at the edge"
    );
}
