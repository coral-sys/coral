//! The record's tables against the engine's batch: right tables pass, and each way to break one is
//! refused by name.
use super::record_cells::{check_cells, CellCause, CellTables, BatchPages, WindowAt};
use super::StagedTable;
use coral_collections::lent::LentLists;
use crate::batch::{Batch, BatchEntry, OutputSteps};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::paged_read::TableAt;
use vstd::prelude::Ghost;

/// The record's upload block. All three tables lie in it, as in every plan: the starts from word 0,
/// the lengths and the slots after room for the largest start table, each from a word of its own
/// kind.
pub(super) const BLOCK: BufferIx = BufferIx(1);
pub(super) const LENS_AT: u64 = 40;
pub(super) const SLOTS_AT: u64 = 40;
const CELLS: u32 = 4;

pub(super) fn entry(old: usize, count: usize) -> BatchEntry {
    BatchEntry {
        first: 0,
        count,
        old,
        gives: OutputSteps::none(),
        way: None,
        chain: Ghost::assume_new(),
    }
}

pub(super) fn batch(requests: Vec<BatchEntry>) -> Batch {
    Batch {
        requests,
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    }
}

pub(super) fn plan(requests: u32, tokens: u32) -> CellTables {
    CellTables {
        starts: TableAt {
            buf: BLOCK.0,
            at: 0,
        },
        lens: TableAt {
            buf: BLOCK.0,
            at: LENS_AT as i64,
        },
        slots: TableAt {
            buf: BLOCK.0,
            at: SLOTS_AT as i64,
        },
        kind: WordKindData::I32,
        slot_kind: WordKindData::I64,
        requests,
        tokens,
        cells: CELLS,
        window: None,
    }
}

/// The pages of `rows` batched requests: `pages[s]` pages for number `s`, at most `width`.
pub(super) fn pages(requests: usize, width: usize, pages: &[usize]) -> Vec<Vec<u32>> {
    let mut t = vec![vec![]; requests];
    // The batched requests take turns, so the pages of one are not neighbours.
    let turns = (0..width).flat_map(|j| pages.iter().enumerate().filter(move |(_, n)| j < **n));
    (0u32..).zip(turns).for_each(|(u, (s, _))| t[s].push(u));
    t
}

/// The same lists, as the record check takes them.
pub(super) fn listed(pages: &[Vec<u32>]) -> BatchPages<'_> {
    let mut all = LentLists::new();
    pages.iter().for_each(|p| all.push_list(p));
    BatchPages::whole(all)
}

/// What a right layout writes.
#[derive(Clone)]
pub(super) struct Words {
    pub(super) starts: Vec<i32>,
    pub(super) lens: Vec<i32>,
    pub(super) slots: Vec<i64>,
}

pub(super) fn layout(batch: &Batch, u: &BatchPages, t: &CellTables) -> Words {
    let mut w = Words {
        starts: Vec::new(),
        lens: Vec::new(),
        slots: Vec::new(),
    };
    for (s, r) in batch.requests.iter().enumerate() {
        w.starts.push(w.slots.len() as i32);
        w.lens.push((r.old + r.count) as i32);
        for at in r.old..r.old + r.count {
            w.slots.push(
                u.units.list(s)[at / t.cells as usize] as i64 * t.cells as i64
                    + (at % t.cells as usize) as i64,
            );
        }
    }
    w.starts
        .resize(t.requests as usize + 1, w.slots.len() as i32);
    w.lens.resize(t.requests as usize, 0);
    w.slots.resize(t.tokens as usize, -1);
    w
}

fn check(batch: &Batch, u: &BatchPages, t: &CellTables, w: &Words) -> Result<(), (CellCause, u32)> {
    let words = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let (starts, lens) = (words(&w.starts), words(&w.lens));
    let slots: Vec<u8> = w.slots.iter().flat_map(|x| x.to_le_bytes()).collect();
    let tables = [
        StagedTable {
            buffer: BLOCK,
            offset: 8 * SLOTS_AT,
            bytes: &slots,
        },
        StagedTable {
            buffer: BLOCK,
            offset: 0,
            bytes: &starts,
        },
        StagedTable {
            buffer: BLOCK,
            offset: 4 * LENS_AT,
            bytes: &lens,
        },
    ];
    check_cells(batch, u, t, &tables)
}

/// A decode step that starts a page, a prompt chunk over three pages, and a decode step inside a
/// page. Their page lists are leaked, so they live as long as the test runs.
pub(super) fn three() -> (Batch, BatchPages<'static>, CellTables) {
    let batch = batch(vec![entry(4, 1), entry(2, 7), entry(6, 1)]);
    (batch, listed(pages(5, 3, &[2, 3, 2]).leak()), plan(4, 12))
}

/// The answer of the check after one edit of the right words.
fn broken(edit: impl Fn(&mut Words)) -> Result<(), (CellCause, u32)> {
    let (batch, u, t) = three();
    let mut w = layout(&batch, &u, &t);
    edit(&mut w);
    check(&batch, &u, &t, &w)
}

#[test]
fn a_true_layout_passes() {
    assert_eq!(broken(|_| ()), Ok(()));
    let (_, u, t) = three();
    assert_eq!(
        check(&batch(vec![]), &u, &t, &layout(&batch(vec![]), &u, &t)),
        Ok(()),
        "no batched request: every token row is idle"
    );
}

#[test]
fn a_wrong_start_is_refused() {
    assert_eq!(broken(|w| w.starts[1] += 1), Err((CellCause::Start, 1)));
    assert_eq!(
        broken(|w| w.starts[4] = 12),
        Err((CellCause::Start, 4)),
        "the end of the last row"
    );
    assert_eq!(
        broken(|w| w.starts.truncate(4)),
        Err((CellCause::Start, 4)),
        "not staged"
    );
}

#[test]
fn a_wrong_length_is_refused() {
    assert_eq!(broken(|w| w.lens[1] -= 1), Err((CellCause::Length, 1)));
    assert_eq!(
        broken(|w| w.lens[3] = 1),
        Err((CellCause::Length, 3)),
        "a row past the batch has a length"
    );
}

#[test]
fn a_wrong_cell_is_refused() {
    assert_eq!(
        broken(|w| w.slots[0] += 1),
        Err((CellCause::Slot, 0)),
        "one cell late"
    );
    assert_eq!(
        broken(|w| w.slots[3] = w.slots[8]),
        Err((CellCause::Slot, 1)),
        "another row's cell, and one cell twice"
    );
    assert_eq!(
        broken(|w| w.slots[8] = -1),
        Err((CellCause::Slot, 2)),
        "a step that writes nothing"
    );
    assert_eq!(
        broken(|w| w.slots[9] = 0),
        Err((CellCause::Slot, 9)),
        "a token row past the last writes a cell"
    );
}

#[test]
fn numbers_past_the_words_are_refused() {
    let (given, u, t) = three();
    let w = layout(&given, &u, &t);
    assert_eq!(
        check(&batch(vec![entry(usize::MAX, 1)]), &u, &t, &w),
        Err((CellCause::Pages, 0))
    );
    assert_eq!(
        check(&batch(vec![entry(0, usize::MAX)]), &u, &t, &w),
        Err((CellCause::TooMany, 0))
    );
}

#[test]
fn rows_that_do_not_fit_are_refused() {
    let (given, u, t) = three();
    let w = layout(&given, &u, &t);
    let long = batch(vec![entry(4, 1), entry(6, 7), entry(6, 1)]);
    assert_eq!(
        check(&long, &u, &t, &w),
        Err((CellCause::Pages, 1)),
        "steps past the last page"
    );
    assert_eq!(
        check(&given, &u, &CellTables { tokens: 8, ..t }, &w),
        Err((CellCause::TooMany, 2))
    );
    assert_eq!(
        check(&given, &u, &CellTables { requests: 2, ..t }, &w),
        Err((CellCause::TooMany, 0))
    );
    assert_eq!(
        check(&given, &u, &CellTables { requests: 6, ..t }, &w),
        Err((CellCause::TooMany, 0)),
        "more rows than the block table"
    );
}

/// Three tables in one buffer: a right layout is refused if a table is read from another table's
/// first word.
#[test]
fn a_table_is_read_from_its_first_word() {
    let (batch, u, t) = three();
    let w = layout(&batch, &u, &t);
    let at = |at: u64| TableAt {
        buf: BLOCK.0,
        at: at as i64,
    };
    assert_eq!(
        check(&batch, &u, &CellTables { lens: at(0), ..t }, &w),
        Err((CellCause::Length, 0))
    );
    assert_eq!(
        check(
            &batch,
            &u,
            &CellTables {
                starts: at(LENS_AT),
                ..t
            },
            &w
        ),
        Err((CellCause::Start, 0))
    );
    assert_eq!(
        check(&batch, &u, &CellTables { slots: at(0), ..t }, &w),
        Err((CellCause::Slot, 0))
    );
    assert_eq!(
        check(
            &batch,
            &u,
            &CellTables {
                lens: TableAt {
                    buf: BLOCK.0,
                    at: i64::MAX
                },
                ..t
            },
            &w
        ),
        Err((CellCause::Length, 0))
    );
}

/// A place of the batch without a request, and one past the batch: each must say length 0 and no
/// batch tokens. What an earlier request left there is refused.
#[test]
fn a_stale_idle_place_is_refused() {
    let batch = batch(vec![entry(4, 1), entry(0, 0), entry(6, 1)]);
    let lists = pages(4, 3, &[2, 0, 2]);
    let (u, t) = (listed(&lists), plan(4, 4));
    let w = layout(&batch, &u, &t);
    assert_eq!(
        (w.lens.as_slice(), w.starts.as_slice()),
        ([5, 0, 7, 0].as_slice(), [0, 1, 1, 2, 2].as_slice())
    );
    assert_eq!(check(&batch, &u, &t, &w), Ok(()));
    for place in [1, 3] {
        let mut old = w.clone();
        old.lens[place] = 9;
        assert_eq!(
            check(&batch, &u, &t, &old),
            Err((CellCause::Length, place as u32)),
            "an old length"
        );
        let mut old = w.clone();
        old.starts[place + 1] += 1;
        assert_eq!(
            check(&batch, &u, &t, &old),
            Err((CellCause::Start, place as u32 + 1)),
            "a token row"
        );
    }
}

/// A request that sits the record out keeps its length.
#[test]
fn a_waiting_request_keeps_its_length() {
    let batch = batch(vec![entry(4, 1), entry(3, 0)]);
    let lists = pages(4, 3, &[2, 1]);
    let (u, t) = (listed(&lists), plan(4, 4));
    let mut w = layout(&batch, &u, &t);
    assert_eq!((w.lens[1], check(&batch, &u, &t, &w)), (3, Ok(())));
    w.lens[1] = 0;
    assert_eq!(check(&batch, &u, &t, &w), Err((CellCause::Length, 1)));
}

/// Each of two devices has its own tables, and a wrong table on one is refused there.
#[test]
fn a_second_device_with_a_wrong_table_is_refused() {
    let (batch, u, t) = three();
    let first = layout(&batch, &u, &t);
    let mut second = first.clone();
    second.slots[2] += 1;
    assert_eq!(check(&batch, &u, &t, &first), Ok(()));
    assert_eq!(check(&batch, &u, &t, &second), Err((CellCause::Slot, 1)));
}

/// The time of one check, for 32 decode steps and for one prompt chunk of 512 steps.
#[test]
#[ignore = "a measurement"]
fn cost_of_the_cells_check() {
    let decode = batch((0..32).map(|_| entry(2047, 1)).collect());
    let chunk = batch(vec![entry(1536, 512)]);
    for (name, batch, t) in [
        ("32 rows", &decode, plan(32, 32)),
        ("512 steps", &chunk, plan(32, 512)),
    ] {
        let lists = pages(32, 512, &vec![512; batch.requests.len()]);
        let u = listed(&lists);
        let w = layout(batch, &u, &t);
        let bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (starts, lens) = (bytes(&w.starts), bytes(&w.lens));
        let slots: Vec<u8> = w.slots.iter().flat_map(|x| x.to_le_bytes()).collect();
        let tables = [
            StagedTable {
                buffer: BLOCK,
                offset: 8 * SLOTS_AT,
                bytes: &slots,
            },
            StagedTable {
                buffer: BLOCK,
                offset: 0,
                bytes: &starts,
            },
            StagedTable {
                buffer: BLOCK,
                offset: 4 * LENS_AT,
                bytes: &lens,
            },
        ];
        let began = std::time::Instant::now();
        for _ in 0..10_000 {
            assert_eq!(check_cells(batch, &u, &t, &tables), Ok(()));
        }
        println!("{name}: {:.2} us", began.elapsed().as_secs_f64() * 100.0);
    }
}

/// `three` in a store whose old pages may leave: request 1 lists its pages from page 5 on, and
/// request 2 from page 1 on. The words of the first pages lie in a buffer of their own.
fn three_later() -> (Batch, BatchPages<'static>, CellTables) {
    let (mut batch, mut u, mut t) = three();
    batch.requests[1].old += 5 * CELLS as usize;
    batch.requests[2].old += CELLS as usize;
    u.first = vec![0, 5, 1];
    t.window = Some(WindowAt {
        first: TableAt { buf: 9, at: 2 },
        most: 64,
    });
    (batch, u, t)
}

/// The answer of the check for batched requests that list their pages from the first one that `u`
/// says, with the words `firsts` for the first pages.
fn later(
    given: &Batch,
    u: &BatchPages,
    t: &CellTables,
    firsts: &[i32],
) -> Result<(), (CellCause, u32)> {
    later_after(given, u, t, firsts, |_| ())
}

/// `later` after one edit of the right words.
fn later_after(
    given: &Batch,
    u: &BatchPages,
    t: &CellTables,
    firsts: &[i32],
    edit: impl Fn(&mut Words),
) -> Result<(), (CellCause, u32)> {
    // Counted from the first page listed, the batched requests are those of `three`: their slots
    // are the same, and their lengths are longer.
    let shift = |s: usize| u.first.get(s).map_or(0, |f| *f as usize * CELLS as usize);
    let near = batch(
        given
            .requests
            .iter()
            .enumerate()
            .map(|(s, r)| entry(r.old - shift(s), r.count))
            .collect(),
    );
    let mut w = layout(&near, u, t);
    for (s, r) in given.requests.iter().enumerate() {
        w.lens[s] = (r.old + r.count) as i32;
    }
    edit(&mut w);
    let words = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let (starts, lens, firsts) = (words(&w.starts), words(&w.lens), words(firsts));
    let slots: Vec<u8> = w.slots.iter().flat_map(|x| x.to_le_bytes()).collect();
    let tables = [
        StagedTable {
            buffer: BLOCK,
            offset: 8 * SLOTS_AT,
            bytes: &slots,
        },
        StagedTable {
            buffer: BLOCK,
            offset: 0,
            bytes: &starts,
        },
        StagedTable {
            buffer: BLOCK,
            offset: 4 * LENS_AT,
            bytes: &lens,
        },
        StagedTable {
            buffer: BufferIx(9),
            offset: 8,
            bytes: &firsts,
        },
    ];
    check_cells(given, u, t, &tables)
}

/// Batched requests whose old pages left pass with the words of their first pages. They are refused
/// with another word, without one, and in a plan that has no place for it.
#[test]
fn a_row_may_list_its_pages_from_a_later_one() {
    let (batch, u, t) = three_later();
    assert_eq!(later(&batch, &u, &t, &[0, 5, 1, 0]), Ok(()));
    assert_eq!(
        later(&batch, &u, &t, &[0, 4, 1, 0]),
        Err((CellCause::First, 1)),
        "one page too low"
    );
    assert_eq!(
        later(&batch, &u, &t, &[0, 5, 2, 0]),
        Err((CellCause::First, 2)),
        "one page too high"
    );
    assert_eq!(
        later(&batch, &u, &t, &[0, 5, 1, 3]),
        Err((CellCause::First, 3)),
        "a row that the batch leaves empty"
    );
    assert_eq!(
        later(&batch, &u, &t, &[0, 5, 1]),
        Err((CellCause::First, 3)),
        "not staged"
    );
    assert_eq!(
        later(&batch, &u, &CellTables { window: None, ..t }, &[0, 5, 1, 0]),
        Err((CellCause::First, 1))
    );
}

/// **One record, two stores, each with its own slots.** The store that keeps all pages passes with
/// its right words. The other one gave pages of request 1 back: a slot of its own that names such a
/// page is refused, though the first store's slots of the same step are right.
#[test]
fn a_slot_in_a_page_that_was_given_back_is_refused_beside_a_right_store() {
    let (given, u, t) = three_later();
    let all = [2, 5 + 3, 1 + 2];
    let whole = listed(pages(5, 8, &all).leak());
    let every = plan(t.requests, t.tokens);
    let right = layout(&given, &whole, &every);
    assert_eq!(check(&given, &whole, &every, &right), Ok(()));
    let firsts = [0, 5, 1, 0];
    assert_eq!(later(&given, &u, &t, &firsts), Ok(()));
    // Request 1's first new token, at the same place in a page that no request lists any more.
    let free = 1
        + (0..u.units.lists())
            .flat_map(|s| u.units.list(s))
            .max()
            .expect("a page");
    let slot = i64::from(free * CELLS) + 2;
    assert_eq!(
        later_after(&given, &u, &t, &firsts, |w| w.slots[1] = slot),
        Err((CellCause::Slot, 1))
    );
}

/// A request that is longer than the plan's facts about kept pages cover is refused by name, even
/// if its pages hold it.
#[test]
fn a_request_longer_than_the_facts_boxes_is_refused() {
    let (batch, u, t) = three_later();
    let longest = batch
        .requests
        .iter()
        .map(|r| (r.old + r.count) as u32)
        .max()
        .expect("a row");
    let last = batch
        .requests
        .iter()
        .position(|r| (r.old + r.count) as u32 == longest)
        .expect("a row") as u32;
    let at_most = |most| {
        let t = CellTables {
            window: t.window.map(|x| WindowAt { most, ..x }),
            ..t
        };
        later(&batch, &u, &t, &[0, 5, 1, 0])
    };
    assert_eq!(at_most(longest), Ok(()));
    assert_eq!(at_most(longest - 1), Err((CellCause::Long, last)));
}

/// A batched request that starts below its first page, or ends past its last one, does not fit,
/// however large the numbers are.
#[test]
fn a_row_outside_the_pages_that_it_lists_is_refused() {
    let (given, mut u, t) = three_later();
    u.first[1] = 6;
    let refused = check_cells(
        &given,
        &u,
        &t,
        &[StagedTable {
            buffer: BLOCK,
            offset: 0,
            bytes: &[0, 0, 0, 0, 1, 0, 0, 0],
        }],
    );
    assert!(refused.is_err());
    let two = [vec![1, 2]];
    let one = |old: usize, first: u32| {
        let u = BatchPages {
            first: vec![first],
            ..listed(&two)
        };
        let t = CellTables {
            requests: 1,
            tokens: 1,
            ..t
        };
        check_cells(
            &batch(vec![entry(old, 1)]),
            &u,
            &t,
            &[StagedTable {
                buffer: BLOCK,
                offset: 0,
                bytes: &[0; 4],
            }],
        )
    };
    let c = CELLS as usize;
    assert_eq!(
        one(5 * c - 1, 5),
        Err((CellCause::Pages, 0)),
        "below the first page"
    );
    assert_eq!(
        one(7 * c, 5),
        Err((CellCause::Pages, 0)),
        "past the last one"
    );
    assert_eq!(
        one(5 * c, u32::MAX),
        Err((CellCause::Pages, 0)),
        "no number wraps"
    );
    assert_eq!(
        one(5 * c, 5),
        Err((CellCause::Slot, 0)),
        "it fits, and its slot is not staged"
    );
}
