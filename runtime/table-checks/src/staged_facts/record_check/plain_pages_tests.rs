//! Tests of the positions of a pass against the tables of its block and the pages of the engine's
//! block table: right ones are accepted, and each wrong one is refused by name.
use super::super::super::apart_kv::KvIds;
use super::super::super::block_table::BlockTable;
use super::super::super::cell_tests::{batch, layout, entry, BLOCK, LENS_AT, SLOTS_AT};
use super::super::super::record_cells::{CellCause, CellTables, BatchPages};
use super::super::super::record_uploads::BlockUpload;
use super::super::InboxPart;
use super::{check_ids, PassPositions, PassFault};
use coral_collections::lent::LentLists;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
use vstd::prelude::Ghost;

/// Cells of a page.
const CELLS: usize = 4;
/// Batch tokens that a whole pass has room for.
const TOKENS: usize = 12;
/// The first byte after the slots.
const END: usize = 8 * (SLOTS_AT as usize + TOKENS);

/// Requests 0 and 1 begin with the same page, 5. Their other pages are their own, and the one page
/// of request 2 is its own.
const PAGES: [&[u32]; 3] = [&[5, 1], &[5, 2, 3], &[7]];
/// The place in each list from which on the pages are the request's own.
const OWN: [usize; 3] = [1, 1, 0];

/// The lists `all`. The pages of batched request `s` are its own alone from `own[s]` on.
fn lists<'a>(all: &[&'a [u32]], own: &[usize]) -> BatchPages<'a> {
    let mut pages = LentLists::new();
    all.iter().for_each(|r| pages.push_list(r));
    BatchPages {
        own: own.to_vec(),
        ..BatchPages::whole(pages)
    }
}

fn table() -> BlockTable {
    BlockTable::after_step(9, 4, 3, &PAGES, OWN.to_vec()).expect("a table, and pages of the pool")
}

/// The cache write over the block's tables: parameter 0 counts the batch tokens, parameter 1 the
/// batched requests.
fn ids() -> KvIds {
    let at = |at: u64| TableAt {
        buf: BLOCK.0,
        at: at as i64,
    };
    KvIds {
        slots: at(SLOTS_AT),
        slot_kind: WordKindData::I64,
        token_count_param: ParamIx(0),
        reqs: ParamIx(1),
        lens: at(LENS_AT),
        starts: at(0),
        block: BufferIx(0),
        kind: WordKindData::I32,
        width: 3,
        cells: CELLS as i64,
        first: None,
    }
}

fn pass(passes: &[(u32, u32)]) -> Vec<PassPositions> {
    passes
        .iter()
        .map(|&(old, count)| PassPositions { old, count })
        .collect()
}

/// The block that a true writer makes for `rows`, if batched request `s` has the pages `pages[s]`.
fn block(passes: &[(u32, u32)], pages: &[&[u32]]) -> Vec<u8> {
    let mut u = LentLists::new();
    pages.iter().for_each(|r| u.push_list(r));
    let i = ids();
    let t = CellTables {
        starts: i.starts,
        lens: i.lens,
        slots: i.slots,
        kind: i.kind,
        slot_kind: i.slot_kind,
        requests: passes.len() as u32,
        tokens: TOKENS as u32,
        cells: CELLS as u32,
        window: None,
    };
    let b = batch(
        passes
            .iter()
            .map(|&(old, count)| entry(old as usize, count as usize))
            .collect(),
    );
    let w = layout(&b, &BatchPages::whole(u), &t);
    let mut bytes = vec![0; END];
    let mut put = |at: usize, x: Vec<u8>| bytes[at..at + x.len()].copy_from_slice(&x);
    put(0, w.starts.iter().flat_map(|x| x.to_le_bytes()).collect());
    put(
        4 * LENS_AT as usize,
        w.lens.iter().flat_map(|x| x.to_le_bytes()).collect(),
    );
    put(
        8 * SLOTS_AT as usize,
        w.slots.iter().flat_map(|x| x.to_le_bytes()).collect(),
    );
    bytes
}

/// Checks `rows` against `bytes`, with parameters that count them.
fn check(passes: &[(u32, u32)], bytes: &[u8]) -> Result<(), PassFault> {
    checked(passes, bytes, &[TOKENS as i64, passes.len() as i64])
}

fn checked(passes: &[(u32, u32)], bytes: &[u8], params: &[i64]) -> Result<(), PassFault> {
    check_after(&table(), passes, bytes, params)
}

/// The same after the step that left `t`.
fn check_after(
    t: &BlockTable,
    passes: &[(u32, u32)],
    bytes: &[u8],
    params: &[i64],
) -> Result<(), PassFault> {
    let part = InboxPart {
        buffer: BufferIx(8),
        start: 0,
        end: END,
    };
    let u = BlockUpload {
        unit: 3,
        contract: 0,
        part,
        slot: BufferIx(9),
        dev: BLOCK,
        from: vec![],
        like: None,
    };
    check_ids(bytes, params, &pass(passes), t, &u, &ids())
}

/// Request 0 goes on at 6, request 1 reads the shared page and goes on after it past a page's end,
/// request 2 begins.
const RIGHT: [(u32, u32); 3] = [(6, 2), (4, 5), (0, 3)];

#[test]
fn rows_that_go_on_after_the_older_ones_are_accepted() {
    assert_eq!(check(&RIGHT, &block(&RIGHT, &PAGES)), Ok(()));
    let rests = [(6, 2), (0, 0), (0, 3)];
    assert_eq!(
        check(&rests, &block(&rests, &PAGES)),
        Ok(()),
        "request 1 is not in the pass"
    );
    assert_eq!(
        check(&[], &block(&[], &PAGES)),
        Ok(()),
        "no row: every slot is idle"
    );
}

/// **Page 5 is shared, so no pass adds a position there**, whatever the proposer says is old. Each
/// request may add from its next page on.
#[test]
fn a_new_row_where_an_older_one_of_another_request_may_lie_is_refused() {
    for old in 0..8 {
        let passes = [(6, 2), (old, 3), (0, 3)];
        let want = if old < CELLS as u32 {
            Err(PassFault::Older { batch_index: 1 })
        } else {
            Ok(())
        };
        assert_eq!(
            check(&passes, &block(&passes, &PAGES)),
            want,
            "from {old} on"
        );
    }
    // A request that only reads may end in the shared page.
    let reads = [(6, 2), (2, 0), (0, 3)];
    assert_eq!(check(&reads, &block(&reads, &PAGES)), Ok(()));
}

/// **After the pages that a batched request had in the last step, the table may still list one of
/// an older step**, here page 4, which now belongs to another request. No pass goes there, though
/// the table has the entry.
#[test]
fn a_pass_after_the_pages_of_the_last_step_is_refused() {
    let mut t =
        BlockTable::after_step(9, 4, 3, &[&[5, 1, 4], &[5, 2, 3]], vec![1, 1]).expect("a table");
    let next = t
        .plan_change(0, &lists(&[&[5, 1], &[5, 4]], &[1, 1]))
        .expect("pages of the pool");
    t.submitted(
        &next.changes,
        (next.used, next.own, next.gone, &next.marks),
        next.voucher,
        Ghost::assume_new(),
    );
    assert_eq!(
        t.entry(0, 2),
        Some(4),
        "the older step's page stands there still"
    );
    let ours: [&[u32]; 2] = [&[5, 1, 4], &[5, 4]];
    let at = |passes: &[(u32, u32)]| {
        check_after(
            &t,
            passes,
            &block(passes, &ours),
            &[TOKENS as i64, passes.len() as i64],
        )
    };
    assert_eq!(at(&[(7, 1), (6, 1)]), Ok(()));
    assert_eq!(
        at(&[(8, 1), (6, 1)]),
        Err(PassFault::Pages { batch_index: 0 })
    );
    assert_eq!(
        at(&[(7, 2), (6, 1)]),
        Err(PassFault::Pages { batch_index: 0 })
    );
}

/// **No table is made from lists that claim too much**: a page that a list calls its own stands in
/// another list, or twice in the same one.
#[test]
fn a_page_that_is_no_rows_own_makes_no_table() {
    let table_stands = |lists: &[&[u32]], own: &[usize]| {
        BlockTable::after_step(9, 4, 3, lists, own.to_vec()).is_some()
    };
    assert!(table_stands(&PAGES, &OWN));
    assert!(
        !table_stands(&PAGES, &[0, 1, 0]),
        "page 5 is request 1's too"
    );
    assert!(!table_stands(&PAGES, &[1, 0, 0]), "and request 0's");
    assert!(!table_stands(&[&[5, 1, 5]], &[2]), "twice in one row");
    assert!(
        table_stands(&[&[5, 1, 5]], &[3]) && table_stands(&PAGES, &[]),
        "of these nobody says that they are his own"
    );
}

/// A table that was never sent does not say whose any page is.
#[test]
fn a_table_that_was_never_sent_is_refused() {
    let t = BlockTable::open(9, 4, 3).expect("a table");
    assert_eq!(
        check_after(&t, &RIGHT, &block(&RIGHT, &PAGES), &[TOKENS as i64, 3]),
        Err(PassFault::Count)
    );
}

/// The caller names no page, so only the block's slots can name a wrong one.
#[test]
fn a_page_of_another_request_is_refused() {
    let theirs: [&[u32]; 3] = [&[5, 1], &[5, 2, 3], &[1]];
    assert_eq!(
        check(&RIGHT, &block(&RIGHT, &theirs)),
        Err(PassFault::Cells(CellCause::Slot, 2))
    );
}

/// The block has other counts of older or new positions than the caller gives.
#[test]
fn tables_of_other_rows_are_refused() {
    let shifted = [(5, 2), (4, 5), (0, 3)];
    assert_eq!(
        check(&RIGHT, &block(&shifted, &PAGES)),
        Err(PassFault::Cells(CellCause::Slot, 0))
    );
    let mut bytes = block(&RIGHT, &PAGES);
    bytes[4] += 1;
    assert_eq!(
        check(&RIGHT, &bytes),
        Err(PassFault::Cells(CellCause::Start, 1))
    );
    let mut bytes = block(&RIGHT, &PAGES);
    bytes[4 * LENS_AT as usize + 8] += 1;
    assert_eq!(
        check(&RIGHT, &bytes),
        Err(PassFault::Cells(CellCause::Length, 2))
    );
}

#[test]
fn rows_past_the_pages_are_refused() {
    let long = [(6, 2), (4, 5), (12, 1)];
    let ours: [&[u32]; 3] = [&[5, 1], &[5, 2, 3], &[7, 8, 6, 4]];
    assert_eq!(
        check(&long, &block(&long, &ours)),
        Err(PassFault::Pages { batch_index: 2 })
    );
}

#[test]
fn counts_that_are_not_the_rows_are_refused() {
    let bytes = block(&RIGHT, &PAGES);
    for params in [&[12, 2][..], &[12, 4], &[-1, 3], &[12], &[12, 1 << 32]] {
        assert_eq!(
            checked(&RIGHT, &bytes, params),
            Err(PassFault::Count),
            "{params:?}"
        );
    }
    // Fewer batch tokens than the batch has.
    assert_eq!(
        checked(&RIGHT, &bytes, &[9, 3]),
        Err(PassFault::Cells(CellCause::TooMany, 2))
    );
    let five = [(0, 0); 5];
    assert_eq!(
        check(&five, &bytes),
        Err(PassFault::Count),
        "the table has four rows"
    );
}

#[test]
fn a_copy_of_no_part_of_the_block_is_refused() {
    assert_eq!(
        check(&RIGHT, &block(&RIGHT, &PAGES)[1..]),
        Err(PassFault::Part { unit: 3 })
    );
}
