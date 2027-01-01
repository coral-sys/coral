//! **The page lists of the request slots, lent to one record after another while the request slots
//! go on.** The tests ask which rows of the block table each record sends, that the GPU then has
//! the pages that each batched request had when the record was made, and that nothing is sent where
//! no list changed.
//!
//! Between two records a request may get a page, give its pages to another one, leave while a
//! record made ahead still has it, or let its oldest pages go. A record keeps no list, only the
//! words that change and the numbers of the lists. What it sends follows from what the rows on the
//! GPU last had, in their order. A record that is made and given up counts for nothing.
//!
//! The lists here are fixtures: what the request slots lend in these scenarios, which the request
//! slots' half of these tests asserts (`coral-runtime-request-state`, `lists_lent_tests`, the test
//! of the same name). The two halves meet at the lent lists.
use super::block_table::BlockTable;
use super::cell_tests::{batch, entry};
use super::record_cells::{LentLists, BatchPages};
use super::record_group::{CheckedStepInvocations, TableState};
use super::record_group_tests::{checked, ROWS, WIDTH};

/// Tokens of a page.
const CELLS: usize = 4;

/// One batched request's list as the request slots lend it to a record: its pages, the first page
/// of its request that it lists, and the list's number.
type Lent = (&'static [u32], u32, u64);

/// The engine's block table, and the words that the GPU has. Records come one after another.
struct Chats {
    table: Option<TableState>,
    gpu: Vec<u32>,
}

/// A record that was made: the pages that each batched request had then, and what the record sends.
struct Made {
    lists: Vec<Vec<u32>>,
    record: CheckedStepInvocations,
}

impl Chats {
    fn open() -> Chats {
        let table = BlockTable::open(1000, ROWS, WIDTH).into_iter().collect();
        Chats {
            table: Some(TableState::open(table)),
            gpu: vec![u32::MAX; ROWS * WIDTH],
        }
    }

    /// The lists `on` as a record is lent them, one batched request each.
    fn lent(on: &[Lent]) -> BatchPages<'static> {
        let mut units = LentLists::with_capacity(on.len());
        on.iter().for_each(|l| units.push_list(l.0));
        BatchPages {
            first: on.iter().map(|l| l.1).collect(),
            marks: on.iter().map(|l| l.2).collect(),
            ..BatchPages::whole(units)
        }
    }

    /// Makes a record of one step for each batched request of `on`.
    fn build_record(&mut self, on: &[Lent]) -> Made {
        let given = batch(on.iter().map(|l| entry(CELLS * l.0.len() - 1, 1)).collect());
        let table = self.table.as_ref().expect("the session goes on");
        let record = checked(&[Chats::lent(on)], given, table).unwrap_or_else(|e| panic!("{e:?}"));
        Made {
            lists: on.iter().map(|l| l.0.to_vec()).collect(),
            record,
        }
    }

    /// Sends the record, and returns the rows of the table that it sends. Afterwards each of its
    /// rows on the GPU has the pages that its batched request had when the record was made.
    fn submit_built_record(&mut self, m: Made) -> Vec<usize> {
        let (sent, out) = self
            .table
            .take()
            .expect("the session goes on")
            .send_checked(m.record);
        let mut rows = vec![];
        for w in sent.updates().row(0) {
            let words = w
                .bytes()
                .chunks(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            words
                .enumerate()
                .for_each(|(k, u)| self.gpu[w.row() * WIDTH + k] = u);
            rows.extend(w.row()..w.row() + w.rows());
        }
        self.table = out.settle(&Ok::<(), ()>(()));
        for (r, list) in m.lists.iter().enumerate() {
            assert_eq!(
                self.gpu[r * WIDTH..][..list.len()],
                *list,
                "the pages of row {r} on the GPU"
            );
        }
        rows
    }

    /// Makes a record and sends it at once.
    fn step(&mut self, on: &[Lent]) -> Vec<usize> {
        let m = self.build_record(on);
        self.submit_built_record(m)
    }
}

/// **A request gets a page**: only its row is sent, and only once.
#[test]
fn a_list_that_grows_sends_its_row() {
    const FIRST: &[Lent] = &[(&[8, 7], 0, 1), (&[6, 5], 0, 2), (&[4], 0, 3)];
    const GREW: &[Lent] = &[(&[8, 7], 0, 1), (&[6, 5, 3], 0, 2), (&[4], 0, 3)];
    let mut c = Chats::open();
    assert_eq!(
        c.step(FIRST).len(),
        ROWS,
        "the first record sends the whole table"
    );
    assert_eq!(c.step(FIRST), [], "nobody's list moved");
    assert_eq!(c.step(GREW), [1]);
    assert_eq!(c.step(GREW), []);
}

/// **A list that is cut and grows again with other pages is sent whole**, even if it is longer than
/// the one on the GPU: the request in the slot leaves, and the next one gets its pages in another
/// order. If only the entries after the old length were sent, the old request's pages would stay at
/// the front.
#[test]
fn a_list_that_is_cut_and_grows_again_is_another_list() {
    const FIRST: &[Lent] = &[(&[8, 7], 0, 1), (&[6, 5], 0, 2)];
    const AGAIN: &[Lent] = &[(&[7, 4, 3], 0, 4), (&[6, 5, 8], 0, 2)];
    let mut c = Chats::open();
    assert_eq!(c.step(FIRST).len(), ROWS);
    assert_eq!(c.step(AGAIN), [0, 1]);
    assert_eq!(
        (&c.gpu[..3], &c.gpu[WIDTH..][..3]),
        (AGAIN[0].0, AGAIN[1].0)
    );
    assert_eq!(c.step(AGAIN), []);
}

/// **A page goes from one request to another**: the request in slot 0 ends, slot 1 takes one of its
/// pages, and the next request in slot 0 takes the other. Each row whose entries differ from what
/// the GPU has is sent.
#[test]
fn a_page_that_another_chat_took_goes_out_in_both_rows() {
    const FIRST: &[Lent] = &[(&[3, 2], 0, 1), (&[1, 0], 0, 2)];
    const SHARED: &[Lent] = &[(&[2], 0, 4), (&[1, 0, 3], 0, 2)];
    const ALONE: &[Lent] = &[(&[1, 0, 3, 2], 0, 2)];
    let mut c = Chats::open();
    assert_eq!(c.step(FIRST).len(), ROWS);
    assert_eq!(c.step(SHARED), [0, 1]);
    // Request slot 0's last page goes to request slot 1, whose row changes with it.
    assert_eq!(
        c.step(ALONE),
        [0],
        "request slot 1 in the row that request slot 0 had"
    );
}

/// **A request leaves while a record made ahead still has it**: the record is sent with the pages
/// that the request had, though the slot's list is another request's by then. The next record sends
/// that request's pages.
#[test]
fn a_record_made_ahead_has_the_pages_of_the_chat_that_left() {
    const FIRST: &[Lent] = &[(&[5, 4], 0, 1), (&[3, 2], 0, 2)];
    const LEFT: &[Lent] = &[(&[5, 4, 1], 0, 1), (&[3, 2], 0, 2)];
    // The next request has as many pages, so the length does not tell the lists apart, only the
    // entries do.
    const NOW: &[Lent] = &[(&[4, 1, 0], 0, 5), (&[3, 2], 0, 2)];
    let mut c = Chats::open();
    assert_eq!(c.step(FIRST).len(), ROWS);
    let ahead = c.build_record(LEFT);
    assert_eq!(
        c.submit_built_record(ahead),
        [0],
        "the page that the chat got before it left"
    );
    assert_eq!(c.gpu[..3], *LEFT[0].0);
    assert_eq!(c.step(NOW), [0], "the new request's pages");
    assert_eq!(c.gpu[..3], *NOW[0].0);
    assert_eq!(c.step(NOW), []);
}

/// **The oldest pages go** in a store that is read through a window: the list begins at a later
/// page, so each of its entries changes, and the row is sent though the request got no page.
#[test]
fn pages_that_leave_in_front_move_the_whole_row() {
    const FIRST: &[Lent] = &[(&[8, 7, 6, 5], 0, 1), (&[4, 3], 0, 2)];
    const PASSED: &[Lent] = &[(&[6, 5], 2, 3), (&[4, 3], 0, 2)];
    let mut c = Chats::open();
    assert_eq!(c.step(FIRST).len(), ROWS);
    assert_eq!(c.step(FIRST), [], "the words that ran moved no list");
    assert_eq!(c.step(PASSED), [0]);
    assert_eq!(c.step(PASSED), []);
}

/// **A record that is made and never sent changes nothing**: the row on the GPU has two pages, a
/// record with a third is made and given up, and the next one has the same three. It sends the row,
/// though the list did not change after the record that was given up. The same holds with a fourth
/// page: the next record sends both. A table that took the first record for sent would send nothing
/// here, or only the fourth page.
#[test]
fn a_record_that_is_given_up_leaves_its_page_to_the_next_one() {
    const FIRST: &[Lent] = &[(&[8, 7], 0, 1), (&[6, 5], 0, 2)];
    const GIVEN_UP: &[Lent] = &[(&[8, 7, 4], 0, 1), (&[6, 5], 0, 2)];
    const MORE: [&[Lent]; 2] = [
        &[(&[8, 7, 4], 0, 1), (&[6, 5], 0, 2)],
        &[(&[8, 7, 4, 3], 0, 1), (&[6, 5], 0, 2)],
    ];
    for (more, next) in MORE.iter().enumerate() {
        let mut c = Chats::open();
        assert_eq!(c.step(FIRST).len(), ROWS);
        let had = c.gpu.clone();
        drop(c.build_record(GIVEN_UP));
        assert_eq!(c.gpu, had, "nothing went");
        assert_eq!(
            c.step(next),
            [0],
            "the row with its new pages, {more} of them behind the one that was given up"
        );
        assert_eq!(c.gpu[..3 + more], *next[0].0);
        assert_eq!(c.step(next), []);
    }
}

/// **Two batched requests with as many pages that change places are both sent**, though no request
/// slot's list changed: what counts is what each row on the GPU had. A record that was made for the
/// new places and given up changes nothing, neither for the new places nor for the old ones.
#[test]
fn two_rows_that_change_places_go_out_though_no_list_moved() {
    const PLACES: &[Lent] = &[(&[8, 7], 0, 1), (&[6, 5], 0, 2)];
    const SWAPPED: &[Lent] = &[(&[6, 5], 0, 2), (&[8, 7], 0, 1)];
    let mut c = Chats::open();
    assert_eq!(c.step(PLACES).len(), ROWS);
    drop(c.build_record(SWAPPED));
    assert_eq!(c.step(PLACES), [], "the GPU has the old places still");
    drop(c.build_record(SWAPPED));
    assert_eq!(c.step(SWAPPED), [0, 1]);
    assert_eq!(
        (&c.gpu[..2], &c.gpu[WIDTH..][..2]),
        (SWAPPED[0].0, SWAPPED[1].0)
    );
    assert_eq!(c.step(SWAPPED), []);
}

/// **A page that a record in flight reads keeps its row on the GPU** until the pool gives it again
/// (the request slots' half asks that it is given to nobody before): then the GPU gets the new
/// request's list.
#[test]
fn a_page_with_a_reader_on_its_way_waits_for_it() {
    const FIRST: &[Lent] = &[(&[2, 1], 0, 1), (&[0], 0, 2)];
    const AFTER: &[Lent] = &[(&[1], 0, 4), (&[0, 2], 0, 2)];
    let mut c = Chats::open();
    assert_eq!(c.step(FIRST).len(), ROWS);
    assert_eq!(
        c.gpu[..2],
        *FIRST[0].0,
        "record 1 finds both pages by its row"
    );
    c.step(AFTER);
    assert_eq!(
        (&c.gpu[..1], &c.gpu[WIDTH..][..2]),
        (AFTER[0].0, AFTER[1].0)
    );
    assert_eq!(c.step(AFTER), []);
}

/// **A record of one request between two of three changes only the row that it has**: the requests
/// that were not in it come back to their own rows, and nothing is sent for them. A request that
/// got a page in the meantime is sent.
#[test]
fn a_narrow_record_leaves_the_other_rows_to_their_chats() {
    const ALL: &[Lent] = &[(&[8, 7], 0, 1), (&[6, 5], 0, 2), (&[4], 0, 3)];
    const SECOND: &[Lent] = &[(&[6, 5], 0, 2)];
    const FIRST: &[Lent] = &[(&[8, 7], 0, 1)];
    const GREW: &[Lent] = &[(&[8, 7], 0, 1), (&[6, 5], 0, 2), (&[4, 3], 0, 3)];
    let mut c = Chats::open();
    assert_eq!(c.step(ALL).len(), ROWS);
    assert_eq!(
        c.step(SECOND),
        [0],
        "request slot 1 alone, in the first row"
    );
    assert_eq!(c.step(ALL), [0], "request slot 0 takes its row again");
    assert_eq!(c.step(FIRST), []);
    assert_eq!(c.step(GREW), [2]);
}
