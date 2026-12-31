//! **The page lists of the request slots, lent to one record after another while the request slots
//! go on.** The tests ask which rows of the block table each record sends, that the GPU then has
//! the pages that each batched request had when the record was made, and that nothing is sent where
//! no list changed.
//!
//! Between two records a request may get a page, give its pages to another one, leave while a
//! record made ahead still has it, or let its oldest pages go. A record keeps no list, only the
//! words that change and the numbers of the lists. What it sends follows from what the rows on the
//! GPU last had, in their order. A record that is made and given up counts for nothing.
use super::block_table::BlockTable;
use super::cell_tests::{batch, entry};
use super::record_cells::{LentLists, BatchPages};
use super::record_group::{CheckedStepInvocations, TableState};
use super::record_group_tests::{checked, ROWS, WIDTH};
use crate::request_cells::RequestSlotPages;
use vstd::prelude::Ghost;

/// Tokens of a page.
const CELLS: usize = 4;

/// Request slots with their pages, the engine's block table, and the words that the GPU has.
/// Records come one after another.
struct Chats {
    request_slots: RequestSlotPages,
    table: Option<TableState>,
    gpu: Vec<u32>,
    records: u64,
}

/// A record that was made: the pages that each batched request had then, and what the record sends.
struct Made {
    lists: Vec<Vec<u32>>,
    record: CheckedStepInvocations,
}

impl Chats {
    /// Three request slots in a store of `pool` pages. `pages`: how many pages each of the first
    /// slots has. `back`: how many tokens back the store is read, if it is read through a window.
    fn with_pages(pool: u32, pages: &[usize], back: Option<u32>) -> Chats {
        let mut request_slots =
            RequestSlotPages::new(&[pool], 3, WIDTH, None, vec![CELLS], vec![back]);
        for (q, n) in pages.iter().enumerate() {
            assert!(
                request_slots.try_assign_request_slot(q)
                    && (0..*n).all(|_| request_slots.grow(0, q))
            );
        }
        let table = BlockTable::open(1000, ROWS, WIDTH).into_iter().collect();
        Chats {
            request_slots,
            table: Some(TableState::open(table)),
            gpu: vec![u32::MAX; ROWS * WIDTH],
            records: 0,
        }
    }

    fn list(&self, q: usize) -> Vec<u32> {
        self.request_slots.pages_of(0, q).to_vec()
    }

    /// The request slots' own lists, for a record with a batched request for each of `on`.
    fn lent(&self, on: &[usize]) -> BatchPages<'_> {
        let mut units = LentLists::with_capacity(on.len());
        on.iter()
            .for_each(|q| units.push_list(self.request_slots.pages_of(0, *q)));
        BatchPages {
            first: on
                .iter()
                .map(|q| self.request_slots.first_of(0, *q))
                .collect(),
            marks: on
                .iter()
                .map(|q| self.request_slots.number_of(0, *q))
                .collect(),
            ..BatchPages::whole(units)
        }
    }

    /// Makes a record of one step for each of `on`. The request slots are free to go on afterwards.
    fn build_record(&mut self, on: &[usize]) -> Made {
        let given = batch(
            on.iter()
                .map(|q| entry(CELLS * self.list(*q).len() - 1, 1))
                .collect(),
        );
        let table = self.table.as_ref().expect("the session goes on");
        let record = checked(&[self.lent(on)], given, table).unwrap_or_else(|e| panic!("{e:?}"));
        Made {
            lists: on.iter().map(|q| self.list(*q)).collect(),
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
    fn step(&mut self, on: &[usize]) -> Vec<usize> {
        let m = self.build_record(on);
        self.submit_built_record(m)
    }

    /// Request slot `q` runs `n` tokens, and they are judged.
    fn ran(&mut self, q: usize, n: usize) {
        self.records += 1;
        let at = self.request_slots.steps_of(q) + n;
        self.request_slots.launch(
            self.records,
            &[(q, at as u64)],
            &[n],
            &mut vec![],
            Ghost::assume_new(),
        );
        self.request_slots.over(self.records);
        assert!(self.request_slots.judge_to(q, at));
    }
}

/// **A request gets a page**: only its row is sent, and only once.
#[test]
fn a_list_that_grows_sends_its_row() {
    let mut c = Chats::with_pages(9, &[2, 2, 1], None);
    assert_eq!(
        c.step(&[0, 1, 2]).len(),
        ROWS,
        "the first record sends the whole table"
    );
    assert_eq!(c.step(&[0, 1, 2]), [], "nobody's list moved");
    assert!(c.request_slots.grow(0, 1));
    assert_eq!(c.step(&[0, 1, 2]), [1]);
    assert_eq!(c.step(&[0, 1, 2]), []);
}

/// **A list that is cut and grows again with other pages is sent whole**, even if it is longer than
/// the one on the GPU: the request in the slot leaves, and the next one gets its pages in another
/// order. If only the entries after the old length were sent, the old request's pages would stay at
/// the front.
#[test]
fn a_list_that_is_cut_and_grows_again_is_another_list() {
    let mut c = Chats::with_pages(9, &[2, 2], None);
    assert_eq!(c.step(&[0, 1]).len(), ROWS);
    let (had, number) = (c.list(0), c.request_slots.number_of(0, 0));
    assert!(
        c.request_slots.grow(0, 0) && c.request_slots.number_of(0, 0) == number,
        "a list that grows is the same one"
    );
    c.request_slots.vacate(0);
    assert!(
        c.request_slots.grow(0, 1)
            && c.request_slots.try_assign_request_slot(0)
            && (0..3).all(|_| c.request_slots.grow(0, 0))
    );
    assert!(c.list(0)[..2] != had[..], "{:?} behind {had:?}", c.list(0));
    assert_ne!(c.request_slots.number_of(0, 0), number);
    assert_eq!(c.step(&[0, 1]), [0, 1]);
    assert_eq!(
        (&c.gpu[..3], &c.gpu[WIDTH..][..3]),
        (&*c.list(0), &*c.list(1))
    );
    assert_eq!(c.step(&[0, 1]), []);
}

/// **A page goes from one request to another**: the request in slot 0 ends, slot 1 takes one of its
/// pages, and the next request in slot 0 takes the other. Each row whose entries differ from what
/// the GPU has is sent.
#[test]
fn a_page_that_another_chat_took_goes_out_in_both_rows() {
    let mut c = Chats::with_pages(4, &[2, 2], None);
    assert_eq!(c.step(&[0, 1]).len(), ROWS);
    let had = c.list(0);
    c.request_slots.vacate(0);
    assert!(
        c.request_slots.grow(0, 1)
            && c.request_slots.try_assign_request_slot(0)
            && c.request_slots.grow(0, 0)
    );
    assert!(
        had.contains(&c.list(1)[2]) && had.contains(&c.list(0)[0]),
        "the pages of the request that left"
    );
    assert_ne!(c.list(0)[0], c.list(1)[2]);
    let moved = c.list(0)[0] != had[0];
    assert_eq!(c.step(&[0, 1]), if moved { vec![0, 1] } else { vec![1] });
    // Request slot 0's last page goes to request slot 1, whose row changes with it.
    c.request_slots.vacate(0);
    assert!(
        c.request_slots.grow(0, 1)
            && c.request_slots.try_assign_request_slot(0)
            && !c.request_slots.grow(0, 0),
        "the pool has no other page"
    );
    assert_eq!(
        c.step(&[1]),
        [0],
        "request slot 1 in the row that request slot 0 had"
    );
}

/// **A request leaves while a record made ahead still has it**: the record is sent with the pages
/// that the request had, though the slot's list is another request's by then. The next record sends
/// that request's pages.
#[test]
fn a_record_made_ahead_has_the_pages_of_the_chat_that_left() {
    let mut c = Chats::with_pages(6, &[2, 2], None);
    assert_eq!(c.step(&[0, 1]).len(), ROWS);
    assert!(c.request_slots.grow(0, 0));
    let ahead = c.build_record(&[0, 1]);
    let left = c.list(0);
    c.request_slots.vacate(0);
    // The next request has as many pages, so the length does not tell the lists apart, only the
    // entries do.
    assert!(
        c.request_slots.try_assign_request_slot(2)
            && c.request_slots.grow(0, 2)
            && c.request_slots.try_assign_request_slot(0)
    );
    assert!((0..3).all(|_| c.request_slots.grow(0, 0)));
    let now = c.list(0);
    assert!(now.len() == left.len() && now != left, "{now:?}, {left:?}");
    assert_eq!(
        c.submit_built_record(ahead),
        [0],
        "the page that the chat got before it left"
    );
    assert_eq!(c.gpu[..left.len()], *left);
    assert_eq!(c.step(&[0, 1]), [0], "the new request's pages");
    assert_eq!(c.gpu[..now.len()], *now);
    assert_eq!(c.step(&[0, 1]), []);
}

/// **The oldest pages go** in a store that is read through a window: the list begins at a later
/// page, so each of its entries changes, and the row is sent though the request got no page.
#[test]
fn pages_that_leave_in_front_move_the_whole_row() {
    let mut c = Chats::with_pages(9, &[4, 2], Some(CELLS as u32));
    assert_eq!(c.step(&[0, 1]).len(), ROWS);
    let had = c.list(0);
    c.ran(0, 3 * CELLS);
    assert_eq!(c.step(&[0, 1]), [], "the words that ran moved no list");
    assert!(c.request_slots.pass(0));
    let gone = c.request_slots.first_of(0, 0) as usize;
    assert!(
        gone > 0 && c.list(0) == had[gone..],
        "{gone} pages left, {:?} of {had:?} stay",
        c.list(0)
    );
    let lent = c.lent(&[0, 1]);
    assert_eq!(lent.first, [gone as u32, 0]);
    drop(lent);
    assert_eq!(c.step(&[0, 1]), [0]);
    assert_eq!(c.step(&[0, 1]), []);
}

/// **A record that is made and never sent changes nothing**: the row on the GPU has two pages, a
/// record with a third is made and given up, and the next one has the same three. It sends the row,
/// though the list did not change after the record that was given up. The same holds with a fourth
/// page: the next record sends both. A table that took the first record for sent would send nothing
/// here, or only the fourth page.
#[test]
fn a_record_that_is_given_up_leaves_its_page_to_the_next_one() {
    for more in [0, 1] {
        let mut c = Chats::with_pages(9, &[2, 2], None);
        assert_eq!(c.step(&[0, 1]).len(), ROWS);
        let had = c.gpu.clone();
        assert!(c.request_slots.grow(0, 0));
        drop(c.build_record(&[0, 1]));
        assert_eq!(c.gpu, had, "nothing went");
        assert!((0..more).all(|_| c.request_slots.grow(0, 0)));
        assert_eq!(
            c.step(&[0, 1]),
            [0],
            "the row with its new pages, {more} of them behind the one that was given up"
        );
        assert_eq!(c.gpu[..3 + more], *c.list(0));
        assert_eq!(c.step(&[0, 1]), []);
    }
}

/// **Two batched requests with as many pages that change places are both sent**, though no request
/// slot's list changed: what counts is what each row on the GPU had. A record that was made for the
/// new places and given up changes nothing, neither for the new places nor for the old ones.
#[test]
fn two_rows_that_change_places_go_out_though_no_list_moved() {
    let mut c = Chats::with_pages(9, &[2, 2], None);
    assert_eq!(c.step(&[0, 1]).len(), ROWS);
    drop(c.build_record(&[1, 0]));
    assert_eq!(c.step(&[0, 1]), [], "the GPU has the old places still");
    drop(c.build_record(&[1, 0]));
    assert_eq!(c.step(&[1, 0]), [0, 1]);
    assert_eq!(
        (&c.gpu[..2], &c.gpu[WIDTH..][..2]),
        (&*c.list(1), &*c.list(0))
    );
    assert_eq!(c.step(&[1, 0]), []);
}

/// **A page that a record in flight reads is given to nobody**, even if its request left and
/// another one has the same request slot: the pool gives it once the record is over. Then the GPU
/// gets the new request's list.
#[test]
fn a_page_with_a_reader_on_its_way_waits_for_it() {
    let mut c = Chats::with_pages(3, &[2, 1], None);
    assert_eq!(c.step(&[0, 1]).len(), ROWS);
    let had = c.list(0);
    c.request_slots.launch(
        1,
        &[(0, 1), (1, 2)],
        &[1, 1],
        &mut vec![],
        Ghost::assume_new(),
    );
    c.request_slots.vacate(0);
    assert!(
        c.request_slots.try_assign_request_slot(0)
            && !c.request_slots.grow(0, 0)
            && !c.request_slots.grow(0, 1),
        "record 1 reads both pages still"
    );
    assert_eq!(c.gpu[..2], *had, "and finds them by its row");
    c.request_slots.over(1);
    assert!(
        c.request_slots.grow(0, 1) && c.request_slots.grow(0, 0) && !c.request_slots.grow(0, 0)
    );
    assert!(had.contains(&c.list(1)[1]) && had.contains(&c.list(0)[0]));
    c.step(&[0, 1]);
    assert_eq!(
        (&c.gpu[..1], &c.gpu[WIDTH..][..2]),
        (&*c.list(0), &*c.list(1))
    );
    assert_eq!(c.step(&[0, 1]), []);
}

/// **A record of one request between two of three changes only the row that it has**: the requests
/// that were not in it come back to their own rows, and nothing is sent for them. A request that
/// got a page in the meantime is sent.
#[test]
fn a_narrow_record_leaves_the_other_rows_to_their_chats() {
    let mut c = Chats::with_pages(9, &[2, 2, 1], None);
    assert_eq!(c.step(&[0, 1, 2]).len(), ROWS);
    assert_eq!(c.step(&[1]), [0], "request slot 1 alone, in the first row");
    assert_eq!(
        c.step(&[0, 1, 2]),
        [0],
        "request slot 0 takes its row again"
    );
    assert_eq!(c.step(&[0]), []);
    assert!(c.request_slots.grow(0, 2));
    assert_eq!(c.step(&[0, 1, 2]), [2]);
}
