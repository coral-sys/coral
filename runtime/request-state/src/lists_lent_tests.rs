//! **The page lists that the request slots lend to one record after another while they go on.**
//! The tests ask which list each batched request lends when a record is made: its pages, the first
//! page of its request that it lists, and its number, which stays while the list only grows and is
//! new for every other list.
//!
//! Between two records a request may get a page, give its pages to another one, leave while a
//! record made ahead still has it, or let its oldest pages go. The lists asserted here are the
//! fixtures of the block table's half of these tests (`coral-runtime-table-checks`,
//! `staged_facts::request_slot_lists_tests`), which feeds them to records and asks which rows each
//! record sends: the two halves meet at the lent lists.
use crate::request_cells::RequestSlotPages;
use vstd::prelude::Ghost;

/// Tokens of a page.
const CELLS: usize = 4;
/// The most pages of a list: a row of the block table.
const WIDTH: usize = 6;

/// One batched request's list as lent to a record: its pages, the first page of its request that
/// it lists, and the list's number.
type Lent = (Vec<u32>, u32, u64);

/// Request slots with their pages. Records come one after another.
struct Slots {
    request_slots: RequestSlotPages,
    records: u64,
}

impl Slots {
    /// Three request slots in a store of `pool` pages. `pages`: how many pages each of the first
    /// slots has. `back`: how many tokens back the store is read, if it is read through a window.
    fn with_pages(pool: u32, pages: &[usize], back: Option<u32>) -> Slots {
        let mut request_slots =
            RequestSlotPages::new(&[pool], 3, WIDTH, None, vec![CELLS], vec![back]);
        for (q, n) in pages.iter().enumerate() {
            assert!(
                request_slots.try_assign_request_slot(q)
                    && (0..*n).all(|_| request_slots.grow(0, q))
            );
        }
        Slots {
            request_slots,
            records: 0,
        }
    }

    fn list(&self, q: usize) -> Vec<u32> {
        self.request_slots.pages_of(0, q).to_vec()
    }

    /// The lists that a record with a batched request for each of `on` is lent.
    fn lent(&self, on: &[usize]) -> Vec<Lent> {
        on.iter()
            .map(|q| {
                (
                    self.list(*q),
                    self.request_slots.first_of(0, *q),
                    self.request_slots.number_of(0, *q),
                )
            })
            .collect()
    }

    /// A record for each of `on` is lent `want`.
    fn lends(&self, on: &[usize], want: &[(&[u32], u32, u64)]) {
        let want: Vec<Lent> = want.iter().map(|(p, f, k)| (p.to_vec(), *f, *k)).collect();
        assert_eq!(self.lent(on), want, "the lists lent to a record of {on:?}");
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

/// **A request gets a page**: its list grows and keeps its number; the others stay as they were.
#[test]
fn a_list_that_grows_sends_its_row() {
    let mut c = Slots::with_pages(9, &[2, 2, 1], None);
    c.lends(
        &[0, 1, 2],
        &[(&[8, 7], 0, 1), (&[6, 5], 0, 2), (&[4], 0, 3)],
    );
    assert!(c.request_slots.grow(0, 1));
    c.lends(
        &[0, 1, 2],
        &[(&[8, 7], 0, 1), (&[6, 5, 3], 0, 2), (&[4], 0, 3)],
    );
}

/// **A list that is cut and grows again with other pages is another list**, even if it is longer
/// than the one before: the request in the slot leaves, and the next one gets its pages in another
/// order and a new number.
#[test]
fn a_list_that_is_cut_and_grows_again_is_another_list() {
    let mut c = Slots::with_pages(9, &[2, 2], None);
    c.lends(&[0, 1], &[(&[8, 7], 0, 1), (&[6, 5], 0, 2)]);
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
    c.lends(&[0, 1], &[(&[7, 4, 3], 0, 4), (&[6, 5, 8], 0, 2)]);
}

/// **A page goes from one request to another**: the request in slot 0 ends, slot 1 takes one of its
/// pages, and the next request in slot 0 takes the other.
#[test]
fn a_page_that_another_chat_took_goes_out_in_both_rows() {
    let mut c = Slots::with_pages(4, &[2, 2], None);
    c.lends(&[0, 1], &[(&[3, 2], 0, 1), (&[1, 0], 0, 2)]);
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
    c.lends(&[0, 1], &[(&[2], 0, 4), (&[1, 0, 3], 0, 2)]);
    // Request slot 0's last page goes to request slot 1.
    c.request_slots.vacate(0);
    assert!(
        c.request_slots.grow(0, 1)
            && c.request_slots.try_assign_request_slot(0)
            && !c.request_slots.grow(0, 0),
        "the pool has no other page"
    );
    c.lends(&[1], &[(&[1, 0, 3, 2], 0, 2)]);
}

/// **A request leaves while a record made ahead still has it**: the record was lent the pages that
/// the request had; the next request in the slot has as many pages, but other ones, and another
/// number.
#[test]
fn a_record_made_ahead_has_the_pages_of_the_chat_that_left() {
    let mut c = Slots::with_pages(6, &[2, 2], None);
    c.lends(&[0, 1], &[(&[5, 4], 0, 1), (&[3, 2], 0, 2)]);
    assert!(c.request_slots.grow(0, 0));
    c.lends(&[0, 1], &[(&[5, 4, 1], 0, 1), (&[3, 2], 0, 2)]);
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
    c.lends(&[0, 1], &[(&[4, 1, 0], 0, 5), (&[3, 2], 0, 2)]);
}

/// **The oldest pages go** in a store that is read through a window: the list begins at a later
/// page of its request and has a new number, though the request got no page. The tokens that ran
/// before move no list.
#[test]
fn pages_that_leave_in_front_move_the_whole_row() {
    let mut c = Slots::with_pages(9, &[4, 2], Some(CELLS as u32));
    c.lends(&[0, 1], &[(&[8, 7, 6, 5], 0, 1), (&[4, 3], 0, 2)]);
    let had = c.list(0);
    c.ran(0, 3 * CELLS);
    c.lends(&[0, 1], &[(&[8, 7, 6, 5], 0, 1), (&[4, 3], 0, 2)]);
    assert!(c.request_slots.pass(0));
    let gone = c.request_slots.first_of(0, 0) as usize;
    assert!(
        gone > 0 && c.list(0) == had[gone..],
        "{gone} pages left, {:?} of {had:?} stay",
        c.list(0)
    );
    c.lends(&[0, 1], &[(&[6, 5], 2, 3), (&[4, 3], 0, 2)]);
}

/// **A record that is made and never sent changes nothing of the lists**: the next record is lent
/// the list with the page that the given-up one had, and as many more as came since.
#[test]
fn a_record_that_is_given_up_leaves_its_page_to_the_next_one() {
    for more in [0, 1] {
        let mut c = Slots::with_pages(9, &[2, 2], None);
        c.lends(&[0, 1], &[(&[8, 7], 0, 1), (&[6, 5], 0, 2)]);
        assert!(c.request_slots.grow(0, 0));
        c.lends(&[0, 1], &[(&[8, 7, 4], 0, 1), (&[6, 5], 0, 2)]);
        assert!((0..more).all(|_| c.request_slots.grow(0, 0)));
        match more {
            0 => c.lends(&[0, 1], &[(&[8, 7, 4], 0, 1), (&[6, 5], 0, 2)]),
            _ => c.lends(&[0, 1], &[(&[8, 7, 4, 3], 0, 1), (&[6, 5], 0, 2)]),
        }
    }
}

/// **Two batched requests that change places are lent the same lists in the other order**: no
/// request slot's list changes.
#[test]
fn two_rows_that_change_places_go_out_though_no_list_moved() {
    let c = Slots::with_pages(9, &[2, 2], None);
    c.lends(&[0, 1], &[(&[8, 7], 0, 1), (&[6, 5], 0, 2)]);
    c.lends(&[1, 0], &[(&[6, 5], 0, 2), (&[8, 7], 0, 1)]);
}

/// **A page that a record in flight reads is given to nobody**, even if its request left and
/// another one has the same request slot: the pool gives it once the record is over.
#[test]
fn a_page_with_a_reader_on_its_way_waits_for_it() {
    let mut c = Slots::with_pages(3, &[2, 1], None);
    c.lends(&[0, 1], &[(&[2, 1], 0, 1), (&[0], 0, 2)]);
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
    c.request_slots.over(1);
    assert!(
        c.request_slots.grow(0, 1) && c.request_slots.grow(0, 0) && !c.request_slots.grow(0, 0)
    );
    assert!(had.contains(&c.list(1)[1]) && had.contains(&c.list(0)[0]));
    c.lends(&[0, 1], &[(&[1], 0, 4), (&[0, 2], 0, 2)]);
}

/// **A record of one request between two of three is lent that request's list alone**, and the
/// lists of the others stay; a request that got a page in the meantime lends the longer list.
#[test]
fn a_narrow_record_leaves_the_other_rows_to_their_chats() {
    let mut c = Slots::with_pages(9, &[2, 2, 1], None);
    c.lends(
        &[0, 1, 2],
        &[(&[8, 7], 0, 1), (&[6, 5], 0, 2), (&[4], 0, 3)],
    );
    c.lends(&[1], &[(&[6, 5], 0, 2)]);
    c.lends(&[0], &[(&[8, 7], 0, 1)]);
    assert!(c.request_slots.grow(0, 2));
    c.lends(
        &[0, 1, 2],
        &[(&[8, 7], 0, 1), (&[6, 5], 0, 2), (&[4, 3], 0, 3)],
    );
}
