//! **An honest move**, proved and run: a mover takes a request slot, a record copies three steps
//! into its page, and the next record reads that page out again. The two launches accept it, and
//! the log says that the second one read just the steps that the first one left.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "it is proved that the launches take an honest move, and the test runs it; no session calls it"
    )
)]
use super::super::*;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use super::{listed_pages_held, request_pages_used};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::held_page;

verus! {

/// The steps that move. They are old ones, whose numbers do not follow one another because steps of
/// other requests ran between them.
spec fn text() -> Seq<StepId> {
    seq![StepId(5), StepId(9), StepId(7)]
}

/// The numbers of `RequestSlotPages::lists_all` by themselves: `n` pages of `size` cells for the
/// steps from `filled_before_copy` to `steps`, in a list of `len` pages that begins at page
/// `first`.
spec fn numbers_fit_in(size: int, first: int, len: int, had: int, n: int, steps: int) -> bool {
    &&& 0 < size && had % size == 0 && 0 <= had < steps && steps <= (first + len) * size
    &&& first <= had / size && had / size + n <= first + len && (had / size + n - 1) * size < steps
        <= (had / size + n) * size
}

impl RequestSlotPages {
    /// The pages of a request slot with a holder are held, namely by that holder.
    proof fn lemma_slot_pages_held(self, q: int)
        requires
            self.inv() && 0 <= q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some,
        ensures
            listed_pages_held(
                self.stores(),
                self.with_pages_of(RequestSlotSteps { request_slot: q, new: Seq::empty() }),
            ),
    {
        reveal(listed_pages_held);
        reveal(holds_pages);
        let r = self.with_pages_of(RequestSlotSteps { request_slot: q, new: Seq::empty() });
        assert forall|e: int, i: int|
            0 <= e < self.stores().count() && 0 <= i < r.stores[e].list.len() implies held_page(
            self.stores().store(e).pool(),
            #[trigger] r.stores[e].list[i] as int,
        ) by {
            self.stores.lemma_request_slot(e, q);
            let list = self.stores().store(e).list(q);
            assert(r.stores[e].list == list);
            assert(self.stores().store(e).pool().owner(list[i] as int).holders().contains(
                self.stores().request_slot_holders()[q]->0.holder_id,
            ));
        }
    }

    /// Pages that come into store `e` alone, for which the request slot has places.
    proof fn lemma_one_comes(self, q: int, pages: Ragged<u32>, steps: int, e: int)
        requires
            pages@.len() == self.stores().count() && 0 <= e < pages@.len() && pages@[e].len() > 0
                && forall|x: int|
                0 <= x < pages@.len() && x != e ==> (#[trigger] pages@[x]).len() == 0,
            numbers_fit_in(
                self.sizes()[e] as int,
                self.first(e, q) as int,
                self.stores().store(e).list(q).len() as int,
                self.filled(e, q),
                pages@[e].len() as int,
                steps,
            ),
        ensures
            self.places_for(q, pages, steps) && self.filled_before_copy(q, pages) == self.filled(
                e,
                q,
            ),
    {
        reveal(RequestSlotPages::places_for);
        reveal(RequestSlotPages::lists_all);
        assert(Self::store_gets_page(pages, e));
        self.lemma_had(q, pages);
        assert forall|x: int| #[trigger] Self::store_gets_page(pages, x) implies x == e by {
            if x != e {
                assert(pages@[x].len() == 0);
            }
        }
        assert forall|x: int| 0 <= x < pages@.len() implies #[trigger] self.lists_all(
            q,
            pages,
            steps,
            x,
        ) by {
            if x != e {
                assert(pages@[x].len() == 0);
            }
        }
    }

    /// **Case: a page is refused if its place lies before what the request slot has in a store**,
    /// whether that is before its window or a page that it shares with the prefix cache or another
    /// request slot.
    proof fn lemma_no_place_before(self, q: int, pages: Ragged<u32>, e: int)
        requires
            Self::store_gets_page(pages, e),
        ensures
            forall|steps: int|
                steps <= self.filled(e, q) ==> !#[trigger] self.places_for(q, pages, steps),
    {
        assert forall|steps: int| steps <= self.filled(e, q) implies !#[trigger] self.places_for(
            q,
            pages,
            steps,
        ) by {
            if self.places_for(q, pages, steps) {
                self.lemma_comes(q, pages, steps, e);
            }
        }
    }
}

/// One list for each store, of which only the list of store `e` has pages.
fn into_one(n: usize, e: usize, pages: &[u32]) -> (r: Ragged<u32>)
    requires
        e < n,
    ensures
        r@.len() == n && r@[e as int] == pages@ && forall|x: int|
            0 <= x < n && x != e ==> (#[trigger] r@[x]).len() == 0,
{
    let mut r: Ragged<u32> = Ragged::new();
    let none: Vec<u32> = Vec::new();
    let mut x: usize = 0;
    while x < n
        invariant
            e < n && x <= n && r@.len() == x && none@.len() == 0 && forall|y: int|
                0 <= y < x ==> #[trigger] r@[y] == if y == e {
                    pages@
                } else {
                    none@
                },
        decreases n - x,
    {
        r.push_row(
            if x == e {
                pages
            } else {
                none.as_slice()
            },
        );
        x += 1;
    }
    r
}

/// **In by one record, out by the next.** `None`: the empty pool gave no page. Its contract does
/// not promise one, so the test below runs this.
fn a_move_in_and_out() -> (r: Option<RequestSlotPages>)
    ensures
        r matches Some(s) ==> {
            &&& s.inv() && s.chain(0) == text() && s.moved(0) && s.log().taken.len()
                == 2
            // What the second record read is what the first one left, and it wrote nothing.
            &&& s.log().taken[0].requests[0].chain == text() && s.log().taken[0].requests[0].old
                == 0
            &&& s.log().taken[1].requests[0].chain == text() && s.log().taken[1].requests[0].old
                == 3
        },
{
    let mut s = RequestSlotPages::new(&[2], 1, 2, None, vec![4], vec![None]);
    if !s.try_assign_request_slot(0) || !s.grow(0, 0) {
        return None;
    }
    let listed: Vec<u32> = vec![7];
    let pages = into_one(1, 0, listed.as_slice());
    let ghost before = s;
    proof {
        s.lemma_request_slot_cells(0, 0);
        s.lemma_out(0);
        assert(s.sizes()[0] == 4 && s.chain(0).len() == 0 && s.first(0, 0) == 0 && s.filled(0, 0)
            == 0);
        assert(s.stores().store(0).list(0).len() == 1 && pages@[0].len() == 1);
        assert(numbers_fit_in(4, 0, 1, 0, 1, 3)) by (compute_only);
        s.lemma_one_comes(0, pages, 3, 0);
        assert(text().take(3) =~= text());
    }
    s.launch_copy_in(1, 0, &pages, 3, 7, Ghost(text()));
    let ghost mid = s;
    let ghost out = s.with_pages_of(RequestSlotSteps { request_slot: 0, new: Seq::empty() });
    proof {
        reveal(RequestSlotPages::restore_logged);
        let came = before.request_of_copy(0, pages, text(), 3);
        assert(seq![came][0] == came);
        assert(s.log().taken[0].requests[0].chain == text() && s.log().taken[0].requests[0].old
            == 0);
        s.lemma_request_slot_cells(0, 0);
        assert(out.chain =~= text());
        assert(s.sizes()[0] == 4 && s.back(0) == before.back(0));
        assert(batched_request_ready(s.log().held, out, s.sizes())) by {
            reveal(batched_request_ready);
        }
        s.lemma_slot_pages_held(0);
    }
    s.launch_reads(2, Ghost(out));
    proof {
        assert(s.log().taken[0] == mid.log().taken[0]);
        assert(seq![out][0] == out);
    }
    Some(s)
}

/// **A request that comes back takes all its pages first**: three pages of two cells, though its
/// chain is empty and reaches none of them yet. Then its six steps come in two pieces. A page that
/// the chain does not reach holds nothing, and nothing else is said of it.
fn a_chat_comes_back_in_pieces() -> (r: Option<RequestSlotPages>)
    ensures
        r matches Some(s) ==> s.inv() && s.moved(0) && s.stores().store(0).list(0).len() == 3
            && s.chain(0) == six(),
{
    let mut s = RequestSlotPages::new(&[3], 1, 3, None, vec![2], vec![None]);
    if !s.try_assign_request_slot(0) || !s.grow(0, 0) || !s.grow(0, 0) || !s.grow(0, 0) {
        return None;
    }
    let (first, rest): (Vec<u32>, Vec<u32>) = (vec![5, 6], vec![8]);
    let pages = into_one(1, 0, first.as_slice());
    proof {
        s.lemma_request_slot_cells(0, 0);
        s.lemma_out(0);
        assert(s.sizes()[0] == 2 && s.chain(0).len() == 0 && s.stores().store(0).list(0).len() == 3
            && s.first(0, 0) == 0 && s.filled(0, 0) == 0);
        assert(pages@[0].len() == 2);
        assert(numbers_fit_in(2, 0, 3, 0, 2, 4)) by (compute_only);
        s.lemma_one_comes(0, pages, 4, 0);
    }
    s.launch_copy_in(1, 0, &pages, 4, 8, Ghost(six()));
    // The first piece may still be in flight.
    let pages = into_one(1, 0, rest.as_slice());
    proof {
        assert(s.sizes()[0] == 2 && s.stores().store(0).list(0).len() == 3 && s.first(0, 0) == 0
            && s.filled(0, 0) == 4);
        assert(pages@[0].len() == 1);
        assert(numbers_fit_in(2, 0, 3, 4, 1, 6)) by (compute_only);
        s.lemma_one_comes(0, pages, 6, 0);
        assert(six().take(6) =~= six());
    }
    s.launch_copy_in(2, 0, &pages, 6, 10, Ghost(six()));
    Some(s)
}

/// Six steps of a text.
spec fn six() -> Seq<StepId> {
    seq![StepId(5), StepId(9), StepId(7), StepId(8), StepId(12), StepId(10)]
}

/// The request slot of a request whose second store is read only a window back, with a place for
/// every page. Three pages of two cells hold the text in the first store, and the second store has
/// only the last of them, page 2. No value has come yet.
spec fn restored_behind_window(s: RequestSlotPages) -> bool {
    &&& s.inv() && !s.follows_rounds() && s.stores().count() == 2
        && s.stores().request_slot_holders().len() == 1
        && s.stores().request_slot_holders()[0] is Some && s.state_units().unjudged(0) == 0
        && !s.out(0) && s.stores().last_invocations().0 == 0
    &&& s.sizes()[0] == 2 && s.sizes()[1] == 2 && s.chain(0) == six()
    &&& s.first(0, 0) == 0 && s.filled(0, 0) == 0 && s.stores().store(0).list(0).len() == 3
    &&& s.first(1, 0) == 2 && s.filled(1, 0) == 4 && s.stores().store(1).list(0).len() == 1
}

/// The same before the request slot has a place for any page that it lacks.
spec fn begun(s: RequestSlotPages) -> bool {
    &&& s.inv() && !s.follows_rounds() && s.stores().count() == 2
        && s.stores().request_slot_holders().len() == 1
        && s.stores().request_slot_holders()[0] is Some && s.state_units().unjudged(0) == 0
        && !s.out(0) && s.stores().last_invocations().0 == 0
    &&& s.sizes()[0] == 2 && s.sizes()[1] == 2 && s.chain(0) == six()
    &&& s.first(0, 0) == 0 && s.filled(0, 0) == 0 && s.stores().store(0).list(0).len() == 0
    &&& s.first(1, 0) == 2 && s.filled(1, 0) == 4 && s.stores().store(1).list(0).len() == 0
}

/// How such a request slot begins: with no page in either store, and in the second store after the
/// pages that its window has passed.
fn begins_behind_a_window() -> (r: Option<RequestSlotPages>)
    ensures
        r matches Some(s) ==> begun(s),
{
    // Hidden to keep the proof cheap.
    hide(RequestSlotPages::inv);
    let mut s = RequestSlotPages::new(&[3, 1], 1, 3, None, vec![2, 2], vec![None, Some(2)]);
    assert(s.back(0) is None && s.back(1) == Some(2nat) && s.sizes()[0] == 2 && s.sizes()[1] == 2);
    if !s.try_assign_request_slot(0) {
        return None;
    }
    let none: Vec<u32> = Vec::new();
    proof {
        s.lemma_request_slot_cells(0, 0);
        s.lemma_request_slot_cells(1, 0);
        lemma_no_cells(s.log().held, 1, 2, six().skip(4));
        assert(none@ =~= Seq::<u32>::empty());
        assert(window_cells(s.log().held, 1, 2, 2, none@, six(), 4));
        assert(six().take(6) =~= six());
        // A list without pages has no cells.
        lemma_mul_is_distributive_add_other_way(s.sizes()[1] as int, 2, none@.len() as int);
        vstd::arithmetic::mul::lemma_mul_nonzero(none@.len() as int, s.sizes()[1] as int);
    }
    if !s.begins_in(1, 0, 2, none.as_slice(), (6, 10), Ghost(six())) {
        return None;
    }
    proof {
        assert(s.first(1, 0) == 2 && s.filled(1, 0) == 4);
        assert(s.first(0, 0) == 0 && s.filled(0, 0) == 0);
    }
    Some(s)
}

/// The request slot then gets a place for each page that it lacks.
fn request_slot_for_restore() -> (r: Option<RequestSlotPages>)
    ensures
        r matches Some(s) ==> restored_behind_window(s),
{
    hide(RequestSlotPages::inv);
    let mut s = begins_behind_a_window()?;
    if !s.grow(1, 0) || !s.grow(0, 0) || !s.grow(0, 0) || !s.grow(0, 0) {
        return None;
    }
    Some(s)
}

/// **A store that is read a window back lacks other pages than the first store**, and gets them by
/// a transfer of its own. Its page comes first, while all pages of the first store are still
/// missing. Those come after it.
fn each_store_comes_by_itself() -> (r: Option<RequestSlotPages>)
    ensures
        r matches Some(s) ==> {
            &&& s.inv() && s.chain(0) == six() && s.filled(1, 0) == 6 && s.filled(0, 0)
                == 6
            // The first copy wrote in the second store alone.
            &&& s.log().taken.len() == 2 && s.log().taken[0].requests[0].old == 4
                && s.log().taken[0].requests[0].chain == six() && forall|p: int|
                (#[trigger] (s.log().taken[0].unit)(0, 0, p)) == -1
        },
{
    let mut s = request_slot_for_restore()?;
    let (last, all): (Vec<u32>, Vec<u32>) = (vec![0], vec![0, 1, 2]);
    let pages = into_one(2, 1, last.as_slice());
    let ghost before = s;
    proof {
        assert(six().take(6) =~= six());
        assert(pages@[1].len() == 1);
        assert(s.sizes()[1] as int == 2 && s.first(1, 0) as int == 2 && s.stores().store(1).list(
            0,
        ).len() == 1);
        assert(numbers_fit_in(2, 2, 1, 4, 1, 6)) by (compute_only);
        s.lemma_one_comes(0, pages, 6, 1);
        // A copy for the page before it is refused, since the request slot has no place for that
        // page.
        s.lemma_no_place_before(0, pages, 1);
        assert(!s.places_for(0, pages, 4));
    }
    s.launch_copy_in(1, 0, &pages, 6, 10, Ghost(six()));
    let ghost mid = s;
    proof {
        before.lemma_nothing_in_the_first(mid, pages);
    }
    let pages = into_one(2, 0, all.as_slice());
    proof {
        assert(s.first(0, 0) == before.first(0, 0) && s.filled(0, 0) == 0);
        assert(s.sizes()[0] == 2 && s.stores().store(0).list(0).len() == 3 && pages@[0].len() == 3);
        assert(numbers_fit_in(2, 0, 3, 0, 3, 6)) by (compute_only);
        s.lemma_one_comes(0, pages, 6, 0);
    }
    s.launch_copy_in(2, 0, &pages, 6, 10, Ghost(six()));
    proof {
        reveal(RequestSlotPages::restore_logged);
        assert(s.log().taken[0] == mid.log().taken[0]);
    }
    Some(s)
}

impl RequestSlotPages {
    /// What the first record says: the last page of the second store, and nothing of the first one.
    proof fn lemma_nothing_in_the_first(self, now: RequestSlotPages, pages: Ragged<u32>)
        requires
            restored_behind_window(self) && now.restore_logged(self, 0, pages, six(), 6, 1)
                && self.filled_before_copy(0, pages) == 4 && pages@.len() == 2 && pages@[0].len()
                == 0,
        ensures
            now.log().taken.len() == 1 && now.log().taken[0].requests[0].old == 4
                && now.log().taken[0].requests[0].chain == six() && forall|p: int|
                (#[trigger] (now.log().taken[0].unit)(0, 0, p)) == -1,
    {
        reveal(RequestSlotPages::restore_logged);
        let came = self.request_of_copy(0, pages, six(), 6);
        assert(seq![came][0] == came && !Self::store_gets_page(pages, 0));
        assert(now.log().taken[0] == takes(seq![came], self.sizes()).copied());
        assert(came.stores[0].list.len() == 0 && six().take(6) =~= six());
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// The honest move is accepted. No step goes out from the mover's request slot, and it keeps no
    /// state. Once the mover has left, the next request there may run.
    #[test]
    fn an_honest_move_goes_in_and_out_and_nobody_runs_from_the_movers_request_slot() {
        let mut s = a_move_in_and_out().expect("a page of the empty pool");
        assert!(!s.check_can_launch(0, Some(7), None, 1) && s.keep_state(0).is_none());
        s.complete_records_through(2);
        s.vacate(0);
        assert!(
            s.try_assign_request_slot(0) && s.grow(0, 0) && s.check_can_launch(0, None, None, 4)
        );
    }

    /// Two stores, each by a transfer of its own. The first record says nothing of the store that
    /// got nothing.
    #[test]
    fn a_store_behind_a_window_gets_its_page_before_the_first_one_has_all() {
        let s = each_store_comes_by_itself().expect("pages of the empty pool");
        assert_eq!(
            (
                s.pages_of(0, 0).len(),
                s.pages_of(1, 0).len(),
                s.first_of(1, 0)
            ),
            (3, 1, 2)
        );
    }

    /// The client leaves with the second piece in flight. The pages come free when that piece is
    /// over, and not before.
    #[test]
    fn a_chat_that_leaves_in_the_middle_gives_all_its_pages_back_in_one_call() {
        let mut s = a_chat_comes_back_in_pieces().expect("three pages of the empty pool");
        s.complete_records_through(1);
        s.vacate(0);
        assert!(s.try_assign_request_slot(0) && !s.grow(0, 0));
        s.complete_records_through(2);
        assert!(s.grow(0, 0) && s.grow(0, 0) && s.grow(0, 0));
    }
}
