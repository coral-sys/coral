//! What the invariant of [`Stores`] says to those who hold one: whose a page is, what a mark names,
//! and which records are over.
#[cfg(verus_keep_ghost)]
use crate::held::{holds_no_pages, holds_pages, lemma_holds, names};
#[cfg(verus_keep_ghost)]
use super::{RequestSlotStore, holder_ids_distinct, holder_id_unused};
use super::Stores;
use vstd::prelude::*;

verus! {

impl Stores {
    /// The number of pages that left is at least 0.
    pub proof fn lemma_first(self, e: int, q: int)
        ensures
            self.store(e).first(q) >= 0,
    {
    }

    /// **What the invariant says of a request slot in one store**: it has exactly the pages that
    /// its number holds, and those from the open one on are its alone. An empty request slot has
    /// none.
    pub proof fn lemma_request_slot(self, e: int, q: int)
        requires
            self.inv() && 0 <= e < self.count() && 0 <= q < self.request_slot_holders().len(),
        ensures
            match self.request_slot_holders()[q] {
                None => self.store(e).list(q).len() == 0 && self.store(e).first(q) == 0,
                Some(s) => s.holder_id >= 0 && s.holder_id < self.next() && holds_pages(
                    self.store(e).pool(),
                    s.holder_id,
                    self.store(e).list(q),
                    s.first_open_pages[e],
                ) && 0 <= s.first_open_pages[e] <= self.store(e).list(q).len(),
            },
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        reveal(RequestSlotStore::right);
        assert(self.store_right(self.request_slot_holders@, e));
        assert(self.stores@[e].request_slot_pages_ok(self.request_slot_holders@, e, q));
    }

    /// **A number that nobody has holds no page**, whether it was that of an earlier request in a
    /// request slot or is the next one to give.
    pub proof fn lemma_nobody(self, e: int, h: int)
        requires
            self.inv() && 0 <= e < self.count() && h >= 0 && holder_id_unused(
                self.request_slot_holders(),
                h,
            ),
        ensures
            holds_no_pages(self.store(e).pool(), h),
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        reveal(RequestSlotStore::right);
        assert(self.store_right(self.request_slot_holders@, e));
    }

    /// No two holders have the same number, and nobody has the next one.
    pub proof fn lemma_numbers(self)
        requires
            self.inv(),
        ensures
            holder_ids_distinct(self.request_slot_holders()) && self.next() >= 0
                && holder_id_unused(self.request_slot_holders(), self.next()),
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
    }

    /// **All count the same records**: each store and the units.
    pub proof fn lemma_records(self)
        requires
            self.inv(),
        ensures
            self.last_invocations().1 <= self.last_invocations().0,
            forall|e: int|
                0 <= e < self.count() ==> {
                    let p = (#[trigger] self.store(e)).pool();
                    p.inv() && p.last_launched_invocation() == self.last_invocations().0
                        && p.last_finished_invocation() == self.last_invocations().1
                },
            self.units() matches Some(u) ==> u.inv() && u.request_slots()
                == self.request_slot_holders().len() && u.launched() == self.last_invocations().0
                && u.ended() == self.last_invocations().1 && forall|q: int|
                0 <= q < self.request_slot_holders().len() ==> #[trigger] u.is_allocated(q) == (
                self.request_slot_holders()[q] is Some),
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        assert forall|e: int| 0 <= e < self.count() implies {
            let p = (#[trigger] self.store(e)).pool();
            p.inv() && p.last_launched_invocation() == self.last_invocations().0
                && p.last_finished_invocation() == self.last_invocations().1
        } by {
            reveal(RequestSlotStore::right);
            assert(self.store_right(self.request_slot_holders@, e));
        }
    }

    /// **A page that waits is its request's alone, full and judged**, in each store.
    pub proof fn lemma_mark(self, i: int)
        requires
            self.inv() && 0 <= i < self.marks().len(),
        ensures
            self.marks()[i].request_slot < self.request_slot_holders().len()
                && self.request_slot_holders()[self.marks()[i].request_slot as int] is Some,
            forall|e: int| 0 <= e < self.count() ==> #[trigger] self.may_wait(self.marks()[i], e),
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        assert(self.mark_right(self.marks@[i]));
    }

    /// The same for any request slot: one without a holder has no page.
    pub proof fn lemma_list_there(self, e: int, q: int, i: int)
        requires
            self.inv() && 0 <= e < self.count() && 0 <= q < self.request_slot_holders().len() && 0
                <= i < self.store(e).list(q).len(),
        ensures
            self.store(e).list(q)[i] < self.store(e).pool().pages(),
    {
        if self.request_slot_holders@[q] is None {
            reveal(RequestSlotStore::right);
            assert(self.store_right(self.request_slot_holders@, e));
            assert(self.stores@[e].request_slot_pages_ok(self.request_slot_holders@, e, q));
        }
        self.lemma_page_there(e, q, i);
    }

    /// Page `i` of a request slot's list is one of the pool's.
    pub(super) proof fn lemma_page_there(self, e: int, q: int, i: int)
        requires
            self.inv() && 0 <= e < self.stores@.len() && 0 <= q < self.request_slot_holders@.len()
                && self.request_slot_holders@[q] is Some && 0 <= i < self.store(e).list(q).len(),
        ensures
            self.store(e).list(q)[i] < self.store(e).pool().pages(),
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        reveal(RequestSlotStore::right);
        assert(self.store_right(self.request_slot_holders@, e));
        assert(self.stores@[e].request_slot_pages_ok(self.request_slot_holders@, e, q));
        lemma_holds(
            self.store(e).pool(),
            self.request_slot_holders@[q]->0.holder_id,
            self.store(e).list(q),
            self.request_slot_holders@[q]->0.first_open_pages[e],
            i,
        );
    }
}

} // verus!
