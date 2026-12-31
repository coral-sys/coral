//! What [`Stores`] tells without a change: the pages of a request slot, the room there is, and the
//! marks that wait.
#[cfg(verus_keep_ghost)]
use crate::held::{holds_no_pages, names};
#[cfg(verus_keep_ghost)]
use crate::pool::cache_holder;
#[cfg(verus_keep_ghost)]
use super::{RequestSlotStore, holder_ids_distinct, holder_id_unused};
use super::Stores;
use super::marks::PageToOffer;
use vstd::prelude::*;

verus! {

impl Stores {
    /// The pages of request slot `q` in store `e`, the first one first.
    pub fn pages_of(&self, e: usize, q: usize) -> (r: &[u32])
        requires
            self.inv() && e < self.count() && q < self.request_slot_holders().len(),
        ensures
            r@ == self.store(e as int).list(q as int),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
        }
        proof {
            reveal(RequestSlotStore::right);
            assert(self.store_right(self.request_slot_holders@, e as int));
        }
        self.stores[e].lists[q].list.as_slice()
    }

    /// The index in its text of the first page in the list of request slot `q` in store `e`: that
    /// many pages before it left.
    pub fn first_page_index(&self, e: usize, q: usize) -> (n: usize)
        requires
            self.inv() && e < self.count() && q < self.request_slot_holders().len(),
        ensures
            n == self.store(e as int).first(q as int),
    {
        proof {
            reveal(RequestSlotStore::right);
            assert(self.store_right(self.request_slot_holders@, e as int));
        }
        self.stores[e].released_front_pages[q]
    }

    /// How many pages store `e` has.
    pub fn size(&self, e: usize) -> (n: usize)
        requires
            e < self.count(),
        ensures
            n == self.store(e as int).pool().pages(),
    {
        self.stores[e].pages.size()
    }

    /// How many pages are free in store `e`.
    pub fn free_pages_in(&self, e: usize) -> (n: usize)
        requires
            self.inv() && e < self.count(),
        ensures
            n == self.store(e as int).pool().free_page_count(),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
        }
        self.stores[e].pages.count_free_pages()
    }

    /// **Whether `enough` pages of store `e` are free, or can be without losing anything.**
    /// `copied`: how many of the prefix cache's pages are in the host cache as well. A page that a
    /// request slot reads does not go, so the pages listed by request slots are subtracted, each as
    /// often as it is listed; the answer errs towards too little room. It is advice.
    pub fn has_room_for(&self, e: usize, copied: usize, enough: usize) -> (b: bool)
        requires
            self.inv() && e < self.count(),
    {
        let spare = self.free_pages_in(e);
        if spare >= enough || spare.saturating_add(copied) < enough {
            return spare >= enough;
        }
        proof {
            reveal(RequestSlotStore::right);
            assert(self.store_right(self.request_slot_holders@, e as int));
        }
        let request_slots = self.stores[e].lists.len();
        let (mut listed, mut q): (usize, usize) = (0, 0);
        while q < request_slots
            invariant
                self.inv() && e < self.count() && request_slots
                    == self.request_slot_holders().len(),
            decreases request_slots - q,
        {
            listed = listed.saturating_add(self.pages_of(e, q).len());
            q += 1;
        }
        spare.saturating_add(copied.saturating_sub(listed)) >= enough
    }

    /// How many stores of pages there are.
    pub fn stores(&self) -> (n: usize)
        ensures
            n == self.count(),
    {
        self.stores.len()
    }

    /// How many more pages have to be let go so that `want` are free in each store from `from` up
    /// to, not including, `to`: the most that any of them lacks.
    pub fn lacks(&self, from: usize, to: usize, want: usize) -> (n: usize)
        requires
            self.inv() && from <= to <= self.count(),
        ensures
            forall|e: int| from <= e < to ==> #[trigger] self.lack(e, want as int) <= n,
            n > 0 ==> exists|e: int| from <= e < to && #[trigger] self.lack(e, want as int) == n,
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
        }
        let mut most: usize = 0;
        let mut e: usize = from;
        while e < to
            invariant
                self.inv() && from <= e <= to <= self.count() && self.count() == self.stores@.len(),
                forall|x: int| from <= x < e ==> #[trigger] self.lack(x, want as int) <= most,
                most > 0 ==> exists|x: int|
                    from <= x < e && #[trigger] self.lack(x, want as int) == most,
            decreases to - e,
        {
            proof {
                reveal(holder_ids_distinct);
                reveal(holds_no_pages);
                reveal(names);
                reveal(holder_id_unused);
            }
            proof {
                self.lemma_records();
                assert(self.store(e as int).pool().inv());
            }
            let n = self.stores[e].pages.lacks(want);
            assert(n == self.lack(e as int, want as int));
            if n > most {
                most = n;
            }
            e += 1;
        }
        most
    }

    /// Whether only the prefix cache holds page `p` of store `e`, so that it may go when room is
    /// needed.
    pub fn only_cache_holds_page(&self, e: usize, p: u32) -> (b: bool)
        requires
            self.inv() && e < self.count() && p < self.store(e as int).pool().pages(),
        ensures
            b <==> self.store(e as int).pool().owner(p as int).holders().contains(cache_holder())
                && self.store(e as int).pool().owner(p as int).holders().len() == 1,
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
        }
        proof {
            self.lemma_records();
            assert(self.store(e as int).pool().inv());
        }
        self.stores[e].pages.only_cache_holds(p)
    }

    /// Whether the prefix cache holds page `p` of store `e`.
    pub fn cache_holds(&self, e: usize, p: u32) -> (b: bool)
        requires
            self.inv() && e < self.count() && p < self.store(e as int).pool().pages(),
        ensures
            b == self.store(e as int).pool().owner(p as int).holders().contains(cache_holder()),
    {
        proof {
            self.lemma_records();
            assert(self.store(e as int).pool().inv());
        }
        self.stores[e].pages.in_cache(p)
    }

    /// Whether the prefix cache holds page `p` of the first store.
    pub fn in_cache(&self, p: u32) -> (b: bool)
        requires
            self.inv() && self.count() > 0 && p < self.store(0).pool().pages(),
        ensures
            b == self.store(0).pool().owner(p as int).holders().contains(cache_holder()),
    {
        proof {
            self.lemma_records();
            assert(self.store(0).pool().inv());
        }
        self.stores[0].pages.in_cache(p)
    }

    /// The page that has waited longest, which `offer` or `skip` takes next.
    #[allow(clippy::len_zero, reason = "vstd has no specification for is_empty of a VecDeque")]
    pub fn next_mark(&self) -> (m: Option<PageToOffer>)
        ensures
            m is None <==> self.marks().len() == 0,
            m matches Some(m) ==> m == self.marks()[0],
    {
        if self.marks.len() == 0 {
            None
        } else {
            Some(self.marks[0])
        }
    }

    /// How many pages wait to be offered.
    pub fn waiting(&self) -> (n: usize)
        ensures
            n == self.marks().len(),
    {
        self.marks.len()
    }
}

} // verus!
