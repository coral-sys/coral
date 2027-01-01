//! **The cells of one request slot**, from what holds of all of them.
use super::*;

verus! {

impl RequestSlotPages {
    /// **What the invariant is for**: the pages in a request slot's list hold its request's steps.
    pub proof fn lemma_request_slot_cells(self, e: int, q: int)
        requires
            self.inv(),
            0 <= e < self.stores().count() && 0 <= q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some && 0 < self.sizes()[e],
        ensures
    // Not if the request slot is held for a copy out: then it may have any pages, and it has no
    // step.

            self.chain(q).len() > 0 || !self.moved(q) ==> window_cells(
                self.log().held,
                e,
                self.sizes()[e] as int,
                self.first(e, q),
                self.stores().store(e).list(q),
                self.chain(q),
                self.filled(e, q),
            ),
            // All its steps lie there, unless a transfer still lacks something.
            !self.bare(q) || self.stores().count() == 1 ==> self.filled(e, q) == self.chain(q).len()
                && (self.chain(q).len() > 0 || !self.moved(q) ==> window_cells(
                self.log().held,
                e,
                self.sizes()[e] as int,
                self.first(e, q),
                self.stores().store(e).list(q),
                self.chain(q),
                self.chain(q).len() as int,
            )),
            self.judged_to(q) <= self.chain(q).len() && (self.back(e) is None ==> self.first(e, q)
                == 0),
            !self.moved(q) ==> !self.bare(q),
            !self.moved(q) || self.back(e) is None ==> self.first(e, q) * self.sizes()[e]
                <= self.judged_to(q) && none_too_early(
                self.first(e, q),
                self.judged_to(q) as int,
                self.back(e),
                self.sizes()[e] as int,
            ),
    {
        self.lemma_cells_of(e, q);
    }

    /// The same, whatever is in the units.
    pub(super) proof fn lemma_cells_of(self, e: int, q: int)
        requires
            self.right(),
            0 <= e < self.stores().count() && 0 <= q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some && 0 < self.sizes()[e],
        ensures
    // Not if the request slot is held for a copy out: then it may have any pages, and it has no
    // step.

            self.chain(q).len() > 0 || !self.moved(q) ==> window_cells(
                self.log().held,
                e,
                self.sizes()[e] as int,
                self.first(e, q),
                self.stores().store(e).list(q),
                self.chain(q),
                self.filled(e, q),
            ),
            // All its steps lie there, unless a transfer still lacks something.
            !self.bare(q) || self.stores().count() == 1 ==> self.filled(e, q) == self.chain(q).len()
                && (self.chain(q).len() > 0 || !self.moved(q) ==> window_cells(
                self.log().held,
                e,
                self.sizes()[e] as int,
                self.first(e, q),
                self.stores().store(e).list(q),
                self.chain(q),
                self.chain(q).len() as int,
            )),
            self.judged_to(q) <= self.chain(q).len() && (self.back(e) is None ==> self.first(e, q)
                == 0),
            !self.moved(q) ==> !self.bare(q),
            !self.moved(q) || self.back(e) is None ==> self.first(e, q) * self.sizes()[e]
                <= self.judged_to(q) && none_too_early(
                self.first(e, q),
                self.judged_to(q) as int,
                self.back(e),
                self.sizes()[e] as int,
            ),
    {
        assert(self.cells_right(e, q));
        assert(self.ran_right(self.ran@[q], q));
        assert(self.good@[q] <= self.chains@[q].len());
        let (first, open, size, good) = (
            self.first(e, q) as int,
            self.stores.request_slot_holders()[q]->0.first_open_pages[e],
            self.sizes@[e] as int,
            self.good@[q] as int,
        );
        assert(!self.moved(q) ==> first * size <= good) by {
            if !self.moved(q) {
                lemma_mul_inequality(first, first + open, size);
            }
        }
    }

    /// A request slot that is held for a copy out has no step, and no batched request may go from
    /// it.
    pub(super) proof fn lemma_out(self, q: int)
        requires
            self.right() && 0 <= q < self.stores.request_slot_holders().len(),
        ensures
            self.out(q) ==> self.chains@[q].len() == 0 && self.good@[q] == 0 && self.moved(q),
    {
        assert(self.ran_right(self.ran@[q], q));
        assert(self.good@[q] <= self.chains@[q].len());
    }

    /// The parts of the invariant that callers use, each by itself.
    pub proof fn lemma_parts(self)
        requires
            self.inv(),
        ensures
            self.stores().inv() && self.log().inv() && self.sizes().len() == self.stores().count()
                && self.log().taken.len() <= self.stores().last_invocations().0,
    {
    }
}

} // verus!
