//! **What two states of the request slots have in common** when only a part of them changed: sizes,
//! shape and pages.
use super::*;

verus! {

impl RequestSlotPages {
    /// `same_sizes` holds if the stores are the same ones.
    pub(super) proof fn lemma_sizes_itself(self, was: RequestSlotPages)
        requires
            self.stores == was.stores && self.sizes == was.sizes && self.issuer() == was.issuer()
                && self.backs == was.backs && self.by_round == was.by_round,
            was.copy_holds().subset_of(self.copy_holds()),
        ensures
            self.same_sizes(was),
    {
        self.lemma_shape_itself(was);
    }

    /// `same_shape` holds if the stores are the same ones.
    pub(super) proof fn lemma_shape_itself(self, was: RequestSlotPages)
        requires
            self.stores == was.stores && self.sizes == was.sizes && self.issuer() == was.issuer()
                && self.backs == was.backs && self.by_round == was.by_round,
        ensures
            self.same_shape(was),
    {
        assert forall|e: int| 0 <= e < was.stores.count() implies pass_positions_stay(
            was.stores.store(e).pool(),
            (#[trigger] self.stores.store(e)).pool(),
        ) by {
            reveal(pass_positions_stay);
        }
        self.stores.lemma_names_stay(was.stores);
        reveal(RequestSlotPages::same_pages);
    }

    /// `same_sizes` holds over two such changes, one after the other.
    pub proof fn lemma_sizes_twice(a: RequestSlotPages, b: RequestSlotPages, c: RequestSlotPages)
        requires
            b.same_sizes(a) && c.same_sizes(b),
        ensures
            c.same_sizes(a),
    {
        Self::lemma_shape_twice(a, b, c);
    }

    /// `same_shape` holds over two such changes, one after the other.
    pub proof fn lemma_shape_twice(a: RequestSlotPages, b: RequestSlotPages, c: RequestSlotPages)
        requires
            b.same_shape(a) && c.same_shape(b),
        ensures
            c.same_shape(a),
    {
        assert forall|e: int| 0 <= e < a.stores().count() implies (#[trigger] b.stores().store(
            e,
        )).pool().pages() == a.stores().store(e).pool().pages() by {
            reveal(RequestSlotPages::same_pages);
        }
        Stores::lemma_names_twice(a.stores(), b.stores(), c.stores());
        reveal(RequestSlotPages::same_pages);
        assert forall|e: int| 0 <= e < a.stores().count() implies (#[trigger] c.stores().store(
            e,
        )).pool().pages() == a.stores().store(e).pool().pages() && c.stores().store(
            e,
        ).pool().reserved_pages() == a.stores().store(e).pool().reserved_pages() by {
            assert(b.stores().store(e).pool().pages() == a.stores().store(e).pool().pages());
        }
    }

    /// `same_sizes` follows from `unchanged_except`.
    pub(super) proof fn lemma_same_sizes(self, was: RequestSlotPages, q: int, t: int)
        requires
    // No unit changed but that of request slot `t`. That request slot has no copy in flight, or it
    // still has what it had for one.

            was.stores.inv() && units_match_slots(was.stores, was.units())
                && host_transfers::copy_holds::units_same_but(was.units(), self.units(), t) && (0
                <= t < was.stores.request_slot_holders().len() ==> was.transfers@[t].copies@.len()
                == 0 || self.unit_kept(was, t)),
            self.stores.unchanged_except(was.stores, q) && self.sizes == was.sizes && self.issuer()
                == was.issuer() && self.backs == was.backs && self.by_round == was.by_round,
            // No copy's end was told. The request slot has no copy in flight, or it still has what
            // it had for one.
            self.transfers@.len() == was.transfers@.len() && self.ran@.len() == was.ran@.len()
                && was.transfers@.len() == was.stores.request_slot_holders().len() && was.ran@.len()
                == was.stores.request_slot_holders().len(),
            forall|x: int|
                0 <= x < was.transfers@.len() && x != q ==> #[trigger] self.transfers@[x]
                    == was.transfers@[x],
            forall|x: int|
                0 <= x < was.transfers@.len() ==> was.transfers_right(
                    #[trigger] was.transfers@[x],
                    x,
                ),
            forall|x: int|
                0 <= x < was.ran@.len() && x != q ==> (#[trigger] self.ran@[x]).moved
                    == was.ran@[x].moved && self.ran@[x].out == was.ran@[x].out,
            0 <= q < was.stores.request_slot_holders().len() ==> was.transfers@[q].copies@.len()
                == 0 || self.copy_holds_kept(was, q, None),
        ensures
            self.same_sizes(was),
    {
        self.lemma_same_form(was, q, t);
        assert forall|e: int| 0 <= e < was.stores.count() implies pass_positions_stay(
            was.stores.store(e).pool(),
            (#[trigger] self.stores.store(e)).pool(),
        ) by {
            reveal(Stores::pass_positions_stay);
        }
        self.stores.lemma_names_stay(was.stores);
    }

    /// The same without the cached positions that passes made.
    pub(super) proof fn lemma_same_form(self, was: RequestSlotPages, q: int, t: int)
        requires
    // No unit changed but that of request slot `t`. That request slot has no copy in flight, or it
    // still has what it had for one.

            was.stores.inv() && units_match_slots(was.stores, was.units())
                && host_transfers::copy_holds::units_same_but(was.units(), self.units(), t) && (0
                <= t < was.stores.request_slot_holders().len() ==> was.transfers@[t].copies@.len()
                == 0 || self.unit_kept(was, t)),
            self.stores.slots_unchanged_except(was.stores, q) && self.sizes == was.sizes
                && self.issuer() == was.issuer() && self.backs == was.backs && self.by_round
                == was.by_round,
            // No copy's end was told. The request slot has no copy in flight, or it still has what
            // it had for one.
            self.transfers@.len() == was.transfers@.len() && self.ran@.len() == was.ran@.len()
                && was.transfers@.len() == was.stores.request_slot_holders().len() && was.ran@.len()
                == was.stores.request_slot_holders().len(),
            forall|x: int|
                0 <= x < was.transfers@.len() && x != q ==> #[trigger] self.transfers@[x]
                    == was.transfers@[x],
            forall|x: int|
                0 <= x < was.transfers@.len() ==> was.transfers_right(
                    #[trigger] was.transfers@[x],
                    x,
                ),
            forall|x: int|
                0 <= x < was.ran@.len() && x != q ==> (#[trigger] self.ran@[x]).moved
                    == was.ran@[x].moved && self.ran@[x].out == was.ran@[x].out,
            0 <= q < was.stores.request_slot_holders().len() ==> was.transfers@[q].copies@.len()
                == 0 || self.copy_holds_kept(was, q, None),
        ensures
            self.same_form(was) && was.copy_holds().subset_of(self.copy_holds()),
    {
        assert forall|x: int|
            0 <= x < was.stores().request_slot_holders().len() && x
                != q implies #[trigger] self.copies(x) == was.copies(x) by {
            assert(self.transfers@[x] == was.transfers@[x]);
        }
        assert forall|x: int|
            0 <= x < was.stores().request_slot_holders().len() && x
                != q implies #[trigger] self.moved(x) || was.copies(x).len() == 0 by {
            assert(was.transfers_right(was.transfers@[x], x) && self.ran@[x].moved
                == was.ran@[x].moved);
        }
        assert forall|x: int|
            0 <= x < was.stores().request_slot_holders().len() && x
                != q implies #[trigger] self.out(x) == was.out(x) || was.copies(x).len() == 0 by {
            assert(self.ran@[x].moved == was.ran@[x].moved);
        }
        was.stores.lemma_records();
        super::state_units::lemma_units_match_facts(was.stores, was.units());
        assert forall|x: int|
            0 <= x < was.stores().request_slot_holders().len() && x
                != q implies #[trigger] self.unit_kept(was, x) || was.copies(x).len() == 0 by {
            assert(self.out(x) == was.out(x) || was.copies(x).len() == 0);
            if x != t && was.copies(x).len() > 0 {
                self.lemma_unit_stays(was, t, x);
            }
        }
        self.lemma_copy_holds_beside(was, q);
        reveal(RequestSlotPages::same_pages);
        reveal(Stores::slots_unchanged_except);
        reveal(moves_on);
        assert forall|e: int| 0 <= e < was.stores().count() implies (#[trigger] self.stores().store(
            e,
        )).pool().pages() == was.stores().store(e).pool().pages() && self.stores().store(
            e,
        ).pool().reserved_pages() == was.stores().store(e).pool().reserved_pages() by {
            assert(moves_on(was.stores.store(e).pool(), self.stores.store(e).pool()));
        }
    }
}

} // verus!
