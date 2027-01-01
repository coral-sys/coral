//! **The positions that a proposing network's passes made in the request slots' pages**
//! (`coral_memory_pools::request_slots::passes`), with the number of positions that a page of each
//! store has.
#[cfg(verus_keep_ghost)]
use super::shared::lemma_claims_stay;
use super::RequestSlotPages;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    held::pass_positions_stay,
    request_slots::{units_stand, RequestSlotStore, Stores},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_decreases;
use vstd::prelude::*;

verus! {

impl RequestSlotPages {
    /// The positions in a page of store `e`, for the host: 0 where there is no such store, or where
    /// no step reads it across steps.
    pub closed spec fn cells_of(self, e: int) -> int {
        if 0 <= e < self.cells@.len() {
            self.cells@[e] as int
        } else {
            0
        }
    }

    /// This is the number by which the pages' steps are counted.
    pub proof fn lemma_page_cells(self, e: int)
        requires
            self.inv(),
        ensures
            self.cells_of(e) >= 0 && (0 <= e < self.sizes().len() ==> self.cells_of(e)
                == self.sizes()[e]) && (0 < self.cells_of(e) ==> 0 <= e < self.sizes().len()),
    {
        if 0 <= e < self.sizes@.len() {
            assert(self.cells@[e] == self.sizes@[e]);
        }
    }

    /// **The first position that a pass may read in store `e` for batched request `row` of the last
    /// record**, of the `old` that it finds (`Stores::first_row`). The first stage of a pass made
    /// each position from there on, after its page was given out or came back.
    pub fn first_position(&self, e: usize, batch_index: usize, old: u32) -> (f: u32)
        requires
            self.inv(),
        ensures
            f <= old,
            f < old ==> 0 < self.cells_of(e as int) && e < self.stores().count() && (
            self.stores().slot_of(batch_index as int) matches Some(q) && self.stores().store(
                e as int,
            ).positions_readable_between(q, self.cells_of(e as int), f as int, old as int)),
    {
        if e >= self.cells.len() {
            return old;
        }
        self.stores.first_row(e, batch_index, old, self.cells[e])
    }

    /// Nothing moved but what is known of the positions of the pages.
    // verus-lint: allow(no-new-open-spec): what a pass leaves alone
    pub open spec fn same_but_pass_positions(self, was: RequestSlotPages) -> bool {
        self.over_stores(was, self.stores()) && self.stores().same_but_pass_positions(was.stores())
    }

    /// Where nothing moved.
    pub proof fn lemma_pages_still(self)
        ensures
            self.same_but_pass_positions(self),
    {
        self.stores.lemma_rows_itself();
    }

    /// Two such moves, one after the other.
    pub proof fn lemma_pages_moved_twice(
        a: RequestSlotPages,
        b: RequestSlotPages,
        c: RequestSlotPages,
    )
        requires
            b.same_but_pass_positions(a) && c.same_but_pass_positions(b),
        ensures
            c.same_but_pass_positions(a),
    {
        Stores::lemma_rows_twice(a.stores, b.stores, c.stores);
    }

    /// After such a move all is right, and stands as it did.
    pub proof fn lemma_pages_moved(self, was: RequestSlotPages)
        requires
            was.inv() && self.stores().inv() && self.same_but_pass_positions(was),
        ensures
            self.inv() && self.same_form(was) && was.copy_holds().subset_of(self.copy_holds())
                && self.sizes() == was.sizes() && self.log() == was.log() && self.keeps_cache(was)
                && self.adds_no_state(was),
            forall|x: int| #[trigger] self.chain(x) == was.chain(x),
            forall|x: int| #[trigger] self.judged_to(x) == was.judged_to(x),
    {
        reveal(Stores::same_but_pass_positions);
        reveal(RequestSlotStore::same_but_pass_positions);
        self.stores.lemma_same_but_rows(was.stores);
        if let Some(u) = was.units() {
            was.stores.lemma_records();
            was.lemma_units_ready();
            u.lemma_itself(-1);
        }
        was.lemma_units_ready();
        coral_memory_pools::request_slots::lemma_same_slots_itself(was.units());
        assert(units_stand(was.units(), self.units(), -1));
        self.lemma_lent_form(was);
        lemma_claims_stay(was.units(), self.units());
        self.lemma_keeps_by_log(was);
    }

    /// **Pass `record` went**, and left for batched request `row` of the last record the positions
    /// `at` (`Stores::pass_went`).
    pub fn record_pass_launch(
        &mut self,
        e: usize,
        batch_index: usize,
        at: (u32, u32, u32),
        Ghost(record): Ghost<nat>,
    )
        requires
            old(self).inv() && at.0 <= at.1 <= at.2 && record > old(
                self,
            ).stores().last_invocations().0,
        ensures
            final(self).inv() && final(self).same_but_pass_positions(*old(self))
                && final(self).same_form(*old(self)) && old(self).copy_holds().subset_of(
                final(self).copy_holds(),
            ) && final(self).log() == old(self).log() && final(self).keeps_cache(*old(self))
                && final(self).adds_no_state(*old(self)),
            forall|x: int| #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int| #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            0 < old(self).cells_of(e as int) <= u32::MAX && e < old(self).stores().count() && at.0
                < at.2 ==> (old(self).stores().slot_of(batch_index as int) matches Some(q)
                ==> final(self).stores().store(e as int).passed_in(
                old(self).stores().store(e as int),
                q,
                (at.0 as int, at.1 as int, at.2 as int),
                old(self).cells_of(e as int),
                record,
            )),
            e < old(self).stores().count() ==> final(self).stores().named_beside(
                old(self).stores(),
                e as int,
                batch_index as int,
                (at.0 as int, at.1 as int, at.2 as int),
                old(self).cells_of(e as int),
                record,
            ) || old(self).cells_of(e as int) == 0 || old(self).cells_of(e as int) > u32::MAX,
            e >= old(self).stores().count() || old(self).cells_of(e as int) == 0 || old(
                self,
            ).cells_of(e as int) > u32::MAX ==> final(self).stores() == old(self).stores(),
            forall|x: int|
                0 <= x < old(self).stores().count() && x != e
                    ==> #[trigger] final(self).stores().store(x) == old(self).stores().store(x),
    {
        let ghost was = *self;
        if e < self.cells.len() {
            self.stores.pass_went(e, batch_index, at, self.cells[e], Ghost(record));
        }
        proof {
            reveal(Stores::same_but_pass_positions);
            reveal(RequestSlotStore::same_but_pass_positions);
            self.lemma_pages_moved(was);
        }
    }

    /// In each store for which `pages` names some, the pages after the steps that request slot `q`
    /// has there, up to `steps`, come back by a copy: no position that a pass made counts in them.
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    pub(super) fn pages_come_back(&mut self, q: usize, pages: &Ragged<u32>, steps: usize)
        requires
            0 < steps && old(self).inv() && q < old(self).stores().request_slot_holders().len()
                && old(self).stores().request_slot_holders()[q as int] is Some && pages@.len()
                == old(self).stores().count(),
        ensures
            final(self).inv() && final(self).same_but_pass_positions(*old(self))
                && final(self).stores().names_stay(old(self).stores()),
    {
        let ghost was = *self;
        proof {
            reveal(Stores::same_but_pass_positions);
            reveal(RequestSlotStore::same_but_pass_positions);
            assert forall|x: int| 0 <= x < was.stores.count() implies pass_positions_stay(
                was.stores.store(x).pool(),
                (#[trigger] self.stores.store(x)).pool(),
            ) by {
                reveal(pass_positions_stay);
            }
            self.stores.lemma_names_stay(was.stores);
        }
        let mut e: usize = 0;
        while e < self.cells.len()
            invariant
                0 < steps && self.inv() && self.same_but_pass_positions(was)
                    && self.stores().names_stay(was.stores()) && e <= self.cells@.len()
                    && self.cells@.len() == self.stores().count() == pages@.len(),
                q < self.stores().request_slot_holders().len()
                    && self.stores().request_slot_holders()[q as int] is Some,
            decreases self.cells@.len() - e,
        {
            let size = self.cells[e];
            if size > 0 && !pages.row(e).is_empty() {
                let from = self.filled_of(e, q) / size;
                proof {
                    if steps % size != 0 {
                        lemma_div_decreases(steps as int, size as int);
                    }
                }
                let to = if steps % size == 0 {
                    steps / size
                } else {
                    steps / size + 1
                };
                let ghost before = *self;
                self.stores.note_pages_restored(e, q, from, to);
                proof {
                    reveal(Stores::same_but_pass_positions);
                    reveal(RequestSlotStore::same_but_pass_positions);
                    self.lemma_pages_moved(before);
                    Stores::lemma_rows_twice(was.stores, before.stores, self.stores);
                    assert forall|x: int|
                        0 <= x < before.stores.count() implies pass_positions_stay(
                        before.stores.store(x).pool(),
                        (#[trigger] self.stores.store(x)).pool(),
                    ) by {
                        reveal(pass_positions_stay);
                        assert(self.stores.store(x).same_but_pass_positions(
                            before.stores.store(x),
                        ));
                    }
                    self.stores.lemma_names_stay(before.stores);
                    assert forall|x: int| 0 <= x < was.stores.count() implies (
                    #[trigger] before.stores.store(x)).pool().pages() == was.stores.store(
                        x,
                    ).pool().pages() by {
                        assert(before.stores.store(x).same_but_pass_positions(was.stores.store(x)));
                    }
                    Stores::lemma_names_twice(was.stores, before.stores, self.stores);
                }
            }
            e += 1;
        }
    }
}

} // verus!
