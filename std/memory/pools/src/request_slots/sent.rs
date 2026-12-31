//! **A record goes out** ([`Stores::launch`]): from now on it uses the pages that its batched
//! requests name, in every store, and the units of each.
#[cfg(verus_keep_ghost)]
use super::added_states::*;
use super::*;

verus! {

impl Stores {
    /// **Record `record` goes out.** `uses`: for each store the pages that its batched requests
    /// name, each in the list of a request slot that has a holder. `rows`: where the model keeps
    /// states, the request slot of each batched request and the step at its end. `words` gets the
    /// units of each, for the block. None of these pages and units is given to anybody else before
    /// the record is over.
    pub fn launch(
        &mut self,
        record: u64,
        rows: &[(usize, u64)],
        words: &mut Vec<UnitWords>,
        Ghost(uses): Ghost<Seq<Set<int>>>,
    )
        requires
            old(self).inv() && record > old(self).last_invocations().0 && uses.len() == old(
                self,
            ).count(),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> exists|q: int|
                    0 <= q < old(self).request_slot_holders().len() && old(
                        self,
                    ).request_slot_holders()[q] is Some && names(
                        #[trigger] old(self).store(e).list(q),
                        p,
                    ),
            old(self).units() is Some ==> rows@.len() > 0,
            forall|i: int|
                0 <= i < rows@.len() ==> (#[trigger] rows@[i]).0 < old(
                    self,
                ).request_slot_holders().len() && old(
                    self,
                ).request_slot_holders()[rows@[i].0 as int] is Some && old(self).unjudged(
                    rows@[i].0 as int,
                ) == 0,
            forall|i: int, j: int|
                0 <= i < j < rows@.len() ==> (#[trigger] rows@[i]).0 != (#[trigger] rows@[j]).0,
        ensures
            final(self).inv() && final(self).last_invocations() == (
                record as nat,
                old(self).last_invocations().1,
            ) && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks(),
            final(self).count() == old(self).count() && final(self).next() == old(self).next(),
            final(self).units() is Some == old(self).units() is Some,
            old(self).units() is Some ==> units_went(
                old(self).units()->0,
                final(self).units()->0,
                rows@,
                rows@.len() as int,
                final(words)@,
                record,
            ) && states_came(old(self).units()->0, final(self).units()->0, rows@, final(words)@),
            forall|e: int, x: int|
                0 <= e < old(self).count() && 0 <= x < old(self).request_slot_holders().len()
                    ==> #[trigger] final(self).store(e).list(x) == old(self).store(e).list(x),
            forall|e: int, x: int|
                0 <= e < old(self).count() && 0 <= x < old(self).request_slot_holders().len()
                    ==> #[trigger] final(self).store(e).first(x) == old(self).store(e).first(x),
            forall|e: int|
                0 <= e < old(self).count() ==> rises(
                    old(self).store(e).pool(),
                    (#[trigger] final(self).store(e)).pool(),
                ),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> final(self).store(
                    e,
                ).pool().used(p) == record,
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) && !old(self).store(
                    e,
                ).pool().owner(p).holders().contains(cache_holder()) ==> final(self).store(
                    e,
                ).pool().last_write_of(p) == record,
            forall|e: int, p: int|
                0 <= e < old(self).count() && 0 <= p < old(self).store(e).pool().pages()
                    ==> #[trigger] final(self).store(e).pool().owner(p) == old(self).store(
                    e,
                ).pool().owner(p),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(names);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(units_went);
        }
        let ghost was = *self;
        proof {
            was.lemma_all_held(uses);
        }
        self.pages_go(record, Ghost(uses));
        words.clear();
        let ghost mid = *self;
        self.note_batch_slots_of_pairs(rows);
        if let Some(u) = &mut self.units {
            let ghost first = *u;
            let mut i: usize = 0;
            proof {
                first.lemma_itself(-1);
                lemma_none_came(first, rows@, words@);
                assert forall|x: int| 0 <= x < rows@.len() implies (#[trigger] rows@[x]).0
                    < first.request_slots() && first.is_allocated(rows@[x].0 as int)
                    && first.unjudged_step_count(rows@[x].0 as int) == 0 by {
                    assert(was.units->0.is_allocated(rows@[x].0 as int) == (
                    was.request_slot_holders@[rows@[x].0 as int] is Some));
                    assert(was.unjudged(rows@[x].0 as int) == 0);
                }
                assert forall|x: int|
                    0 <= x < first.request_slots() implies #[trigger] first.slot_unchanged(
                    first,
                    x,
                ) by {
                    reveal(RecurrentStatePool::same_unjudged_units);
                }
                first.lemma_unchanged_free_units();
                assert(first.same_offers(first)) by {
                    reveal(RecurrentStatePool::same_offers);
                }
            }
            while i < rows.len()
                invariant
                    i <= rows@.len() && first.inv() && first.launched() < record && first.ended()
                        < record,
                    forall|x: int|
                        0 <= x < rows@.len() ==> (#[trigger] rows@[x]).0 < first.request_slots()
                            && first.is_allocated(rows@[x].0 as int) && first.unjudged_step_count(
                            rows@[x].0 as int,
                        ) == 0,
                    forall|x: int, y: int|
                        0 <= x < y < rows@.len() ==> (#[trigger] rows@[x]).0 != (
                        #[trigger] rows@[y]).0,
                    units_went(first, *u, rows@, i as int, words@, record) && states_came(
                        first,
                        *u,
                        rows@,
                        words@,
                    ) && words@.len() == i,
                decreases rows@.len() - i,
            {
                proof {
                    reveal(holder_ids_distinct);
                    reveal(names);
                    reveal(moves_on);
                    reveal(pass_positions_stay);
                    reveal(units_went);
                }
                let (q, end) = rows[i];
                let ghost before = *u;
                let ghost had = words@;
                proof {
                    assert(before.slot_unchanged(first, q as int)) by {
                        assert forall|x: int| 0 <= x < i implies (#[trigger] rows@[x]).0 != q by {
                            assert(rows@[i as int].0 == q);
                        }
                    }
                    first.lemma_launched();
                    first.lemma_words(q as int);
                    assert(first.last(q as int) <= first.launched());
                }
                let w = u.launch(q, end, record);
                words.push(w);
                proof {
                    lemma_one_went(first, before, *u, rows@, i as int, words@, record);
                    assert(words@.drop_last() =~= had);
                    lemma_one_came(first, before, *u, rows@, words@);
                }
                i += 1;
            }
        }
        self.launched_invocation = record;
        proof {
            if was.units is Some {
                assert forall|x: int|
                    0 <= x
                        < was.request_slot_holders@.len() implies #[trigger] self.units->0.is_allocated(
                x) == (was.request_slot_holders@[x] is Some) by {
                    assert(was.units->0.is_allocated(x) == (was.request_slot_holders@[x] is Some));
                    assert(self.units->0.is_allocated(x) == was.units->0.is_allocated(x));
                }
            }
            self.lemma_sent(was, mid, record, uses);
        }
    }

    /// Pages in the lists of request slots with a holder are held.
    pub(super) proof fn lemma_all_held(self, uses: Seq<Set<int>>)
        requires
            self.inv() && uses.len() == self.count(),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> exists|q: int|
                    0 <= q < self.request_slot_holders().len()
                        && self.request_slot_holders()[q] is Some && names(
                        #[trigger] self.store(e).list(q),
                        p,
                    ),
        ensures
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> held_page(
                    self.store(e).pool(),
                    p,
                ),
    {
        assert forall|e: int, p: int|
            0 <= e < uses.len() && #[trigger] uses[e].contains(p) implies held_page(
            self.store(e).pool(),
            p,
        ) by {
            assert(self.store_right(self.request_slot_holders@, e));
            self.store(e).lemma_listed_held(self.request_slot_holders@, e, p);
        }
    }

    /// The pages that record `record` uses are told to each store.
    pub(super) fn pages_go(&mut self, record: u64, Ghost(uses): Ghost<Seq<Set<int>>>)
        requires
            old(self).inv() && record > old(self).last_invocations().0 && uses.len() == old(
                self,
            ).count(),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> held_page(
                    old(self).store(e).pool(),
                    p,
                ),
        ensures
            *final(self) == (Stores { stores: final(self).stores, ..*old(self) })
                && final(self).pages_went(*old(self), record, uses),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(names);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        let n = self.stores.len();
        let mut e: usize = 0;
        while e < n
            invariant
                e <= n && n == was.stores@.len() && self.stores@.len() == n && was.inv() && record
                    > was.launched_invocation && uses.len() == n,
                self.units == was.units && self.launched_invocation == was.launched_invocation
                    && self.finished_invocation == was.finished_invocation
                    && self.request_slot_holders == was.request_slot_holders && self.next
                    == was.next && self.marks == was.marks,
                forall|x: int, p: int|
                    0 <= x < n && #[trigger] uses[x].contains(p) ==> held_page(
                        was.store(x).pool(),
                        p,
                    ),
                forall|x: int|
                    0 <= x < e ==> #[trigger] went(
                        self.store(x),
                        was.store(x),
                        was.request_slot_holders@,
                        x,
                        record,
                        uses[x],
                    ),
                forall|x: int| e <= x < n ==> #[trigger] self.store(x) == was.store(x),
            decreases n - e,
        {
            proof {
                reveal(holder_ids_distinct);
                reveal(names);
                reveal(moves_on);
                reveal(pass_positions_stay);
            }
            let ghost before = *self;
            assert(was.store_right(was.request_slot_holders@, e as int));
            assert(self.store(e as int) == was.store(e as int));
            self.stores[e].launch(
                record,
                Ghost(uses[e as int]),
                Ghost(was.request_slot_holders@),
                Ghost(e as int),
            );
            assert forall|x: int| 0 <= x < e + 1 implies #[trigger] went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            ) by {
                if x < e {
                    assert(self.store(x) == before.store(x));
                }
            }
            assert forall|x: int| e + 1 <= x < n implies #[trigger] self.store(x) == was.store(
                x,
            ) by {
                assert(self.store(x) == before.store(x));
            }
            e += 1;
        }
    }

    /// Each store was told of record `record`.
    pub(super) open spec fn pages_went(
        self,
        was: Stores,
        record: u64,
        uses: Seq<Set<int>>,
    ) -> bool {
        self.stores@.len() == was.stores@.len() && forall|x: int|
            0 <= x < was.stores@.len() ==> #[trigger] went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            )
    }

    /// All is right after a record whose pages were told and whose batched requests have their
    /// units.
    pub(super) proof fn lemma_sent(self, was: Stores, mid: Stores, record: u64, uses: Seq<Set<int>>)
        requires
            was.inv() && record > was.launched_invocation && uses.len() == was.count(),
            mid == (Stores { stores: mid.stores, ..was }) && mid.pages_went(was, record, uses),
            self == (Stores {
                units: self.units,
                launched_invocation: record,
                on_last: self.on_last,
                ..mid
            }) && self.units_right(self.request_slot_holders@) && self.last_invocation_slots_ok(),
        ensures
            self.inv(),
            forall|e: int, x: int|
                0 <= e < was.count() && 0 <= x < was.request_slot_holders().len()
                    ==> #[trigger] self.store(e).list(x) == was.store(e).list(x),
            forall|e: int, x: int|
                0 <= e < was.count() && 0 <= x < was.request_slot_holders().len()
                    ==> #[trigger] self.store(e).first(x) == was.store(e).first(x),
            forall|e: int|
                0 <= e < was.count() ==> rises(
                    was.store(e).pool(),
                    (#[trigger] self.store(e)).pool(),
                ),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> self.store(e).pool().used(
                    p,
                ) == record,
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) && !was.store(e).pool().owner(
                    p,
                ).holders().contains(cache_holder()) ==> self.store(e).pool().last_write_of(p)
                    == record,
            forall|e: int, p: int|
                0 <= e < was.count() && 0 <= p < was.store(e).pool().pages()
                    ==> #[trigger] self.store(e).pool().owner(p) == was.store(e).pool().owner(p),
    {
        reveal(holder_ids_distinct);
        reveal(names);
        reveal(moves_on);
        reveal(pass_positions_stay);
        let n = was.stores@.len();
        assert forall|x: int| 0 <= x < was.count() implies rises(
            was.store(x).pool(),
            (#[trigger] self.store(x)).pool(),
        ) by {
            assert(mid.store(x) == self.store(x));
            assert(went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            ));
        }
        assert forall|x: int| 0 <= x < n implies #[trigger] self.store_right(
            self.request_slot_holders@,
            x,
        ) by {
            assert(mid.store(x) == self.store(x));
            assert(went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            ));
            assert(was.store_right(was.request_slot_holders@, x));
        }
        assert forall|x: int, y: int|
            0 <= x < was.count() && 0 <= y
                < was.request_slot_holders@.len() implies #[trigger] self.store(x).list(y)
            == was.store(x).list(y) by {
            assert(mid.store(x) == self.store(x));
            assert(went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            ));
        }
        assert forall|x: int, y: int|
            0 <= x < was.count() && 0 <= y
                < was.request_slot_holders@.len() implies #[trigger] self.store(x).first(y)
            == was.store(x).first(y) by {
            assert(mid.store(x) == self.store(x));
            assert(went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            ));
        }
        assert forall|x: int, p: int|
            0 <= x < was.count() && 0 <= p < was.store(x).pool().pages() && was.store(
                x,
            ).pool().owner(p) is SoleWriter implies #[trigger] self.store(x).pool().owner(p)
            == was.store(x).pool().owner(p) by {
            assert(mid.store(x) == self.store(x));
            assert(went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            ));
        }
        assert forall|x: int, p: int|
            0 <= x < was.count() && 0 <= p < was.store(
                x,
            ).pool().pages() implies #[trigger] self.store(x).pool().owner(p) == was.store(
            x,
        ).pool().owner(p) by {
            assert(mid.store(x) == self.store(x));
            assert(went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            ));
        }
        assert forall|x: int, p: int|
            0 <= x < uses.len() && #[trigger] uses[x].contains(p) implies self.store(x).pool().used(
            p,
        ) == record by {
            assert(mid.store(x) == self.store(x));
            assert(went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            ));
        }
        assert forall|x: int, p: int|
            0 <= x < uses.len() && #[trigger] uses[x].contains(p) && !was.store(x).pool().owner(
                p,
            ).holders().contains(cache_holder()) implies self.store(x).pool().last_write_of(p)
            == record by {
            assert(mid.store(x) == self.store(x));
            assert(went(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
                uses[x],
            ));
        }
        self.lemma_marks_stay(was);
    }
}

} // verus!
