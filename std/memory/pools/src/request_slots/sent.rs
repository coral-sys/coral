//! **A record goes out** ([`Stores::launch`]): from now on it uses the pages that its batched
//! requests name, in every store.
use super::*;

verus! {

impl Stores {
    /// **Record `record` goes out.** `uses`: for each store the pages that its batched requests
    /// name, each in the list of a request slot that has a holder. `rows`: the request slot of each
    /// batched request and the step at its end. None of these pages is given to anybody else before
    /// the record is over. The units of the rows go by [`super::StateUnits::launch`].
    pub fn launch(&mut self, record: u64, rows: &[(usize, u64)], Ghost(uses): Ghost<Seq<Set<int>>>)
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
            forall|i: int|
                0 <= i < rows@.len() ==> (#[trigger] rows@[i]).0 < old(
                    self,
                ).request_slot_holders().len() && old(
                    self,
                ).request_slot_holders()[rows@[i].0 as int] is Some,
            forall|i: int, j: int|
                0 <= i < j < rows@.len() ==> (#[trigger] rows@[i]).0 != (#[trigger] rows@[j]).0,
        ensures
            final(self).inv() && final(self).last_invocations() == (
                record as nat,
                old(self).last_invocations().1,
            ) && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks(),
            final(self).count() == old(self).count() && final(self).next() == old(self).next(),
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
        }
        let ghost was = *self;
        proof {
            was.lemma_all_held(uses);
        }
        self.pages_go(record, Ghost(uses));
        let ghost mid = *self;
        self.note_batch_slots_of_pairs(rows);
        self.launched_invocation = record;
        proof {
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
                self.launched_invocation == was.launched_invocation && self.finished_invocation
                    == was.finished_invocation && self.request_slot_holders
                    == was.request_slot_holders && self.next == was.next && self.marks == was.marks,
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

    /// All is right after a record whose pages were told.
    pub(super) proof fn lemma_sent(self, was: Stores, mid: Stores, record: u64, uses: Seq<Set<int>>)
        requires
            was.inv() && record > was.launched_invocation && uses.len() == was.count(),
            mid == (Stores { stores: mid.stores, ..was }) && mid.pages_went(was, record, uses),
            self == (Stores { launched_invocation: record, on_last: self.on_last, ..mid })
                && self.last_invocation_slots_ok(),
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
