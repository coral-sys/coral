//! **What ends** (`RequestSlotPages`): a record is over, steps are judged, a request leaves its
//! slot.
use super::*;

verus! {

impl RequestSlotPages {
    /// **Every record up to `record` is over** (`Stores::finish_invocation_in_stores`).
    pub fn over(&mut self, record: u64)
        requires
            old(self).inv() && old(self).stores().last_invocations().1 <= record <= old(
                self,
            ).stores().last_invocations().0,
        ensures
            final(self).inv() && final(self).sizes() == old(self).sizes() && final(self).log()
                == old(self).log() && final(self).issuer() == old(self).issuer(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            final(self).stores().last_invocations() == (
                old(self).stores().last_invocations().0,
                record as nat,
            ) && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders() && final(self).stores().marks() == old(
                self,
            ).stores().marks(),
            final(self).stores().count() == old(self).stores().count()
                && final(self).stores().next() == old(self).stores().next(),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> (#[trigger] final(self).stores().store(
                    e,
                )).pool().pages() == old(self).stores().store(e).pool().pages()
                    && final(self).stores().store(e).pool().reserved_pages() == old(
                    self,
                ).stores().store(e).pool().reserved_pages(),
            forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).list(x) == old(self).stores().store(e).list(x),
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
            final(self).same_sizes(*old(self)),
            final(self).same_but_completed(*old(self)),
    {
        let ghost was = *self;
        proof {
            was.lemma_units_ready();
        }
        self.stores.finish_invocation_in_stores(record);
        self.units.finish(record);
        self.done = record;
        proof {
            was.lemma_units_ready();
            state_units::lemma_records_counted(
                (was.stores, was.units()),
                (self.stores, self.units()),
            );
            lemma_claims_stay(was.units(), self.units());
            self.lemma_keeps_by_log(was);
            self.lemma_ties_stay(was, -1);
            self.lemma_stamps_stay(was);
            self.lemma_only_copies_after_move(was, -1);
            self.numbers.lemma_same_lists(was.stores, self.stores);
            self.lemma_unjudged_kept(was, -1);
            self.stores.lemma_names_stay(was.stores);
            assert forall|x: int|
                0 <= x
                    < was.stores().request_slot_holders().len() implies #[trigger] self.copy_holds_kept(
            was, x, None) by {
                assert(was.transfers_right(was.transfers@[x], x));
                was.stores.lemma_records();
                was.lemma_units_ready();
                self.lemma_unit_stays(was, -1, x);
                self.lemma_copy_holds_itself(was, x);
            }
            self.lemma_copy_holds_kept(was, None);
            assert forall|e: int| 0 <= e < was.stores().count() implies (
            #[trigger] self.stores().store(e)).pool().pages() == was.stores().store(
                e,
            ).pool().pages() && self.stores().store(e).pool().reserved_pages()
                == was.stores().store(e).pool().reserved_pages() by {
                reveal(moves_on);
                assert(moves_on(was.stores.store(e).pool(), self.stores.store(e).pool()));
            }
            assert(self.same_pages(was)) by {
                reveal(RequestSlotPages::same_pages);
            }
            assert forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x
                    < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
                e,
                x,
            ) by {
                assert(was.cells_right(e, x));
            }
            assert(self.same_but_completed(was)) by {
                reveal(RequestSlotPages::same_but_completed);
                reveal(coral_memory_pools::units::RecurrentStatePool::unchanged_except);
                assert forall|x: int|
                    0 <= x
                        < was.stores().request_slot_holders().len() implies #[trigger] self.state_units().unjudged(
                x) == was.state_units().unjudged(x) by {
                    assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
                }
                assert forall|e: int, x: int|
                    0 <= e < was.stores().count() && 0 <= x
                        < was.stores().request_slot_holders().len() implies #[trigger] self.first(
                    e,
                    x,
                ) == was.first(e, x) by {
                    assert(self.stores.store(e).first(x) == was.stores.store(e).first(x));
                }
            }
        }
    }

    /// Every record up to `record` is over, as far as records went. One that was told before is not
    /// told again.
    pub fn complete_records_through(&mut self, record: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).sizes() == old(self).sizes() && final(self).log()
                == old(self).log(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            final(self).same_sizes(*old(self)),
            final(self).stores().last_invocations().0 == old(self).stores().last_invocations().0
                && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders() && final(self).stores().marks() == old(
                self,
            ).stores().marks(),
            final(self).stores().count() == old(self).stores().count()
                && final(self).stores().next() == old(self).stores().next(),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> (#[trigger] final(self).stores().store(
                    e,
                )).pool().pages() == old(self).stores().store(e).pool().pages()
                    && final(self).stores().store(e).pool().reserved_pages() == old(
                    self,
                ).stores().store(e).pool().reserved_pages(),
            forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).list(x) == old(self).stores().store(e).list(x),
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
            final(self).same_but_completed(*old(self)),
            // No record that is not over is told so.
            final(self).stores().last_invocations().1 <= record
                || final(self).stores().last_invocations().1 == old(
                self,
            ).stores().last_invocations().1,
    {
        proof {
            self.lemma_waited_itself();
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        let n = if record < self.last_launched {
            record
        } else {
            self.last_launched
        };
        if n > self.done {
            self.over(n);
        }
    }

    /// **The first `n` steps of request slot `q` are judged**: the pages that they fill are written
    /// no more (`Stores::judged`), and may be offered to the prefix cache.
    pub fn judged(&mut self, q: usize, n: usize, Ghost(open): Ghost<Seq<int>>)
        requires
            old(self).inv() && q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && open.len() == old(
                self,
            ).stores().count(),
            forall|e: int|
                0 <= e < open.len() ==> old(
                    self,
                ).stores().request_slot_holders()[q as int]->0.first_open_pages[e]
                    <= #[trigger] open[e] && open[e] <= old(self).stores().store(e).list(
                    q as int,
                ).len(),
            old(self).judged_to(q as int) <= n <= old(self).chain(q as int).len() && old(
                self,
            ).state_units().unjudged(q as int) == 0,
            // What a copy still brings, or failed to bring, is no step that counts. What it brought
            // is judged as a whole, for it was where it ran.
            !old(self).bare(q as int) && (old(self).moved(q as int) ==> n == old(self).chain(
                q as int,
            ).len() && !old(self).copy_in_flight(q as int)),
            forall|e: int|
                0 <= e < open.len() && 0 < old(self).sizes()[e] ==> (old(self).first(e, q as int)
                    + #[trigger] open[e]) * old(self).sizes()[e] <= n < (old(self).first(
                    e,
                    q as int,
                ) + open[e] + 1) * old(self).sizes()[e],
        ensures
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).moved(x) == (old(self).moved(x) && x != q),
            forall|x: int| #[trigger] final(self).copy_in_flight(x) == old(self).copy_in_flight(x),
            forall|x: int| #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int| #[trigger]
                final(self).failed_or_cancelled(x) == old(self).failed_or_cancelled(x),
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).sizes() == old(
                self,
            ).sizes() && final(self).log() == old(self).log(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == if x == q {
                    n as nat
                } else {
                    old(self).judged_to(x)
                },
            final(self).stores().unchanged_except(old(self).stores(), q as int)
                && final(self).stores().marks() == old(self).stores().marks() && final(self).units()
                == old(self).units(),
            final(self).stores().request_slot_holders()[q as int] == Some(
                RequestSlotHolder {
                    holder_id: old(self).stores().request_slot_holders()[q as int]->0.holder_id,
                    first_open_pages: open,
                },
            ),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> #[trigger] final(self).stores().store(e)
                    == old(self).stores().store(e),
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        let ghost was = *self;
        self.stores.judged(q, Ghost(open));
        proof {
            reveal(Stores::slots_unchanged_except);
            self.numbers.lemma_same_lists(was.stores, self.stores);
        }
        let r = self.ran[q];
        self.ran.set(q, RequestProgress { good: n, moved: false, ..r });
        proof {
            self.lemma_same_sizes(was, q as int, -1);
            assert(was.ran_right(was.ran@[q as int], q as int));
            reveal(Stores::slots_unchanged_except);
            self.good@ = was.good@.update(q as int, n as nat);
            lemma_same_cached(was.stores, self.stores);
            lemma_claims_stay(was.units(), self.units());
            self.lemma_keeps_by_log(was);
            self.lemma_ties_stay(was, -1);
            self.lemma_rounds_stay(was, q as int);
            self.lemma_stamps_stay(was);
            self.lemma_only_copies_after_move(was, q as int);
            assert forall|x: int| 0 <= x < self.stores.request_slot_holders().len() implies covers(
                #[trigger] self.state_units().unjudged(x) as int,
                self.chains@[x].len() - self.good@[x],
            ) by {
                assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
                assert(covers(
                    was.state_units().unjudged(x) as int,
                    was.chains@[x].len() - was.good@[x],
                ));
            }
            assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
                #[trigger] self.ran@[x],
                x,
            ) by {
                assert(was.ran_right(was.ran@[x], x));
            }
            self.lemma_judged_cells(was, q as int, n as int, open);
            self.lemma_same_sizes(was, q as int, -1);
        }
    }

    /// The cells stay right: only more of the request slot's steps are judged, and its open pages
    /// lie behind them.
    proof fn lemma_judged_cells(self, was: RequestSlotPages, q: int, n: int, open: Seq<int>)
        requires
            was.inv() && 0 <= q < was.stores.request_slot_holders().len()
                && was.stores.request_slot_holders()[q] is Some && open.len() == was.stores.count(),
            self == (RequestSlotPages {
                stores: self.stores,
                ran: self.ran,
                good: self.good,
                ..was
            }) && self.good@ == was.good@.update(q, n as nat) && self.ran@.len() == was.ran@.len(),
            was.ran@.len() == was.stores.request_slot_holders().len() && self.ran@
                == was.ran@.update(
                q,
                RequestProgress { good: n as usize, moved: false, ..was.ran@[q] },
            ),
            self.stores.count() == was.stores.count() && self.stores.request_slot_holders().len()
                == was.stores.request_slot_holders().len(),
            forall|x: int|
                0 <= x < was.stores.request_slot_holders().len() && x != q
                    ==> #[trigger] self.stores.request_slot_holders()[x]
                    == was.stores.request_slot_holders()[x],
            self.stores.request_slot_holders()[q] matches Some(h) && h.first_open_pages == open,
            forall|e: int|
                0 <= e < was.stores.count() ==> #[trigger] self.stores.store(e) == was.stores.store(
                    e,
                ),
            forall|e: int|
                0 <= e < open.len() ==> was.stores.request_slot_holders()[q]->0.first_open_pages[e]
                    <= #[trigger] open[e],
            was.judged_to(q) <= n <= was.chain(q).len() && !was.bare(q) && (was.moved(q) ==> n
                == was.chain(q).len()),
            forall|e: int|
                0 <= e < open.len() && 0 < was.sizes()[e] ==> (was.first(e, q) + #[trigger] open[e])
                    * was.sizes()[e] <= n < (was.first(e, q) + open[e] + 1) * was.sizes()[e],
        ensures
            forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x < self.stores.request_slot_holders().len()
                    ==> #[trigger] self.cells_right(e, x),
    {
        assert forall|e: int, x: int|
            0 <= e < self.stores.count() && 0 <= x
                < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
            e,
            x,
        ) by {
            assert(was.cells_right(e, x));
            assert(self.stores.store(e) == was.stores.store(e));
            if let Some(b) = self.back(e) {
                if x == q && 0 < self.sizes@[e] && !was.moved(x) {
                    lemma_gone_rises(
                        was.good@[x] as int,
                        n as int,
                        b as int,
                        self.sizes@[e] as int,
                    );
                }
            }
        }
    }

    /// **After `vacate` the host's numbers and the waiting states are right at every request
    /// slot**: request slot `q` is empty with nothing waiting, and every other one is as it was.
    proof fn lemma_vacated_counts(self, was: RequestSlotPages, q: int)
        requires
            was.inv() && 0 <= q < was.stores.request_slot_holders().len(),
            self.chains@ == was.chains@.insert(q, Seq::empty()) && self.good@ == was.good@.update(
                q,
                0,
            ),
            self.ran@ == was.ran@.update(
                q,
                RequestProgress {
                    here: false,
                    steps: 0,
                    last: 0,
                    good: 0,
                    waits: 0,
                    run: 0,
                    before: 0,
                    moved: false,
                    bare: false,
                    out: false,
                    stepped: false,
                },
            ),
            self.stores.request_slot_holders().len() == was.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is None,
            forall|x: int|
                0 <= x < was.stores.request_slot_holders().len() && x != q
                    ==> #[trigger] self.stores.request_slot_holders()[x]
                    == was.stores.request_slot_holders()[x],
            self.state_units().unjudged(q) == 0,
            forall|x: int|
                0 <= x < was.stores.request_slot_holders().len() && x != q
                    ==> #[trigger] self.state_units().unjudged(x) == was.state_units().unjudged(x),
        ensures
            forall|x: int| 0 <= x < self.ran@.len() ==> self.ran_right(#[trigger] self.ran@[x], x),
            forall|x: int|
                0 <= x < self.stores.request_slot_holders().len() ==> covers(
                    #[trigger] self.state_units().unjudged(x) as int,
                    self.chains@[x].len() - self.good@[x],
                ),
    {
        assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
            #[trigger] self.ran@[x],
            x,
        ) by {
            if x != q {
                assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
                assert(was.ran_right(was.ran@[x], x));
            }
        }
        assert forall|x: int| 0 <= x < self.stores.request_slot_holders().len() implies covers(
            #[trigger] self.state_units().unjudged(x) as int,
            self.chains@[x].len() - self.good@[x],
        ) by {
            if x != q {
                assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
                assert(covers(
                    was.state_units().unjudged(x) as int,
                    was.chains@[x].len() - was.good@[x],
                ));
            }
        }
    }

    /// **The request of request slot `q` is over, and gives back everything**
    /// (`Stores::release_whole_request_slot`). What the prefix cache keeps of it stays in its
    /// cells.
    pub fn vacate(&mut self, q: usize)
        requires
            old(self).inv() && q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some,
            forall|i: int|
                0 <= i < old(self).stores().marks().len() ==> (#[trigger] old(
                    self,
                ).stores().marks()[i]).request_slot != q,
            // A copy that is on its way holds the request slot's places.
            !old(self).copy_in_flight(q as int),
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).sizes() == old(
                self,
            ).sizes() && final(self).log() == old(self).log(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            final(self).stores().unchanged_except(old(self).stores(), q as int)
                && final(self).stores().marks() == old(self).stores().marks()
                && final(self).stores().next() == old(self).stores().next(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
            forall|x: int| #[trigger] final(self).copy_in_flight(x) == old(self).copy_in_flight(x),
            forall|x: int| #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int| #[trigger]
                final(self).failed_or_cancelled(x) == old(self).failed_or_cancelled(x),
            final(self).stores().request_slot_holders()[q as int] is None && final(self).chain(
                q as int,
            ).len() == 0 && final(self).judged_to(q as int) == 0,
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        let ghost was = *self;
        proof {
            assert(was.state_units().allocated(q as int) && was.state_units().inv()) by {
                was.lemma_units_ready();
            }
        }
        proof {
            assert(was.transfers_right(was.transfers@[q as int], q as int));
        }
        self.stores.release_whole_request_slot(q);
        self.units.release(q);
        proof {
            reveal(Stores::slots_unchanged_except);
        }
        self.numbers.moved_all(q, Ghost(was.stores), Ghost(self.stores));
        self.ran.set(
            q,
            RequestProgress {
                here: false,
                steps: 0,
                last: 0,
                good: 0,
                waits: 0,
                run: 0,
                before: 0,
                moved: false,
                bare: false,
                out: false,
                stepped: false,
            },
        );
        proof {
            was.lemma_rounds_len();
        }
        self.rounds.set(q, None);
        proof {
            self.lemma_same_sizes(was, q as int, q as int);
            reveal(Stores::slots_unchanged_except);
            assert(units_match_slots(was.stores, was.units())) by {
                was.lemma_units_ready();
            }
            state_units::lemma_slot_moved(
                (was.stores, was.units()),
                (self.stores, self.units()),
                q as int,
            );
            self.chains@ = was.chains@.insert(q as int, Seq::empty());
            self.good@ = was.good@.update(q as int, 0);
            // The units gave back request slot `q` with no step waiting, and kept every other
            // one's.
            self.lemma_unjudged_kept(was, q as int);
            assert(self.state_units().unjudged(q as int) == self.units.unjudged(q as int));
            self.lemma_vacated_counts(was, q as int);
            reveal(claims_stay);
            self.lemma_keeps_by_log(was);
            self.lemma_ties_stay(was, q as int);
            self.lemma_stamps_stay(was);
            self.lemma_only_copies_after_move(was, q as int);
            self.lemma_ties_all(q as int);
            assert forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x
                    < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
                e,
                x,
            ) by {
                assert(was.cells_right(e, x));
            }
            self.lemma_same_sizes(was, q as int, q as int);
        }
    }
}

} // verus!
