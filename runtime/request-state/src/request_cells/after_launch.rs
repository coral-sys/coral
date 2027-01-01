//! **A launched record leaves the request slots right**: whose pages it writes, whose steps go up,
//! and what stays for all others.
use super::*;

verus! {

impl RequestSlotPages {
    /// Each of these pages is in the list of a request slot that somebody has.
    pub(super) proof fn lemma_used_listed(
        self,
        requests: Seq<RequestSlotSteps>,
        uses: Seq<Set<int>>,
    )
        requires
            forall|s: int| 0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
            uses == Seq::new(self.stores().count(), |e: int| self.used_by(requests, e)),
        ensures
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> exists|q: int|
                    0 <= q < self.stores().request_slot_holders().len()
                        && self.stores().request_slot_holders()[q] is Some && names(
                        #[trigger] self.stores().store(e).list(q),
                        p,
                    ),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::used_by);
        assert forall|e: int, p: int|
            0 <= e < uses.len() && #[trigger] uses[e].contains(p) implies exists|q: int|
            0 <= q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some && names(
                #[trigger] self.stores().store(e).list(q),
                p,
            ) by {
            let s = choose|s: int|
                0 <= s < requests.len() && (#[trigger] requests[s]).request_slot >= 0 && names(
                    self.stores().store(e).list(requests[s].request_slot),
                    p,
                );
            assert(self.has_room(requests[s]));
            assert(names(self.stores().store(e).list(requests[s].request_slot), p));
        }
    }

    /// The host's numbers for the batched requests' slots are what the lemmas about them ask for.
    pub(super) proof fn lemma_all_go(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        waits: Seq<nat>,
    )
        requires
            forall|s: int|
                0 <= s < requests.len() ==> numbered((#[trigger] requests[s]).new) && 0
                    < requests[s].new.len() <= usize::MAX,
            forall|k: int|
                0 <= k < requests.len() ==> now.ran@[(#[trigger] requests[k]).request_slot]
                    == self.ran_after(requests[k], waits[k]),
        ensures
            forall|k: int|
                0 <= k < requests.len() ==> self.ran_goes(
                    now.ran@[(#[trigger] requests[k]).request_slot],
                    requests[k],
                    waits[k],
                ),
    {
        assert forall|k: int| 0 <= k < requests.len() implies self.ran_goes(
            now.ran@[(#[trigger] requests[k]).request_slot],
            requests[k],
            waits[k],
        ) by {
            self.lemma_ran_goes(requests[k], waits[k]);
        }
    }

    /// If a batched request may go, its older steps are in their cells, and the cells after them
    /// are empty.
    pub(super) proof fn lemma_may_go(self, r: RequestSlotSteps)
        requires
            self.inv() && self.has_room(r),
        ensures
            batched_request_ready(self.log().held, self.with_pages_of(r), self.sizes()),
    {
        reveal(RequestSlotPages::has_room);
        let (x, sizes, held) = (self.with_pages_of(r), self.sizes(), self.log().held);
        reveal(batched_request_ready);
        assert forall|e: int| 0 <= e < sizes.len() && 0 < sizes[e] implies #[trigger] store_may_go(
            held,
            x,
            e,
            sizes[e] as int,
        ) by {
            let (list, size) = (x.stores[e].list, sizes[e] as int);
            if r.request_slot < 0 {
                lemma_no_cells(held, e, size, x.chain);
                assert(list =~= Seq::empty());
            } else {
                assert(self.cells_right(e, r.request_slot) && self.ran_right(
                    self.ran@[r.request_slot],
                    r.request_slot,
                ));
                assert(self.stores().store(e).list(r.request_slot) == list);
                let (first, off) = (
                    self.first(e, r.request_slot),
                    self.first(e, r.request_slot) * size,
                );
                assert(self.good@[r.request_slot] <= self.chains@[r.request_slot].len());
                if let Some(b) = self.back(e) {
                    lemma_gone_rises(
                        self.good@[r.request_slot] as int,
                        x.old as int,
                        b as int,
                        size,
                    );
                }
                lemma_chain_goes_on(
                    held,
                    e,
                    size,
                    list,
                    self.chain(r.request_slot).skip(off),
                    x.chain.skip(off),
                    x.old - off,
                );
                lemma_mul_is_distributive_add_other_way(size, first as int, list.len() as int);
            }
            if r.request_slot < 0 {
                lemma_none_left(held, e, size, list, x.chain, x.old as int);
            }
        }
    }

    /// **A page that a batched request writes belongs to its request slot alone**: it is the
    /// request slot's open page or a later one.
    pub(super) proof fn lemma_writes_own(self, r: RequestSlotSteps, e: int, u: u32)
        requires
            self.inv() && self.has_room(r) && 0 <= e < self.stores().count() && 0 < self.sizes()[e],
            writes_page(self.with_pages_of(r), e, self.sizes()[e] as int, u),
        ensures
            r.request_slot >= 0 && u < self.stores().store(e).pool().pages(),
            self.stores().store(e).pool().owner(u as int) == (PageOwner::SoleWriter {
                holder: self.stores().request_slot_holders()[r.request_slot]->0.holder_id,
            }),
    {
        reveal(RequestSlotPages::has_room);
        let (x, size) = (self.with_pages_of(r), self.sizes()[e] as int);
        reveal(writes_page);
        let at = choose|at: int|
            x.old <= at < x.chain.len() && #[trigger] x.stores[e].list[at / size
                - x.stores[e].first] == u;
        assert(r.request_slot >= 0);
        let (q, list) = (r.request_slot, self.stores().store(e).list(r.request_slot));
        assert(x.stores[e].list == list && self.stores().store(e).list(r.request_slot) == list);
        assert(self.cells_right(e, q));
        let (first, open) = (
            self.first(e, q) as int,
            self.stores().request_slot_holders()[q]->0.first_open_pages[e],
        );
        assert(self.good@[q] <= self.chains@[q].len());
        assert(self.stores().store(e).list(q).len() == list.len());
        lemma_quotient_between(at, first + open, first + list.len(), size);
        self.stores.lemma_request_slot(e, q);
        reveal(holds_pages);
        assert(open <= at / size - first < list.len() && list[at / size - first] == u);
    }

    /// No other request slot lists such a page.
    pub(super) proof fn lemma_not_listed(self, r: RequestSlotSteps, e: int, u: u32, q: int)
        requires
            self.inv() && self.has_room(r) && 0 <= e < self.stores().count() && 0 < self.sizes()[e],
            writes_page(self.with_pages_of(r), e, self.sizes()[e] as int, u),
            0 <= q < self.stores().request_slot_holders().len() && q != r.request_slot,
        ensures
            !self.stores().store(e).list(q).contains(u),
    {
        reveal(RequestSlotPages::has_room);
        self.lemma_writes_own(r, e, u);
        self.stores.lemma_request_slot(e, q);
        self.stores.lemma_numbers();
        reveal(holder_ids_distinct);
        reveal(holds_pages);
        let list = self.stores().store(e).list(q);
        if list.contains(u) {
            let i = choose|i: int| 0 <= i < list.len() && list[i] == u;
            let me = self.stores().request_slot_holders()[q]->0.holder_id;
            assert(self.stores().store(e).pool().owner(list[i] as int).holders().contains(me));
            assert(me == self.stores().request_slot_holders()[r.request_slot]->0.holder_id);
        }
    }

    /// No batched request of the record writes a page that another one has.
    pub(super) proof fn lemma_apart(self, requests: Seq<RequestSlotSteps>)
        requires
            self.inv() && Self::distinct_request_slots(requests),
            forall|s: int| 0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
        ensures
            written_pages_exclusive(self.all_with_pages(requests), self.sizes()),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::distinct_request_slots);
        let (xs, sizes) = (self.all_with_pages(requests), self.sizes());
        reveal(written_pages_exclusive);
        assert forall|s: int, e: int| 0 <= s < xs.len() && 0 <= e < sizes.len() implies (
        #[trigger] xs[s].stores[e].list).no_duplicates() by {
            assert(self.has_room(requests[s]));
            if requests[s].request_slot >= 0 {
                self.stores.lemma_request_slot(e, requests[s].request_slot);
                reveal(holds_pages);
                assert(xs[s].stores[e].list == self.stores().store(e).list(
                    requests[s].request_slot,
                ));
            }
        }
        assert forall|s: int, r: int, e: int, u: u32|
            0 <= s < xs.len() && 0 <= r < xs.len() && s != r && 0 <= e < sizes.len() && 0 < sizes[e]
                && #[trigger] writes_page(xs[s], e, sizes[e] as int, u) implies !(
        #[trigger] xs[r].stores[e].list).contains(u) by {
            assert(self.has_room(requests[s]) && self.has_room(requests[r]));
            self.lemma_writes_own(requests[s], e, u);
            if requests[r].request_slot >= 0 {
                assert(requests[r].request_slot != requests[s].request_slot) by {
                    if s < r {
                        assert(requests[s].request_slot != requests[r].request_slot);
                    } else {
                        assert(requests[r].request_slot != requests[s].request_slot);
                    }
                }
                self.lemma_not_listed(requests[s], e, u, requests[r].request_slot);
                assert(xs[r].stores[e].list == self.stores().store(e).list(
                    requests[r].request_slot,
                ));
            }
        }
    }

    /// Batched requests that may go have request slots of their own, no step of which waits to be
    /// judged, and the pages that they use are in those request slots' lists. This is what the
    /// stores ask of a record (`Stores::launch`).
    pub(super) proof fn lemma_batched_requests_hold_request_slots_and_pages(
        self,
        requests: Seq<RequestSlotSteps>,
        uses: Seq<Set<int>>,
        units: Seq<(usize, u64)>,
    )
        requires
            forall|s: int| 0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
            Self::distinct_request_slots(requests) && units.len() == requests.len(),
            uses == Seq::new(self.stores.count(), |e: int| self.used_by(requests, e)),
            forall|i: int|
                0 <= i < requests.len() ==> requests[i].request_slot == (#[trigger] units[i]).0,
        ensures
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> exists|q: int|
                    0 <= q < self.stores.request_slot_holders().len()
                        && self.stores.request_slot_holders()[q] is Some && names(
                        #[trigger] self.stores.store(e).list(q),
                        p,
                    ),
            forall|i: int|
                0 <= i < units.len() ==> (#[trigger] units[i]).0
                    < self.stores.request_slot_holders().len()
                    && self.stores.request_slot_holders()[units[i].0 as int] is Some
                    && self.state_units().unjudged(units[i].0 as int) == 0,
            forall|i: int, j: int|
                0 <= i < j < units.len() ==> (#[trigger] units[i]).0 != (#[trigger] units[j]).0,
    {
        self.lemma_used_listed(requests, uses);
        assert forall|i: int| 0 <= i < units.len() implies (#[trigger] units[i]).0
            < self.stores.request_slot_holders().len()
            && self.stores.request_slot_holders()[units[i].0 as int] is Some
            && self.state_units().unjudged(units[i].0 as int) == 0 by {
            reveal(RequestSlotPages::has_room);
            assert(self.has_room(requests[i]));
        }
        assert forall|i: int, j: int| 0 <= i < j < units.len() implies (#[trigger] units[i]).0 != (
        #[trigger] units[j]).0 by {
            reveal(RequestSlotPages::distinct_request_slots);
            assert(requests[i].request_slot == units[i].0 && requests[j].request_slot
                == units[j].0);
            assert(requests[i].request_slot != requests[j].request_slot);
        }
    }

    /// It is so after a launch whose batched requests are numbered.
    pub(super) proof fn lemma_ran_goes(self, r: RequestSlotSteps, waits: nat)
        requires
            numbered(r.new) && 0 < r.new.len() <= usize::MAX,
        ensures
            self.ran_goes(self.ran_after(r, waits), r, waits),
    {
        lemma_numbered_last(r.new);
    }

    /// What `chain_after` is in each case.
    pub(super) proof fn lemma_chain_after(self, requests: Seq<RequestSlotSteps>, q: int, n: int)
        requires
            0 <= n <= requests.len() && 0 <= q && Self::distinct_request_slots(requests),
        ensures
            (forall|s: int| 0 <= s < n ==> (#[trigger] requests[s]).request_slot != q)
                ==> self.chain_after(requests, q, n) == self.chains@[q],
            forall|s: int|
                0 <= s < n && (#[trigger] requests[s]).request_slot == q ==> self.chain_after(
                    requests,
                    q,
                    n,
                ) == self.chains@[q] + requests[s].new,
        decreases n,
    {
        reveal(RequestSlotPages::distinct_request_slots);
        if n > 0 {
            self.lemma_chain_after(requests, q, n - 1);
        }
    }

    /// A record whose steps all count (`Stores::launch`) leaves as many steps waiting at every
    /// request slot as before.
    pub(super) proof fn lemma_none_waits_more(
        self,
        now: RequestSlotPages,
        units: Seq<(usize, u64)>,
        words: Seq<UnitWords>,
        record: u64,
    )
        requires
            self.inv() && now.units() is Some == self.units() is Some,
            (self.units(), now.units()) matches (Some(a), Some(b)) ==> units_went(
                a,
                b,
                units,
                units.len() as int,
                words,
                record,
            ),
        ensures
            forall|q: int|
                0 <= q < self.stores.request_slot_holders().len()
                    ==> #[trigger] now.state_units().unjudged(q) == self.state_units().unjudged(q),
    {
        reveal(units_went);
        self.stores.lemma_records();
        self.lemma_units_ready();
        assert forall|q: int|
            0 <= q
                < self.stores.request_slot_holders().len() implies #[trigger] now.state_units().unjudged(
        q) == self.state_units().unjudged(q) by {
            if let (Some(a), Some(b)) = (self.units(), now.units()) {
                assert(b.is_allocated(q) == a.is_allocated(q) && b.unjudged_step_count(q)
                    == a.unjudged_step_count(q));
            }
        }
    }

    /// By their cells the batched requests may go, so there is such a log.
    pub(super) proof fn lemma_log_went(self, requests: Seq<RequestSlotSteps>, record: u64) -> (l:
        CellLog)
        requires
            self.inv() && record > self.stores.last_invocations().0 && Self::distinct_request_slots(
                requests,
            ),
            forall|s: int| 0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
        ensures
            self.log_after_launch(l, requests, record) && numbers_fit(
                takes(self.all_with_pages(requests), self.sizes@),
            ),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::distinct_request_slots);
        let (xs, sizes) = (self.all_with_pages(requests), self.sizes@);
        let t = takes(xs, sizes);
        assert forall|s: int| 0 <= s < xs.len() implies batched_request_ready(
            self.log@.held,
            #[trigger] xs[s],
            sizes,
        ) by {
            assert(self.has_room(requests[s]));
            self.lemma_may_go(requests[s]);
        }
        self.lemma_apart(requests);
        lemma_rows_go(self.log@.held, xs, sizes);
        assert(numbers_fit(t)) by {
            reveal(numbers_fit);
            assert forall|s: int, x: int| #[trigger]
                t.is_new_step(s, x) implies t.requests[s].chain[x].0 <= u64::MAX by {
                assert(self.has_room(requests[s]));
                assert(t.requests[s].chain[x] == requests[s].new[x - xs[s].old]);
            }
        }
        self.log@.goes(record - 1, t)
    }

    /// This holds if only batched requests that may go were launched: none of them is of such a
    /// request slot.
    pub(super) proof fn lemma_movers_stay(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
    )
        requires
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot >= 0,
            forall|q: int|
                0 <= q < self.ran@.len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] now.ran@[q] == self.ran@[q],
        ensures
            self.movers_stay(now),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::movers_stay);
        assert forall|x: int| 0 <= x < self.ran@.len() && self.ran@[x].moved implies (
        #[trigger] now.ran@[x]).moved by {
            if exists|k: int| Self::in_record_at(requests, k, x) {
                let k = choose|k: int| Self::in_record_at(requests, k, x);
                assert(self.has_room(requests[k]));
            } else {
                assert forall|k: int| 0 <= k < requests.len() implies (
                #[trigger] requests[k]).request_slot != x by {
                    assert(!Self::in_record_at(requests, k, x));
                }
            }
        }
    }

    /// No batched request is of a request slot with a copy in flight, so the units of those request
    /// slots are unchanged.
    pub(super) proof fn lemma_units_kept_for_copies(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
    )
        requires
            self.inv() && forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
            forall|x: int|
                0 <= x < self.stores.request_slot_holders().len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != x)
                    ==> #[trigger] unit_same(self.units(), now.units(), x),
        ensures
            self.units_kept_for_copies(now),
    {
        reveal(RequestSlotPages::has_room);
        assert forall|q: int|
            0 <= q < self.stores().request_slot_holders().len() && self.copies(q).len()
                > 0 implies #[trigger] unit_same(self.units(), now.units(), q) by {
            assert(self.transfers_right(self.transfers@[q], q));
            assert forall|k: int| 0 <= k < requests.len() implies (
            #[trigger] requests[k]).request_slot != q by {
                assert(self.has_room(requests[k]));
            }
        }
    }

    /// **After a launch all is right**: `now` is `self`, except for what the stores say of the
    /// record, the host's numbers for the batched requests' slots, and what the log and the chains
    /// gain. `waits`: how many states of each batched request wait for its verdict.
    pub(super) proof fn lemma_went(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        uses: Seq<Set<int>>,
        record: u64,
        waits: Seq<nat>,
    )
        requires
            self.inv() && record > self.stores.last_invocations().0 && Self::distinct_request_slots(
                requests,
            ),
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot >= 0 && requests[s].new.len() > 0 && self.chain(
                    requests[s].request_slot,
                ).len() + requests[s].new.len() <= usize::MAX,
            waits.len() == requests.len() && forall|s: int|
                0 <= s < requests.len() && #[trigger] waits[s] > 0 ==> covers(
                    waits[s] as int,
                    requests[s].new.len() as int,
                ) && waits[s] <= usize::MAX && self.judged_to(requests[s].request_slot)
                    == self.chain(requests[s].request_slot).len(),
            uses == Seq::new(self.stores.count(), |e: int| self.used_by(requests, e)),
            now == (RequestSlotPages {
                stores: now.stores,
                units: now.units,
                ran: now.ran,
                last_launched: record,
                log: now.log,
                chains: now.chains,
                last_steps: now.last_steps,
                rounds: now.rounds,
                ..self
            }) && now.ran@.len() == self.ran@.len() && now.rounds_right(),
            now.units.inv() && units_match_slots(now.stores, now.units()),
            now.last_steps.of(now.log@.taken),
            self.log_after_launch(now.log@, requests, record) && now.chains@ == self.chains_after(
                requests,
            ),
            noted(now.log@.units, now.stores, now.units()) && now.log@.units.len() == record,
            forall|k: int|
                0 <= k < requests.len() ==> self.ran_goes(
                    now.ran@[(#[trigger] requests[k]).request_slot],
                    requests[k],
                    waits[k],
                ),
            forall|q: int|
                0 <= q < self.ran@.len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] now.ran@[q] == self.ran@[q],
            self.movers_stay(now) && self.units_kept_for_copies(now),
            record_in_stores(self.stores, now.stores, uses, record),
            forall|k: int|
                0 <= k < requests.len() ==> now.state_units().unjudged(
                    (#[trigger] requests[k]).request_slot,
                ) == waits[k],
            forall|q: int|
                0 <= q < self.stores.request_slot_holders().len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] now.state_units().unjudged(q) == self.state_units().unjudged(q),
        ensures
            now.right() && now.launched_from(self, requests, record) && now.kept_stay(self),
    {
        reveal(record_in_stores);
        reveal(RequestSlotPages::launched_from);
        reveal(RequestSlotPages::request_slots_updated);
        reveal(RequestSlotPages::movers_stay);
        now.stores.lemma_names_stay(self.stores);
        assert forall|q: int| 0 <= q < now.transfers@.len() implies now.transfers_right(
            #[trigger] now.transfers@[q],
            q,
        ) by {
            assert(self.transfers_right(self.transfers@[q], q));
            assert(self.ran@[q].moved ==> now.ran@[q].moved);
        }
        assert(self.copy_holds().subset_of(now.copy_holds())) by {
            assert forall|q: int|
                0 <= q
                    < self.stores().request_slot_holders().len() implies #[trigger] now.copy_holds_kept(
            self, q, None) by {
                assert(self.transfers_right(self.transfers@[q], q));
                if self.copies(q).len() > 0 {
                    // A copy moved the request slot, so none of the batched requests is of it.
                    reveal(RequestSlotPages::has_room);
                    assert forall|k: int| 0 <= k < requests.len() implies (
                    #[trigger] requests[k]).request_slot != q by {
                        assert(self.has_room(requests[k]));
                    }
                    assert(now.ran@[q] == self.ran@[q]);
                    now.lemma_unit_same(self, q);
                }
                now.lemma_copy_holds_itself(self, q);
            }
            now.lemma_copy_holds_kept(self, None);
        }
        let _log = self.lemma_log_went(requests, record);
        self.lemma_stamps_went(now, requests, uses, record);
        self.numbers.lemma_same_lists(self.stores, now.stores);
        now.stores.lemma_records();
        crate::request_cells::state_units::lemma_units_match_facts(now.stores, now.units());
        self.stores.lemma_records();
        self.lemma_units_ready();
        assert forall|s: int|
            0 <= s < requests.len() && (#[trigger] requests[s]).request_slot
                >= 0 implies now.chains@[requests[s].request_slot]
            == self.chains@[requests[s].request_slot] + requests[s].new by {
            self.lemma_chain_after(requests, requests[s].request_slot, requests.len() as int);
        }
        assert forall|e: int, q: int|
            0 <= e < now.stores.count() && 0 <= q
                < now.stores.request_slot_holders().len() implies #[trigger] now.cells_right(
            e,
            q,
        ) by {
            self.lemma_chain_after(requests, q, requests.len() as int);
            self.lemma_launched(now, requests, e, q);
        }
        assert forall|q: int|
            #![trigger now.ran@[q]]
            #![trigger now.state_units().unjudged(q)]
            #![trigger now.chains@[q]]
            #![trigger now.good@[q]]
            0 <= q < now.ran@.len() implies now.ran_right(now.ran@[q], q) && (covers(
            now.state_units().unjudged(q) as int,
            now.chains@[q].len() - now.good@[q],
        )) && now.good@[q] <= now.chains@[q].len() && (now.stores.request_slot_holders()[q] is None
            ==> now.chains@[q].len() == 0) by {
            self.lemma_ran_after(now, requests, q, waits);
        }
        assert forall|e: int, p: int|
            0 <= e < self.stores.count() && #[trigger] self.used_by(requests, e).contains(
                p,
            ) implies now.stores.store(e).pool().used(p) == record by {
            assert(uses[e].contains(p));
        }
        assert forall|e: int| 0 <= e < self.stores().count() implies (#[trigger] now.stores().store(
            e,
        )).pool().pages() == self.stores().store(e).pool().pages() && now.stores().store(
            e,
        ).pool().reserved_pages() == self.stores().store(e).pool().reserved_pages() by {
            reveal(moves_on);
            assert(moves_on(self.stores.store(e).pool(), now.stores.store(e).pool()));
        }
        assert forall|q: int|
            0 <= q < self.stores().request_slot_holders().len() && (forall|s: int|
                0 <= s < requests.len() ==> (#[trigger] requests[s]).request_slot
                    != q) implies #[trigger] now.chain(q) == self.chain(q) by {
            self.lemma_chain_after(requests, q, requests.len() as int);
        }
        assert(now.kept_stay(self)) by {
            self.lemma_kept_stay(now, requests);
        }
        self.lemma_only_copies_after_launch(now, requests, record);
    }

    /// The host's numbers for the request slot of batched request `r` after it was launched, from
    /// what is known of this one request slot.
    pub(super) proof fn lemma_ran_request(
        self,
        now: RequestSlotPages,
        r: RequestSlotSteps,
        waits: nat,
    )
        requires
            r.new.len() > 0 && r.new[r.new.len() - 1].0 <= u64::MAX && self.chain(
                r.request_slot,
            ).len() + r.new.len() <= usize::MAX,
            self.judged_to(r.request_slot) <= self.chain(r.request_slot).len() && covers(
                waits as int,
                r.new.len() as int,
            ) && waits <= usize::MAX && (waits > 0 ==> self.judged_to(r.request_slot) == self.chain(
                r.request_slot,
            ).len()),
            now.stores.request_slot_holders()[r.request_slot] is Some && now.good == self.good
                && now.chains@[r.request_slot] == self.chains@[r.request_slot] + r.new,
            self.ran_goes(now.ran@[r.request_slot], r, waits),
            now.state_units().unjudged(r.request_slot) == waits,
            self.ran_right(self.ran@[r.request_slot], r.request_slot),
        ensures
            now.ran_right(now.ran@[r.request_slot], r.request_slot) && now.good@[r.request_slot]
                <= now.chains@[r.request_slot].len(),
            covers(
                now.state_units().unjudged(r.request_slot) as int,
                now.chains@[r.request_slot].len() - now.good@[r.request_slot],
            ),
    {
        reveal(numbered_last);
        let (q, old, n, run) = (
            r.request_slot,
            self.chains@[r.request_slot].len() as int,
            r.new.len() as int,
            now.ran@[r.request_slot].run as int,
        );
        assert(now.chains@[q].last() == r.new[n - 1] && r.new.last() == r.new[n - 1]);
        assert forall|j: int| old + n - run <= j < old + n implies (#[trigger] now.chains@[q][j]).0
            + (old + n - 1 - j) == r.new.last().0 by {
            assert(now.chains@[q][j] == r.new[j - old]);
        }
        if 0 < old {
            assert(now.chains@[q][old - 1] == self.chains@[q].last());
        }
    }

    /// The host's numbers for request slot `q` after the launch.
    pub(super) proof fn lemma_ran_after(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        q: int,
        waits: Seq<nat>,
    )
        requires
            self.inv() && Self::distinct_request_slots(requests) && 0 <= q
                < self.stores.request_slot_holders().len() && now.good == self.good
                && now.stores.request_slot_holders() == self.stores.request_slot_holders()
                && now.chains@ == self.chains_after(requests) && now.ran@.len() == self.ran@.len(),
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot >= 0 && requests[s].new.len() > 0 && self.chain(
                    requests[s].request_slot,
                ).len() + requests[s].new.len() <= usize::MAX,
            waits.len() == requests.len() && forall|s: int|
                0 <= s < requests.len() && #[trigger] waits[s] > 0 ==> covers(
                    waits[s] as int,
                    requests[s].new.len() as int,
                ) && waits[s] <= usize::MAX && self.judged_to(requests[s].request_slot)
                    == self.chain(requests[s].request_slot).len(),
            forall|s: int|
                0 <= s < requests.len() ==> now.chains@[(#[trigger] requests[s]).request_slot]
                    == self.chains@[requests[s].request_slot] + requests[s].new,
            forall|k: int|
                0 <= k < requests.len() ==> self.ran_goes(
                    now.ran@[(#[trigger] requests[k]).request_slot],
                    requests[k],
                    waits[k],
                ),
            forall|x: int|
                0 <= x < self.ran@.len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != x)
                    ==> #[trigger] now.ran@[x] == self.ran@[x],
            forall|k: int|
                0 <= k < requests.len() ==> now.state_units().unjudged(
                    (#[trigger] requests[k]).request_slot,
                ) == waits[k],
            forall|x: int|
                0 <= x < self.stores.request_slot_holders().len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != x)
                    ==> #[trigger] now.state_units().unjudged(x) == self.state_units().unjudged(x),
        ensures
            now.ran_right(now.ran@[q], q) && now.good@[q] <= now.chains@[q].len() && (
            now.stores.request_slot_holders()[q] is None ==> now.chains@[q].len() == 0),
            covers(now.state_units().unjudged(q) as int, now.chains@[q].len() - now.good@[q]),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::distinct_request_slots);
        assert(self.ran_right(self.ran@[q], q));
        assert(self.good@[q] <= self.chains@[q].len());
        if exists|k: int| Self::in_record_at(requests, k, q) {
            let k = choose|k: int| Self::in_record_at(requests, k, q);
            assert(self.has_room(requests[k]) && requests[k].request_slot == q);
            assert(self.stores.request_slot_holders()[q] is Some
                && requests[k].new[requests[k].new.len() - 1].0 <= u64::MAX);
            self.lemma_ran_request(now, requests[k], waits[k]);
        } else {
            assert forall|k: int| 0 <= k < requests.len() implies (
            #[trigger] requests[k]).request_slot != q by {
                assert(!Self::in_record_at(requests, k, q));
            }
            self.lemma_chain_after(requests, q, requests.len() as int);
            assert(now.chains@[q] == self.chains@[q]);
            assert(covers(
                self.state_units().unjudged(q) as int,
                self.chains@[q].len() - self.good@[q],
            ));
        }
    }

    /// After the record the cells of request slot `q` are right, whether it had a batched request
    /// in it or not.
    pub(super) proof fn lemma_launched(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        e: int,
        q: int,
    )
        requires
            self.inv() && Self::distinct_request_slots(requests) && 0 <= e < self.stores.count()
                && 0 <= q < self.stores.request_slot_holders().len(),
            forall|s: int| 0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
            numbers_fit(takes(self.all_with_pages(requests), self.sizes@)),
            now.stores.request_slot_holders() == self.stores.request_slot_holders()
                && now.stores.count() == self.stores.count() && now.stores.store(e).list(q)
                == self.stores.store(e).list(q),
            now.stores.store(e).first(q) == self.stores.store(e).first(q) && now.sizes == self.sizes
                && now.good == self.good && now.backs == self.backs,
            cells_filled_by_record(
                self.log@.held,
                now.log@.held,
                takes(self.all_with_pages(requests), self.sizes@),
            ),
            forall|s: int|
                0 <= s < requests.len() && (#[trigger] requests[s]).request_slot >= 0
                    ==> now.chains@[requests[s].request_slot]
                    == self.chains@[requests[s].request_slot] + requests[s].new,
            (forall|s: int| 0 <= s < requests.len() ==> (#[trigger] requests[s]).request_slot != q)
                ==> now.chains@[q] == self.chains@[q] && now.ran@[q] == self.ran@[q],
            // No batched request is of a request slot that a copy moved.
            forall|s: int|
                0 <= s < requests.len() && (#[trigger] requests[s]).request_slot >= 0
                    ==> !now.ran@[requests[s].request_slot].moved
                    && !now.ran@[requests[s].request_slot].bare,
            now.ends == self.ends,
        ensures
            now.cells_right(e, q),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::distinct_request_slots);
        let (xs, sizes, held, after) = (
            self.all_with_pages(requests),
            self.sizes@,
            self.log@.held,
            now.log@.held,
        );
        assert(self.cells_right(e, q));
        if exists|s: int| Self::in_record_at(requests, s, q) {
            let s = choose|s: int| Self::in_record_at(requests, s, q);
            assert(self.has_room(requests[s]));
            if 0 < sizes[e] {
                assert forall|r: int| 0 <= r < xs.len() implies batched_request_ready(
                    held,
                    #[trigger] xs[r],
                    sizes,
                ) by {
                    assert(self.has_room(requests[r]));
                    self.lemma_may_go(requests[r]);
                }
                self.lemma_apart(requests);
                lemma_row_went(held, after, xs, sizes, s, e);
                assert(xs[s].stores[e].list == self.stores().store(e).list(q)
                    && xs[s].stores[e].first == self.first(e, q));
                assert(!now.ran@[requests[s].request_slot].moved);
                assert(self.good@[q] <= self.chains@[q].len());
                if let Some(b) = self.back(e) {
                    lemma_gone_rises(
                        self.good@[q] as int,
                        now.chains@[q].len() as int,
                        b as int,
                        sizes[e] as int,
                    );
                }
            }
        } else {
            assert forall|s: int| 0 <= s < requests.len() implies (
            #[trigger] requests[s]).request_slot != q by {
                assert(!Self::in_record_at(requests, s, q));
            }
            if self.stores.request_slot_holders()[q] is Some && 0 < sizes[e] && !self.out(q) {
                let list = self.stores.store(e).list(q);
                assert forall|s: int, u: u32|
                    0 <= s < xs.len() && #[trigger] writes_page(
                        xs[s],
                        e,
                        sizes[e] as int,
                        u,
                    ) implies !list.contains(u) by {
                    assert(self.has_room(requests[s]));
                    self.lemma_not_listed(requests[s], e, u, q);
                }
                let chain = self.chains@[q].skip(self.first(e, q) * sizes[e] as int);
                lemma_others_stay(
                    held,
                    after,
                    xs,
                    sizes,
                    PagedChain {
                        g: e,
                        size: sizes[e] as int,
                        list,
                        chain,
                        done: self.filled(e, q) - self.first(e, q) * sizes[e] as int,
                    },
                );
            }
        }
    }

    /// After the record the kept pages still hold their steps.
    pub(super) proof fn lemma_kept_stay(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
    )
        requires
            self.inv() && now.sizes == self.sizes,
            forall|s: int| 0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
            cells_filled_by_record(
                self.log@.held,
                now.log@.held,
                takes(self.all_with_pages(requests), self.sizes@),
            ),
        ensures
            now.kept_stay(self),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::kept_stay);
        let (xs, sizes, held, after) = (
            self.all_with_pages(requests),
            self.sizes@,
            self.log@.held,
            now.log@.held,
        );
        assert forall|e: int, list: Seq<u32>, chain: Seq<StepId>, done: int|
            #![trigger has_cells(now.log().held, e, now.sizes()[e] as int, list, chain, done)]
            0 <= e < self.stores().count() && has_cells(
                self.log().held,
                e,
                self.sizes()[e] as int,
                list,
                chain,
                done,
            ) && (forall|i: int|
                0 <= i < list.len() ==> self.stores().store(e).pool().owner(
                    #[trigger] list[i] as int,
                ) is SharedPage) implies has_cells(
            now.log().held,
            e,
            now.sizes()[e] as int,
            list,
            chain,
            done,
        ) by {
            assert(0 < sizes[e]) by {
                reveal(has_cells);
            }
            assert forall|s: int, u: u32|
                0 <= s < xs.len() && #[trigger] writes_page(
                    xs[s],
                    e,
                    sizes[e] as int,
                    u,
                ) implies !list.contains(u) by {
                assert(self.has_room(requests[s]));
                self.lemma_writes_own(requests[s], e, u);
            }
            lemma_others_stay(
                held,
                after,
                xs,
                sizes,
                PagedChain { g: e, size: sizes[e] as int, list, chain, done },
            );
        }
    }
}

} // verus!
