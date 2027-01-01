//! **Records with steps that may not count** ([`RequestSlotPages::launch_provisional_steps`]). At
//! the launch all steps of a batched request are the request slot's, and their cells are written.
//! The verdict says how many of them stay ([`RequestSlotPages::judge_step_prefix`]). Until then no
//! other batched request goes out from the request slot, and none of its pages after the judged
//! steps is offered to the prefix cache.
use super::*;
#[cfg(verus_keep_ghost)]
use super::stamps::units_of_steps;
pub use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{
    proposed_steps::{judged_now, batched_request_waits},
    added_states::step_states_came,
    lemma_same_slots_facts, same_slots, same_states, units_stand,
};

verus! {

impl RequestSlotPages {
    /// Every step of the request at request slot `q` is judged.
    pub fn all_judged(&self, q: usize) -> (b: bool)
        requires
            self.inv() && q < self.stores().request_slot_holders().len(),
        ensures
            b == (self.judged_to(q as int) == self.chain(q as int).len()),
    {
        let r = self.ran[q];
        assert(self.ran_right(r, q as int));
        r.good == r.steps
    }

    /// How many steps the batched requests of a record may have together so that each step leaves a
    /// state of its own, and how many a single one may have. Where the model keeps no states there
    /// is no limit.
    pub fn room_for_steps(&self) -> (r: (usize, usize))
        ensures
            self.units() matches Some(u) ==> r == (u.free_unit_count() as usize, u.most() as usize)
                && u.free_unit_count() <= usize::MAX && u.most() <= usize::MAX,
    {
        if self.units.keeps_states() {
            (self.units.free_units(), self.units.most_steps())
        } else {
            (usize::MAX, usize::MAX)
        }
    }

    /// **What the units say after a record whose rows have steps that may not count**: they fit
    /// the request slots, they offer the same states, and a request slot without a row keeps its
    /// unit. `now` is `self` after the record.
    proof fn lemma_steps_units(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        request_slots: Seq<usize>,
        ends: Ragged<u64>,
        reads: Seq<StateReadUnit>,
        record: u64,
    )
        requires
            self.inv() && record > self.stores.last_invocations().0,
            now.stores.request_slot_holders() == self.stores.request_slot_holders()
                && now.stores.last_invocations() == (
                record as nat,
                self.stores.last_invocations().1,
            ),
            request_slots.len() == requests.len() && forall|s: int|
                0 <= s < requests.len() ==> (#[trigger] requests[s]).request_slot
                    == request_slots[s],
            now.units() is Some == self.units() is Some,
            self.units() is Some ==> requests.len() > 0 && reads.len() == requests.len()
                && steps_went(self.units()->0, now.units()->0, request_slots, ends, reads, record),
        ensures
            units_match_slots(now.stores, now.units()),
            same_states(self.units(), now.units()),
            forall|x: int|
                0 <= x < self.stores.request_slot_holders().len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != x)
                    ==> #[trigger] unit_same(self.units(), now.units(), x),
    {
        reveal(steps_went);
        self.lemma_units_ready();
        crate::request_cells::state_units::lemma_records_counted(
            (self.stores, self.units()),
            (now.stores, now.units()),
        );
        assert forall|x: int|
            0 <= x < self.stores.request_slot_holders().len() && (forall|k: int|
                0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot
                    != x) implies #[trigger] unit_same(self.units(), now.units(), x) by {
            assert forall|i: int| 0 <= i < request_slots.len() implies #[trigger] request_slots[i]
                != x by {
                assert(requests[i].request_slot == request_slots[i]);
            }
            if let (Some(a), Some(b)) = (self.units(), now.units()) {
                assert(b.slot_unchanged(a, x));
            }
        }
    }

    /// **Record `record` goes out with the batched requests `rows`, and not every step of them may
    /// count** (`Stores::note_proposed_launch`). `request_slots`: their request slots. `counts`:
    /// how many steps each runs. `ends`: the numbers of the steps of each that leave a state,
    /// either all of them or the last alone, which is a piece of a prompt (`leave_states`). `reads`
    /// gets the state that each goes on from, and [`StateUnits::unjudged_step_units`] has the units
    /// that its steps write. Every step before is judged.
    pub fn launch_provisional_steps(
        &mut self,
        record: u64,
        request_slots: &[usize],
        counts: &[usize],
        ends: &Ragged<u64>,
        reads: &mut Vec<StateReadUnit>,
        Ghost(requests): Ghost<Seq<RequestSlotSteps>>,
    )
        requires
            old(self).inv() && record > old(self).stores().last_invocations().0
                && Self::distinct_request_slots(requests),
            // A round counts always, so it goes by `launch`.
            !old(self).follows_rounds(),
            request_slots@.len() == requests.len() && ends@.len() == requests.len(),
            counts@.len() == requests.len() && forall|s: int|
                0 <= s < requests.len() ==> #[trigger] counts@[s] == requests[s].new.len(),
            forall|s: int|
                0 <= s < requests.len() ==> old(self).has_room(#[trigger] requests[s])
                    && requests[s].request_slot == request_slots@[s] && leave_states(
                    requests[s].new,
                    ends@[s],
                ),
            forall|s: int|
                0 <= s < requests.len() ==> {
                    let q = (#[trigger] requests[s]).request_slot;
                    old(self).judged_to(q) == old(self).chain(q).len() && old(self).chain(q).len()
                        + requests[s].new.len() <= usize::MAX && numbered(requests[s].new)
                },
            old(self).units() matches Some(u) ==> {
                &&& requests.len() > 0 && step_count_of_first(*ends, requests.len() as int)
                    <= u.free_unit_count()
                &&& forall|i: int| 0 <= i < ends@.len() ==> (#[trigger] ends@[i]).len() <= u.most()
            },
        ensures
            final(self).inv() && final(self).launched_from(*old(self), requests, record),
            final(self).units() is Some == old(self).units() is Some,
            // The log has the units that the batched requests read, and those of their steps.
            old(self).units() matches Some(_) ==> final(self).log().units == noted_on(
                old(self).log().units,
                record,
                units_of_steps(final(self).units()->0, request_slots@, final(reads)@),
            ),
            old(self).units() is Some ==> final(reads)@.len() == requests.len() && steps_went(
                old(self).units()->0,
                final(self).units()->0,
                request_slots@,
                *ends,
                final(reads)@,
                record,
            ),
            final(self).keeps_cache(*old(self)),
            old(self).units() is Some ==> step_states_came(
                old(self).units()->0,
                final(self).units()->0,
                request_slots@,
                request_slots@.len() as int,
            ),
    {
        proof {
            reveal(numbered);
            reveal(RequestSlotPages::has_room);
            reveal(RequestSlotPages::distinct_request_slots);
            reveal(RequestSlotPages::used_by);
            reveal(leave_states);
        }
        let ghost was = *self;
        let ghost uses = Seq::new(was.stores.count(), |e: int| was.used_by(requests, e));
        proof {
            was.lemma_used_listed(requests, uses);
            assert forall|i: int| 0 <= i < request_slots@.len() implies #[trigger] request_slots@[i]
                < was.stores.request_slot_holders().len()
                && was.stores.request_slot_holders()[request_slots@[i] as int] is Some
                && was.state_units().unjudged(request_slots@[i] as int) == 0 by {
                assert(was.has_room(requests[i]));
            }
            assert forall|i: int| 0 <= i < ends@.len() implies 1 <= (#[trigger] ends@[i]).len() by {
                assert(was.has_room(requests[i]));
            }
            assert forall|i: int, j: int|
                0 <= i < j < request_slots@.len() implies #[trigger] request_slots@[i]
                != #[trigger] request_slots@[j] by {
                assert(requests[i].request_slot != requests[j].request_slot);
            }
            assert(was.state_units().inv() && was.state_units().before_record(record) && forall|
                i: int,
            |
                0 <= i < request_slots@.len() ==> was.state_units().allocated(
                    #[trigger] request_slots@[i] as int,
                )) by {
                was.lemma_units_ready();
            }
        }
        self.stores.note_proposed_launch(record, request_slots, Ghost(uses));
        self.units.note_proposed_launch(record, request_slots, ends, reads);
        // Without states a step also waits for its verdict, but no state waits with it.
        let states = self.units.most_steps() > 0;
        let ghost waits = Seq::new(
            requests.len(),
            |s: int|
                if states {
                    ends@[s].len()
                } else {
                    0
                },
        );
        self.note_provisional_progress(
            request_slots,
            counts,
            ends,
            states,
            Ghost(was),
            Ghost(requests),
        );
        self.last_launched = record;
        proof {
            let its = if self.units() is Some {
                units_of_steps(self.units()->0, request_slots@, reads@)
            } else {
                ISet::empty()
            };
            self.log@ = CellLog {
                units: noted_on(was.log@.units, record, its),
                ..was.lemma_log_went(requests, record)
            };
            was.lemma_noted_steps(*self, request_slots@, *ends, reads@, record);
            self.chains@ = was.chains_after(requests);
            was.lemma_all_go(*self, requests, waits);
            was.lemma_movers_stay(*self, requests);
            was.lemma_steps_units(*self, requests, request_slots@, *ends, reads@, record);
            was.lemma_units_kept_for_copies(*self, requests);
            was.lemma_requests_noted(*self, requests, record);
            was.lemma_no_rounds(*self);
            was.lemma_waits_cover(requests, *ends, waits, states);
            assert(record_in_stores(was.stores, self.stores, uses, record)) by {
                reveal(record_in_stores);
            }
            was.lemma_steps_wait(*self, requests, request_slots@, *ends, reads@, record, states);
            was.lemma_went(*self, requests, uses, record, waits);
            was.lemma_ties_wait(*self, requests, request_slots@, *ends, reads@, record);
            lemma_owners_cached(was.stores, self.stores);
            lemma_claims_stay(was.units(), self.units());
            self.lemma_keeps_by_kept(was);
        }
    }

    /// The host's numbers after such a launch but its record, as `note_progress` for one whose
    /// steps all count. `states`: the steps' states wait for the verdict too.
    fn note_provisional_progress(
        &mut self,
        request_slots: &[usize],
        counts: &[usize],
        ends: &Ragged<u64>,
        states: bool,
        Ghost(was): Ghost<RequestSlotPages>,
        Ghost(requests): Ghost<Seq<RequestSlotSteps>>,
    )
        requires
            was.inv() && Self::distinct_request_slots(requests) && *old(self) == (RequestSlotPages {
                stores: old(self).stores,
                units: old(self).units,
                ..was
            }),
            request_slots@.len() == requests.len() && ends@.len() == requests.len(),
            forall|s: int|
                0 <= s < requests.len() ==> was.has_room(#[trigger] requests[s])
                    && requests[s].request_slot == request_slots@[s] && leave_states(
                    requests[s].new,
                    ends@[s],
                ) && was.chain(requests[s].request_slot).len() + requests[s].new.len() <= usize::MAX
                    && numbered(requests[s].new),
            counts@.len() == requests.len() && forall|s: int|
                0 <= s < requests.len() ==> #[trigger] counts@[s] == requests[s].new.len(),
        ensures
            *final(self) == (RequestSlotPages {
                stores: old(self).stores,
                units: old(self).units,
                ran: final(self).ran,
                last_steps: final(self).last_steps,
                ..was
            }) && final(self).ran@.len() == was.ran@.len(),
            final(self).last_steps.noted(was.last_steps, was, requests, requests.len() as int),
            forall|k: int|
                0 <= k < requests.len() ==> final(self).ran@[(#[trigger] requests[k]).request_slot]
                    == was.ran_after(
                    requests[k],
                    if states {
                        ends@[k].len()
                    } else {
                        0
                    },
                ),
            forall|q: int|
                0 <= q < was.ran@.len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] final(self).ran@[q] == was.ran@[q],
    {
        let ghost stores = self.stores;
        let ghost kept_units = self.units;
        let ghost waits = Seq::new(
            requests.len(),
            |s: int|
                if states {
                    ends@[s].len()
                } else {
                    0
                },
        );
        self.last_steps.begin(!request_slots.is_empty(), Ghost(was), Ghost(requests));
        let mut i: usize = 0;
        while i < request_slots.len()
            invariant
                i <= request_slots@.len() == requests.len() && ends@.len() == requests.len()
                    && was.inv() && Self::distinct_request_slots(requests),
                *self == (RequestSlotPages {
                    stores,
                    units: kept_units,
                    ran: self.ran,
                    last_steps: self.last_steps,
                    ..was
                }) && self.ran@.len() == was.ran@.len(),
                self.last_steps.noted(was.last_steps, was, requests, i as int),
                forall|s: int|
                    0 <= s < requests.len() ==> was.has_room(#[trigger] requests[s])
                        && requests[s].request_slot == request_slots@[s] && leave_states(
                        requests[s].new,
                        ends@[s],
                    ) && was.chain(requests[s].request_slot).len() + requests[s].new.len()
                        <= usize::MAX && numbered(requests[s].new),
                counts@.len() == requests.len() && forall|s: int|
                    0 <= s < requests.len() ==> #[trigger] counts@[s] == requests[s].new.len(),
                waits == Seq::new(
                    requests.len(),
                    |s: int|
                        if states {
                            ends@[s].len()
                        } else {
                            0
                        },
                ),
                forall|k: int|
                    0 <= k < i ==> self.ran@[(#[trigger] requests[k]).request_slot]
                        == was.ran_after(requests[k], waits[k]),
                forall|q: int|
                    0 <= q < was.ran@.len() && (forall|k: int|
                        0 <= k < i ==> (#[trigger] requests[k]).request_slot != q)
                        ==> #[trigger] self.ran@[q] == was.ran@[q],
            decreases request_slots@.len() - i,
        {
            proof {
                reveal(numbered);
                reveal(RequestSlotPages::has_room);
                reveal(RequestSlotPages::distinct_request_slots);
                reveal(RequestSlotPages::used_by);
                reveal(leave_states);
            }
            let q = request_slots[i];
            let ends_of_request = ends.row(i);
            proof {
                assert(was.has_room(requests[i as int]));
                assert forall|k: int| 0 <= k < i implies (#[trigger] requests[k]).request_slot
                    != q by {
                    assert(requests[k].request_slot != requests[i as int].request_slot);
                }
                assert(self.ran@[q as int] == was.ran@[q as int]);
                assert(was.ran_right(was.ran@[q as int], q as int));
                assert(requests[i as int].new.last().0 == ends@[i as int][ends_of_request@.len()
                    - 1]);
                assert(waits[i as int] == if states {
                    ends_of_request@.len()
                } else {
                    0
                });
            }
            let r = self.ran[q];
            self.last_steps.note(
                r.steps,
                r.steps + counts[i],
                Ghost(was.last_steps),
                Ghost(was),
                Ghost(requests),
                Ghost(i as int),
            );
            self.ran.set(
                q,
                RequestProgress {
                    here: true,
                    steps: r.steps + counts[i],
                    last: ends_of_request[ends_of_request.len() - 1],
                    good: r.good,
                    waits: if states {
                        ends_of_request.len()
                    } else {
                        0
                    },
                    run: counts[i],
                    before: r.last,
                    moved: false,
                    bare: false,
                    out: false,
                    stepped: true,
                },
            );
            i += 1;
        }
    }

    /// The states that a batched request leaves wait for the verdict on its steps, one after each
    /// step or one after the last alone, and none of its request's earlier steps waits.
    proof fn lemma_waits_cover(
        self,
        requests: Seq<RequestSlotSteps>,
        ends: Ragged<u64>,
        waits: Seq<nat>,
        states: bool,
    )
        requires
            ends@.len() == requests.len() && waits == Seq::new(
                requests.len(),
                |s: int|
                    if states {
                        ends@[s].len()
                    } else {
                        0
                    },
            ),
            forall|s: int|
                0 <= s < requests.len() ==> {
                    let q = (#[trigger] requests[s]).request_slot;
                    self.judged_to(q) == self.chain(q).len() && self.chain(q).len()
                        + requests[s].new.len() <= usize::MAX && leave_states(
                        requests[s].new,
                        ends@[s],
                    )
                },
        ensures
            forall|s: int|
                0 <= s < requests.len() && #[trigger] waits[s] > 0 ==> covers(
                    waits[s] as int,
                    requests[s].new.len() as int,
                ) && waits[s] <= usize::MAX && self.judged_to(requests[s].request_slot)
                    == self.chain(requests[s].request_slot).len(),
    {
        assert forall|s: int| 0 <= s < requests.len() && #[trigger] waits[s] > 0 implies covers(
            waits[s] as int,
            requests[s].new.len() as int,
        ) && waits[s] <= usize::MAX && self.judged_to(requests[s].request_slot) == self.chain(
            requests[s].request_slot,
        ).len() by {
            assert(leave_states(requests[s].new, ends@[s]));
            reveal(leave_states);
        }
    }

    /// How many states wait at each request slot after `Stores::note_proposed_launch`: those that
    /// its batched request left, where the model keeps states.
    proof fn lemma_steps_wait(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        request_slots: Seq<usize>,
        ends: Ragged<u64>,
        reads: Seq<StateReadUnit>,
        record: u64,
        states: bool,
    )
        requires
            self.inv() && now.stores.inv() && now.stores.request_slot_holders()
                == self.stores.request_slot_holders() && now.units() is Some
                == self.units() is Some,
            request_slots.len() == requests.len() && ends@.len() == requests.len(),
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot == request_slots[s],
            self.units() matches Some(u) ==> forall|i: int|
                0 <= i < ends@.len() ==> (#[trigger] ends@[i]).len() <= u.most(),
            self.units() is Some ==> reads.len() == requests.len() && steps_went(
                self.units()->0,
                now.units()->0,
                request_slots,
                ends,
                reads,
                record,
            ),
            states == (now.units() is Some && now.units()->0.most() > 0),
        ensures
            forall|k: int|
                0 <= k < requests.len() ==> now.state_units().unjudged(
                    (#[trigger] requests[k]).request_slot,
                ) == if states {
                    ends@[k].len()
                } else {
                    0
                },
            forall|q: int|
                0 <= q < self.stores.request_slot_holders().len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] now.state_units().unjudged(q) == self.state_units().unjudged(q),
    {
        reveal(RequestSlotPages::has_room);
        if let (Some(a), Some(b)) = (self.units(), now.units()) {
            reveal(steps_went);
            assert forall|k: int| 0 <= k < requests.len() implies now.state_units().unjudged(
                (#[trigger] requests[k]).request_slot,
            ) == if states {
                ends@[k].len()
            } else {
                0
            } by {
                assert(self.has_room(requests[k]));
                assert(ends@[k].len() <= a.most());
                assert(batched_request_waits(
                    a,
                    b,
                    request_slots[k] as int,
                    ends@[k],
                    reads[k],
                    record,
                )) by {
                    assert(request_slots[k] as int == requests[k].request_slot);
                }
                reveal(batched_request_waits);
            }
            assert forall|q: int|
                0 <= q < self.stores.request_slot_holders().len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot
                        != q) implies #[trigger] now.state_units().unjudged(q)
                == self.state_units().unjudged(q) by {
                assert forall|i: int| 0 <= i < reads.len() implies #[trigger] request_slots[i]
                    != q by {
                    assert(requests[i].request_slot != q);
                }
                self.stores.lemma_records();
                self.lemma_units_ready();
                assert(b.slot_unchanged(a, q));
            }
        }
    }

    /// **Where request slot `q` stands if just the first `m` steps of its last batched request
    /// count**: how many steps it has then, and the number of the last one. `None`: its last
    /// batched request has no such step, the request slot would have no step at all, or there is no
    /// state after them.
    fn position_after_counted_steps(&self, q: usize, m: usize) -> (x: Option<(usize, u64)>)
        requires
            self.inv(),
        ensures
            x matches Some((kept, last)) ==> {
                &&& q < self.stores.request_slot_holders().len() == self.ran@.len()
                    && self.stores.request_slot_holders()[q as int] is Some
                &&& 0 < kept <= self.chains@[q as int].len() && kept == self.good@[q as int] + m
                    && last == self.chains@[q as int][kept - 1].0
                &&& !self.moved(
                    q as int,
                )
                // All steps of a piece count, since its one state waits for all of them (`covers`).
                &&& self.units() is Some ==> {
                    let (n, k) = (
                        self.state_units().unjudged(q as int) as int,
                        self.chains@[q as int].len() - self.good@[q as int],
                    );
                    covers(n, k) && 0 < n && 1 <= m <= k && (n == 1 ==> m == k)
                }
            },
    {
        if q >= self.ran.len() {
            return None;
        }
        let r = self.ran[q];
        proof {
            assert(self.ran_right(r, q as int));
            assert(self.good@[q as int] <= self.chains@[q as int].len());
            assert(covers(
                self.state_units().unjudged(q as int) as int,
                self.chains@[q as int].len() - self.good@[q as int],
            ));
        }
        // Where the model keeps states, each step that may be taken back has one of its own.
        // A round is judged by `judge_round`.
        if self.by_round && self.units.keeps_states() || !r.here || m > r.steps - r.good
            || self.units.keeps_states() && (m == 0 || r.waits == 0) {
            return None;
        }
        // A single state is that of the last step, so all of the steps count or none.

        if self.units.keeps_states() && r.waits == 1 && m != r.steps - r.good {
            return None;
        }
        // Step `m` is of the request slot's last batched request, whose numbers go up by one. So
        // its number is found by counting back from the last one.

        let kept = r.good + m;
        let less = r.steps - kept;
        if less < r.run {
            assert(self.chains@[q as int][kept - 1].0 + less == r.last);
            Some((kept, r.last - less as u64))
        } else if less == r.run && 0 < r.run && 0 < kept {
            // All steps of the last batched request are taken back.
            Some((kept, r.before))
        } else {
            None
        }
    }

    /// What each of the three moves of a verdict leaves as it was, all three together leave as it
    /// was: the states are judged, the steps after are taken back, and the rest are judged.
    proof fn lemma_verdict_stays(
        was: RequestSlotPages,
        mid: RequestSlotPages,
        back: RequestSlotPages,
        now: RequestSlotPages,
    )
        requires
            mid.same_sizes(was) && back.same_sizes(mid) && now.same_sizes(back),
            mid.keeps_cache(was) && back.keeps_cache(mid) && now.keeps_cache(back),
            mid.adds_no_state(was) && back.adds_no_state(mid) && now.adds_no_state(back),
            back.kept_stay(mid) && mid.log() == was.log() && now.log() == back.log(),
            forall|e: int|
                0 <= e < was.stores().count() ==> #[trigger] mid.stores().store(e)
                    == was.stores().store(e),
        ensures
            now.same_sizes(was) && now.keeps_cache(was) && now.adds_no_state(was) && now.kept_stay(
                was,
            ),
    {
        Self::lemma_keeps_twice(was, mid, back);
        Self::lemma_keeps_twice(was, back, now);
        Self::lemma_sizes_twice(was, mid, back);
        Self::lemma_sizes_twice(was, back, now);
        Self::lemma_no_state_twice(was, mid, back);
        Self::lemma_no_state_twice(was, back, now);
        reveal(RequestSlotPages::kept_stay);
        assert forall|e: int, list: Seq<u32>, chain: Seq<StepId>, done: int|
            #![trigger has_cells(now.log().held, e, now.sizes()[e] as int, list, chain, done)]
            0 <= e < was.stores().count() && has_cells(
                was.log().held,
                e,
                was.sizes()[e] as int,
                list,
                chain,
                done,
            ) && (forall|i: int|
                0 <= i < list.len() ==> was.stores().store(e).pool().owner(
                    #[trigger] list[i] as int,
                ) is SharedPage) implies has_cells(
            now.log().held,
            e,
            now.sizes()[e] as int,
            list,
            chain,
            done,
        ) by {
            assert(mid.stores().store(e) == was.stores().store(e));
            assert(has_cells(back.log().held, e, back.sizes()[e] as int, list, chain, done));
        }
    }

    /// **The verdict on the batched request that request slot `q` has in flight, in one call: its
    /// first `m` steps count, and no more.** The request slot goes on from the state after the last
    /// of them, the others are taken back, and the pages that the request slot's steps fill may
    /// then be offered to the prefix cache. `false`, and nothing changed: the request slot's last
    /// batched request has no such step that waits, it left a single state and not all of its steps
    /// are to count, or the request slot has no holder.
    ///
    /// `m` may be 0: none of the steps counts, and the request slot stands where it stood before
    /// that batched request. A block that is written in rounds needs this, since each round goes on
    /// from the prompt. It is refused where the model keeps recurrent states, and for a request's
    /// first batched request.
    ///
    /// A request slot may be given up before its verdict: `vacate` takes all of its steps.
    pub fn judge_step_prefix(&mut self, q: usize, m: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).same_sizes(*old(self))
                && final(self).stores().last_invocations() == old(self).stores().last_invocations()
                && final(self).log().taken == old(self).log().taken && final(self).log().units
                == old(self).log().units,
            !ok ==> *final(self) == *old(self),
            ok ==> {
                let kept = old(self).judged_to(q as int) + m;
                &&& q < old(self).stores().request_slot_holders().len() && 0 < kept <= old(
                    self,
                ).chain(q as int).len()
                &&& final(self).judged_to(q as int) == kept && final(self).chain(q as int) == old(
                    self,
                ).chain(q as int).take(kept as int) && final(self).state_units().unjudged(q as int)
                    == 0
                &&& forall|x: int|
                    0 <= x < old(self).stores().request_slot_holders().len() && x != q
                        ==> #[trigger] final(self).chain(x) == old(self).chain(x)
                        && final(self).judged_to(x) == old(self).judged_to(x)
                &&& forall|e: int, x: int|
                    0 <= e < old(self).stores().count() && 0 <= x < old(
                        self,
                    ).stores().request_slot_holders().len()
                        ==> #[trigger] final(self).stores().store(e).list(x) == old(
                        self,
                    ).stores().store(e).list(x)
                &&& forall|e: int|
                    0 <= e < old(self).stores().count() ==> #[trigger] final(self).stores().store(e)
                        == old(self).stores().store(e)
                &&& old(self).stores().request_slot_holders()[q as int] is Some
                    && final(self).stores().request_slot_holders()[q as int] is Some
                &&& final(self).stores().marks() == old(self).stores().marks()
                    && final(self).kept_stay(
                    *old(self),
                )
                // No copy moved the request slot: steps that wait for a verdict ran here.
                &&& !old(self).moved(q as int) && !final(self).moved(q as int)
                &&& (old(self).units(), final(self).units()) matches (Some(a), Some(b))
                    ==> judged_now(
                    a,
                    b,
                    q as int,
                    if a.unjudged_step_count(q as int) == 1 {
                        1
                    } else {
                        m as int
                    },
                )
            },
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        let Some((kept, last)) = self.position_after_counted_steps(q, m) else {
            return false;
        };
        let r = self.ran[q];
        // A single state is that of the last step, so all of the steps count or none
        // (`position_after_counted_steps`).
        let state = if r.waits == 1 {
            1
        } else {
            m
        };
        let ghost was = *self;
        proof {
            assert(was.state_units().allocated(q as int) && was.state_units().inv()) by {
                was.lemma_units_ready();
            }
        }
        self.units.accept_steps_state(q, state);
        self.ran.set(q, RequestProgress { waits: 0, ..r });
        proof {
            assert(was.transfers_right(was.transfers@[q as int], q as int) && was.ran_right(
                r,
                q as int,
            ));
            was.stores.lemma_itself_but(-1);
            self.lemma_state_judged(was, q as int);
            self.lemma_ties_judged(was, q as int, (state as int, m as int));
            lemma_same_cached(was.stores, self.stores);
            lemma_claims_stay(was.units(), self.units());
            self.lemma_keeps_by_log(was);
        }
        let ghost mid = *self;
        proof {
            // The request slot has steps, so it is not held for a copy out.
            was.lemma_out(q as int);
        }
        self.take_back(q, kept, last);
        let ghost back = *self;
        let _judged = self.judge_to(q, kept);
        proof {
            assert(back.ran_right(back.ran@[q as int], q as int));
            Self::lemma_verdict_stays(was, mid, back, *self);
            assert(!was.moved(q as int) && !mid.moved(q as int) && !back.moved(q as int));
        }
        true
    }

    /// The verdict on the states alone leaves everything else as it was.
    proof fn lemma_state_judged(self, was: RequestSlotPages, q: int)
        requires
            same_slots(was.units(), self.units()),
            was.inv() && 0 <= q < was.stores.request_slot_holders().len()
                && was.stores.request_slot_holders()[q] is Some && was.transfers@[q].copies@.len()
                == 0,
            self == (RequestSlotPages { units: self.units, ran: self.ran, ..was }) && self.ran@
                == was.ran@.update(q, RequestProgress { waits: 0, ..was.ran@[q] }),
            self.stores.inv() && self.stores.unchanged_except(was.stores, -1)
                && self.stores.request_slot_holders() == was.stores.request_slot_holders()
                && self.stores.marks() == was.stores.marks(),
            forall|e: int|
                0 <= e < was.stores.count() ==> #[trigger] self.stores.store(e) == was.stores.store(
                    e,
                ),
            units_stand(was.units(), self.units(), q) && self.state_units().unjudged(q) == 0,
        ensures
            self.right() && self.same_sizes(was) && self.stores.last_invocations()
                == was.stores.last_invocations() && self.stores.count() == was.stores.count(),
    {
        was.lemma_units_ready();
        lemma_same_slots_facts(was.units(), self.units());
        crate::request_cells::state_units::lemma_units_still_match(
            self.stores,
            was.units(),
            self.units(),
        );
        crate::request_cells::state_units::lemma_units_match_facts(self.stores, self.units());
        reveal(Stores::slots_unchanged_except);
        self.lemma_same_sizes(was, -1, q);
        self.numbers.lemma_same_lists(was.stores, self.stores);
        self.lemma_unjudged_kept(was, q);
        self.lemma_stamps_stay(was);
        self.lemma_only_copies_after_move(was, -1);
        self.lemma_rounds_stay(was, -1);
        assert forall|x: int|
            0 <= x
                < self.stores.request_slot_holders().len() implies #[trigger] self.state_units().unjudged(
        x) == (if x == q {
            0
        } else {
            was.state_units().unjudged(x)
        }) by {}
        self.lemma_state_judged_lines(was, q);
    }

    /// The pages and the host's numbers stay right after it: no list, no step and no judged step
    /// changed, and the request slot's states wait no more.
    proof fn lemma_state_judged_lines(self, was: RequestSlotPages, q: int)
        requires
            same_slots(was.units(), self.units()),
            was.inv() && 0 <= q < was.stores.request_slot_holders().len(),
            self == (RequestSlotPages { units: self.units, ran: self.ran, ..was }) && self.ran@
                == was.ran@.update(q, RequestProgress { waits: 0, ..was.ran@[q] }),
            self.stores.count() == was.stores.count() && self.stores.request_slot_holders()
                == was.stores.request_slot_holders(),
            forall|e: int|
                0 <= e < was.stores.count() ==> #[trigger] self.stores.store(e) == was.stores.store(
                    e,
                ),
            forall|x: int|
                0 <= x < self.stores.request_slot_holders().len()
                    ==> #[trigger] self.state_units().unjudged(x) == if x == q {
                    0
                } else {
                    was.state_units().unjudged(x)
                },
        ensures
            forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x < self.stores.request_slot_holders().len()
                    ==> #[trigger] self.cells_right(e, x),
            forall|x: int| 0 <= x < self.ran@.len() ==> self.ran_right(#[trigger] self.ran@[x], x),
            forall|x: int|
                0 <= x < self.stores.request_slot_holders().len() ==> covers(
                    #[trigger] self.state_units().unjudged(x) as int,
                    self.chains@[x].len() - self.good@[x],
                ),
    {
        assert forall|e: int, x: int|
            0 <= e < self.stores.count() && 0 <= x
                < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
            e,
            x,
        ) by {
            assert(was.cells_right(e, x));
        }
        assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
            #[trigger] self.ran@[x],
            x,
        ) && (covers(
            self.state_units().unjudged(x) as int,
            self.chains@[x].len() - self.good@[x],
        )) by {
            assert(was.ran_right(was.ran@[x], x));
            assert(covers(
                was.state_units().unjudged(x) as int,
                was.chains@[x].len() - was.good@[x],
            ));
        }
        assert forall|x: int| 0 <= x < self.stores.request_slot_holders().len() implies covers(
            #[trigger] self.state_units().unjudged(x) as int,
            self.chains@[x].len() - self.good@[x],
        ) by {
            assert(covers(
                was.state_units().unjudged(x) as int,
                was.chains@[x].len() - was.good@[x],
            ));
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::RequestSlotPages;
    use coral_collections::ragged::Ragged;
    use vstd::prelude::Ghost;

    /// A piece of a prompt beside a batched request with proposed tokens. The piece runs three
    /// steps and leaves one state, and the other runs two and leaves one after each. The piece
    /// counts in full or not at all, and the next step of its request slot reads the state after
    /// its last token.
    #[test]
    fn a_piece_beside_proposed_tokens_stays_whole() {
        let mut s = RequestSlotPages::new(&[8], 2, 4, Some((8, 2, 4)), vec![4], vec![None]);
        assert!(
            s.try_assign_request_slot(0)
                && s.try_assign_request_slot(1)
                && s.grow(0, 0)
                && s.grow(0, 1)
        );
        let (mut words, mut reads) = (vec![], vec![]);
        s.launch(1, &[(0, 1)], &[1], &mut words, Ghost::assume_new());
        s.complete_records_through(1);
        assert!(s.judge_to(0, 1));
        // Steps 2 and 3 are the chat's, and 4 to 6 the prompt's.
        s.launch_provisional_steps(
            2,
            &[0, 1],
            &[2, 3],
            &Ragged::from_rows(&[&[2, 3], &[6]]),
            &mut reads,
            Ghost::assume_new(),
        );
        assert!(
            (reads[0].has_prior_state, reads[1].has_prior_state) == (true, false)
                && s.steps_of(1) == 3
        );
        let behind = s.units.unjudged_step_units(1)[0];
        for m in 0..3 {
            assert!(
                !s.judge_step_prefix(1, m),
                "{m} of three steps have no state behind them"
            );
        }
        assert!(!s.judge_step_prefix(1, 4) && s.steps_of(1) == 3);
        assert!(s.judge_step_prefix(1, 3) && s.judge_step_prefix(0, 1));
        assert_eq!((s.steps_of(0), s.steps_of(1)), (2, 3));
        s.complete_records_through(2);
        s.launch(3, &[(1, 7)], &[1], &mut words, Ghost::assume_new());
        assert_eq!(
            (words[0].read_unit, words[0].has_prior_state),
            (behind, true)
        );
    }
}
