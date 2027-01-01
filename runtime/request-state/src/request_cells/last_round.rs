//! **Request slots of a rule whose steps go on from the round before on an edge of their own**, as
//! the rounds of a block do. The pages of such a request slot follow the prompt, and its state
//! follows the last round. So the request slot has two steps before: the last step of its chain,
//! and its last round ([`RequestSlotPages::last_round`]).
//!
//! What a record reads and in which order is settled by the plan. Which round the unit of a request
//! holds is not, since a request gets its unit as it enters and the caller names the round. So each
//! batched request is compared with one number here (`RequestSlotPages::check_can_launch`).
use super::*;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    request_slots::{held_page, units_stand},
    units::RecurrentStatePool,
};

verus! {

/// A number of the host's, as the proofs have it.
// verus-lint: allow(no-new-open-spec): one number in another type, which the slots and the engine's rows compare
pub open spec fn number_told(n: Option<u64>) -> Option<nat> {
    match n {
        Some(x) => Some(x as nat),
        None => None,
    }
}

/// No round at any of `n` request slots.
pub(super) fn no_rounds(n: usize) -> (r: Vec<Option<u64>>)
    ensures
        r@.len() == n && forall|q: int| 0 <= q < n ==> #[trigger] r@[q] is None,
{
    let mut r: Vec<Option<u64>> = Vec::with_capacity(n);
    while r.len() < n
        invariant
            r@.len() <= n && forall|q: int| 0 <= q < r@.len() ==> #[trigger] r@[q] is None,
        decreases n - r@.len(),
    {
        r.push(None);
    }
    r
}

impl RequestSlotPages {
    /// The state of a request slot goes on from its last round, and not from the last step of its
    /// pages.
    // verus-lint: allow(no-new-open-spec): one word of the request slots, open to their own files alone
    pub open(in crate::request_cells) spec fn follows_rounds(self) -> bool {
        self.by_round
    }

    /// The last round of request slot `q` that was launched. `None`: none was, or the request
    /// slots do not follow rounds.
    // verus-lint: allow(no-new-open-spec): one word of the request slots, open to their own files alone
    pub open(in crate::request_cells) spec fn last_round(self, q: int) -> Option<nat> {
        number_told(self.rounds@[q])
    }

    /// The host's rounds. An empty request slot has none. No copy moves such a request slot: every
    /// call that starts one refuses it.
    #[verifier::opaque]
    pub(super) open spec fn rounds_right(self) -> bool {
        &&& self.rounds@.len() == self.stores.request_slot_holders().len()
        &&& forall|q: int|
            0 <= q < self.rounds@.len() ==> (#[trigger] self.rounds@[q] is None || self.by_round
                && self.stores.request_slot_holders()[q] is Some) && (self.by_round
                ==> !self.ran@[q].moved)
    }

    /// **After a launch that left a state for each of the batched requests `requests`** each of
    /// their request slots has its last step as its last round, and the others have what they had.
    /// Request slots that do not follow rounds have none, as before.
    pub(super) open spec fn rounds_went(
        self,
        was: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
    ) -> bool {
        let moves = was.by_round && was.units() is Some;
        &&& self.by_round == was.by_round && self.rounds@.len() == was.rounds@.len()
        &&& moves ==> forall|s: int|
            0 <= s < requests.len() ==> number_told(
                self.rounds@[(#[trigger] requests[s]).request_slot],
            ) == Some(requests[s].new.last().0)
        &&& forall|q: int|
            0 <= q < was.rounds@.len() && (moves ==> forall|k: int|
                0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                ==> #[trigger] self.rounds@[q] == was.rounds@[q]
    }

    /// There is a round, or none, for each request slot.
    pub(super) proof fn lemma_rounds_len(self)
        requires
            self.rounds_right(),
        ensures
            self.rounds@.len() == self.stores.request_slot_holders().len(),
    {
        reveal(RequestSlotPages::rounds_right);
    }

    /// Request slot `q` alone changed, or none (`-1`), and it follows the rule for itself.
    pub(super) open spec fn rounds_kept(self, was: RequestSlotPages, q: int) -> bool {
        &&& self.by_round == was.by_round && self.rounds@.len() == was.rounds@.len()
            && self.ran@.len() == was.ran@.len() && self.stores.request_slot_holders().len()
            == was.stores.request_slot_holders().len() && was.ran@.len()
            == was.stores.request_slot_holders().len()
        &&& forall|x: int|
            0 <= x < was.stores.request_slot_holders().len() && x != q
                ==> #[trigger] self.rounds@[x] == was.rounds@[x] && self.ran@[x].moved
                == was.ran@[x].moved && self.stores.request_slot_holders()[x] is Some
                == was.stores.request_slot_holders()[x] is Some
        &&& 0 <= q < was.stores.request_slot_holders().len() ==> (self.by_round
            ==> !self.ran@[q].moved) && (self.rounds@[q] is None || self.by_round
            && self.stores.request_slot_holders()[q] is Some || self.rounds@[q] == was.rounds@[q]
            && self.stores.request_slot_holders()[q] is Some
            == was.stores.request_slot_holders()[q] is Some)
    }

    /// The host's rounds are right after a call that changed one request slot, or none.
    pub(super) proof fn lemma_rounds_stay(self, was: RequestSlotPages, q: int)
        requires
            was.rounds_right() && self.rounds_kept(was, q),
        ensures
            self.rounds_right(),
    {
        reveal(RequestSlotPages::rounds_right);
        assert forall|x: int| 0 <= x < self.rounds@.len() implies (
        #[trigger] self.rounds@[x] is None || self.by_round
            && self.stores.request_slot_holders()[x] is Some) && (self.by_round
            ==> !self.ran@[x].moved) by {
            assert(was.rounds@[x] is None || was.by_round
                && was.stores.request_slot_holders()[x] is Some);
        }
    }

    /// A request slot that a copy moved follows no round.
    pub(super) proof fn lemma_moved_follows_none(self, q: int)
        requires
            self.rounds_right() && 0 <= q < self.stores.request_slot_holders().len()
                && self.ran@[q].moved,
        ensures
            !self.by_round,
    {
        reveal(RequestSlotPages::rounds_right);
        assert(self.rounds@[q] is None || self.by_round);
    }

    /// The same, as the callers of a launch read it.
    pub(super) open spec fn rounds_after(
        self,
        was: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
    ) -> bool {
        &&& self.follows_rounds() == was.follows_rounds()
        &&& was.follows_rounds() && was.units() is Some ==> forall|s: int|
            0 <= s < requests.len() ==> self.last_round((#[trigger] requests[s]).request_slot)
                == Some(requests[s].new.last().0)
        &&& forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() && (forall|k: int|
                0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                ==> #[trigger] self.last_round(q) == was.last_round(q)
    }

    /// `note_rounds` noted the last step of each batched request.
    pub(super) proof fn lemma_rounds_noted(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        units: Seq<(usize, u64)>,
    )
        requires
            self.rounds_right() && units.len() == requests.len() && now.by_round == self.by_round
                && now.rounds@.len() == self.rounds@.len(),
            forall|i: int|
                0 <= i < requests.len() ==> requests[i].request_slot == (#[trigger] units[i]).0
                    && requests[i].new.last().0 == units[i].1,
            self.by_round && self.units() is Some ==> forall|i: int|
                0 <= i < units.len() ==> now.rounds@[(#[trigger] units[i]).0 as int] == Some(
                    units[i].1,
                ),
            forall|q: int|
                0 <= q < self.rounds@.len() && (self.by_round && self.units() is Some ==> forall|
                    i: int,
                |
                    0 <= i < units.len() ==> (#[trigger] units[i]).0 != q)
                    ==> #[trigger] now.rounds@[q] == self.rounds@[q],
        ensures
            now.rounds_went(self, requests) && now.rounds_after(self, requests),
    {
        reveal(RequestSlotPages::rounds_right);
        assert forall|s: int|
            self.by_round && self.units() is Some && 0 <= s < requests.len() implies number_told(
            now.rounds@[(#[trigger] requests[s]).request_slot],
        ) == Some(requests[s].new.last().0) by {
            assert(units[s].0 == requests[s].request_slot);
        }
        assert forall|q: int|
            0 <= q < self.rounds@.len() && (self.by_round && self.units() is Some ==> forall|k: int|

                0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot
                    != q) implies #[trigger] now.rounds@[q] == self.rounds@[q] by {
            if self.by_round && self.units() is Some {
                assert forall|i: int| 0 <= i < units.len() implies (#[trigger] units[i]).0 != q by {
                    assert(requests[i].request_slot == units[i].0);
                }
            }
        }
    }

    /// Request slots that do not follow rounds have none after a call that noted none.
    pub(super) proof fn lemma_no_rounds(self, now: RequestSlotPages)
        requires
            self.rounds_right() && !self.by_round && !now.by_round && now.rounds@ == self.rounds@,
            now.stores.request_slot_holders().len() == self.stores.request_slot_holders().len(),
        ensures
            now.rounds_right(),
    {
        reveal(RequestSlotPages::rounds_right);
    }

    /// The host's rounds and the marks of the copies are right after such a launch.
    pub(super) proof fn lemma_rounds_went(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        waits: Seq<nat>,
    )
        requires
            self.rounds_right() && now.ran@.len() == self.ran@.len() && waits.len()
                == requests.len() && self.ran@.len() == self.stores.request_slot_holders().len(),
            // Or no round moved, as after a record that left no state.
            now.rounds_went(self, requests) || now.by_round == self.by_round && now.rounds@
                == self.rounds@,
            now.stores.request_slot_holders() == self.stores.request_slot_holders(),
            forall|s: int| 0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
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
        ensures
            now.rounds_right(),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::rounds_right);
        assert forall|q: int| 0 <= q < now.rounds@.len() implies (#[trigger] now.rounds@[q] is None
            || now.by_round && now.stores.request_slot_holders()[q] is Some) && (now.by_round
            ==> !now.ran@[q].moved) by {
            assert(self.rounds@[q] is None || self.by_round
                && self.stores.request_slot_holders()[q] is Some);
            if exists|k: int|
                0 <= k < requests.len() && (#[trigger] requests[k]).request_slot == q {
                let k = choose|k: int|
                    0 <= k < requests.len() && (#[trigger] requests[k]).request_slot == q;
                assert(self.has_room(requests[k]));
                assert(self.ran_goes(now.ran@[requests[k].request_slot], requests[k], waits[k]));
            } else {
                assert(now.ran@[q] == self.ran@[q]);
            }
        }
    }

    /// **The batched request names the round whose state the request slot has.** Where the request
    /// slots do not follow rounds, or keep no state, nothing is asked.
    // verus-lint: allow(no-new-open-spec): what the caller of a launch compares, in one word
    pub open spec fn goes_on_from_round(self, q: int, round: Option<nat>) -> bool {
        self.follows_rounds() && self.units() is Some ==> round == self.last_round(q)
    }

    /// Whether the request slots follow rounds.
    pub fn follows_rounds_now(&self) -> (b: bool)
        ensures
            b == self.follows_rounds(),
    {
        self.by_round
    }

    /// **From now on the state of each request slot goes on from its last round.** Nobody has a
    /// request slot yet.
    pub fn follow_rounds(&mut self)
        requires
            old(self).inv() && forall|q: int|
                0 <= q < old(self).stores().request_slot_holders().len() ==> #[trigger] old(
                    self,
                ).stores().request_slot_holders()[q] is None,
        ensures
            final(self).inv() && final(self).follows_rounds() && final(self).stores() == old(
                self,
            ).stores() && final(self).sizes() == old(self).sizes() && final(self).log() == old(
                self,
            ).log(),
            forall|q: int| #[trigger] final(self).chain(q) == old(self).chain(q),
            forall|q: int| #[trigger] final(self).judged_to(q) == old(self).judged_to(q),
            forall|e: int| #[trigger] final(self).back(e) == old(self).back(e),
            final(self).state_units() == old(self).state_units() && final(self).units() == old(
                self,
            ).units(),
    {
        let ghost was = *self;
        self.by_round = true;
        proof {
            reveal(RequestSlotPages::rounds_right);
            assert(was.stores() == was.stores && self.stores == was.stores);
            assert forall|q: int|
                0 <= q
                    < self.stores.request_slot_holders().len() implies #[trigger] self.stores.request_slot_holders()[q] is None by {
                assert(was.stores().request_slot_holders()[q] is None);
            }
            self.lemma_nobody_tied();
            assert forall|q: int| 0 <= q < self.ran@.len() implies self.ran_right(
                #[trigger] self.ran@[q],
                q,
            ) && !self.ran@[q].moved by {
                assert(self.state_units().unjudged(q) == was.state_units().unjudged(q));
                assert(was.ran_right(was.ran@[q], q));
                assert(self.stores.request_slot_holders()[q] is None);
            }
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
            assert forall|q: int| 0 <= q < self.transfers@.len() implies self.transfers_right(
                #[trigger] self.transfers@[q],
                q,
            ) by {
                assert(was.transfers_right(was.transfers@[q], q));
            }
            assert forall|e: int, q: int|
                0 <= e < self.stores.count() && 0 <= q
                    < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
                e,
                q,
            ) by {
                assert(was.cells_right(e, q));
            }
            self.lemma_only_copies_same_stores(was);
        }
    }

    /// The last rounds of the request slots `units` are the steps beside them.
    pub(super) fn note_rounds(&mut self, units: &[(usize, u64)])
        requires
            forall|i: int|
                0 <= i < units@.len() ==> (#[trigger] units@[i]).0 < old(self).rounds@.len(),
            forall|i: int, j: int|
                0 <= i < j < units@.len() ==> (#[trigger] units@[i]).0 != (#[trigger] units@[j]).0,
        ensures
            *final(self) == (RequestSlotPages { rounds: final(self).rounds, ..*old(self) })
                && final(self).rounds@.len() == old(self).rounds@.len(),
            forall|i: int|
                0 <= i < units@.len() ==> final(self).rounds@[(#[trigger] units@[i]).0 as int]
                    == Some(units@[i].1),
            forall|q: int|
                0 <= q < old(self).rounds@.len() && (forall|i: int|
                    0 <= i < units@.len() ==> (#[trigger] units@[i]).0 != q)
                    ==> #[trigger] final(self).rounds@[q] == old(self).rounds@[q],
    {
        let ghost was = *self;
        let mut i: usize = 0;
        while i < units.len()
            invariant
                i <= units@.len() && *self == (RequestSlotPages { rounds: self.rounds, ..was })
                    && self.rounds@.len() == was.rounds@.len(),
                forall|k: int|
                    0 <= k < units@.len() ==> (#[trigger] units@[k]).0 < was.rounds@.len(),
                forall|k: int, j: int|
                    0 <= k < j < units@.len() ==> (#[trigger] units@[k]).0 != (
                    #[trigger] units@[j]).0,
                forall|k: int|
                    0 <= k < i ==> self.rounds@[(#[trigger] units@[k]).0 as int] == Some(
                        units@[k].1,
                    ),
                forall|q: int|
                    0 <= q < was.rounds@.len() && (forall|k: int|
                        0 <= k < i ==> (#[trigger] units@[k]).0 != q) ==> #[trigger] self.rounds@[q]
                        == was.rounds@[q],
            decreases units@.len() - i,
        {
            let (q, end) = units[i];
            assert(units@[i as int].0 == q);
            self.rounds.set(q, Some(end));
            i += 1;
        }
    }

    /// **Launches record `record` of prompts**: its batched requests `requests` run steps that the
    /// pages keep, as `launch` has it, and leave no state. So it names no unit, and the last round
    /// of every request slot stays. Only request slots that follow rounds have such a record: a
    /// state that follows the pages would lack these steps.
    pub fn launch_without_states(
        &mut self,
        record: u64,
        units: &[(usize, u64)],
        counts: &[usize],
        Ghost(requests): Ghost<Seq<RequestSlotSteps>>,
    )
        requires
            old(self).inv() && old(self).follows_rounds() && record > old(
                self,
            ).stores().last_invocations().0,
            forall|s: int| 0 <= s < requests.len() ==> old(self).has_room(#[trigger] requests[s]),
            Self::distinct_request_slots(requests),
            units@.len() == requests.len() && counts@.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> requests[i].request_slot == (#[trigger] units@[i]).0
                    && counts@[i] == requests[i].new.len() && counts@[i] > 0
                    && requests[i].new.last().0 == units@[i].1,
            forall|i: int|
                0 <= i < requests.len() ==> old(self).chain(
                    (#[trigger] requests[i]).request_slot,
                ).len() + requests[i].new.len() <= usize::MAX && numbered(requests[i].new),
        ensures
            final(self).inv() && final(self).launched_from(*old(self), requests, record),
            final(self).keeps_cache(*old(self)) && final(self).adds_no_state(*old(self)),
            final(self).log().units == noted_on(old(self).log().units, record, ISet::empty()),
            units_stand(old(self).units(), final(self).units(), -1),
            final(self).follows_rounds() && forall|q: int| #[trigger]
                final(self).last_round(q) == old(self).last_round(q),
    {
        let ghost was = *self;
        proof {
            was.lemma_units_ready();
        }
        let ghost uses = Seq::new(was.stores.count(), |e: int| was.used_by(requests, e));
        proof {
            was.lemma_batched_requests_hold_request_slots_and_pages(requests, uses, units@);
            was.lemma_listed_held(uses);
        }
        self.stores.launch_reads(record, Ghost(uses));
        self.units.launch_reads(record);
        self.note_progress(record, units, counts, Ghost(was), Ghost(requests));
        proof {
            self.log@ = CellLog {
                units: noted_on(was.log@.units, record, ISet::empty()),
                ..was.lemma_log_went(requests, record)
            };
            self.chains@ = was.chains_after(requests);
            was.lemma_noted_none(*self, record);
            assert forall|s: int| 0 <= s < requests.len() implies (
            #[trigger] requests[s]).request_slot == units@[s].0 && requests[s].new.len() > 0 by {
                assert(units@[s].0 == requests[s].request_slot);
            }
            was.lemma_none_moved(*self);
            was.lemma_all_go(*self, requests, Seq::new(requests.len(), |k: int| 0nat));
            was.lemma_movers_stay(*self, requests);
            was.lemma_units_kept_for_copies(*self, requests);
            was.lemma_requests_noted(*self, requests, record);
            was.lemma_rounds_went(*self, requests, Seq::new(requests.len(), |k: int| 0nat));
            assert(record_in_stores(was.stores, self.stores, uses, record)) by {
                reveal(record_in_stores);
            }
            crate::request_cells::state_units::lemma_records_counted(
                (was.stores, was.units()),
                (self.stores, self.units()),
            );
            was.lemma_went(*self, requests, uses, record, Seq::new(requests.len(), |k: int| 0nat));
            was.lemma_ties_read(*self, requests);
            lemma_owners_cached(was.stores, self.stores);
            lemma_claims_stay(was.units(), self.units());
            self.lemma_keeps_by_kept(was);
            self.lemma_no_state_stands(was, -1);
        }
    }

    /// Pages that somebody's list names are held.
    proof fn lemma_listed_held(self, uses: Seq<Set<int>>)
        requires
            self.stores.inv() && uses.len() == self.stores.count(),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> exists|q: int|
                    0 <= q < self.stores.request_slot_holders().len()
                        && self.stores.request_slot_holders()[q] is Some && names(
                        #[trigger] self.stores.store(e).list(q),
                        p,
                    ),
        ensures
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> held_page(
                    self.stores.store(e).pool(),
                    p,
                ),
    {
        reveal(names);
        reveal(holds_pages);
        assert forall|e: int, p: int|
            0 <= e < uses.len() && #[trigger] uses[e].contains(p) implies held_page(
            self.stores.store(e).pool(),
            p,
        ) by {
            let q = choose|q: int|
                0 <= q < self.stores.request_slot_holders().len()
                    && self.stores.request_slot_holders()[q] is Some && names(
                    #[trigger] self.stores.store(e).list(q),
                    p,
                );
            self.stores.lemma_request_slot(e, q);
            let list = self.stores.store(e).list(q);
            let i = choose|i: int| 0 <= i < list.len() && #[trigger] list[i] == p;
            assert(self.stores.store(e).pool().owner(list[i] as int).holders().contains(
                self.stores.request_slot_holders()[q]->0.holder_id,
            ));
        }
    }

    /// Where no unit moved, each request slot has its unit and its waiting states as before.
    proof fn lemma_none_moved(self, now: RequestSlotPages)
        requires
            self.stores.inv() && now.stores.inv() && units_stand(self.units(), now.units(), -1)
                && now.stores.request_slot_holders() == self.stores.request_slot_holders(),
            units_match_slots(self.stores, self.units()),
        ensures
            forall|q: int|
                0 <= q < self.stores.request_slot_holders().len()
                    ==> #[trigger] now.state_units().unjudged(q) == self.state_units().unjudged(q),
            forall|q: int|
                0 <= q < self.stores.request_slot_holders().len() ==> #[trigger] unit_same(
                    self.units(),
                    now.units(),
                    q,
                ),
    {
        reveal(RecurrentStatePool::unchanged_except);
        self.stores.lemma_records();
        crate::request_cells::state_units::lemma_units_match_facts(self.stores, self.units());
        assert forall|q: int| 0 <= q < self.stores.request_slot_holders().len() implies (
        #[trigger] now.state_units().unjudged(q)) == self.state_units().unjudged(q) && unit_same(
            self.units(),
            now.units(),
            q,
        ) by {
            if let (Some(a), Some(b)) = (self.units(), now.units()) {
                assert(b.slot_unchanged(a, q));
            }
        }
        assert forall|q: int|
            0 <= q < self.stores.request_slot_holders().len() implies #[trigger] unit_same(
            self.units(),
            now.units(),
            q,
        ) by {
            assert(now.state_units().unjudged(q) == self.state_units().unjudged(q));
        }
    }

    /// The states still follow the last rounds, which such a record leaves alone.
    proof fn lemma_ties_read(self, now: RequestSlotPages, requests: Seq<RequestSlotSteps>)
        requires
            self.inv() && now.stores.inv() && self.by_round && now.by_round && now.rounds@
                == self.rounds@ && now.rounds_right(),
            units_stand(self.units(), now.units(), -1) && now.stores.request_slot_holders()
                == self.stores.request_slot_holders(),
            units_match_slots(now.stores, now.units()),
        ensures
            now.tied_but(-1),
    {
        reveal(RequestSlotPages::tied_but);
        reveal(RequestSlotPages::rounds_right);
        reveal(RecurrentStatePool::unchanged_except);
        self.stores.lemma_records();
        self.lemma_units_ready();
        now.stores.lemma_records();
        crate::request_cells::state_units::lemma_units_match_facts(now.stores, now.units());
        assert forall|q: int|
            0 <= q < now.stores.request_slot_holders().len() implies #[trigger] now.tied(q) by {
            assert(self.tied(q) && self.rounds@[q] == now.rounds@[q]);
            assert(self.ran_right(self.ran@[q], q) && !self.ran@[q].moved);
            if let (Some(a), Some(b)) = (self.units(), now.units()) {
                assert(b.slot_unchanged(a, q));
            }
        }
    }

    /// **What the next round of request slot `q` reads is the state of its last round**, or it
    /// begins without one.
    pub proof fn lemma_state_of_round(self, q: int)
        requires
            self.inv() && self.follows_rounds() && 0 <= q
                < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some,
        ensures
            !self.moved(q),
            self.units() matches Some(u) ==> self.state_units().unjudged(q) == 0 && u.prior_step(q)
                == self.last_round(q),
    {
        reveal(RequestSlotPages::tied_but);
        reveal(RequestSlotPages::rounds_right);
        self.stores.lemma_records();
        self.lemma_units_ready();
        assert(self.rounds@[q] == self.rounds@[q]);
        assert(self.ran_right(self.ran@[q], q) && !self.ran@[q].moved);
        assert(self.tied(q));
    }

    /// **The verdict on the round that request slot `q` has in flight**: it gives its place in the
    /// pages back, since the next round goes on from the prompt as it did, and its state stays.
    /// `false`, and nothing changed: the step in flight there is not the request slot's last round,
    /// as a prompt's step is not, or there is no judged step before it.
    pub fn judge_round(&mut self, q: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).stores() == old(
                self,
            ).stores() && final(self).log().taken == old(self).log().taken
                && final(self).log().units == old(self).log().units,
            !ok ==> *final(self) == *old(self),
            ok ==> {
                let kept = old(self).judged_to(q as int);
                &&& old(self).follows_rounds() && q < old(
                    self,
                ).stores().request_slot_holders().len() && 0 < kept && old(self).chain(
                    q as int,
                ).len() == kept
                    + 1
                // The step is the round itself: the number that the launch of the round noted.
                &&& old(self).last_round(q as int) == Some(old(self).chain(q as int).last().0)
                &&& old(self).stores().request_slot_holders()[q as int] is Some
                &&& final(self).chain(q as int) == old(self).chain(q as int).take(kept as int)
                &&& forall|x: int|
                    0 <= x < old(self).stores().request_slot_holders().len()
                        ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x)
                &&& forall|x: int|
                    0 <= x < old(self).stores().request_slot_holders().len() && x != q
                        ==> #[trigger] final(self).chain(x) == old(self).chain(x)
                &&& final(self).kept_stay(*old(self))
                &&& !old(self).moved(q as int) && !final(self).moved(q as int)
            },
            final(self).follows_rounds() == old(self).follows_rounds(),
            forall|x: int| #[trigger] final(self).last_round(x) == old(self).last_round(x),
            final(self).keeps_cache(*old(self)) && final(self).adds_no_state(*old(self)),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        if q >= self.ran.len() || !self.by_round || !self.units.keeps_states() {
            return false;
        }
        let r = self.ran[q];
        assert(self.ran_right(r, q as int));
        assert(self.good@[q as int] <= self.chains@[q as int].len());
        if !r.here || r.run != 1 || r.good == 0 || r.steps - r.good != 1 {
            return false;
        }
        proof {
            self.lemma_rounds_len();
        }
        let is_the_round = match self.rounds[q] {
            Some(n) => n == r.last,
            None => false,
        };
        if !is_the_round {
            return false;
        }
        proof {
            self.lemma_state_of_round(q as int);
            assert(self.tied_but(q as int)) by {
                reveal(RequestSlotPages::tied_but);
            }
        }
        self.take_back(q, r.good, r.before);
        true
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// Request slots that follow rounds: pages of four steps, and one state a request.
    fn slots(n: usize) -> RequestSlotPages {
        let mut s = RequestSlotPages::new(&[8], n, 4, Some((8, 0, 0)), vec![4], vec![None]);
        s.follow_rounds();
        for q in 0..n {
            assert!(s.try_assign_request_slot(q) && s.grow(0, q));
        }
        s
    }

    /// Record `record` runs one round in each of the request slots of `rounds`, and each finds its
    /// request slot's last state, if there is one.
    fn round(s: &mut RequestSlotPages, record: u64, rounds: &[(usize, u64)]) {
        let had: Vec<_> = rounds.iter().map(|(q, _)| s.rounds[*q].is_some()).collect();
        let (counts, mut words) = (vec![1; rounds.len()], vec![]);
        s.launch(record, rounds, &counts, &mut words, Ghost::assume_new());
        let has: Vec<_> = words.iter().map(|w| w.has_prior_state).collect();
        assert_eq!(has, had, "record {record}");
    }

    /// Two requests with their prompts of three steps, numbered up to 12 and 22, which left no
    /// state.
    fn two_prompts() -> RequestSlotPages {
        let mut s = slots(2);
        s.launch_without_states(1, &[(0, 12), (1, 22)], &[3, 3], Ghost::assume_new());
        assert!(s.judge_to(0, 3) && s.judge_to(1, 3));
        s
    }

    /// Two requests side by side, the first one a round ahead. Each round goes on from the prompt
    /// and from the request's own last round, and gives its place in the pages back.
    #[test]
    fn each_request_goes_on_from_its_own_last_round() {
        let mut s = two_prompts();
        assert!(s.check_can_launch(0, Some(12), None, 1));
        round(&mut s, 2, &[(0, 31)]);
        assert!(!s.check_can_launch(0, Some(12), Some(31), 1), "it runs");
        assert!(s.judge_round(0) && !s.judge_round(0), "one verdict a round");
        assert!(
            s.check_can_launch(0, Some(12), Some(31), 1)
                && s.check_can_launch(1, Some(22), None, 1)
        );
        round(&mut s, 3, &[(0, 41), (1, 42)]);
        assert!(s.judge_round(0) && s.judge_round(1));
        assert_eq!((s.steps_of(0), s.steps_of(1)), (3, 3));
        assert!(
            s.check_can_launch(0, Some(12), Some(41), 1)
                && s.check_can_launch(1, Some(22), Some(42), 1)
        );
    }

    /// A round before the last one, none where there is one, and another request's.
    #[test]
    fn a_wrong_round_is_refused() {
        let mut s = two_prompts();
        round(&mut s, 2, &[(0, 31), (1, 32)]);
        assert!(s.judge_round(0) && s.judge_round(1));
        round(&mut s, 3, &[(0, 41)]);
        assert!(s.judge_round(0));
        for (why, wrong) in [("stale", Some(31)), ("none", None), ("another's", Some(32))] {
            assert!(!s.check_can_launch(0, Some(12), wrong, 1), "{why}");
        }
        assert!(s.check_can_launch(0, Some(12), Some(41), 1));
    }

    /// A request leaves while its second round runs. The next one in its request slot begins
    /// without a round, and may not name the old one.
    #[test]
    fn a_request_slot_that_is_used_again_has_no_round() {
        let mut s = two_prompts();
        round(&mut s, 2, &[(0, 31)]);
        assert!(s.judge_round(0));
        round(&mut s, 3, &[(0, 41)]);
        s.vacate(0);
        s.complete_records_through(3);
        assert!(s.try_assign_request_slot(0) && s.grow(0, 0));
        s.launch_without_states(4, &[(0, 52)], &[2], Ghost::assume_new());
        assert!(s.judge_to(0, 2));
        assert!(
            !s.check_can_launch(0, Some(52), Some(41), 1)
                && s.check_can_launch(0, Some(52), None, 1)
        );
        round(&mut s, 5, &[(0, 61)]);
    }

    /// Pages of two steps, of which a round reads the last two: the first page leaves behind the
    /// prompt, and the rounds go on. No page leaves behind a round, since it adds no step.
    #[test]
    fn rounds_go_on_where_the_front_of_the_prompt_left_its_window() {
        let mut s = RequestSlotPages::new(&[8], 1, 4, Some((8, 0, 0)), vec![2], vec![Some(2)]);
        s.follow_rounds();
        assert!(s.try_assign_request_slot(0) && (0..3).all(|_| s.grow(0, 0)));
        s.launch_without_states(1, &[(0, 15)], &[5], Ghost::assume_new());
        assert!(s.judge_to(0, 5) && s.pass(0));
        assert_eq!(s.first_of(0, 0), 1);
        let mut before = None;
        for (record, number) in [(2, 31), (3, 41), (4, 51)] {
            assert!(s.check_can_launch(0, Some(15), before, 1), "{record}");
            round(&mut s, record, &[(0, number)]);
            assert!(s.judge_round(0) && s.pass(0));
            assert_eq!((s.steps_of(0), s.first_of(0, 0)), (5, 1), "{record}");
            before = Some(number);
        }
    }

    /// No state is kept for another request, and a prompt's steps are no round.
    #[test]
    fn a_round_is_not_kept_and_a_prompt_is_not_judged_as_one() {
        let mut s = slots(1);
        s.launch_without_states(1, &[(0, 12)], &[1], Ghost::assume_new());
        assert!(!s.judge_round(0), "nothing is judged before it");
        assert!(s.judge_to(0, 1));
        round(&mut s, 2, &[(0, 31)]);
        assert!(s.keep_state(0).is_none() && s.judge_round(0) && s.keep_state(0).is_none());
    }

    /// A prompt's step behind a judged one is as many steps as a round is, and none the less no
    /// round: not where the request has none yet, and not behind an older round.
    #[test]
    fn a_prompt_that_goes_on_by_one_step_is_no_round() {
        let mut s = slots(1);
        s.launch_without_states(1, &[(0, 11)], &[1], Ghost::assume_new());
        assert!(s.judge_to(0, 1));
        s.launch_without_states(2, &[(0, 12)], &[1], Ghost::assume_new());
        assert!(!s.judge_round(0), "there is no round");
        assert_eq!(s.steps_of(0), 2);
        assert!(s.judge_to(0, 2));
        round(&mut s, 3, &[(0, 31)]);
        assert!(s.judge_round(0));
        s.launch_without_states(4, &[(0, 13)], &[1], Ghost::assume_new());
        assert!(!s.judge_round(0), "the round is an older step");
        assert_eq!(s.steps_of(0), 3);
    }

    /// Where the steps follow one edge, the round is not looked at.
    #[test]
    fn request_slots_on_one_edge_do_not_ask_for_a_round() {
        let mut s = RequestSlotPages::new(&[8], 1, 4, Some((8, 0, 0)), vec![4], vec![None]);
        assert!(s.try_assign_request_slot(0) && s.grow(0, 0));
        s.launch(1, &[(0, 12)], &[1], &mut vec![], Ghost::assume_new());
        assert!(s.judge_to(0, 1) && !s.judge_round(0));
        assert!(
            s.check_can_launch(0, Some(12), None, 1) && s.check_can_launch(0, Some(12), Some(3), 1)
        );
    }
}
