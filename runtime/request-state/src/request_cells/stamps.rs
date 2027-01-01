//! **A page that a record in flight took carries that record's number**, in every state and not
//! only when the record goes out. The log has the pages of each record's batched requests
//! (`CellLog::taken`), and the pool decides by numbers which pages may be given to somebody else.
//! This file ties the two together: a number only rises, so what a launch wrote down holds until
//! the record is over. So no such page is free (`RequestSlotPages::lemma_taken_kept`), however many
//! records are in flight.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::page_listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{StoreCell, InvocationCellUse};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{
    proposed_steps::{batched_request_waits, step_waits},
    units_stand,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;

verus! {

/// **Each page that a record listed was used by it last, or by a later one**, whether the record is
/// over or not. `taken`: by place, what each record took; record `n + 1` of the pages is at place
/// `n`.
#[verifier::opaque]
pub(super) open spec fn stamped(taken: Seq<InvocationCellUse>, s: Stores) -> bool {
    &&& wrote_last(taken, s)
    &&& forall|n: int, e: int, r: int, k: int|
        0 <= n < taken.len() && 0 <= e < s.count() && 0 <= r < taken[n].requests.len()
            && #[trigger] (taken[n].unit)(e, r, k) >= 0 ==> {
            let p = (taken[n].unit)(e, r, k);
            p < s.store(e).pool().pages() && s.store(e).pool().used(p) >= n + 1
        }
}

/// **Each page that a record wrote was written last by it or by a later one**, as long as the
/// record is not over. `taken`: as in `stamped`.
#[verifier::opaque]
pub(super) open spec fn wrote_last(taken: Seq<InvocationCellUse>, s: Stores) -> bool {
    forall|n: int, at: StoreCell|
        s.last_invocations().1 <= n < taken.len() && 0 <= at.store < s.count()
            && #[trigger] taken[n].writes(at) ==> at.unit < s.store(at.store).pool().pages()
            && s.store(at.store).pool().last_write_of(at.unit) >= n + 1
}

/// **Each unit that a record read or wrote was used last by it or by a later one**, as long as the
/// record is not over. `units`: those of each record, by place, as in `stamped`.
#[verifier::opaque]
pub(super) open spec fn noted(
    units: Seq<ISet<int>>,
    s: Stores,
    us: Option<RecurrentStatePool>,
) -> bool {
    us matches Some(u) ==> forall|n: int, x: int|
        s.last_invocations().1 <= n < units.len() && 0 <= x < u.units()
            && #[trigger] units[n].contains(x) ==> u.at(x).used >= n + 1
}

/// The units of the older records, and then those in `new` for record `record`. A number in between
/// that no record of the request slots has read and wrote none.
// verus-lint: allow(no-new-open-spec): one entry more, at the record's place
pub open spec fn noted_on(units: Seq<ISet<int>>, record: u64, new: ISet<int>) -> Seq<ISet<int>> {
    Seq::new(
        record as nat,
        |n: int|
            if n < units.len() {
                units[n]
            } else if n == record - 1 {
                new
            } else {
                ISet::empty()
            },
    )
}

/// The units that the batched requests of a record name in the block: each reads one and writes
/// one.
#[verifier::opaque]
pub open spec fn units_of_requests(words: Seq<UnitWords>) -> ISet<int> {
    ISet::new(
        |x: int|
            exists|i: int|
                0 <= i < words.len() && ((#[trigger] words[i]).read_unit == x || words[i].write_unit
                    == x),
    )
}

/// The units of batched requests whose steps wait for a verdict: the one that each says it goes on
/// from, and one for each of its steps. The first counts even if there is no step before and that
/// unit holds nothing, for a kernel may load any unit that it is given.
#[verifier::opaque]
pub open spec fn units_of_steps(
    now: RecurrentStatePool,
    request_slots: Seq<usize>,
    reads: Seq<StateReadUnit>,
) -> ISet<int> {
    ISet::new(
        |x: int|
            exists|i: int|
                0 <= i < request_slots.len() && i < reads.len() && ((#[trigger] reads[i]).unit == x
                    || exists|j: int|
                    0 <= j < now.unjudged_step_count(request_slots[i] as int)
                        && #[trigger] now.unjudged_unit(request_slots[i] as int, j) == x),
    )
}

/// The units are the same ones, or none has a lower number after the move (`units_stand`), even if
/// one request slot got another state.
pub(super) open spec fn units_rise(
    a: Option<RecurrentStatePool>,
    b: Option<RecurrentStatePool>,
) -> bool {
    a == b || (exists|q: int| #[trigger] units_stand(a, b, q)) || (a is Some && b is Some && exists|
        q: int,
    | #[trigger]
        b->0.unchanged_except(a->0, q))
}

impl RequestSlotPages {
    /// One record more: the older ones keep their numbers, and what is noted of the new one has its
    /// own.
    pub(super) proof fn lemma_noted_on(
        units: Seq<ISet<int>>,
        s: (Stores, Option<RecurrentStatePool>),
        t: (Stores, Option<RecurrentStatePool>),
        record: u64,
        new: ISet<int>,
    )
        requires
            noted(units, s.0, s.1) && units.len() < record && t.0.last_invocations().1
                == s.0.last_invocations().1,
            t.1 is Some == s.1 is Some,
            (s.1, t.1) matches (Some(a), Some(b)) ==> b.units() == a.units() && forall|x: int|
                0 <= x < a.units() ==> a.at(x).used <= (#[trigger] b.at(x)).used,
            t.1 matches Some(b) ==> forall|x: int|
                0 <= x < b.units() && #[trigger] new.contains(x) ==> b.at(x).used >= record,
        ensures
            noted(noted_on(units, record, new), t.0, t.1) && noted_on(units, record, new).len()
                == record,
    {
        reveal(noted);
        let l = noted_on(units, record, new);
        if let (Some(a), Some(b)) = (s.1, t.1) {
            assert forall|n: int, x: int|
                t.0.last_invocations().1 <= n < l.len() && 0 <= x < b.units()
                    && #[trigger] l[n].contains(x) implies b.at(x).used >= n + 1 by {
                if n < units.len() {
                    assert(units[n].contains(x));
                    assert(a.at(x).used <= b.at(x).used);
                } else if n == record - 1 {
                    assert(new.contains(x));
                }
            }
        }
    }

    /// After a launch whose steps all count.
    pub(super) proof fn lemma_noted_words(
        self,
        now: RequestSlotPages,
        units: Seq<(usize, u64)>,
        words: Seq<UnitWords>,
        record: u64,
    )
        requires
            self.inv() && record > self.stores.last_invocations().0
                && now.stores.last_invocations().1 == self.stores.last_invocations().1,
            now.log@.units == noted_on(self.log@.units, record, units_of_requests(words)),
            now.units() is Some == self.units() is Some,
            (self.units(), now.units()) matches (Some(a), Some(b)) ==> units_went(
                a,
                b,
                units,
                units.len() as int,
                words,
                record,
            ),
        ensures
            noted(now.log@.units, now.stores, now.units()) && now.log@.units.len() == record,
    {
        reveal(units_went);
        reveal(units_of_requests);
        let new = units_of_requests(words);
        if let (Some(a), Some(b)) = (self.units(), now.units()) {
            assert forall|x: int| 0 <= x < b.units() && #[trigger] new.contains(x) implies b.at(
                x,
            ).used >= record by {
                let i = choose|i: int|
                    0 <= i < words.len() && ((#[trigger] words[i]).read_unit == x
                        || words[i].write_unit == x);
                assert(units[i].0 >= 0);
            }
        }
        Self::lemma_noted_on(
            self.log@.units,
            (self.stores, self.units()),
            (now.stores, now.units()),
            record,
            new,
        );
    }

    /// After one whose steps wait for a verdict.
    pub(super) proof fn lemma_noted_steps(
        self,
        now: RequestSlotPages,
        request_slots: Seq<usize>,
        ends: Ragged<u64>,
        reads: Seq<StateReadUnit>,
        record: u64,
    )
        requires
            self.inv() && record > self.stores.last_invocations().0
                && now.stores.last_invocations().1 == self.stores.last_invocations().1,
            now.log@.units == noted_on(
                self.log@.units,
                record,
                if now.units() is Some {
                    units_of_steps(now.units()->0, request_slots, reads)
                } else {
                    ISet::empty()
                },
            ),
            now.units() is Some == self.units() is Some,
            (self.units(), now.units()) matches (Some(a), Some(b)) ==> reads.len()
                == request_slots.len() && steps_went(a, b, request_slots, ends, reads, record),
        ensures
            noted(now.log@.units, now.stores, now.units()) && now.log@.units.len() == record,
    {
        reveal(steps_went);
        reveal(batched_request_waits);
        reveal(units_of_steps);
        let new = if now.units() is Some {
            units_of_steps(now.units()->0, request_slots, reads)
        } else {
            ISet::empty()
        };
        if let (Some(a), Some(b)) = (self.units(), now.units()) {
            assert forall|x: int| 0 <= x < b.units() && #[trigger] new.contains(x) implies b.at(
                x,
            ).used >= record by {
                let i = choose|i: int|
                    0 <= i < request_slots.len() && i < reads.len() && ((#[trigger] reads[i]).unit
                        == x || exists|j: int|
                        0 <= j < b.unjudged_step_count(request_slots[i] as int)
                            && #[trigger] b.unjudged_unit(request_slots[i] as int, j) == x);
                assert(batched_request_waits(
                    a,
                    b,
                    request_slots[i] as int,
                    ends@[i],
                    reads[i],
                    record,
                ));
                if reads[i].unit != x {
                    let j = choose|j: int|
                        0 <= j < b.unjudged_step_count(request_slots[i] as int)
                            && #[trigger] b.unjudged_unit(request_slots[i] as int, j) == x;
                    assert(step_waits(
                        a,
                        b,
                        b.unjudged_unit(request_slots[i] as int, j) as int,
                        ends@[i][j],
                        record,
                    ));
                }
            }
        }
        Self::lemma_noted_on(
            self.log@.units,
            (self.stores, self.units()),
            (now.stores, now.units()),
            record,
            new,
        );
    }

    /// Before the first record nothing is taken.
    pub(super) proof fn lemma_stamps_new(s: Stores, us: Option<RecurrentStatePool>)
        ensures
            stamped(CellLog::new().taken, s) && noted(CellLog::new().units, s, us),
    {
        reveal(stamped);
        reveal(wrote_last);
        reveal(noted);
    }

    /// **After a move**: no page has a lower number, and no record that was over is in flight
    /// again.
    pub(super) proof fn lemma_stamps_stay(self, was: RequestSlotPages)
        requires
            stamped(was.log@.taken, was.stores),
            self.log@.taken == was.log@.taken && self.stores.count() == was.stores.count()
                && was.stores.last_invocations().1 <= self.stores.last_invocations().1,
            forall|e: int|
                0 <= e < was.stores.count() ==> moves_on(
                    was.stores.store(e).pool(),
                    (#[trigger] self.stores.store(e)).pool(),
                ),
            noted(was.log@.units, was.stores, was.units()) && self.log@.units == was.log@.units
                && units_rise(was.units(), self.units()),
        ensures
            stamped(self.log@.taken, self.stores) && noted(
                self.log@.units,
                self.stores,
                self.units(),
            ),
    {
        reveal(stamped);
        reveal(moves_on);
        self.lemma_noted_stay(was);
        self.lemma_wrote_stay(was);
        let taken = was.log@.taken;
        assert forall|n: int, e: int, r: int, k: int|
            0 <= n < taken.len() && 0 <= e < self.stores.count() && 0 <= r < taken[n].requests.len()
                && #[trigger] (taken[n].unit)(e, r, k) >= 0 implies ({
            let p = (taken[n].unit)(e, r, k);
            p < self.stores.store(e).pool().pages() && self.stores.store(e).pool().used(p) >= n + 1
        }) by {
            let p = (taken[n].unit)(e, r, k);
            assert(moves_on(was.stores.store(e).pool(), self.stores.store(e).pool()));
            assert(was.stores.store(e).pool().used(p) <= self.stores.store(e).pool().used(p));
        }
    }

    /// The same of the last record that wrote a page.
    proof fn lemma_wrote_stay(self, was: RequestSlotPages)
        requires
            wrote_last(was.log@.taken, was.stores),
            self.log@.taken == was.log@.taken && self.stores.count() == was.stores.count()
                && was.stores.last_invocations().1 <= self.stores.last_invocations().1,
            forall|e: int|
                0 <= e < was.stores.count() ==> moves_on(
                    was.stores.store(e).pool(),
                    (#[trigger] self.stores.store(e)).pool(),
                ),
        ensures
            wrote_last(self.log@.taken, self.stores),
    {
        reveal(wrote_last);
        reveal(moves_on);
        let taken = was.log@.taken;
        assert forall|n: int, at: StoreCell|
            self.stores.last_invocations().1 <= n < taken.len() && 0 <= at.store
                < self.stores.count() && #[trigger] taken[n].writes(at) implies at.unit
            < self.stores.store(at.store).pool().pages() && self.stores.store(
            at.store,
        ).pool().last_write_of(at.unit) >= n + 1 by {
            assert(moves_on(was.stores.store(at.store).pool(), self.stores.store(at.store).pool()));
            reveal(InvocationCellUse::writes);
            assert(at.unit >= 0);
            assert(was.stores.store(at.store).pool().last_write_of(at.unit) <= self.stores.store(
                at.store,
            ).pool().last_write_of(at.unit));
        }
    }

    /// The same of the units.
    proof fn lemma_noted_stay(self, was: RequestSlotPages)
        requires
            was.stores.last_invocations().1 <= self.stores.last_invocations().1,
            noted(was.log@.units, was.stores, was.units()) && self.log@.units == was.log@.units
                && units_rise(was.units(), self.units()),
        ensures
            noted(self.log@.units, self.stores, self.units()),
    {
        reveal(noted);
        reveal(RecurrentStatePool::unchanged_except);
        if let (Some(a), Some(b)) = (was.units(), self.units()) {
            assert forall|n: int, x: int|
                self.stores.last_invocations().1 <= n < self.log@.units.len() && 0 <= x < b.units()
                    && #[trigger] self.log@.units[n].contains(x) implies b.at(x).used >= n + 1 by {
                assert(a.at(x).used <= b.at(x).used);
            }
        }
    }

    /// **After a launch**: the pages that the batched requests list carry the record's own number.
    pub(super) proof fn lemma_stamps_went(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        uses: Seq<Set<int>>,
        record: u64,
    )
        requires
            self.inv() && record > self.stores.last_invocations().0,
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot >= 0,
            uses == Seq::new(self.stores.count(), |e: int| self.used_by(requests, e)),
            self.log_after_launch(now.log@, requests, record),
            now.stores.count() == self.stores.count() && now.stores.last_invocations().1
                == self.stores.last_invocations().1,
            forall|e: int|
                0 <= e < self.stores.count() ==> moves_on(
                    self.stores.store(e).pool(),
                    (#[trigger] now.stores.store(e)).pool(),
                ),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> now.stores.store(
                    e,
                ).pool().used(p) == record,
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) && !self.stores.store(
                    e,
                ).pool().owner(p).holders().contains(cache_holder()) ==> now.stores.store(
                    e,
                ).pool().last_write_of(p) == record,
        ensures
            stamped(now.log@.taken, now.stores),
    {
        reveal(stamped);
        reveal(moves_on);
        let (l, taken, xs, sizes) = (
            self.log@.taken,
            now.log@.taken,
            self.all_with_pages(requests),
            self.sizes@,
        );
        let t = takes(xs, sizes);
        self.lemma_wrote_went(now, requests, uses, record);
        assert forall|n: int, e: int, r: int, k: int|
            0 <= n < taken.len() && 0 <= e < now.stores.count() && 0 <= r < taken[n].requests.len()
                && #[trigger] (taken[n].unit)(e, r, k) >= 0 implies ({
            let p = (taken[n].unit)(e, r, k);
            p < now.stores.store(e).pool().pages() && now.stores.store(e).pool().used(p) >= n + 1
        }) by {
            let p = (taken[n].unit)(e, r, k);
            assert(moves_on(self.stores.store(e).pool(), now.stores.store(e).pool()));
            if n < l.len() {
                assert(taken[n] == l[n]);
                assert(self.stores.store(e).pool().used(p) <= now.stores.store(e).pool().used(p));
            } else if n == record - 1 {
                assert(taken[n] == t && p == page_listed(xs, sizes, e, r, k));
                self.lemma_listed_used(requests, e, r, k);
                assert(uses[e].contains(p));
            } else {
                // A number that no record of the request slots has: it took nothing.
                assert(taken[n].requests.len() == 0);
            }
        }
    }

    /// The record wrote the pages that the new steps go to: each is its request slot's alone, so
    /// the prefix cache does not hold it.
    proof fn lemma_wrote_went(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        uses: Seq<Set<int>>,
        record: u64,
    )
        requires
            self.inv() && record > self.stores.last_invocations().0,
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot >= 0,
            uses == Seq::new(self.stores.count(), |e: int| self.used_by(requests, e)),
            self.log_after_launch(now.log@, requests, record),
            now.stores.count() == self.stores.count() && now.stores.last_invocations().1
                == self.stores.last_invocations().1,
            forall|e: int|
                0 <= e < self.stores.count() ==> moves_on(
                    self.stores.store(e).pool(),
                    (#[trigger] now.stores.store(e)).pool(),
                ),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) && !self.stores.store(
                    e,
                ).pool().owner(p).holders().contains(cache_holder()) ==> now.stores.store(
                    e,
                ).pool().last_write_of(p) == record,
        ensures
            wrote_last(now.log@.taken, now.stores),
    {
        reveal(stamped);
        reveal(wrote_last);
        reveal(moves_on);
        reveal(InvocationCellUse::writes);
        let (l, taken, xs, sizes) = (
            self.log@.taken,
            now.log@.taken,
            self.all_with_pages(requests),
            self.sizes@,
        );
        assert forall|n: int, at: StoreCell|
            now.stores.last_invocations().1 <= n < taken.len() && 0 <= at.store < now.stores.count()
                && #[trigger] taken[n].writes(at) implies at.unit < now.stores.store(
            at.store,
        ).pool().pages() && now.stores.store(at.store).pool().last_write_of(at.unit) >= n + 1 by {
            let (e, p) = (at.store, at.unit);
            assert(moves_on(self.stores.store(e).pool(), now.stores.store(e).pool()));
            if n < l.len() {
                assert(taken[n] == l[n]);
                assert(self.stores.store(e).pool().last_write_of(p) <= now.stores.store(
                    e,
                ).pool().last_write_of(p));
            } else if n == record - 1 {
                assert(taken[n] == takes(xs, sizes));
                let (s, x) = choose|s: int, x: int|
                    taken[n].is_new_step(s, x) && #[trigger] taken[n].lies(s, x, at);
                self.lemma_wrote_own(requests, (s, x), at);
                assert(uses[e].contains(p));
            } else {
                // A number that no record of the request slots has: it took nothing.
                assert(taken[n].requests.len() == 0);
            }
        }
    }

    /// The record uses the page that a new step goes to, and the prefix cache does not hold it.
    proof fn lemma_wrote_own(self, requests: Seq<RequestSlotSteps>, new: (int, int), at: StoreCell)
        requires
            self.inv() && 0 <= at.store < self.stores.count(),
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot >= 0,
            takes(self.all_with_pages(requests), self.sizes@).is_new_step(new.0, new.1) && takes(
                self.all_with_pages(requests),
                self.sizes@,
            ).lies(new.0, new.1, at),
        ensures
            self.used_by(requests, at.store).contains(at.unit) && 0 <= at.unit < self.stores.store(
                at.store,
            ).pool().pages(),
            !self.stores.store(at.store).pool().owner(at.unit).holders().contains(cache_holder()),
    {
        let ((s, x), e, xs, sizes) = (new, at.store, self.all_with_pages(requests), self.sizes@);
        let k = x / (sizes[e] as int);
        assert(xs[s] == self.with_pages_of(requests[s]));
        assert(page_listed(xs, sizes, e, s, k) == at.unit);
        self.lemma_listed_used(requests, e, s, k);
        assert(writes_page(self.with_pages_of(requests[s]), e, sizes[e] as int, at.unit as u32))
            by {
            reveal(writes_page);
            assert(xs[s].stores[e].list[x / (sizes[e] as int) - xs[s].stores[e].first]
                == at.unit as u32);
        }
        self.lemma_writes_own(requests[s], e, at.unit as u32);
        self.stores.lemma_numbers();
        reveal(holder_ids_distinct);
        reveal(RequestSlotPages::has_room);
        assert(self.stores.request_slot_holders()[requests[s].request_slot]->0.holder_id >= 0);
    }

    /// A page that batched request `r` lists is one of those that the record uses.
    proof fn lemma_listed_used(self, requests: Seq<RequestSlotSteps>, e: int, r: int, k: int)
        requires
            self.inv() && 0 <= e < self.stores.count() && 0 <= r < requests.len(),
            self.has_room(requests[r]) && requests[r].request_slot >= 0,
            page_listed(self.all_with_pages(requests), self.sizes@, e, r, k) >= 0,
        ensures
            self.used_by(requests, e).contains(
                page_listed(self.all_with_pages(requests), self.sizes@, e, r, k),
            ),
            page_listed(self.all_with_pages(requests), self.sizes@, e, r, k) < self.stores.store(
                e,
            ).pool().pages(),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::used_by);
        reveal(names);
        reveal(holds_pages);
        let (q, p) = (
            requests[r].request_slot,
            page_listed(self.all_with_pages(requests), self.sizes@, e, r, k),
        );
        let list = self.stores.store(e).list(q);
        self.stores.lemma_request_slot(e, q);
        assert(self.all_with_pages(requests)[r] == self.with_pages_of(requests[r]));
        let i = k - self.with_pages_of(requests[r]).stores[e].first;
        assert(0 <= i < list.len() && list[i] == p);
        assert(names(list, p));
    }

    /// **What the clause is for: no page that a record in flight took is free.** The record at
    /// place `n` of the log, whose number is `n + 1`, is not over. Its batched request `r` lists
    /// page `k` of store `e`.
    pub proof fn lemma_taken_kept(self, n: int, e: int, r: int, k: int)
        requires
            self.inv(),
            self.stores().last_invocations().1 <= n < self.log().taken.len(),
            0 <= e < self.stores().count() && 0 <= r < self.log().taken[n].requests.len() && (
            self.log().taken[n].unit)(e, r, k) >= 0,
        ensures
            (self.log().taken[n].unit)(e, r, k) < self.stores().store(e).pool().pages(),
            !(self.stores().store(e).pool().owner((self.log().taken[n].unit)(e, r, k)) is Free),
    {
        reveal(stamped);
        self.stores.lemma_records();
        self.lemma_units_ready();
        let p = (self.log@.taken[n].unit)(e, r, k);
        self.stores.store(e).pool().lemma_not_free(p);
    }

    /// **No record ever listed a reserved page**: a page that was listed has the number of a
    /// record, and a reserved page has none.
    pub proof fn lemma_reserved_pages_unlisted(self, n: int, e: int, r: int, k: int)
        requires
            self.inv(),
            0 <= n < self.log().taken.len(),
            0 <= e < self.stores().count() && 0 <= r < self.log().taken[n].requests.len() && (
            self.log().taken[n].unit)(e, r, k) >= 0,
        ensures
            self.stores().store(e).pool().reserved_pages() <= (self.log().taken[n].unit)(e, r, k),
    {
        reveal(stamped);
        self.stores.lemma_records();
        self.lemma_units_ready();
        self.stores.store(e).pool().lemma_reserved_pages((self.log@.taken[n].unit)(e, r, k));
    }

    /// **If the last writer of a page is over, so is every record that wrote it.** So after that
    /// nobody writes a page that a copy takes out (`PagePool::is_settled`), however many records
    /// are in flight.
    pub proof fn lemma_writer_over(self, n: int, at: StoreCell)
        requires
            self.inv(),
            0 <= n < self.log().taken.len() && 0 <= at.store < self.stores().count()
                && self.log().taken[n].writes(at),
            self.stores().store(at.store).pool().last_write_of(at.unit)
                <= self.stores().last_invocations().1,
        ensures
            n < self.stores().last_invocations().1,
    {
        reveal(stamped);
        reveal(wrote_last);
    }

    /// Control: request slots that call a page settled while a record that writes it runs are not
    /// right.
    proof fn control_still_written(self, n: int, at: StoreCell)
        requires
            self.stores().last_invocations().1 <= n < self.log().taken.len() && 0 <= at.store
                < self.stores().count() && self.log().taken[n].writes(at),
            self.stores().store(at.store).pool().last_write_of(at.unit)
                <= self.stores().last_invocations().1,
        ensures
            !self.inv(),
    {
        if self.inv() {
            self.lemma_writer_over(n, at);
        }
    }

    /// **No unit of a state is free that a record in flight reads or writes.**
    pub proof fn lemma_noted_kept(self, n: int, x: int)
        requires
            self.inv(),
            self.units() matches Some(u) && 0 <= x < u.units(),
            self.stores().last_invocations().1 <= n < self.log().units.len()
                && self.log().units[n].contains(x),
        ensures
            !(self.units()->0.at(x).owner is Free),
    {
        reveal(noted);
        self.stores.lemma_records();
        self.lemma_units_ready();
        self.units()->0.lemma_not_free(x);
    }

    /// Control: request slots whose pool gave a page away while a record that lists it runs are not
    /// right.
    proof fn control_given_on(self, n: int, e: int, r: int, k: int)
        requires
            self.stores().inv() && self.stores().last_invocations().1 <= n < self.log().taken.len(),
            0 <= e < self.stores().count() && 0 <= r < self.log().taken[n].requests.len() && 0 <= (
            self.log().taken[n].unit)(e, r, k) < self.stores().store(e).pool().pages(),
            self.stores().store(e).pool().owner((self.log().taken[n].unit)(e, r, k)) is Free,
        ensures
            !self.inv(),
    {
        if self.inv() {
            self.lemma_taken_kept(n, e, r, k);
        }
    }
}

} // verus!
