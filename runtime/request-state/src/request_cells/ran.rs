//! **No step in flight lists a page that a copy fills**
//! (`only_copies_list_pages_before_first_step`). A page that a request slot has for itself alone
//! was free when the request slot got it, so every record that had listed it was over by then
//! (`PagePool::take`). From then on only the request slot's own records list it. So as long as no
//! step went out from the request slot, the records in flight that list the page are all copies:
//! earlier pieces for the same chat also list the pages of the next one.
//!
//! The request slot says whether a step went out (`RequestProgress::stepped`), and a copy back asks
//! it once (`RequestSlotPages::RUNS`). The log says of each record whether it copies
//! (`InvocationCellUse::is_copy`), in the proof alone.
//!
//! This refuses a step that goes out between the moment the request slot is given out and the copy
//! (`control_step_in_between`), even if that step was taken back since.
use super::*;
#[cfg(verus_keep_ghost)]
use super::moved::CopiedPages;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{held::holds_no_pages, request_slots::holder_id_unused};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cell_log::page_listed,
    origins::{with_last_marked_copy, lemma_copied_writes, StoreCell, InvocationCellUse},
};
#[cfg(verus_keep_ghost)]
use stamps::wrote_last;

verus! {

/// A batched request of record `t` lists a page that holder `who` has for itself alone.
#[verifier::opaque]
pub(super) open spec fn lists_private_page(t: InvocationCellUse, s: Stores, who: int) -> bool {
    exists|e: int, r: int, k: int|
        0 <= e < s.count() && 0 <= r < t.requests.len() && #[trigger] (t.unit)(e, r, k) >= 0
            && s.store(e).pool().owner((t.unit)(e, r, k)) == (PageOwner::SoleWriter { holder: who })
}

/// Each record that is not over and lists such a page copies. `taken`: by place, what each record
/// took; record `n + 1` of the pages is at place `n`.
#[verifier::opaque]
pub(super) open spec fn only_copies_list_private_pages(
    taken: Seq<InvocationCellUse>,
    s: Stores,
    who: int,
) -> bool {
    forall|n: int|
        s.last_invocations().1 <= n < taken.len() && #[trigger] lists_private_page(taken[n], s, who)
            ==> taken[n].is_copy
}

/// **This is true of every request slot from which no step went out.**
#[verifier::opaque]
pub(super) open spec fn only_copies_list_pages_before_first_step(
    taken: Seq<InvocationCellUse>,
    s: Stores,
    ran: Seq<RequestProgress>,
) -> bool {
    forall|q: int|
        0 <= q < ran.len() && s.request_slot_holders()[q] is Some && !(#[trigger] ran[q]).stepped
            ==> only_copies_list_private_pages(taken, s, s.request_slot_holders()[q]->0.holder_id)
}

/// Before the first record nothing is taken.
pub(super) proof fn lemma_only_copies_new(s: Stores, ran: Seq<RequestProgress>)
    ensures
        only_copies_list_pages_before_first_step(CellLog::new().taken, s, ran),
{
    reveal(only_copies_list_pages_before_first_step);
    reveal(only_copies_list_private_pages);
}

impl RequestSlotPages {
    /// A step went out from request slot `q` since its holder got it.
    // verus-lint: allow(no-new-open-spec): one word of one request slot, open to the request slots' own files alone
    pub open(in crate::request_cells) spec fn stepped(self, q: int) -> bool {
        self.ran@[q].stepped
    }

    /// Request slot `q` has a holder and can take the pages that a copy brings: no step went out
    /// from there, and it is not held for a copy out.
    // verus-lint: allow(no-new-open-spec): three words of one request slot
    pub open spec fn may_fill(self, q: int) -> bool {
        0 <= q < self.stores().request_slot_holders().len()
            && self.stores().request_slot_holders()[q] is Some && !self.stepped(q) && !self.out(q)
    }

    /// If the holder of request slot `x` after the move has a page for itself alone that a record
    /// in flight lists, then it held the request slot before the move too, and had the page. `q`:
    /// the request slot that moved. `at`: the store, the batched request of the record, and the
    /// place in its list.
    proof fn lemma_was_own(self, now: RequestSlotPages, q: int, x: int, n: int, at: (int, int, int))
        requires
            self.stores.inv() && now.stores.inv() && stamped(self.log@.taken, self.stores),
            now.stores.count() == self.stores.count() && self.stores.last_invocations().1
                <= now.stores.last_invocations().1 && now.stores.request_slot_holders().len()
                == self.stores.request_slot_holders().len(),
            forall|e: int|
                0 <= e < self.stores.count() ==> moves_on(
                    self.stores.store(e).pool(),
                    (#[trigger] now.stores.store(e)).pool(),
                ),
            forall|y: int|
                0 <= y < self.stores.request_slot_holders().len() && y != q
                    ==> #[trigger] now.stores.request_slot_holders()[y]
                    == self.stores.request_slot_holders()[y],
            0 <= x < now.stores.request_slot_holders().len()
                && now.stores.request_slot_holders()[x] is Some,
            now.stores.last_invocations().1 <= n < self.log@.taken.len(),
            0 <= at.0 < now.stores.count() && 0 <= at.1 < self.log@.taken[n].requests.len() && (
            self.log@.taken[n].unit)(at.0, at.1, at.2) >= 0,
            now.stores.store(at.0).pool().owner((self.log@.taken[n].unit)(at.0, at.1, at.2)) == (
            PageOwner::SoleWriter { holder: now.stores.request_slot_holders()[x]->0.holder_id }),
        ensures
            self.stores.request_slot_holders()[x] is Some
                && self.stores.request_slot_holders()[x]->0.holder_id
                == now.stores.request_slot_holders()[x]->0.holder_id,
            self.stores.store(at.0).pool().owner((self.log@.taken[n].unit)(at.0, at.1, at.2)) == (
            PageOwner::SoleWriter { holder: now.stores.request_slot_holders()[x]->0.holder_id }),
    {
        let (e, p, who) = (
            at.0,
            (self.log@.taken[n].unit)(at.0, at.1, at.2),
            now.stores.request_slot_holders()[x]->0.holder_id,
        );
        let (a, b) = (self.stores.store(e).pool(), now.stores.store(e).pool());
        assert(p < a.pages() && a.used(p) >= n + 1) by {
            reveal(stamped);
        }
        now.stores.lemma_records();
        now.stores.lemma_request_slot(e, x);
        assert(moves_on(a, b));
        // The page was not free: the record that lists it is not over.
        assert(a.owner(p) == b.owner(p)) by {
            reveal(moves_on);
            assert(b.owner(p) is SoleWriter);
        }
        assert(a.owner(p).holders().contains(who));
        if holder_id_unused(self.stores.request_slot_holders(), who) {
            self.stores.lemma_nobody(e, who);
            reveal(holds_no_pages);
            assert(false);
        }
        reveal(holder_id_unused);
        let y = choose|y: int|
            0 <= y < self.stores.request_slot_holders().len() && (
            #[trigger] self.stores.request_slot_holders()[y]) is Some
                && self.stores.request_slot_holders()[y]->0.holder_id == who;
        self.stores.lemma_numbers();
        now.stores.lemma_numbers();
        reveal(holder_ids_distinct);
        if y != x {
            if y != q {
                assert(now.stores.request_slot_holders()[y]
                    == self.stores.request_slot_holders()[y]);
            } else {
                assert(now.stores.request_slot_holders()[x]
                    == self.stores.request_slot_holders()[x]);
            }
            assert(false);
        }
    }

    /// Which page it is.
    proof fn lemma_that_page(t: InvocationCellUse, s: Stores, who: int) -> (at: (int, int, int))
        requires
            lists_private_page(t, s, who),
        ensures
            0 <= at.0 < s.count() && 0 <= at.1 < t.requests.len() && (t.unit)(at.0, at.1, at.2) >= 0
                && s.store(at.0).pool().owner((t.unit)(at.0, at.1, at.2)) == (
            PageOwner::SoleWriter { holder: who }),
    {
        reveal(lists_private_page);
        choose|e: int, r: int, k: int|
            0 <= e < s.count() && 0 <= r < t.requests.len() && #[trigger] (t.unit)(e, r, k) >= 0
                && s.store(e).pool().owner((t.unit)(e, r, k)) == (PageOwner::SoleWriter {
                holder: who,
            })
    }

    /// **After a move of request slot `q`, or after a record goes out**: each new record in the
    /// list copies, or lists no page of a request slot that ran no step.
    proof fn lemma_only_copies_after_change(self, now: RequestSlotPages, q: int)
        requires
            self.stores.inv() && now.stores.inv() && stamped(self.log@.taken, self.stores)
                && only_copies_list_pages_before_first_step(
                self.log@.taken,
                self.stores,
                self.ran@,
            ),
            now.stores.count() == self.stores.count() && self.stores.last_invocations().1
                <= now.stores.last_invocations().1 && now.stores.request_slot_holders().len()
                == self.stores.request_slot_holders().len() == self.ran@.len() == now.ran@.len(),
            forall|e: int|
                0 <= e < self.stores.count() ==> moves_on(
                    self.stores.store(e).pool(),
                    (#[trigger] now.stores.store(e)).pool(),
                ),
            forall|y: int|
                0 <= y < self.stores.request_slot_holders().len() && y != q
                    ==> #[trigger] now.stores.request_slot_holders()[y]
                    == self.stores.request_slot_holders()[y],
            forall|y: int|
                0 <= y < self.ran@.len() && !(#[trigger] now.ran@[y]).stepped
                    && now.stores.request_slot_holders()[y] is Some
                    && self.stores.request_slot_holders()[y] is Some ==> !self.ran@[y].stepped,
            self.log@.taken.len() <= now.log@.taken.len() && forall|n: int|
                0 <= n < self.log@.taken.len() ==> #[trigger] now.log@.taken[n]
                    == self.log@.taken[n],
            forall|n: int, y: int|
                #![trigger now.log@.taken[n], now.ran@[y]]
                self.log@.taken.len() <= n < now.log@.taken.len() && 0 <= y < now.ran@.len()
                    && !now.ran@[y].stepped && now.stores.request_slot_holders()[y] is Some
                    && lists_private_page(
                    now.log@.taken[n],
                    now.stores,
                    now.stores.request_slot_holders()[y]->0.holder_id,
                ) ==> now.log@.taken[n].is_copy,
        ensures
            only_copies_list_pages_before_first_step(now.log@.taken, now.stores, now.ran@),
    {
        let (l, m) = (self.log@.taken, now.log@.taken);
        reveal(only_copies_list_pages_before_first_step);
        assert forall|x: int|
            0 <= x < now.ran@.len() && now.stores.request_slot_holders()[x] is Some && !(
            #[trigger] now.ran@[x]).stepped implies only_copies_list_private_pages(
            m,
            now.stores,
            now.stores.request_slot_holders()[x]->0.holder_id,
        ) by {
            let who = now.stores.request_slot_holders()[x]->0.holder_id;
            assert forall|n: int|
                now.stores.last_invocations().1 <= n < m.len() && #[trigger] lists_private_page(
                    m[n],
                    now.stores,
                    who,
                ) implies m[n].is_copy by {
                if n < l.len() {
                    assert(m[n] == l[n]);
                    let at = Self::lemma_that_page(m[n], now.stores, who);
                    self.lemma_was_own(now, q, x, n, at);
                    assert(!self.ran@[x].stepped);
                    assert(lists_private_page(l[n], self.stores, who)) by {
                        reveal(lists_private_page);
                        assert((l[n].unit)(at.0, at.1, at.2) >= 0);
                    }
                    reveal(only_copies_list_private_pages);
                    assert(only_copies_list_private_pages(
                        l,
                        self.stores,
                        self.stores.request_slot_holders()[x]->0.holder_id,
                    ));
                }
            }
            reveal(only_copies_list_private_pages);
        }
    }

    /// **After a move**: at most request slot `q` has another holder, and none that ran a step says
    /// that it did not.
    pub(super) proof fn lemma_only_copies_after_move(self, was: RequestSlotPages, q: int)
        requires
            was.stores.inv() && self.stores.inv() && stamped(was.log@.taken, was.stores)
                && only_copies_list_pages_before_first_step(was.log@.taken, was.stores, was.ran@),
            self.log@.taken == was.log@.taken && self.stores.count() == was.stores.count()
                && was.stores.last_invocations().1 <= self.stores.last_invocations().1,
            self.stores.request_slot_holders().len() == was.stores.request_slot_holders().len()
                == was.ran@.len() == self.ran@.len(),
            forall|e: int|
                0 <= e < was.stores.count() ==> moves_on(
                    was.stores.store(e).pool(),
                    (#[trigger] self.stores.store(e)).pool(),
                ),
            forall|y: int|
                0 <= y < was.stores.request_slot_holders().len() && y != q
                    ==> #[trigger] self.stores.request_slot_holders()[y]
                    == was.stores.request_slot_holders()[y],
            forall|y: int|
                0 <= y < was.ran@.len() && !(#[trigger] self.ran@[y]).stepped
                    && self.stores.request_slot_holders()[y] is Some
                    && was.stores.request_slot_holders()[y] is Some ==> !was.ran@[y].stepped,
        ensures
            only_copies_list_pages_before_first_step(self.log@.taken, self.stores, self.ran@),
    {
        was.lemma_only_copies_after_change(self, q);
    }

    /// After a move that does not change the stores.
    pub(super) proof fn lemma_only_copies_same_stores(self, was: RequestSlotPages)
        requires
            was.right() && self.stores == was.stores && self.log@.taken == was.log@.taken
                && self.ran@.len() == was.ran@.len(),
            forall|y: int|
                0 <= y < was.ran@.len() ==> (#[trigger] self.ran@[y]).stepped
                    == was.ran@[y].stepped,
        ensures
            only_copies_list_pages_before_first_step(self.log@.taken, self.stores, self.ran@),
    {
        reveal(only_copies_list_pages_before_first_step);
        assert forall|q: int|
            0 <= q < self.ran@.len() && self.stores.request_slot_holders()[q] is Some && !(
            #[trigger] self.ran@[q]).stepped implies only_copies_list_private_pages(
            self.log@.taken,
            self.stores,
            self.stores.request_slot_holders()[q]->0.holder_id,
        ) by {
            assert(!was.ran@[q].stepped);
        }
    }

    /// **After a launch**: each batched request is of a request slot that has run a step, and none
    /// lists a page that another request slot has for itself alone.
    pub(super) proof fn lemma_only_copies_after_launch(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        record: u64,
    )
        requires
            self.inv() && now.stores.inv() && record > self.stores.last_invocations().0,
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot >= 0,
            self.log_after_launch(now.log@, requests, record),
            now.stores.count() == self.stores.count() && now.stores.last_invocations().1
                == self.stores.last_invocations().1 && now.stores.request_slot_holders()
                == self.stores.request_slot_holders() && now.ran@.len() == self.ran@.len(),
            forall|e: int|
                0 <= e < self.stores.count() ==> moves_on(
                    self.stores.store(e).pool(),
                    (#[trigger] now.stores.store(e)).pool(),
                ),
            forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x < self.stores.request_slot_holders().len()
                    ==> #[trigger] now.stores.store(e).list(x) == self.stores.store(e).list(x),
            forall|k: int|
                0 <= k < requests.len() ==> now.ran@[(#[trigger] requests[k]).request_slot].stepped,
            forall|q: int|
                0 <= q < self.ran@.len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] now.ran@[q] == self.ran@[q],
        ensures
            only_copies_list_pages_before_first_step(now.log@.taken, now.stores, now.ran@),
    {
        let (l, m, xs, sizes) = (
            self.log@.taken,
            now.log@.taken,
            self.all_with_pages(requests),
            self.sizes@,
        );
        assert forall|y: int|
            0 <= y < self.ran@.len() && !(#[trigger] now.ran@[y]).stepped implies now.ran@[y]
            == self.ran@[y] by {
            assert forall|k: int| 0 <= k < requests.len() implies (
            #[trigger] requests[k]).request_slot != y by {}
        }
        assert forall|n: int, y: int|
            #![trigger m[n], now.ran@[y]]
            l.len() <= n < m.len() && 0 <= y < now.ran@.len() && !now.ran@[y].stepped
                && now.stores.request_slot_holders()[y] is Some && lists_private_page(
                m[n],
                now.stores,
                now.stores.request_slot_holders()[y]->0.holder_id,
            ) implies m[n].is_copy by {
            let who = now.stores.request_slot_holders()[y]->0.holder_id;
            let (e, r, k) = Self::lemma_that_page(m[n], now.stores, who);
            if n == record - 1 {
                assert(m[n] == takes(xs, sizes));
                let (q, p) = (requests[r].request_slot, page_listed(xs, sizes, e, r, k));
                assert(self.has_room(requests[r]));
                reveal(RequestSlotPages::has_room);
                assert(xs[r] == self.with_pages_of(requests[r]));
                let (list, i) = (self.stores.store(e).list(q), k - xs[r].stores[e].first);
                assert(0 <= i < list.len() && list[i] == p);
                now.stores.lemma_request_slot(e, q);
                now.stores.lemma_numbers();
                reveal(holds_pages);
                reveal(holder_ids_distinct);
                assert(now.stores.store(e).list(q) == list);
                assert(now.stores.store(e).pool().owner(list[i] as int).holders().contains(
                    now.stores.request_slot_holders()[q]->0.holder_id,
                ));
                assert(q == y);
                assert(now.ran@[requests[r].request_slot].stepped);
                assert(false);
            } else {
                // A number that no record of the request slots has: it took nothing.
                assert(m[n].requests.len() == 0);
            }
        }
        self.lemma_only_copies_after_change(now, -1);
    }

    /// **The record that went out last copies**, and the log says so in `now`. `self`: the log has
    /// the record's batched requests but does not say that it copies. `was`: before the record.
    pub(super) proof fn lemma_says_copied(
        self,
        now: RequestSlotPages,
        was: RequestSlotPages,
        record: u64,
    )
        requires
            was.inv() && record > was.stores.last_invocations().0 && self.placed() && self.tied_but(
                -1,
            ),
            now == (RequestSlotPages { log: now.log, ..self }) && now.log@
                == self.log@.last_copies() && self.last_steps == was.last_steps,
            was.log@.taken.len() < record == self.log@.taken.len() && was.log@.taken.is_prefix_of(
                self.log@.taken,
            ) && forall|n: int|
                was.log@.taken.len() <= n < record - 1 ==> (
                #[trigger] self.log@.taken[n]).requests.len() == 0,
            self.stores.count() == was.stores.count() && self.stores.last_invocations().1
                == was.stores.last_invocations().1 && self.stores.request_slot_holders()
                == was.stores.request_slot_holders() && self.ran@.len() == was.ran@.len(),
            forall|e: int|
                0 <= e < was.stores.count() ==> moves_on(
                    was.stores.store(e).pool(),
                    (#[trigger] self.stores.store(e)).pool(),
                ),
            forall|y: int|
                0 <= y < was.ran@.len() ==> (#[trigger] self.ran@[y]).stepped
                    == was.ran@[y].stepped,
        ensures
            now.inv() && now.keeps_cache(self) && now.same_sizes(self) && now.adds_no_state(self),
    {
        let (l, m) = (self.log@.taken, now.log@.taken);
        self.log@.lemma_last_copies();
        self.lemma_stamps_copied(now);
        assert forall|n: int, y: int|
            #![trigger m[n], now.ran@[y]]
            was.log@.taken.len() <= n < m.len() && 0 <= y < now.ran@.len() && !now.ran@[y].stepped
                && now.stores.request_slot_holders()[y] is Some && lists_private_page(
                m[n],
                now.stores,
                now.stores.request_slot_holders()[y]->0.holder_id,
            ) implies m[n].is_copy by {
            if n < record - 1 {
                assert(m[n] == l[n]);
                let _at = Self::lemma_that_page(
                    m[n],
                    now.stores,
                    now.stores.request_slot_holders()[y]->0.holder_id,
                );
            }
        }
        assert forall|n: int| 0 <= n < was.log@.taken.len() implies #[trigger] m[n]
            == was.log@.taken[n] by {
            assert(m[n] == l[n]);
        }
        was.lemma_only_copies_after_change(now, -1);
        was.last_steps.lemma_stays(was.log@.taken, m);
        now.lemma_rounds_stay(self, -1);
        assert(now.tied_but(-1)) by {
            reveal(RequestSlotPages::tied_but);
            assert forall|x: int|
                0 <= x < now.stores.request_slot_holders().len() && x
                    != -1 implies #[trigger] now.tied(x) by {
                assert(self.tied(x));
            }
        }
        assert forall|x: int| 0 <= x < now.ran@.len() implies now.ran_right(
            #[trigger] now.ran@[x],
            x,
        ) by {
            assert(self.ran_right(self.ran@[x], x));
        }
        assert forall|x: int| 0 <= x < now.transfers@.len() implies now.transfers_right(
            #[trigger] now.transfers@[x],
            x,
        ) by {
            assert(self.transfers_right(self.transfers@[x], x));
        }
        assert forall|e: int, x: int|
            0 <= e < now.stores.count() && 0 <= x
                < now.stores.request_slot_holders().len() implies #[trigger] now.cells_right(
            e,
            x,
        ) by {
            assert(self.cells_right(e, x));
        }
        assert forall|x: int|
            0 <= x
                < self.stores().request_slot_holders().len() implies #[trigger] now.copy_holds_kept(
            self,
            x,
            None,
        ) by {
            assert(self.transfers_right(self.transfers@[x], x));
            now.lemma_copy_holds_itself(self, x);
        }
        now.lemma_copy_holds_kept(self, None);
        now.lemma_sizes_itself(self);
        lemma_same_cached(self.stores, now.stores);
        lemma_claims_stay(self.units(), now.units());
        now.lemma_keeps_beside_units(self);
        self.lemma_no_state_itself();
        assert forall|x: int| 0 <= x < now.stores.request_slot_holders().len() implies covers(
            #[trigger] now.state_units().unjudged(x) as int,
            now.chains@[x].len() - now.good@[x],
        ) by {
            assert(covers(
                self.state_units().unjudged(x) as int,
                self.chains@[x].len() - self.good@[x],
            ));
        }
    }

    /// The pages of a record carry its number, whether it copies or not.
    proof fn lemma_stamps_copied(self, now: RequestSlotPages)
        requires
            stamped(self.log@.taken, self.stores) && self.log@.taken.len() > 0 && now.stores
                == self.stores && now.log@.taken == with_last_marked_copy(self.log@.taken),
        ensures
            stamped(now.log@.taken, now.stores),
    {
        reveal(stamped);
        let (l, m, s) = (self.log@.taken, now.log@.taken, self.stores);
        assert forall|n: int| 0 <= n < l.len() implies (#[trigger] m[n]).requests == l[n].requests
            && m[n].unit == l[n].unit by {}
        lemma_copied_writes(l.last());
        assert(wrote_last(m, s)) by {
            reveal(wrote_last);
            assert forall|n: int, at: StoreCell|
                s.last_invocations().1 <= n < m.len() && 0 <= at.store < s.count()
                    && #[trigger] m[n].writes(at) implies at.unit < s.store(at.store).pool().pages()
                && s.store(at.store).pool().last_write_of(at.unit) >= n + 1 by {
                assert(l[n].writes(at));
            }
        }
        assert forall|n: int, e: int, r: int, k: int|
            0 <= n < m.len() && 0 <= e < s.count() && 0 <= r < m[n].requests.len() && #[trigger] (
            m[n].unit)(e, r, k) >= 0 implies ({
            let p = (m[n].unit)(e, r, k);
            p < s.store(e).pool().pages() && s.store(e).pool().used(p) >= n + 1
        }) by {
            assert((l[n].unit)(e, r, k) >= 0);
        }
    }

    /// **If a record that is not over lists a page into which a copy writes, it copies too**, in
    /// whichever store the page is. `self`: the request slots before the copy, which brings the
    /// piece `p`. Its new step `x` goes to cell `to`. `at`: the batched request of record `n` that
    /// lists the page of that cell, and which of its pages it is.
    pub proof fn lemma_fills_own(
        self,
        p: CopiedPages,
        x: int,
        to: StoreCell,
        n: int,
        at: (int, int),
    )
        requires
            self.inv() && self.may_fill(p.q) && self.places_for(p.q, p.pages, p.steps),
            self.takes_piece(p).is_new_step(0, x) && self.takes_piece(p).lies(0, x, to),
            self.stores().last_invocations().1 <= n < self.log().taken.len() && 0 <= at.0
                < self.log().taken[n].requests.len(),
            (self.log().taken[n].unit)(to.store, at.0, at.1) == to.unit,
        ensures
            self.log().taken[n].is_copy,
    {
        let (q, who) = (p.q, self.stores.request_slot_holders()[p.q]->0.holder_id);
        self.lemma_had(q, p.pages);
        assert(self.takes_piece(p).requests[0].old == self.filled_before_copy(q, p.pages));
        let _i = self.lemma_copy_lies(p, x, to);
        let t = self.log@.taken[n];
        assert(lists_private_page(t, self.stores, who)) by {
            reveal(lists_private_page);
            assert((t.unit)(to.store, at.0, at.1) >= 0);
        }
        assert(only_copies_list_private_pages(self.log@.taken, self.stores, who)) by {
            reveal(only_copies_list_pages_before_first_step);
            assert(!self.ran@[q].stepped);
        }
        reveal(only_copies_list_private_pages);
    }

    /// What the record of the piece `p` takes: its one batched request.
    // verus-lint: allow(no-new-open-spec): one word for the row of a copy
    pub open spec fn takes_piece(self, p: CopiedPages) -> InvocationCellUse {
        takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes())
    }

    /// **Control: a step that went out between the moment the request slot is given out and the
    /// copy.** Request slots that say of such a request slot that no step went out are not right.
    proof fn control_step_in_between(
        self,
        p: CopiedPages,
        x: int,
        to: StoreCell,
        n: int,
        at: (int, int),
    )
        requires
            self.may_fill(p.q) && self.places_for(p.q, p.pages, p.steps),
            self.takes_piece(p).is_new_step(0, x) && self.takes_piece(p).lies(0, x, to),
            self.stores().last_invocations().1 <= n < self.log().taken.len() && 0 <= at.0
                < self.log().taken[n].requests.len(),
            (self.log().taken[n].unit)(to.store, at.0, at.1) == to.unit
                && !self.log().taken[n].is_copy,
        ensures
            !self.inv(),
    {
        if self.inv() {
            self.lemma_fills_own(p, x, to, n, at);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::host_transfers::{
        CopyNumbers, KeptMove, RestoreRefused, TransferProgress, RestoreRequest,
    };
    use super::super::RequestSlotPages;
    use coral_collections::ragged::Ragged;
    use coral_memory_pools::{
        cached::EvictedPage, host_cache::HostCachePools, request_slots::PageToOffer,
    };
    use vstd::prelude::Ghost;

    /// The request slot that is held for a copy out. The next two are that of a chat that runs, and
    /// that of a chat that comes back.
    const MOVER: usize = 3;
    const RUNS: usize = 2;
    const COMES: usize = 1;

    /// Two steps to a page, and no states. The returned places in the host cache hold the two pages
    /// of a text of four steps.
    fn cached_host_text() -> (RequestSlotPages, HostCachePools, Vec<u32>) {
        let mut s = RequestSlotPages::new(&[8], 4, 4, None, vec![2], vec![None]);
        let mut host_pools = HostCachePools::new(&[4]);
        assert!(s.try_assign_request_slot(0) && s.grow(0, 0) && s.grow(0, 0));
        s.launch(1, &[(0, 4)], &[4], &mut vec![], Ghost::assume_new());
        s.complete_records_through(1);
        assert!(s.judge_to(0, 4));
        let list = s.pages_of(0, 0).to_vec();
        for page in 0..2 {
            s.lend().queue_page_for_cache(PageToOffer {
                request_slot: 0,
                page_index: page,
            });
            assert!(s.lend().offer(1));
        }
        assert!(s.leave(0) && s.try_assign_request_slot(MOVER));
        let mut moves: Vec<KeptMove> = vec![];
        assert_eq!(
            s.launch_offload(
                1,
                MOVER,
                &Ragged::from_rows(&[&list]),
                None,
                &mut host_pools,
                &mut moves
            ),
            Ok(())
        );
        assert_eq!(s.transfer_ended(1, MOVER, true), TransferProgress::Vacated);
        assert!(moves
            .iter()
            .all(|m| host_pools.keep_filled_place(m.kind, m.host_place)));
        host_pools.finish_copies(1);
        let gone: Vec<EvictedPage> = list
            .iter()
            .map(|p| EvictedPage {
                page: *p,
                state_step: None,
            })
            .collect();
        s.lend()
            .release_evicted_from_store(0, &gone, Ghost::assume_new(), Ghost::assume_new());
        (s, host_pools, moves.iter().map(|m| m.host_place).collect())
    }

    /// Asks for the pages `pages` of the host cache for request slot `q`, which then has `steps`
    /// steps.
    fn asks(
        (s, host_pools): (&mut RequestSlotPages, &mut HostCachePools),
        n: u64,
        q: usize,
        steps: usize,
        pages: &[u32],
        more: bool,
    ) -> Result<Vec<u32>, RestoreRefused> {
        let pages = Ragged::from_rows(&[pages]);
        let b = RestoreRequest {
            steps,
            last: steps as u64,
            pages: &pages,
            recurrent_state: None,
            more,
        };
        let mut moves = vec![];
        s.launch_restore(
            CopyNumbers { record: n, copy: n },
            q,
            &b,
            host_pools,
            &mut moves,
            Ghost::assume_new(),
        )?;
        Ok(moves.iter().map(|m| m.device_place).collect())
    }

    /// **A batched request whose steps were all taken back still ran.** It lists the request slot's
    /// second page, and its record is in flight: a copy into that page would write under a step
    /// that reads it. The request slot has none of those steps any more, so its number of steps
    /// does not show this.
    #[test]
    fn no_copy_follows_a_step_whose_tokens_were_taken_back() {
        let (mut s, mut host_pools, places) = cached_host_text();
        assert!(s.try_assign_request_slot(RUNS) && s.grow(0, RUNS) && s.grow(0, RUNS));
        s.launch(2, &[(RUNS, 2)], &[2], &mut vec![], Ghost::assume_new());
        s.complete_records_through(2);
        assert!(s.judge_to(RUNS, 2));
        s.launch_provisional_steps(
            3,
            &[RUNS],
            &[1],
            &Ragged::from_rows(&[&[3]]),
            &mut vec![],
            Ghost::assume_new(),
        );
        assert!(s.judge_step_prefix(RUNS, 0) && s.steps_of(RUNS) == 2);
        assert_eq!(
            asks((&mut s, &mut host_pools), 4, RUNS, 4, &places[1..], false),
            Err(RestoreRefused::NotHere)
        );
        // The next holder of the request slot has run nothing.
        s.complete_records_through(3);
        assert!(
            s.leave(RUNS) && s.try_assign_request_slot(RUNS) && s.grow(0, RUNS) && s.grow(0, RUNS)
        );
        assert!(asks((&mut s, &mut host_pools), 4, RUNS, 4, &places, false).is_ok());
    }

    /// **A transfer of two pieces, beside a step of another request.** The first copy already lists
    /// the page of the second one, and both are in flight.
    #[test]
    fn the_second_piece_comes_while_the_first_is_in_flight() {
        let (mut s, mut host_pools, places) = cached_host_text();
        assert!(s.try_assign_request_slot(RUNS) && s.grow(0, RUNS));
        s.launch(2, &[(RUNS, 2)], &[2], &mut vec![], Ghost::assume_new());
        assert!(s.try_assign_request_slot(COMES) && s.grow(0, COMES) && s.grow(0, COMES));
        let list = s.pages_of(0, COMES).to_vec();
        assert_eq!(
            asks((&mut s, &mut host_pools), 3, COMES, 2, &places[..1], true).as_deref(),
            Ok(&list[..1])
        );
        assert_eq!(
            asks((&mut s, &mut host_pools), 4, COMES, 4, &places[1..], false).as_deref(),
            Ok(&list[1..])
        );
        assert!(
            !list.contains(&s.pages_of(0, RUNS)[0]) && !s.check_can_launch(COMES, Some(4), None, 1)
        );
        assert_eq!(
            (
                s.transfer_ended(3, COMES, true),
                s.transfer_ended(4, COMES, true)
            ),
            (TransferProgress::InProgress, TransferProgress::Runnable)
        );
    }
}
