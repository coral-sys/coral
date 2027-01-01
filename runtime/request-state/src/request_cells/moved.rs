//! **A record that copies pages** touches two stores. In the store that it reads, no request slot
//! has the pages: they are the prefix cache's (`RequestSlotPages::launch_reads`). The log has the
//! record as a batched request without a new step, so it says which pages were read and whose steps
//! lay in them, as for any other record.
//!
//! In the other store a mover holds a request slot, as a request does, and has the pages that the
//! copies go to (`RequestSlotPages::launch_copy_in`). Its steps are those of the text that moves,
//! so they are old ones. The request slot says so (`RequestSlotPages::moved`), and no step ever
//! goes out from there. A copy brings pages of one store or of several, and each store counts for
//! itself how many of the text's steps lie there (`RequestSlotPages::filled`).
use super::*;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{held_page, units_stand, RequestSlotStore};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::{lemma_went_copied, page_listed};
use coral_runtime_session_tables::cell_log::BatchedRequestWithPages;
#[cfg(verus_keep_ghost)]
use super::stamps::wrote_last;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{
    cells_updated_by_record, new_empty, older_steps_held, StoreCell, CellContents,
    InvocationCellUse,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_is_ordered, lemma_div_multiples_vanish},
    mul::lemma_mul_nonnegative,
};

mod witness;

verus! {

/// Each page that batched request `r` lists is held by somebody: a request slot, or the prefix
/// cache.
#[verifier::opaque]
pub open spec fn listed_pages_held(s: Stores, r: BatchedRequestWithPages) -> bool {
    forall|e: int, i: int|
        0 <= e < s.count() && 0 <= i < r.stores[e].list.len() ==> held_page(
            s.store(e).pool(),
            #[trigger] r.stores[e].list[i] as int,
        )
}

/// Record `record` was the last to use each page that `r` lists.
#[verifier::opaque]
pub open spec fn request_pages_used(s: Stores, r: BatchedRequestWithPages, record: u64) -> bool {
    forall|e: int, i: int|
        0 <= e < s.count() && 0 <= i < r.stores[e].list.len() ==> s.store(e).pool().used(
            #[trigger] r.stores[e].list[i] as int,
        ) == record
}

/// Each page that the record writes was written by it last. `t`: what the record takes.
#[verifier::opaque]
pub(super) open spec fn request_pages_written(
    s: Stores,
    t: InvocationCellUse,
    record: u64,
) -> bool {
    forall|at: StoreCell|
        0 <= at.store < s.count() && #[trigger] t.writes(at) ==> at.unit < s.store(
            at.store,
        ).pool().pages() && s.store(at.store).pool().last_write_of(at.unit) >= record
}

/// A batched request without a new step writes no page.
proof fn lemma_wrote_none(s: Stores, r: BatchedRequestWithPages, sizes: Seq<nat>, record: u64)
    requires
        r.old == r.chain.len(),
    ensures
        request_pages_written(s, takes(seq![r], sizes), record),
{
    reveal(request_pages_written);
    reveal(InvocationCellUse::writes);
    let t = takes(seq![r], sizes);
    assert forall|at: StoreCell| !#[trigger] t.writes(at) by {
        assert(forall|s: int, x: int| !t.is_new_step(s, x));
    }
}

/// The pages of store `e` that batched request `r` lists.
spec fn listed_in(s: Stores, r: BatchedRequestWithPages, e: int) -> Set<int> {
    vstd::set_lib::set_int_range(0, s.store(e).pool().pages() as int).filter(
        |p: int| names(r.stores[e].list, p),
    )
}

/// After a record without a new step each cell holds what it held.
proof fn lemma_nothing_new(
    held: CellContents,
    after: CellContents,
    r: BatchedRequestWithPages,
    sizes: Seq<nat>,
)
    requires
        r.old == r.chain.len() && cells_filled_by_record(held, after, takes(seq![r], sizes)),
    ensures
        after == held,
{
    let t = takes(seq![r], sizes);
    reveal(cells_filled_by_record);
    reveal(cells_updated_by_record);
    assert forall|at: StoreCell| #[trigger] after(at) == held(at) by {
        assert(!t.writes(at)) by {
            reveal(InvocationCellUse::writes);
            assert(forall|s: int, x: int| !t.is_new_step(s, x));
        }
    }
    assert(after =~= held);
}

/// What a copy brings to a request slot: pages of one store or of several, which hold steps of a
/// text.
pub ghost struct CopiedPages {
    /// The request slot.
    pub q: int,
    /// The pages that it gets, a list for each store.
    pub pages: Ragged<u32>,
    /// The text.
    pub text: Seq<StepId>,
    /// How many steps of the text there are after the copy, in the stores that get a page.
    pub steps: int,
}

impl RequestSlotPages {
    /// The log after record `record`, which reads the pages of `r` and has no new step.
    proof fn lemma_log_read(self, r: BatchedRequestWithPages, record: u64) -> (l: CellLog)
        requires
            self.inv() && record > self.stores.last_invocations().0 && r.old == r.chain.len()
                && batched_request_ready(self.log@.held, r, self.sizes@),
        ensures
            l.inv() && l.held == self.log@.held && l.taken == padded(
                self.log@.taken,
                record - 1,
                takes(seq![r], self.sizes@).cells,
            ).push(takes(seq![r], self.sizes@)) && l.taken.len() == record,
    {
        let (requests, sizes) = (seq![r], self.sizes@);
        let t = takes(requests, sizes);
        assert(requests[0] == r);
        lemma_rows_go(self.log@.held, requests, sizes);
        assert(numbers_fit(t)) by {
            reveal(numbers_fit);
            assert(forall|s: int, x: int| !t.is_new_step(s, x));
        }
        let l = self.log@.goes(record - 1, t);
        lemma_nothing_new(self.log@.held, l.held, r, sizes);
        l
    }

    /// The pages that the record listed carry its number, and those of older records carry theirs
    /// or a later one.
    proof fn lemma_stamps_read(self, now: RequestSlotPages, r: BatchedRequestWithPages, record: u64)
        requires
            self.inv() && record > self.stores.last_invocations().0 && r.stores.len()
                == self.stores.count() && request_pages_written(
                now.stores,
                takes(seq![r], self.sizes@),
                record,
            ),
            now.log@.taken == padded(
                self.log@.taken,
                record - 1,
                takes(seq![r], self.sizes@).cells,
            ).push(takes(seq![r], self.sizes@)),
            now.stores.count() == self.stores.count() && now.stores.last_invocations().1
                == self.stores.last_invocations().1,
            forall|e: int|
                0 <= e < self.stores.count() ==> rises(
                    self.stores.store(e).pool(),
                    (#[trigger] now.stores.store(e)).pool(),
                ),
            listed_pages_held(self.stores, r) && request_pages_used(now.stores, r, record),
        ensures
            stamped(now.log@.taken, now.stores),
    {
        reveal(stamped);
        reveal(moves_on);
        reveal(listed_pages_held);
        reveal(request_pages_used);
        let (l, taken, requests, sizes) = (self.log@.taken, now.log@.taken, seq![r], self.sizes@);
        assert(requests[0] == r);
        assert(wrote_last(taken, now.stores)) by {
            reveal(wrote_last);
            reveal(InvocationCellUse::writes);
            assert forall|n: int, at: StoreCell|
                now.stores.last_invocations().1 <= n < taken.len() && 0 <= at.store
                    < now.stores.count() && #[trigger] taken[n].writes(at) implies at.unit
                < now.stores.store(at.store).pool().pages() && now.stores.store(
                at.store,
            ).pool().last_write_of(at.unit) >= n + 1 by {
                assert(moves_on(
                    self.stores.store(at.store).pool(),
                    now.stores.store(at.store).pool(),
                ));
                if n == record - 1 {
                    reveal(request_pages_written);
                    assert(taken[n] == takes(requests, sizes));
                } else if n >= l.len() {
                    // A number that no record of the request slots has: it wrote nothing.
                    assert(taken[n].requests.len() == 0);
                    assert(false);
                } else {
                    assert(taken[n] == l[n]);
                    assert(self.stores.store(at.store).pool().last_write_of(at.unit)
                        <= now.stores.store(at.store).pool().last_write_of(at.unit));
                }
            }
        }
        assert forall|n: int, e: int, s: int, k: int|
            0 <= n < taken.len() && 0 <= e < now.stores.count() && 0 <= s < taken[n].requests.len()
                && #[trigger] (taken[n].unit)(e, s, k) >= 0 implies ({
            let p = (taken[n].unit)(e, s, k);
            p < now.stores.store(e).pool().pages() && now.stores.store(e).pool().used(p) >= n + 1
        }) by {
            let p = (taken[n].unit)(e, s, k);
            assert(moves_on(self.stores.store(e).pool(), now.stores.store(e).pool()));
            if n < l.len() {
                assert(taken[n] == l[n]);
                assert(self.stores.store(e).pool().used(p) <= now.stores.store(e).pool().used(p));
            } else if n == record - 1 {
                assert(taken[n] == takes(requests, sizes) && p == page_listed(
                    requests,
                    sizes,
                    e,
                    s,
                    k,
                ));
                let i = k - r.stores[e].first;
                assert(s == 0 && 0 <= i < r.stores[e].list.len() && r.stores[e].list[i] == p);
                assert(held_page(self.stores.store(e).pool(), r.stores[e].list[i] as int));
            } else {
                assert(taken[n].requests.len() == 0);
            }
        }
    }

    /// **Record `record` goes out and reads the pages of `r`, which no request slot has**
    /// (`Stores::launch_reads`): the steps of a text and the pages that the prefix cache has of it.
    /// Nothing is written, so each cell and each request slot stays as it was, and the log says
    /// what was read. None of the pages is given to anybody before the record is over.
    pub fn launch_reads(&mut self, record: u64, Ghost(r): Ghost<BatchedRequestWithPages>)
        requires
            old(self).inv() && record > old(self).stores().last_invocations().0,
            r.old == r.chain.len() && batched_request_ready(
                old(self).log().held,
                r,
                old(self).sizes(),
            ) && listed_pages_held(old(self).stores(), r),
        ensures
            final(self).inv() && final(self).sizes() == old(self).sizes() && final(self).issuer()
                == old(self).issuer(),
            final(self).log().taken == padded(
                old(self).log().taken,
                record - 1,
                takes(seq![r], old(self).sizes()).cells,
            ).push(takes(seq![r], old(self).sizes()).copied()),
            final(self).log().held == old(self).log().held && final(self).log().taken.len()
                == record && final(self).log().units == noted_on(
                old(self).log().units,
                record,
                ISet::empty(),
            ),
            request_pages_used(final(self).stores(), r, record),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
            forall|x: int| #[trigger] final(self).bare(x) == old(self).bare(x),
            forall|x: int| #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int| #[trigger]
                final(self).failed_or_cancelled(x) == old(self).failed_or_cancelled(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            final(self).stores().last_invocations() == (
                record as nat,
                old(self).stores().last_invocations().1,
            ) && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders() && final(self).stores().marks() == old(
                self,
            ).stores().marks(),
            final(self).stores().count() == old(self).stores().count()
                && final(self).stores().next() == old(self).stores().next(),
            forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).list(x) == old(self).stores().store(e).list(x),
            forall|e: int, p: int|
                0 <= e < old(self).stores().count() && 0 <= p < old(self).stores().store(
                    e,
                ).pool().pages() ==> #[trigger] final(self).stores().store(e).pool().owner(p)
                    == old(self).stores().store(e).pool().owner(p),
            final(self).keeps_cache(*old(self)) && final(self).adds_no_state(*old(self))
                && final(self).same_sizes(*old(self)),
            // What the prefix cache's tree asks for: no unit moved, and no page left a list at its
            // front.
            units_stand(old(self).units(), final(self).units(), -1) && same_states(
                old(self).units(),
                final(self).units(),
            ),
            forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).first(x) == old(self).stores().store(e).first(x),
    {
        let ghost was = *self;
        proof {
            was.lemma_units_ready();
        }
        let ghost uses = Seq::new(was.stores.count(), |e: int| listed_in(was.stores, r, e));
        proof {
            assert(r.stores.len() == was.stores.count()) by {
                reveal(batched_request_ready);
            }
            was.lemma_reads_held(r, uses);
        }
        self.stores.launch_reads(record, Ghost(uses));
        self.units.launch_reads(record);
        self.last_launched = record;
        proof {
            self.log@ = CellLog {
                units: noted_on(was.log@.units, record, ISet::empty()),
                ..was.lemma_log_read(r, record)
            };
            crate::request_cells::state_units::lemma_records_counted(
                (was.stores, was.units()),
                (self.stores, self.units()),
            );
            was.lemma_read(*self, r, uses, record);
            let read = *self;
            self.log@ = read.log@.last_copies();
            was.lemma_list_grew(read, takes(seq![r], was.sizes@), record);
            read.lemma_says_copied(*self, was, record);
            Self::lemma_keeps_twice(was, read, *self);
            Self::lemma_sizes_twice(was, read, *self);
        }
    }

    /// Store `e` gets one of the pages that `pages` names, a list for each store.
    // verus-lint: allow(no-new-open-spec): one length
    pub open spec fn store_gets_page(pages: Ragged<u32>, e: int) -> bool {
        0 <= e < pages@.len() && pages@[e].len() > 0
    }

    /// The first store from `e` on that gets a page, or one past the last store if none does.
    spec fn first_in(pages: Ragged<u32>, e: int) -> int
        decreases pages@.len() - e,
    {
        if e < 0 || e >= pages@.len() || Self::store_gets_page(pages, e) {
            e
        } else {
            Self::first_in(pages, e + 1)
        }
    }

    /// How many steps of its text the request slot has where the pages `pages` come: the same
    /// number in each store that gets some (`lists_all`). If no page comes, it is all the steps
    /// that the request slot has (`lemma_had`).
    pub closed spec fn filled_before_copy(self, q: int, pages: Ragged<u32>) -> int {
        let e = Self::first_in(pages, 0);
        if Self::store_gets_page(pages, e) {
            self.filled(e, q)
        } else {
            self.chain(q).len() as int
        }
    }

    /// Says which number `filled_before_copy` is.
    pub proof fn lemma_had(self, q: int, pages: Ragged<u32>)
        ensures
            self.filled_before_copy(q, pages) >= 0,
            (forall|e: int| !#[trigger] Self::store_gets_page(pages, e))
                ==> self.filled_before_copy(q, pages) == self.chain(q).len(),
            (exists|e: int| #[trigger] Self::store_gets_page(pages, e)) ==> exists|e: int|
             #[trigger]
                Self::store_gets_page(pages, e) && self.filled_before_copy(q, pages) == self.filled(
                    e,
                    q,
                ),
    {
        Self::lemma_first_in(pages, 0);
    }

    /// `first_in` is a store that gets a page, if any from `e` on does.
    proof fn lemma_first_in(pages: Ragged<u32>, e: int)
        requires
            0 <= e,
        ensures
            Self::store_gets_page(pages, Self::first_in(pages, e)) || forall|x: int|
                e <= x ==> !#[trigger] Self::store_gets_page(pages, x),
        decreases pages@.len() - e,
    {
        if e < pages@.len() && !Self::store_gets_page(pages, e) {
            Self::lemma_first_in(pages, e + 1);
        }
    }

    /// **The batched request that stands for a copy of `pages` to request slot `q`**: the steps of
    /// the text up to `steps`, of which those after the ones that it had there are new. It lists
    /// the request slot's pages in the stores that get some, and none in any other store, where
    /// nothing is read or written.
    // verus-lint: allow(no-new-open-spec): one row, read by who says what a record took
    pub open spec fn request_of_copy(
        self,
        q: int,
        pages: Ragged<u32>,
        text: Seq<StepId>,
        steps: int,
    ) -> BatchedRequestWithPages {
        BatchedRequestWithPages {
            chain: text.take(steps),
            old: self.filled_before_copy(q, pages) as nat,
            stores: Seq::new(
                self.stores().count(),
                |e: int|
                    if Self::store_gets_page(pages, e) {
                        BatchedRequestPages {
                            list: self.stores().store(e).list(q),
                            first: self.first(e, q),
                            back: Some(0),
                        }
                    } else {
                        BatchedRequestPages { list: Seq::empty(), first: 0, back: Some(0) }
                    },
            ),
        }
    }

    /// **What the log has of a copy back**: record `record` took one batched request and no other,
    /// that of the request slot with the steps that came (`request_of_copy`), and the log says that
    /// it copies. Numbers that no record of the request slots has are entries without a batched
    /// request. No unit is noted here: the caller that keeps the states' history writes the state's
    /// own entry.
    #[verifier::opaque]
    pub open spec fn restore_logged(
        self,
        was: RequestSlotPages,
        q: int,
        pages: Ragged<u32>,
        text: Seq<StepId>,
        steps: int,
        record: u64,
    ) -> bool {
        let t = takes(seq![was.request_of_copy(q, pages, text, steps)], was.sizes()).copied();
        &&& self.log().taken == padded(was.log().taken, record - 1, t.cells).push(t)
            && self.log().taken.len() == record
        &&& self.log().units == noted_on(was.log().units, record, ISet::empty())
        &&& cells_filled_by_record(was.log().held, self.log().held, t)
    }

    /// **The pages that `pages` names for store `e` fit what is missing there**: they are just the
    /// ones after the steps that request slot `q` has there (`filled`), up to step `steps`. If one
    /// comes, the steps before it fill their pages, and every other store that gets a page has as
    /// many steps.
    #[verifier::opaque]
    pub open spec fn lists_all(self, q: int, pages: Ragged<u32>, steps: int, e: int) -> bool {
        let (had, size, first, n) = (
            self.filled(e, q),
            self.sizes()[e] as int,
            self.first(e, q) as int,
            pages@[e].len() as int,
        );
        let done = had / size;
        n > 0 ==> {
            &&& 0 < size && had == self.filled_before_copy(q, pages) && had % size == 0 && had
                < steps && steps <= (first + self.stores().store(e).list(q).len()) * size
            &&& first <= done && done + n <= first + self.stores().store(e).list(q).len() && (done
                + n - 1) * size < steps <= (done + n) * size
        }
    }

    /// **Request slot `q` has a place for each page that comes**, in every store that gets one, and
    /// what it had there are the first of the `steps` steps.
    #[verifier::opaque]
    pub open spec fn places_for(self, q: int, pages: Ragged<u32>, steps: int) -> bool {
        &&& pages@.len() == self.stores().count() && self.filled_before_copy(q, pages) <= steps
            && forall|e: int|
            0 <= e < pages@.len() ==> #[trigger] self.lists_all(
                q,
                pages,
                steps,
                e,
            )
        // If no page comes although there are new steps, no store has cells.
        &&& (forall|e: int| !Self::store_gets_page(pages, e)) && self.filled_before_copy(q, pages)
            < steps ==> forall|e: int| 0 <= e < pages@.len() ==> #[trigger] self.sizes()[e] == 0
    }

    /// What `places_for` says of a store `e` that gets a page.
    proof fn lemma_comes(self, q: int, pages: Ragged<u32>, steps: int, e: int)
        requires
            self.places_for(q, pages, steps) && Self::store_gets_page(pages, e),
        ensures
            0 < self.sizes()[e] && self.filled(e, q) == self.filled_before_copy(q, pages)
                && self.filled(e, q) < steps <= (self.first(e, q) + self.stores().store(e).list(
                q,
            ).len()) * self.sizes()[e],
    {
        reveal(RequestSlotPages::places_for);
        reveal(RequestSlotPages::lists_all);
        assert(self.lists_all(q, pages, steps, e));
    }

    /// How many steps of its text lie in the pages of request slot `q` in store `e`.
    pub fn filled_of(&self, e: usize, q: usize) -> (n: usize)
        requires
            self.inv() && e < self.stores().count() && q
                < self.stores().request_slot_holders().len(),
        ensures
            n == self.filled(e as int, q as int),
    {
        let r = self.ran[q];
        assert(self.ran_right(self.ran@[q as int], q as int));
        assert(self.ends@[q as int].by_store@.len() == self.stores.count());
        if r.bare && !r.out {
            self.ends[q].by_store[e]
        } else {
            r.steps
        }
    }

    /// **Record `record` goes out and copies steps of `text` into the pages of request slot `q`**
    /// (`Stores::launch_reads`, which only tells the pages). Each store for which `pages` names
    /// some gets the steps after those that the request slot has there, up to `steps`. Every other
    /// store stays as it was. `last`: the number of the last step that comes. The steps are old, so
    /// they need not be numbered one after another, and no unit gets the state after them: from
    /// here on the request slot is a mover's (`moved`), and lacks something until its caller says
    /// otherwise (`bare`).
    pub(super) fn launch_moved_anew(
        &mut self,
        record: u64,
        q: usize,
        pages: &Ragged<u32>,
        steps: usize,
        last: u64,
        Ghost(text): Ghost<Seq<StepId>>,
    )
        requires
            old(self).inv() && !old(self).follows_rounds() && record > old(
                self,
            ).stores().last_invocations().0 && 0 < steps <= text.len() && text[steps - 1].0 == last
                && forall|j: int| 0 <= j < steps ==> (#[trigger] text[j]).0 <= u64::MAX,
            q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && old(self).state_units().unjudged(
                q as int,
            ) == 0 && !old(self).out(q as int),
            old(self).chain(q as int).is_prefix_of(text) && old(self).places_for(
                q as int,
                *pages,
                steps as int,
            ),
        ensures
            final(self).inv() && final(self).restore_logged(
                *old(self),
                q as int,
                *pages,
                text,
                steps as int,
                record,
            ),
            final(self).chain(q as int) == text.take(
                if steps < old(self).chain(q as int).len() {
                    old(self).chain(q as int).len() as int
                } else {
                    steps as int
                },
            ),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> #[trigger] final(self).filled(e, q as int)
                    == if Self::store_gets_page(*pages, e) {
                    steps as int
                } else {
                    old(self).filled(e, q as int)
                },
            forall|x: int| #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int| #[trigger]
                final(self).failed_or_cancelled(x) == old(self).failed_or_cancelled(x),
            final(self).moved(q as int) && final(self).bare(q as int) && !final(self).out(q as int),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x) && final(self).moved(
                    x,
                ) == old(self).moved(x),
            final(self).stores().last_invocations() == (
                record as nat,
                old(self).stores().last_invocations().1,
            ) && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders() && final(self).stores().marks() == old(
                self,
            ).stores().marks(),
            final(self).stores().count() == old(self).stores().count()
                && final(self).stores().next() == old(self).stores().next(),
            forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).list(x) == old(self).stores().store(e).list(x),
            final(self).keeps_cache(*old(self)) && final(self).adds_no_state(*old(self))
                && final(self).same_sizes(*old(self)),
            // What the prefix cache's tree asks for: no unit moved, and no page left a list at its
            // front.
            units_stand(old(self).units(), final(self).units(), -1) && same_states(
                old(self).units(),
                final(self).units(),
            ),
            forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).first(x) == old(self).stores().store(e).first(x),
    {
        let ghost was = *self;
        proof {
            reveal(RequestSlotPages::places_for);
        }
        // Positions that a pass of a proposing network wrote do not count in a page that a copy
        // fills.
        self.pages_come_back(q, pages, steps);
        let ghost mid = *self;
        proof {
            self.lemma_pages_moved(was);
            self.lemma_places_on(was, q as int, *pages, steps as int);
        }
        self.launch_copy_in(record, q, pages, steps, last, Ghost(text));
        proof {
            reveal(Stores::same_but_pass_positions);
            reveal(RequestSlotStore::same_but_pass_positions);
            self.lemma_came_behind(
                was,
                mid,
                CopiedPages { q: q as int, pages: *pages, text, steps: steps as int },
                record,
            );
        }
    }

    /// The same, once no position of such a pass counts in the pages that come.
    pub(super) fn launch_copy_in(
        &mut self,
        record: u64,
        q: usize,
        pages: &Ragged<u32>,
        steps: usize,
        last: u64,
        Ghost(text): Ghost<Seq<StepId>>,
    )
        requires
            old(self).inv() && !old(self).follows_rounds() && record > old(
                self,
            ).stores().last_invocations().0 && 0 < steps <= text.len() && text[steps - 1].0 == last
                && forall|j: int| 0 <= j < steps ==> (#[trigger] text[j]).0 <= u64::MAX,
            q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && old(self).state_units().unjudged(
                q as int,
            ) == 0 && !old(self).out(q as int),
            old(self).chain(q as int).is_prefix_of(text) && old(self).places_for(
                q as int,
                *pages,
                steps as int,
            ),
        ensures
            final(self).inv() && final(self).restore_logged(
                *old(self),
                q as int,
                *pages,
                text,
                steps as int,
                record,
            ),
            final(self).chain(q as int) == text.take(
                if steps < old(self).chain(q as int).len() {
                    old(self).chain(q as int).len() as int
                } else {
                    steps as int
                },
            ),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> #[trigger] final(self).filled(e, q as int)
                    == if Self::store_gets_page(*pages, e) {
                    steps as int
                } else {
                    old(self).filled(e, q as int)
                },
            forall|x: int| #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int| #[trigger]
                final(self).failed_or_cancelled(x) == old(self).failed_or_cancelled(x),
            final(self).moved(q as int) && final(self).bare(q as int) && !final(self).out(q as int),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x) && final(self).moved(
                    x,
                ) == old(self).moved(x),
            final(self).stores().last_invocations() == (
                record as nat,
                old(self).stores().last_invocations().1,
            ) && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders() && final(self).stores().marks() == old(
                self,
            ).stores().marks(),
            final(self).stores().count() == old(self).stores().count()
                && final(self).stores().next() == old(self).stores().next(),
            forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).list(x) == old(self).stores().store(e).list(x),
            final(self).keeps_cache(*old(self)) && final(self).adds_no_state(*old(self))
                && final(self).same_sizes(*old(self)),
            // What the prefix cache's tree asks for: no unit moved, and no page left a list at its
            // front.
            units_stand(old(self).units(), final(self).units(), -1) && same_states(
                old(self).units(),
                final(self).units(),
            ),
            forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).first(x) == old(self).stores().store(e).first(x),
    {
        let ghost was = *self;
        proof {
            was.lemma_units_ready();
        }
        let ghost r = was.request_of_copy(q as int, *pages, text, steps as int);
        let ghost uses = Seq::new(was.stores.count(), |e: int| listed_in(was.stores, r, e));
        let had = self.ran[q];
        proof {
            assert(was.ran_right(was.ran@[q as int], q as int));
            assert(pages@.len() == was.stores.count()) by {
                reveal(RequestSlotPages::places_for);
            }
            was.lemma_request_of_copy_held(q as int, *pages, text, steps as int);
            was.lemma_reads_held(r, uses);
        }
        let ends = self.ends_then(q, pages, steps);
        self.stores.launch_reads(record, Ghost(uses));
        self.units.launch_reads(record);
        self.last_launched = record;
        self.ends.set(q, host_transfers::StepsThere { by_store: ends });
        let (all, end) = if steps > had.steps {
            (steps, last)
        } else {
            (had.steps, had.last)
        };
        self.ran.set(
            q,
            RequestProgress {
                here: true,
                steps: all,
                last: end,
                good: had.good,
                waits: 0,
                run: 0,
                before: 0,
                moved: true,
                bare: true,
                out: false,
                stepped: had.stepped,
            },
        );
        proof {
            self.log@ = CellLog {
                units: noted_on(was.log@.units, record, ISet::empty()),
                ..was.lemma_log_came(q as int, *pages, text, steps as int, record)
            };
            self.chains@ = was.chains@.insert(q as int, text.take(all as int));
            crate::request_cells::state_units::lemma_records_counted(
                (was.stores, was.units()),
                (self.stores, self.units()),
            );
            was.lemma_moved_in(
                *self,
                CopiedPages { q: q as int, pages: *pages, text, steps: steps as int },
                uses,
                record,
            );
            // The log also says that the record copies.
            let went = *self;
            self.log@ = went.log@.last_copies();
            was.lemma_moved_copies(
                went,
                *self,
                CopiedPages { q: q as int, pages: *pages, text, steps: steps as int },
                record,
            );
        }
    }

    /// If only the positions that a pass wrote in the pages changed, there is still a place for
    /// each page that comes.
    proof fn lemma_places_on(self, was: RequestSlotPages, q: int, pages: Ragged<u32>, steps: int)
        requires
            was.inv() && self.inv() && self.same_but_pass_positions(was) && 0 <= q
                < was.stores().request_slot_holders().len() && was.places_for(q, pages, steps),
        ensures
            self.places_for(q, pages, steps),
    {
        reveal(RequestSlotPages::places_for);
        reveal(RequestSlotPages::lists_all);
        reveal(Stores::slots_unchanged_except);
        self.stores.lemma_same_but_rows(was.stores);
        assert(self.filled_before_copy(q, pages) == was.filled_before_copy(q, pages) && self.sizes()
            == was.sizes());
        assert forall|e: int| 0 <= e < pages@.len() implies #[trigger] self.lists_all(
            q,
            pages,
            steps,
            e,
        ) by {
            assert(was.lists_all(q, pages, steps, e));
            assert(self.stores().store(e).list(q) == was.stores().store(e).list(q) && self.first(
                e,
                q,
            ) == was.first(e, q));
        }
    }

    /// What the copy did after that change (`mid`), it also did from the state before it (`was`).
    proof fn lemma_came_behind(
        self,
        was: RequestSlotPages,
        mid: RequestSlotPages,
        p: CopiedPages,
        record: u64,
    )
        requires
            was.inv() && mid.inv() && mid.same_but_pass_positions(was) && mid.stores().names_stay(
                was.stores(),
            ) && 0 <= p.q < was.stores().request_slot_holders().len(),
            self.restore_logged(mid, p.q, p.pages, p.text, p.steps, record) && self.keeps_cache(mid)
                && self.adds_no_state(mid) && self.same_sizes(mid),
        ensures
            self.restore_logged(was, p.q, p.pages, p.text, p.steps, record) && self.keeps_cache(was)
                && self.adds_no_state(was) && self.same_sizes(was),
            forall|e: int, x: int|
                0 <= e < was.stores().count() && 0 <= x < was.stores().request_slot_holders().len()
                    ==> #[trigger] mid.stores().store(e).list(x) == was.stores().store(e).list(x),
            forall|e: int, x: int|
                0 <= e < was.stores().count() && 0 <= x < was.stores().request_slot_holders().len()
                    ==> #[trigger] mid.stores().store(e).first(x) == was.stores().store(e).first(x),
    {
        reveal(Stores::slots_unchanged_except);
        mid.lemma_pages_moved(was);
        mid.stores.lemma_same_but_rows(was.stores);
        Self::lemma_keeps_twice(was, mid, self);
        assert(self.same_form(was)) by {
            reveal(RequestSlotPages::same_pages);
        }
        assert forall|e: int| 0 <= e < was.stores.count() implies (#[trigger] mid.stores.store(
            e,
        )).pool().pages() == was.stores.store(e).pool().pages() by {
            reveal(Stores::same_but_pass_positions);
            reveal(RequestSlotStore::same_but_pass_positions);
            assert(mid.stores.store(e).same_but_pass_positions(was.stores.store(e)));
        }
        Stores::lemma_names_twice(was.stores, mid.stores, self.stores);
        Self::lemma_no_state_twice(was, mid, self);
        assert(self.restore_logged(was, p.q, p.pages, p.text, p.steps, record)) by {
            reveal(RequestSlotPages::restore_logged);
            assert(mid.request_of_copy(p.q, p.pages, p.text, p.steps).stores
                =~= was.request_of_copy(p.q, p.pages, p.text, p.steps).stores);
        }
    }

    /// How many steps lie in each store of request slot `q` after such a copy.
    fn ends_then(&self, q: usize, pages: &Ragged<u32>, steps: usize) -> (ends: Vec<usize>)
        requires
            self.inv() && q < self.stores().request_slot_holders().len() && pages@.len()
                == self.stores().count(),
        ensures
            ends@.len() == self.stores().count() && forall|e: int|
                0 <= e < ends@.len() ==> #[trigger] ends@[e] == if Self::store_gets_page(
                    *pages,
                    e,
                ) {
                    steps as int
                } else {
                    self.filled(e, q as int)
                },
    {
        let n = self.cells.len();
        let mut ends: Vec<usize> = Vec::with_capacity(n);
        while ends.len() < n
            invariant
                self.inv() && n == self.stores().count() == pages@.len() && ends@.len() <= n && q
                    < self.stores().request_slot_holders().len(),
                forall|e: int|
                    0 <= e < ends@.len() ==> #[trigger] ends@[e] == if Self::store_gets_page(
                        *pages,
                        e,
                    ) {
                        steps as int
                    } else {
                        self.filled(e, q as int)
                    },
            decreases n - ends@.len(),
        {
            let e = ends.len();
            let to = if !pages.row(e).is_empty() {
                steps
            } else {
                self.filled_of(e, q)
            };
            ends.push(to);
        }
        ends
    }

    /// **Afterwards the log says that the record copies**, and all is right. `went`: before the log
    /// said so.
    proof fn lemma_moved_copies(
        self,
        went: RequestSlotPages,
        now: RequestSlotPages,
        p: CopiedPages,
        record: u64,
    )
        requires
            self.inv() && record > self.stores.last_invocations().0 && went.placed()
                && went.tied_but(-1) && went.keeps_cache(self) && went.adds_no_state(self)
                && went.same_sizes(self),
            ({
                let t = takes(
                    seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)],
                    self.sizes@,
                );
                went.log@.taken == padded(self.log@.taken, record - 1, t.cells).push(t)
                    && cells_filled_by_record(self.log@.held, went.log@.held, t)
            }),
            went.log@.units == noted_on(self.log@.units, record, ISet::empty()) && now == (
            RequestSlotPages { log: now.log, ..went }) && now.log@ == went.log@.last_copies()
                && went.last_steps == self.last_steps,
            went.stores.last_invocations().1 == self.stores.last_invocations().1
                && went.stores.request_slot_holders() == self.stores.request_slot_holders()
                && went.ran@.len() == self.ran@.len(),
            forall|e: int|
                0 <= e < self.stores.count() ==> rises(
                    self.stores.store(e).pool(),
                    (#[trigger] went.stores.store(e)).pool(),
                ),
            forall|y: int|
                0 <= y < self.ran@.len() ==> (#[trigger] went.ran@[y]).stepped
                    == self.ran@[y].stepped,
        ensures
            now.inv() && now.restore_logged(self, p.q, p.pages, p.text, p.steps, record)
                && now.keeps_cache(self) && now.adds_no_state(self) && now.same_sizes(self),
    {
        let t = takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes@);
        self.lemma_list_grew(went, t, record);
        went.lemma_says_copied(now, self, record);
        assert(now.restore_logged(self, p.q, p.pages, p.text, p.steps, record)) by {
            reveal(RequestSlotPages::restore_logged);
            lemma_went_copied(self.log@.held, went.log@.held, t);
        }
        Self::lemma_keeps_twice(self, went, now);
        Self::lemma_sizes_twice(self, went, now);
    }

    /// The old list is the beginning of the one after the record, and the numbers between them took
    /// nothing.
    proof fn lemma_list_grew(self, now: RequestSlotPages, t: InvocationCellUse, record: u64)
        requires
            self.inv() && record > self.stores.last_invocations().0 && now.log@.taken == padded(
                self.log@.taken,
                record - 1,
                t.cells,
            ).push(t),
        ensures
            self.log@.taken.len() < record == now.log@.taken.len() && self.log@.taken.is_prefix_of(
                now.log@.taken,
            ) && forall|n: int|
                self.log@.taken.len() <= n < record - 1 ==> (
                #[trigger] now.log@.taken[n]).requests.len() == 0,
            now.log@.last_copies().taken == padded(self.log@.taken, record - 1, t.cells).push(
                t.copied(),
            ),
    {
        let (a, b) = (self.log@.taken, now.log@.taken);
        assert(a =~= b.take(a.len() as int));
        assert(now.log@.last_copies().taken =~= padded(a, record - 1, t.cells).push(t.copied()));
    }

    /// The pages that the copy's batched request lists are held by the request slot's holder.
    proof fn lemma_request_of_copy_held(
        self,
        q: int,
        pages: Ragged<u32>,
        text: Seq<StepId>,
        steps: int,
    )
        requires
            self.inv() && 0 <= q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some,
        ensures
            listed_pages_held(self.stores(), self.request_of_copy(q, pages, text, steps)),
    {
        reveal(listed_pages_held);
        reveal(holds_pages);
        let r = self.request_of_copy(q, pages, text, steps);
        assert forall|e: int, i: int|
            0 <= e < self.stores().count() && 0 <= i < r.stores[e].list.len() implies held_page(
            self.stores().store(e).pool(),
            #[trigger] r.stores[e].list[i] as int,
        ) by {
            self.stores.lemma_request_slot(e, q);
            let list = self.stores().store(e).list(q);
            assert(r.stores[e].list == list);
            assert(self.stores().store(e).pool().owner(list[i] as int).holders().contains(
                self.stores().request_slot_holders()[q]->0.holder_id,
            ));
        }
    }

    /// The cells of a page in each store that gets one, and 0 for any other store.
    spec fn sizes_in(self, pages: Ragged<u32>) -> Seq<nat> {
        Seq::new(
            self.stores.count(),
            |e: int|
                if Self::store_gets_page(pages, e) {
                    self.sizes@[e]
                } else {
                    0
                },
        )
    }

    /// The batched request lists no page of the other stores, so it lies in the same cells with
    /// either list of sizes.
    proof fn lemma_lies_in(
        self,
        r: BatchedRequestWithPages,
        pages: Ragged<u32>,
        held: CellContents,
        after: CellContents,
    )
        requires
            self.sizes@.len() == self.stores.count() && r.stores.len() == self.stores.count()
                && forall|e: int|
                0 <= e < self.stores.count() && !Self::store_gets_page(pages, e) ==> (
                #[trigger] r.stores[e]).list.len() == 0,
        ensures
            ({
                let (t, less) = (takes(seq![r], self.sizes@), takes(seq![r], self.sizes_in(pages)));
                &&& forall|s: int, x: int, at: StoreCell| #[trigger]
                    t.lies(s, x, at) == less.lies(s, x, at)
                &&& forall|at: StoreCell| #[trigger] t.writes(at) == less.writes(at)
                &&& cells_filled_by_record(held, after, t) == cells_filled_by_record(
                    held,
                    after,
                    less,
                )
            }),
    {
        let (t, less) = (takes(seq![r], self.sizes@), takes(seq![r], self.sizes_in(pages)));
        assert forall|s: int, x: int, at: StoreCell| #[trigger]
            t.lies(s, x, at) == less.lies(s, x, at) by {
            if 0 <= at.store < self.stores.count() && !Self::store_gets_page(pages, at.store) {
                assert(r.stores[at.store].list.len() == 0);
                assert(seq![r][0] == r);
            }
        }
        assert forall|at: StoreCell| #[trigger] t.writes(at) == less.writes(at) by {
            reveal(InvocationCellUse::writes);
            if t.writes(at) {
                let (s, x) = choose|s: int, x: int|
                    t.is_new_step(s, x) && #[trigger] t.lies(s, x, at);
                assert(less.is_new_step(s, x) && less.lies(s, x, at));
            }
            if less.writes(at) {
                let (s, x) = choose|s: int, x: int|
                    less.is_new_step(s, x) && #[trigger] less.lies(s, x, at);
                assert(t.is_new_step(s, x) && t.lies(s, x, at));
            }
        }
        reveal(cells_filled_by_record);
        reveal(cells_updated_by_record);
        assert(t.requests == less.requests);
        assert forall|at: StoreCell|
            #![trigger after(at)]
            t.writes(at) && after(at) is Some implies ((exists|s: int, x: int|
            t.is_new_step(s, x) && #[trigger] t.lies(s, x, at) && t.requests[s].chain[x] == StepId(
                after(at)->0 as nat,
            )) == (exists|s: int, x: int|
            less.is_new_step(s, x) && #[trigger] less.lies(s, x, at) && less.requests[s].chain[x]
                == StepId(after(at)->0 as nat))) by {
            if exists|s: int, x: int|
                t.is_new_step(s, x) && #[trigger] t.lies(s, x, at) && t.requests[s].chain[x]
                    == StepId(after(at)->0 as nat) {
                let (s, x) = choose|s: int, x: int|
                    t.is_new_step(s, x) && #[trigger] t.lies(s, x, at) && t.requests[s].chain[x]
                        == StepId(after(at)->0 as nat);
                assert(less.is_new_step(s, x) && less.lies(s, x, at));
            }
            if exists|s: int, x: int|
                less.is_new_step(s, x) && #[trigger] less.lies(s, x, at)
                    && less.requests[s].chain[x] == StepId(after(at)->0 as nat) {
                let (s, x) = choose|s: int, x: int|
                    less.is_new_step(s, x) && #[trigger] less.lies(s, x, at)
                        && less.requests[s].chain[x] == StepId(after(at)->0 as nat);
                assert(t.is_new_step(s, x) && t.lies(s, x, at));
            }
        }
    }

    /// In the stores that get a page the batched request may go: its older steps lie there, and the
    /// cells after them are empty.
    proof fn lemma_copy_may_go(self, p: CopiedPages)
        requires
            self.copy_in_allowed(p),
        ensures
            batched_request_ready(
                self.log@.held,
                self.request_of_copy(p.q, p.pages, p.text, p.steps),
                self.sizes_in(p.pages),
            ) && written_pages_exclusive(
                seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)],
                self.sizes_in(p.pages),
            ),
    {
        let (r, sizes, held) = (
            self.request_of_copy(p.q, p.pages, p.text, p.steps),
            self.sizes_in(p.pages),
            self.log@.held,
        );
        assert(self.filled_before_copy(p.q, p.pages) >= 0 && r.old <= r.chain.len()) by {
            reveal(RequestSlotPages::places_for);
            self.lemma_had(p.q, p.pages);
        }
        assert(batched_request_ready(held, r, sizes)) by {
            reveal(batched_request_ready);
            assert forall|e: int|
                0 <= e < sizes.len() && 0 < sizes[e] implies #[trigger] store_may_go(
                held,
                r,
                e,
                sizes[e] as int,
            ) by {
                self.lemma_comes(p.q, p.pages, p.steps, e);
                assert(self.cells_right(e, p.q));
                let (size, first, old) = (
                    sizes[e] as int,
                    self.first(e, p.q) as int,
                    self.filled(e, p.q),
                );
                let (list, off) = (self.stores.store(e).list(p.q), first * size);
                assert forall|c: int| 0 <= c < old - off implies #[trigger] r.chain.skip(off)[c]
                    == self.chains@[p.q].skip(off)[c] by {
                    lemma_mul_nonnegative(first, size);
                }
                lemma_chain_goes_on(
                    held,
                    e,
                    size,
                    list,
                    self.chains@[p.q].skip(off),
                    r.chain.skip(off),
                    old - off,
                );
                lemma_mul_is_distributive_add_other_way(size, first, list.len() as int);
                if old > 0 {
                    lemma_div_is_ordered(off, old, size);
                    lemma_div_multiples_vanish(first, size);
                    lemma_mul_is_commutative(first, size);
                } else {
                    assert(first == 0) by {
                        if first >= 1 {
                            lemma_mul_inequality(1, first, size);
                        }
                    }
                }
            }
        }
        reveal(written_pages_exclusive);
        assert forall|s: int, e: int| 0 <= s < seq![r].len() && 0 <= e < sizes.len() implies (
        #[trigger] seq![r][s].stores[e].list).no_duplicates() by {
            self.stores.lemma_request_slot(e, p.q);
            reveal(holds_pages);
        }
    }

    /// The log after record `record`, which takes that batched request.
    proof fn lemma_log_came(
        self,
        q: int,
        pages: Ragged<u32>,
        text: Seq<StepId>,
        steps: int,
        record: u64,
    ) -> (l: CellLog)
        requires
            self.copy_in_allowed(CopiedPages { q, pages, text, steps }) && record
                > self.stores.last_invocations().0,
        ensures
            ({
                let t = takes(seq![self.request_of_copy(q, pages, text, steps)], self.sizes@);
                l.inv() && l.taken == padded(self.log@.taken, record - 1, t.cells).push(t)
                    && l.taken.len() == record && cells_filled_by_record(self.log@.held, l.held, t)
            }),
    {
        let r = self.request_of_copy(q, pages, text, steps);
        let (requests, held) = (seq![r], self.log@.held);
        let (t, less) = (takes(requests, self.sizes@), takes(requests, self.sizes_in(pages)));
        self.lemma_copy_may_go(CopiedPages { q, pages, text, steps });
        self.lemma_lies_in(r, pages, held, held);
        assert(requests[0] == r);
        lemma_rows_go(held, requests, self.sizes_in(pages));
        assert forall|g: int| #[trigger] older_steps_held(held, t, g) by {
            assert(older_steps_held(held, less, g));
            reveal(older_steps_held);
            assert forall|s: int, x: int, at: StoreCell|
                0 <= s < t.requests.len() && 0 <= x < t.requests[s].old && at.store == g
                    && #[trigger] t.lies(s, x, at) implies (held(at) matches Some(p)
                && t.requests[s].chain[x] == StepId(p as nat)) by {
                assert(less.lies(s, x, at));
            }
        }
        assert(new_empty(held, t)) by {
            reveal(new_empty);
            assert forall|at: StoreCell| #[trigger] t.writes(at) implies held(at) is None by {
                assert(less.writes(at));
            }
        }
        assert(numbers_fit(t)) by {
            reveal(numbers_fit);
            assert forall|s: int, x: int| #[trigger]
                t.is_new_step(s, x) implies t.requests[s].chain[x].0 <= u64::MAX by {
                assert(t.requests[s].chain[x] == text[x]);
            }
        }
        self.log@.goes(record - 1, t)
    }

    /// The piece `p` may come: what `launch_copy_in` requires.
    spec fn copy_in_allowed(self, p: CopiedPages) -> bool {
        &&& self.inv() && 0 < p.steps <= p.text.len() && forall|j: int|
            0 <= j < p.steps ==> (#[trigger] p.text[j]).0 <= u64::MAX
        &&& 0 <= p.q < self.stores.request_slot_holders().len()
            && self.stores.request_slot_holders()[p.q] is Some && !self.out(p.q)
        &&& self.chain(p.q).is_prefix_of(p.text) && self.places_for(p.q, p.pages, p.steps)
    }

    /// **A page that the copy writes is its request slot's alone**: it lies after the steps that
    /// the request slot has there, so from its open page on.
    proof fn lemma_copy_writes_own(self, p: CopiedPages, e: int, u: u32)
        requires
            self.copy_in_allowed(p) && Self::store_gets_page(p.pages, e) && writes_page(
                self.request_of_copy(p.q, p.pages, p.text, p.steps),
                e,
                self.sizes@[e] as int,
                u,
            ),
        ensures
            self.stores.store(e).pool().owner(u as int) == (PageOwner::SoleWriter {
                holder: self.stores.request_slot_holders()[p.q]->0.holder_id,
            }),
    {
        let (r, size, list) = (
            self.request_of_copy(p.q, p.pages, p.text, p.steps),
            self.sizes@[e] as int,
            self.stores.store(e).list(p.q),
        );
        assert(e < self.stores.count()) by {
            reveal(RequestSlotPages::places_for);
        }
        self.lemma_comes(p.q, p.pages, p.steps, e);
        reveal(writes_page);
        let at = choose|at: int|
            r.old <= at < r.chain.len() && #[trigger] r.stores[e].list[at / size
                - r.stores[e].first] == u;
        assert(self.cells_right(e, p.q));
        let (first, open) = (
            self.first(e, p.q) as int,
            self.stores.request_slot_holders()[p.q]->0.first_open_pages[e],
        );
        lemma_quotient_between(at, first + open, first + list.len(), size);
        self.stores.lemma_request_slot(e, p.q);
        reveal(holds_pages);
        assert(open <= at / size - first < list.len() && list[at / size - first] == u);
    }

    /// So the prefix cache holds none of these pages, and the copy was the last to write each.
    proof fn lemma_copy_wrote(
        self,
        now: RequestSlotPages,
        p: CopiedPages,
        uses: Seq<Set<int>>,
        record: u64,
    )
        requires
            self.copy_in_allowed(p) && now.stores.count() == self.stores.count() && forall|e: int|
                0 <= e < self.stores.count() ==> rises(
                    self.stores.store(e).pool(),
                    (#[trigger] now.stores.store(e)).pool(),
                ),
            uses == Seq::new(
                self.stores.count(),
                |e: int|
                    listed_in(self.stores, self.request_of_copy(p.q, p.pages, p.text, p.steps), e),
            ),
            forall|e: int, u: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(u) && !self.stores.store(
                    e,
                ).pool().owner(u).holders().contains(cache_holder()) ==> now.stores.store(
                    e,
                ).pool().last_write_of(u) == record,
        ensures
            request_pages_written(
                now.stores,
                takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes@),
                record,
            ),
    {
        let r = self.request_of_copy(p.q, p.pages, p.text, p.steps);
        let (requests, sizes) = (seq![r], self.sizes@);
        let t = takes(requests, sizes);
        assert(requests[0] == r);
        reveal(request_pages_written);
        assert forall|at: StoreCell|
            0 <= at.store < now.stores.count() && #[trigger] t.writes(at) implies at.unit
            < now.stores.store(at.store).pool().pages() && now.stores.store(
            at.store,
        ).pool().last_write_of(at.unit) >= record by {
            let (e, u) = (at.store, at.unit);
            let x = self.lemma_copy_writes_at(p, at);
            let list = self.stores.store(e).list(p.q);
            self.stores.lemma_list_there(e, p.q, x);
            assert(list[x] == u);
            assert(names(r.stores[e].list, u)) by {
                reveal(names);
            }
            assert(uses[e].contains(u));
            self.stores.lemma_numbers();
            reveal(holder_ids_distinct);
            assert(self.stores.request_slot_holders()[p.q]->0.holder_id >= 0);
            reveal(moves_on);
            assert(moves_on(self.stores.store(e).pool(), now.stores.store(e).pool()));
        }
    }

    /// The place in the request slot's list of the page that has a cell which the copy writes. It
    /// is at or after the open page, so the page is the request slot's alone.
    proof fn lemma_copy_writes_at(self, p: CopiedPages, at: StoreCell) -> (i: int)
        requires
            self.inv() && 0 <= p.q < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[p.q] is Some && !self.out(p.q)
                && self.places_for(p.q, p.pages, p.steps),
            takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes@).writes(
                at,
            ),
        ensures
            Self::store_gets_page(p.pages, at.store) && 0 <= at.store < self.stores.count()
                && self.open_from(at.store, p.q) <= i < self.stores.store(at.store).list(p.q).len()
                && 0 <= i && self.stores.store(at.store).list(p.q)[i] == at.unit,
            self.stores.store(at.store).pool().owner(at.unit) == (PageOwner::SoleWriter {
                holder: self.stores.request_slot_holders()[p.q]->0.holder_id,
            }),
    {
        let t = takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes@);
        reveal(InvocationCellUse::writes);
        let (s, x) = choose|s: int, x: int| t.is_new_step(s, x) && #[trigger] t.lies(s, x, at);
        self.lemma_copy_lies(p, x, at)
    }

    /// The same of position `x` of the copy's batched request, which lies in cell `at`. If the step
    /// is new, the page is one of the request slot's own.
    pub(super) proof fn lemma_copy_lies(self, p: CopiedPages, x: int, at: StoreCell) -> (i: int)
        requires
            self.inv() && 0 <= p.q < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[p.q] is Some && !self.out(p.q)
                && self.places_for(p.q, p.pages, p.steps) && 0 <= x,
            takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes@).lies(
                0,
                x,
                at,
            ),
        ensures
            Self::store_gets_page(p.pages, at.store) && 0 <= at.store < self.stores.count() && 0
                <= i < self.stores.store(at.store).list(p.q).len() && self.stores.store(
                at.store,
            ).list(p.q)[i] == at.unit,
            x >= self.filled_before_copy(p.q, p.pages) ==> self.open_from(at.store, p.q) <= i
                && self.stores.store(at.store).pool().owner(at.unit) == (PageOwner::SoleWriter {
                holder: self.stores.request_slot_holders()[p.q]->0.holder_id,
            }),
    {
        let r = self.request_of_copy(p.q, p.pages, p.text, p.steps);
        let (requests, e, q) = (seq![r], at.store, p.q);
        assert(requests[0] == r);
        let size = (takes(requests, self.sizes@).cells)(e);
        assert(page_listed(requests, self.sizes@, e, 0, x / size) == at.unit);
        let (first, list) = (self.first(e, q) as int, self.stores.store(e).list(q));
        // A store that gets no page lists none.
        assert(Self::store_gets_page(p.pages, e));
        self.lemma_comes(q, p.pages, p.steps, e);
        let i = x / size - first;
        assert(0 <= i < list.len() && list[i] == at.unit);
        if x >= self.filled_before_copy(q, p.pages) {
            assert(self.cells_right(e, q));
            let sit = self.stores.request_slot_holders()[q]->0;
            lemma_div_is_ordered((first + sit.first_open_pages[e]) * size, x, size);
            lemma_div_multiples_vanish(first + sit.first_open_pages[e], size);
            lemma_mul_is_commutative(first + sit.first_open_pages[e], size);
            self.stores.lemma_request_slot(e, q);
            lemma_own(self.stores.store(e).pool(), sit.holder_id, list, sit.first_open_pages[e], i);
        }
        i
    }

    /// Pages that are not that request slot's alone hold after the copy what they held before.
    proof fn lemma_copy_leaves(self, p: CopiedPages, after: CellContents, l: PagedChain)
        requires
            self.copy_in_allowed(p) && cells_filled_by_record(
                self.log@.held,
                after,
                takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes@),
            ),
            0 <= l.g < self.stores.count() && l.size == self.sizes@[l.g] && l.there(self.log@.held),
            Self::store_gets_page(p.pages, l.g) ==> forall|i: int|
                0 <= i < l.list.len() ==> self.stores.store(l.g).pool().owner(
                    #[trigger] l.list[i] as int,
                ) != (PageOwner::SoleWriter {
                    holder: self.stores.request_slot_holders()[p.q]->0.holder_id,
                }),
        ensures
            l.there(after),
    {
        let (r, held) = (self.request_of_copy(p.q, p.pages, p.text, p.steps), self.log@.held);
        let requests = seq![r];
        self.lemma_lies_in(r, p.pages, held, after);
        if Self::store_gets_page(p.pages, l.g) {
            assert forall|s: int, u: u32|
                0 <= s < requests.len() && #[trigger] writes_page(
                    requests[s],
                    l.g,
                    l.size,
                    u,
                ) implies !l.list.contains(u) by {
                assert(requests[s] == r);
                self.lemma_copy_writes_own(p, l.g, u);
            }
            lemma_others_stay(held, after, requests, self.sizes_in(p.pages), l);
        } else {
            let t = takes(requests, self.sizes@);
            assert forall|at: StoreCell| at.store == l.g implies #[trigger] after(at) == held(
                at,
            ) by {
                assert(!t.writes(at)) by {
                    reveal(InvocationCellUse::writes);
                    assert(requests[0] == r && r.stores[l.g].list.len() == 0);
                    assert(forall|s: int, x: int|
                        t.is_new_step(s, x) ==> !#[trigger] t.lies(s, x, at));
                }
                reveal(cells_filled_by_record);
                reveal(cells_updated_by_record);
            }
            reveal(has_cells);
        }
    }

    /// **After the copy all is right**: the request slot has the steps that came in the stores that
    /// got them, and is a mover's.
    proof fn lemma_moved_in(
        self,
        now: RequestSlotPages,
        p: CopiedPages,
        uses: Seq<Set<int>>,
        record: u64,
    )
        requires
            now.units.inv() && units_match_slots(now.stores, now.units()),
            self.copy_in_allowed(p) && record > self.stores.last_invocations().0
                && self.state_units().unjudged(p.q) == 0 && !self.by_round,
            uses == Seq::new(
                self.stores.count(),
                |e: int|
                    listed_in(self.stores, self.request_of_copy(p.q, p.pages, p.text, p.steps), e),
            ),
            now == (RequestSlotPages {
                stores: now.stores,
                units: now.units,
                ran: now.ran,
                last_launched: record,
                log: now.log,
                chains: now.chains,
                ends: now.ends,
                ..self
            }),
            ({
                let t = takes(
                    seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)],
                    self.sizes@,
                );
                now.log@.inv() && now.log@.taken == padded(
                    self.log@.taken,
                    record - 1,
                    t.cells,
                ).push(t) && now.log@.taken.len() == record && cells_filled_by_record(
                    self.log@.held,
                    now.log@.held,
                    t,
                )
            }),
            now.log@.units == noted_on(self.log@.units, record, ISet::empty()) && now.chains@
                == self.chains@.insert(p.q, p.text.take(now.ran@[p.q].steps as int)),
            ({
                let (a, b, n) = (self.ran@[p.q], now.ran@[p.q], self.chains@[p.q].len());
                &&& now.ran@ == self.ran@.update(p.q, b) && b == (RequestProgress {
                    here: true,
                    steps: b.steps,
                    last: b.last,
                    good: a.good,
                    waits: 0,
                    run: 0,
                    before: 0,
                    moved: true,
                    bare: true,
                    out: false,
                    stepped: a.stepped,
                })
                &&& if p.steps > n {
                    b.steps == p.steps && b.last == p.text[p.steps - 1].0
                } else {
                    b.steps == n && b.last == a.last
                }
            }),
            now.ends@.len() == self.ends@.len() && now.ends@[p.q].by_store@.len()
                == self.stores.count() && forall|x: int|
                0 <= x < self.ends@.len() && x != p.q ==> #[trigger] now.ends@[x] == self.ends@[x],
            forall|e: int|
                0 <= e < self.stores.count() ==> #[trigger] now.ends@[p.q].by_store@[e]
                    == if Self::store_gets_page(p.pages, e) {
                    p.steps
                } else {
                    self.filled(e, p.q)
                },
            // What the stores say.
            now.stores.inv() && now.stores.last_invocations() == (
                record as nat,
                self.stores.last_invocations().1,
            ) && now.stores.request_slot_holders() == self.stores.request_slot_holders()
                && now.stores.marks() == self.stores.marks(),
            now.stores.count() == self.stores.count() && now.stores.next() == self.stores.next(),
            units_stand(self.units(), now.units(), -1) && same_states(self.units(), now.units()),
            forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x < self.stores.request_slot_holders().len()
                    ==> #[trigger] now.stores.store(e).list(x) == self.stores.store(e).list(x),
            forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x < self.stores.request_slot_holders().len()
                    ==> #[trigger] now.stores.store(e).first(x) == self.stores.store(e).first(x),
            forall|e: int|
                0 <= e < self.stores.count() ==> rises(
                    self.stores.store(e).pool(),
                    (#[trigger] now.stores.store(e)).pool(),
                ),
            forall|e: int, u: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(u) ==> now.stores.store(
                    e,
                ).pool().used(u) == record,
            forall|e: int, u: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(u) && !self.stores.store(
                    e,
                ).pool().owner(u).holders().contains(cache_holder()) ==> now.stores.store(
                    e,
                ).pool().last_write_of(u) == record,
            forall|e: int, u: int|
                0 <= e < self.stores.count() && 0 <= u < self.stores.store(e).pool().pages()
                    ==> #[trigger] now.stores.store(e).pool().owner(u) == self.stores.store(
                    e,
                ).pool().owner(u),
        ensures
            now.placed() && now.tied_but(-1) && now.keeps_cache(self) && now.adds_no_state(self)
                && now.same_sizes(self),
    {
        let (r, q) = (self.request_of_copy(p.q, p.pages, p.text, p.steps), p.q);
        self.lemma_request_of_copy_held(q, p.pages, p.text, p.steps);
        self.lemma_request_pages_used(now, r, uses, record);
        self.lemma_copy_wrote(now, p, uses, record);
        self.lemma_stamps_read(now, r, record);
        self.lemma_noted_none(now, record);
        self.numbers.lemma_same_lists(self.stores, now.stores);
        now.lemma_unjudged_kept(self, -1);
        assert(self.ran_right(self.ran@[q], q) && self.good@[q] <= self.chains@[q].len());
        assert(units_stand(self.units(), now.units(), q)) by {
            reveal(RecurrentStatePool::unchanged_except);
        }
        now.stores.lemma_names_stay(self.stores);
        now.lemma_ties_stay(self, q);
        self.lemma_no_rounds(now);
        now.lemma_ties_all(q);
        now.lemma_no_state_stands(self, -1);
        assert(now.same_pages(self)) by {
            reveal(RequestSlotPages::same_pages);
            reveal(moves_on);
            assert forall|e: int| 0 <= e < self.stores().count() implies (
            #[trigger] now.stores().store(e)).pool().pages() == self.stores().store(
                e,
            ).pool().pages() by {
                assert(moves_on(self.stores.store(e).pool(), now.stores.store(e).pool()));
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
        assert forall|x: int|
            0 <= x < now.stores.request_slot_holders().len() implies #[trigger] now.good@[x]
            <= now.chains@[x].len() && covers(
            now.state_units().unjudged(x) as int,
            now.chains@[x].len() - now.good@[x],
        ) by {
            assert(self.good@[x] <= self.chains@[x].len());
            assert(covers(
                self.state_units().unjudged(x) as int,
                self.chains@[x].len() - self.good@[x],
            ));
            assert(now.state_units().unjudged(x) == self.state_units().unjudged(x));
        }
        assert forall|x: int|
            0 <= x
                < self.stores().request_slot_holders().len() implies #[trigger] now.copy_holds_kept(
            self,
            x,
            None,
        ) by {
            assert(self.transfers_right(self.transfers@[x], x));
            self.stores.lemma_records();
            crate::request_cells::state_units::lemma_units_match_facts(self.stores, self.units());
            now.lemma_unit_stays(self, -1, x);
            now.lemma_copy_holds_itself(self, x);
        }
        now.lemma_copy_holds_kept(self, None);
        assert forall|x: int| 0 <= x < now.ends@.len() implies (
        #[trigger] now.ends@[x]).by_store@.len() == now.stores.count() by {
            assert(self.ends@[x].by_store@.len() == self.stores.count());
        }
        assert forall|e: int, x: int|
            0 <= e < now.stores.count() && 0 <= x
                < now.stores.request_slot_holders().len() implies #[trigger] now.cells_right(
            e,
            x,
        ) by {
            self.lemma_came_cells(now, p, e, x);
        }
        lemma_owners_cached(self.stores, now.stores);
        lemma_claims_stay(self.units(), now.units());
        assert(now.kept_stay(self)) by {
            reveal(RequestSlotPages::kept_stay);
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
                self.lemma_copy_leaves(
                    p,
                    now.log@.held,
                    PagedChain { g: e, size: self.sizes@[e] as int, list, chain, done },
                );
            }
        }
        now.lemma_keeps_by_kept(self);
    }

    /// The request slot's cells in a store that got a page hold the text up to the last step that
    /// came.
    proof fn lemma_came_there(self, after: CellContents, p: CopiedPages, e: int)
        requires
            self.copy_in_allowed(p) && 0 <= e < self.stores.count() && Self::store_gets_page(
                p.pages,
                e,
            ),
            cells_filled_by_record(
                self.log@.held,
                after,
                takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes@),
            ),
        ensures
            window_cells(
                after,
                e,
                self.sizes@[e] as int,
                self.first(e, p.q),
                self.stores.store(e).list(p.q),
                p.text.take(p.steps),
                p.steps,
            ),
    {
        let r = self.request_of_copy(p.q, p.pages, p.text, p.steps);
        let (requests, sizes, held) = (seq![r], self.sizes_in(p.pages), self.log@.held);
        self.lemma_comes(p.q, p.pages, p.steps, e);
        self.lemma_copy_may_go(p);
        self.lemma_lies_in(r, p.pages, held, after);
        assert(requests[0] == r);
        assert(numbers_fit(takes(requests, sizes))) by {
            reveal(numbers_fit);
            assert forall|s: int, j: int| #[trigger]
                takes(requests, sizes).is_new_step(s, j) implies takes(
                requests,
                sizes,
            ).requests[s].chain[j].0 <= u64::MAX by {
                assert(takes(requests, sizes).requests[s].chain[j] == p.text[j]);
            }
        }
        lemma_row_went(held, after, requests, sizes, 0, e);
    }

    /// The cells of any request slot after the copy.
    proof fn lemma_came_cells(self, now: RequestSlotPages, p: CopiedPages, e: int, x: int)
        requires
            self.copy_in_allowed(p) && 0 <= e < self.stores.count() && 0 <= x
                < self.stores.request_slot_holders().len(),
            now.sizes == self.sizes && now.good == self.good && now.backs == self.backs
                && now.stores.count() == self.stores.count() && now.stores.request_slot_holders()
                == self.stores.request_slot_holders(),
            now.stores.store(e).list(x) == self.stores.store(e).list(x) && now.stores.store(
                e,
            ).first(x) == self.stores.store(e).first(x),
            cells_filled_by_record(
                self.log@.held,
                now.log@.held,
                takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes@),
            ),
            x != p.q ==> now.ran@[x] == self.ran@[x] && now.ends@[x] == self.ends@[x]
                && now.chains@[x] == self.chains@[x],
            x == p.q ==> now.moved(x) && now.bare(x) && !now.ran@[x].out && now.filled(e, x)
                == if Self::store_gets_page(p.pages, e) {
                p.steps
            } else {
                self.filled(e, x)
            },
            x == p.q ==> now.chains@[x] == p.text.take(
                if p.steps < self.chains@[x].len() {
                    self.chains@[x].len() as int
                } else {
                    p.steps
                },
            ),
        ensures
            now.cells_right(e, x),
    {
        assert(self.cells_right(e, x));
        if x == p.q && self.stores.count() == 1 && 0 < self.sizes@[e] {
            self.lemma_one_store_came(now, p, e);
        }
        if self.stores.request_slot_holders()[x] is Some && 0 < self.sizes@[e] && !self.out(x) {
            let (size, list, held, after, first) = (
                self.sizes@[e] as int,
                self.stores.store(e).list(x),
                self.log@.held,
                now.log@.held,
                self.first(e, x) as int,
            );
            let (off, chain) = (first * size, self.chains@[x]);
            if x == p.q && Self::store_gets_page(p.pages, e) {
                self.lemma_comes(x, p.pages, p.steps, e);
                self.lemma_came_there(after, p, e);
                lemma_mul_nonnegative(first, size);
                lemma_chain_goes_on(
                    after,
                    e,
                    size,
                    list,
                    p.text.take(p.steps).skip(off),
                    now.chains@[x].skip(off),
                    p.steps - off,
                );
            } else {
                self.lemma_list_cells_stay(now, p, e, x);
            }
        }
    }

    /// With a single store, all steps of request slot `p.q` are in it once the copy came.
    proof fn lemma_one_store_came(self, now: RequestSlotPages, p: CopiedPages, e: int)
        requires
            self.copy_in_allowed(p) && e == 0 && self.stores.count() == 1 && 0 < self.sizes@[e],
            now.filled(e, p.q) == if Self::store_gets_page(p.pages, e) {
                p.steps
            } else {
                self.filled(e, p.q)
            },
            now.chains@[p.q] == p.text.take(
                if p.steps < self.chains@[p.q].len() {
                    self.chains@[p.q].len() as int
                } else {
                    p.steps
                },
            ),
        ensures
            now.filled(e, p.q) == now.chains@[p.q].len(),
    {
        assert(self.cells_right(e, p.q));
        reveal(RequestSlotPages::places_for);
        assert(self.filled(e, p.q) == self.chains@[p.q].len());
        if Self::store_gets_page(p.pages, e) {
            self.lemma_comes(p.q, p.pages, p.steps, e);
        } else {
            assert forall|d: int| !Self::store_gets_page(p.pages, d) by {
                if Self::store_gets_page(p.pages, d) {
                    assert(d == e);
                }
            }
            self.lemma_had(p.q, p.pages);
            assert(self.filled_before_copy(p.q, p.pages) == self.chain(p.q).len() && 0
                < self.sizes()[e]);
        }
    }

    /// No page in the list of request slot `x` is one that the copy may write, unless the copy
    /// brings pages to this very list.
    proof fn lemma_lists_of_others(self, p: CopiedPages, e: int, x: int)
        requires
            self.copy_in_allowed(p) && 0 <= e < self.stores.count() && 0 <= x
                < self.stores.request_slot_holders().len(),
            self.stores.request_slot_holders()[x] is Some && !(x == p.q && Self::store_gets_page(
                p.pages,
                e,
            )),
        ensures
            Self::store_gets_page(p.pages, e) ==> forall|i: int|
                0 <= i < self.stores.store(e).list(x).len() ==> self.stores.store(e).pool().owner(
                    #[trigger] self.stores.store(e).list(x)[i] as int,
                ) != (PageOwner::SoleWriter {
                    holder: self.stores.request_slot_holders()[p.q]->0.holder_id,
                }),
    {
        let list = self.stores.store(e).list(x);
        self.stores.lemma_request_slot(e, x);
        self.stores.lemma_numbers();
        reveal(holder_ids_distinct);
        reveal(holds_pages);
        assert forall|i: int|
            Self::store_gets_page(p.pages, e) && 0 <= i < list.len() implies self.stores.store(
            e,
        ).pool().owner(#[trigger] list[i] as int) != (PageOwner::SoleWriter {
            holder: self.stores.request_slot_holders()[p.q]->0.holder_id,
        }) by {
            assert(self.stores.store(e).pool().owner(list[i] as int).holders().contains(
                self.stores.request_slot_holders()[x]->0.holder_id,
            ));
        }
    }

    /// The cells of request slot `x` in store `e`, whose list the copy leaves, hold what they held,
    /// and that are the steps of its text after the copy too.
    proof fn lemma_list_cells_stay(self, now: RequestSlotPages, p: CopiedPages, e: int, x: int)
        requires
            self.copy_in_allowed(p) && 0 <= e < self.stores.count() && 0 <= x
                < self.stores.request_slot_holders().len(),
            self.stores.request_slot_holders()[x] is Some && 0 < self.sizes@[e] && !self.out(x)
                && !(x == p.q && Self::store_gets_page(p.pages, e)),
            cells_filled_by_record(
                self.log@.held,
                now.log@.held,
                takes(seq![self.request_of_copy(p.q, p.pages, p.text, p.steps)], self.sizes@),
            ),
            x != p.q ==> now.chains@[x] == self.chains@[x],
            x == p.q ==> now.chains@[x] == p.text.take(
                if p.steps < self.chains@[x].len() {
                    self.chains@[x].len() as int
                } else {
                    p.steps
                },
            ),
        ensures
            ({
                let off = self.first(e, x) as int * self.sizes@[e] as int;
                has_cells(
                    now.log@.held,
                    e,
                    self.sizes@[e] as int,
                    self.stores.store(e).list(x),
                    now.chains@[x].skip(off),
                    self.filled(e, x) - off,
                )
            }),
    {
        assert(self.cells_right(e, x));
        let (size, list, after, first) = (
            self.sizes@[e] as int,
            self.stores.store(e).list(x),
            now.log@.held,
            self.first(e, x) as int,
        );
        let (off, chain) = (first * size, self.chains@[x]);
        let done = self.filled(e, x) - off;
        self.lemma_lists_of_others(p, e, x);
        self.lemma_copy_leaves(
            p,
            after,
            PagedChain { g: e, size, list, chain: chain.skip(off), done },
        );
        lemma_mul_nonnegative(first, size);
        lemma_chain_goes_on(after, e, size, list, chain.skip(off), now.chains@[x].skip(off), done);
    }

    /// Each page that the record uses is one that somebody holds.
    proof fn lemma_reads_held(self, r: BatchedRequestWithPages, uses: Seq<Set<int>>)
        requires
            listed_pages_held(self.stores, r) && r.stores.len() == self.stores.count() && uses
                == Seq::new(self.stores.count(), |e: int| listed_in(self.stores, r, e)),
        ensures
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> held_page(
                    self.stores.store(e).pool(),
                    p,
                ),
    {
        reveal(listed_pages_held);
        reveal(names);
        assert forall|e: int, p: int|
            0 <= e < uses.len() && #[trigger] uses[e].contains(p) implies held_page(
            self.stores.store(e).pool(),
            p,
        ) by {
            let i = choose|i: int|
                0 <= i < r.stores[e].list.len() && #[trigger] r.stores[e].list[i] == p;
            assert(held_page(self.stores.store(e).pool(), r.stores[e].list[i] as int));
        }
    }

    /// **After it all is right.** `now` is `self` except for what the stores say of the record, and
    /// the log's new entry.
    proof fn lemma_read(
        self,
        now: RequestSlotPages,
        r: BatchedRequestWithPages,
        uses: Seq<Set<int>>,
        record: u64,
    )
        requires
            now.units.inv() && units_match_slots(now.stores, now.units()),
            self.inv() && record > self.stores.last_invocations().0 && listed_pages_held(
                self.stores,
                r,
            ) && r.stores.len() == self.stores.count() && r.old == r.chain.len(),
            uses == Seq::new(self.stores.count(), |e: int| listed_in(self.stores, r, e)),
            now == (RequestSlotPages {
                stores: now.stores,
                units: now.units,
                last_launched: record,
                log: now.log,
                ..self
            }),
            now.log@.inv() && now.log@.held == self.log@.held && now.log@.taken.len() == record
                && now.log@.units == noted_on(self.log@.units, record, ISet::empty()),
            now.log@.taken == padded(
                self.log@.taken,
                record - 1,
                takes(seq![r], self.sizes@).cells,
            ).push(takes(seq![r], self.sizes@)),
            // What the stores say.
            now.stores.inv() && now.stores.last_invocations() == (
                record as nat,
                self.stores.last_invocations().1,
            ) && now.stores.request_slot_holders() == self.stores.request_slot_holders()
                && now.stores.marks() == self.stores.marks(),
            now.stores.count() == self.stores.count() && now.stores.next() == self.stores.next(),
            units_stand(self.units(), now.units(), -1) && same_states(self.units(), now.units()),
            forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x < self.stores.request_slot_holders().len()
                    ==> #[trigger] now.stores.store(e).list(x) == self.stores.store(e).list(x),
            forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x < self.stores.request_slot_holders().len()
                    ==> #[trigger] now.stores.store(e).first(x) == self.stores.store(e).first(x),
            forall|e: int|
                0 <= e < self.stores.count() ==> rises(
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
            forall|e: int, p: int|
                0 <= e < self.stores.count() && 0 <= p < self.stores.store(e).pool().pages()
                    ==> #[trigger] now.stores.store(e).pool().owner(p) == self.stores.store(
                    e,
                ).pool().owner(p),
        ensures
            now.placed() && now.tied_but(-1) && request_pages_used(now.stores, r, record)
                && now.keeps_cache(self) && now.adds_no_state(self) && now.same_sizes(self),
    {
        now.stores.lemma_names_stay(self.stores);
        self.lemma_request_pages_used(now, r, uses, record);
        lemma_wrote_none(now.stores, r, self.sizes@, record);
        self.lemma_stamps_read(now, r, record);
        self.lemma_noted_none(now, record);
        self.numbers.lemma_same_lists(self.stores, now.stores);
        now.lemma_unjudged_kept(self, -1);
        now.lemma_ties_stay(self, -1);
        assert(now.same_pages(self)) by {
            reveal(RequestSlotPages::same_pages);
            reveal(moves_on);
            assert forall|e: int| 0 <= e < self.stores().count() implies (
            #[trigger] now.stores().store(e)).pool().pages() == self.stores().store(
                e,
            ).pool().pages() && now.stores().store(e).pool().reserved_pages()
                == self.stores().store(e).pool().reserved_pages() by {
                assert(moves_on(self.stores.store(e).pool(), now.stores.store(e).pool()));
            }
        }
        assert forall|x: int|
            0 <= x
                < self.stores().request_slot_holders().len() implies #[trigger] now.copy_holds_kept(
            self,
            x,
            None,
        ) by {
            assert(self.transfers_right(self.transfers@[x], x));
            self.stores.lemma_records();
            self.lemma_units_ready();
            now.lemma_unit_stays(self, -1, x);
            now.lemma_copy_holds_itself(self, x);
        }
        now.lemma_copy_holds_kept(self, None);
        assert forall|e: int, x: int|
            0 <= e < now.stores.count() && 0 <= x
                < now.stores.request_slot_holders().len() implies #[trigger] now.cells_right(
            e,
            x,
        ) by {
            assert(self.cells_right(e, x));
        }
        lemma_owners_cached(self.stores, now.stores);
        lemma_claims_stay(self.units(), now.units());
        assert(now.kept_stay(self)) by {
            reveal(RequestSlotPages::kept_stay);
        }
        now.lemma_keeps_by_kept(self);
    }

    /// What the stores say of the pages, by the lists of the batched request.
    proof fn lemma_request_pages_used(
        self,
        now: RequestSlotPages,
        r: BatchedRequestWithPages,
        uses: Seq<Set<int>>,
        record: u64,
    )
        requires
            listed_pages_held(self.stores, r) && r.stores.len() == self.stores.count()
                && now.stores.count() == self.stores.count(),
            uses == Seq::new(self.stores.count(), |e: int| listed_in(self.stores, r, e)),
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
            request_pages_used(now.stores, r, record),
    {
        reveal(listed_pages_held);
        reveal(request_pages_used);
        reveal(names);
        assert forall|e: int, i: int|
            0 <= e < now.stores.count() && 0 <= i < r.stores[e].list.len() implies now.stores.store(
            e,
        ).pool().used(#[trigger] r.stores[e].list[i] as int) == record by {
            let p = r.stores[e].list[i] as int;
            assert(held_page(self.stores.store(e).pool(), p));
            assert(names(r.stores[e].list, p));
            assert(uses[e].contains(p));
        }
    }

    /// The record names no unit of a state.
    pub(super) proof fn lemma_noted_none(self, now: RequestSlotPages, record: u64)
        requires
            self.inv() && record > self.stores.last_invocations().0
                && now.stores.last_invocations().1 == self.stores.last_invocations().1,
            now.log@.units == noted_on(self.log@.units, record, ISet::empty()) && units_stand(
                self.units(),
                now.units(),
                -1,
            ),
        ensures
            noted(now.log@.units, now.stores, now.units()) && now.log@.units.len() == record,
    {
        reveal(RecurrentStatePool::unchanged_except);
        Self::lemma_noted_on(
            self.log@.units,
            (self.stores, self.units()),
            (now.stores, now.units()),
            record,
            ISet::empty(),
        );
    }
}

} // verus!
