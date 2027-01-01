//! **Steps are taken back** ([`RequestSlotPages::take_back`]): a batched request that took proposed
//! tokens ran more steps than count. After the verdict the request slot's pages hold those that
//! count, and the cells of the others are empty, as if they had never run. Nobody else has a cell
//! of them: they lie from the request slot's open page on, and such a page is that request slot's
//! alone.
use super::{RequestSlotPages, RequestProgress};
#[cfg(verus_keep_ghost)]
use super::{
    covers,
    shared::{lemma_claims_stay, lemma_same_cached},
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{held::holds_pages, pool::PageOwner, request_slots::holder_ids_distinct};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::{
    list_cells_after, cell_of, has_cells, lemma_chain_goes_on, lemma_gone_rises, lemma_taken_back,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{StoreCell, CellContents};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_quotient_between;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_distributive_add_other_way};
use vstd::prelude::*;

verus! {

impl RequestSlotPages {
    /// The cells of request slot `q` after its first `kept` steps, in every store.
    // verus-lint: allow(no-new-open-spec): the cells of one list, by `behind`
    pub open spec fn request_cells_after(self, q: int, kept: int) -> spec_fn(StoreCell) -> bool {
        |at: StoreCell|
            0 <= at.store < self.stores().count() && 0 < self.sizes()[at.store] && list_cells_after(
                at.store,
                self.sizes()[at.store] as int,
                self.stores().store(at.store).list(q),
                kept - self.first(at.store, q) * self.sizes()[at.store],
            )(at)
    }

    /// **Of the steps that request slot `q` ran only the first `kept` count**: its pages hold
    /// these, and the cells after them are empty. No page that waits for the prefix cache, or that
    /// it has, holds one of the others. The cells are emptied in the proof alone: the next record
    /// overwrites them. `last`: the number of the last step that counts, if there is one.
    pub(super) fn take_back(&mut self, q: usize, kept: usize, last: u64)
        requires
            old(self).right() && old(self).tied_but(q as int) && old(self).tied_to(
                q as int,
                old(self).chain(q as int).take(kept as int),
            ),
            q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some,
            old(self).judged_to(q as int) <= kept <= old(self).chain(q as int).len() && old(
                self,
            ).state_units().unjudged(q as int) == 0,
            kept > 0 ==> last == old(self).chain(q as int)[kept - 1].0,
            !old(self).moved(q as int),
        ensures
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).sizes() == old(
                self,
            ).sizes() && final(self).stores() == old(self).stores(),
            final(self).state_units() == old(self).state_units(),
            final(self).chain(q as int) == old(self).chain(q as int).take(kept as int),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            final(self).log() == old(self).log().emptied(
                old(self).request_cells_after(q as int, kept as int),
            ) && final(self).kept_stay(*old(self)),
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
            final(self).rounds@ == old(self).rounds@,
    {
        let ghost was = *self;
        let r = self.ran[q];
        assert(self.ran_right(r, q as int));
        let less = r.steps - kept;
        let run = r.run.saturating_sub(less);
        self.ran.set(q, RequestProgress { steps: kept, last, run, ..r });
        proof {
            let kept = kept as int;
            assert(was.ran_right(was.ran@[q as int], q as int));
            let gone = was.request_cells_after(q as int, kept);
            self.log@ = was.log@.emptied(gone);
            self.chains@ = was.chains@.insert(q as int, was.chains@[q as int].take(kept));
            was.log@.lemma_emptied(gone);
            was.lemma_right_after_take_back(*self, q as int, kept);
            was.lemma_cache_kept_after_take_back(*self, q as int, kept);
            lemma_same_cached(was.stores, self.stores);
            lemma_claims_stay(was.units(), self.units());
            self.lemma_kept_cached(was);
            assert forall|x: int|
                0 <= x
                    < was.stores().request_slot_holders().len() implies #[trigger] self.copy_holds_kept(
            was, x, None) by {
                assert(was.transfers_right(was.transfers@[x], x));
                self.lemma_copy_holds_itself(was, x);
            }
            self.lemma_copy_holds_kept(was, None);
            self.lemma_sizes_itself(was);
            self.lemma_ties_stay(was, q as int);
            self.lemma_ties_all(q as int);
        }
    }

    /// After the move the pages, the host's numbers and the transfers are right: only request slot
    /// `q` has fewer steps.
    proof fn lemma_right_after_take_back(self, now: RequestSlotPages, q: int, kept: int)
        requires
            self.right() && 0 <= q < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is Some && !self.moved(q)
                && self.state_units().unjudged(q) == 0 && self.judged_to(q) <= kept
                <= self.chains@[q].len(),
            now == (RequestSlotPages { ran: now.ran, log: now.log, chains: now.chains, ..self }),
            now.log@ == self.log@.emptied(self.request_cells_after(q, kept)) && now.log@.inv()
                && now.log@.taken == self.log@.taken && now.log@.units == self.log@.units,
            now.chains@ == self.chains@.insert(q, self.chains@[q].take(kept)),
            ({
                let (r, less) = (self.ran@[q], self.ran@[q].steps - kept);
                &&& now.ran@ == self.ran@.update(
                    q,
                    RequestProgress {
                        steps: kept as usize,
                        last: now.ran@[q].last,
                        run: now.ran@[q].run,
                        ..r
                    },
                )
                &&& now.ran@[q].run == (if r.run > less {
                    r.run - less
                } else {
                    0
                }) && (kept > 0 ==> now.ran@[q].last == self.chains@[q][kept - 1].0)
            }),
        ensures
            now.right(),
    {
        now.lemma_only_copies_same_stores(self);
        now.lemma_rounds_stay(self, -1);
        assert(self.ran_right(self.ran@[q], q));
        let (run, last, less) = (
            now.ran@[q].run as int,
            now.ran@[q].last,
            self.ran@[q].steps - kept,
        );
        assert forall|j: int| kept - run <= j < kept implies (#[trigger] now.chains@[q][j]).0 + (
        kept - 1 - j) == last by {
            assert(now.chains@[q][j] == self.chains@[q][j]);
            assert(self.chains@[q][kept - 1].0 + less == self.ran@[q].last);
        }
        assert forall|x: int| 0 <= x < now.ran@.len() implies now.ran_right(
            #[trigger] now.ran@[x],
            x,
        ) by {
            assert(now.state_units().unjudged(x) == self.state_units().unjudged(x));
            assert(self.ran_right(self.ran@[x], x));
        }
        // The units are the same, and request slot `q`, which keeps fewer steps, has none waiting.
        assert forall|x: int| 0 <= x < now.stores.request_slot_holders().len() implies covers(
            #[trigger] now.state_units().unjudged(x) as int,
            now.chains@[x].len() - now.good@[x],
        ) by {
            assert(now.state_units().unjudged(x) == self.state_units().unjudged(x));
            assert(covers(
                self.state_units().unjudged(x) as int,
                self.chains@[x].len() - self.good@[x],
            ));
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
            self.lemma_back(now, q, kept, e, x);
        }
        assert forall|x: int|
            0 <= x < now.stores.request_slot_holders().len() implies #[trigger] now.good@[x]
            <= now.chains@[x].len() by {
            assert(self.good@[x] <= self.chains@[x].len());
        }
        assert forall|x: int|
            0 <= x < now.stores.request_slot_holders().len()
                && now.stores.request_slot_holders()[x] is None implies (
        #[trigger] now.chains@[x]).len() == 0 by {
            assert(self.chains@[x].len() == 0);
        }
    }

    /// What the prefix cache keeps loses none of its steps.
    proof fn lemma_cache_kept_after_take_back(self, now: RequestSlotPages, q: int, kept: int)
        requires
            self.right() && 0 <= q < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is Some && !self.moved(q)
                && self.judged_to(q) <= kept <= self.chains@[q].len(),
            now.stores == self.stores && now.sizes == self.sizes && now.log@ == self.log@.emptied(
                self.request_cells_after(q, kept),
            ),
        ensures
            now.kept_stay(self),
    {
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
            assert(0 < self.sizes()[e]) by {
                reveal(has_cells);
            }
            assert forall|i: int| 0 <= i < list.len() implies !self.takes_from(
                q,
                kept,
                e,
                #[trigger] list[i],
            ) by {
                if self.takes_from(q, kept, e, list[i]) {
                    assert(self.cells_right(e, q));
                    self.lemma_cells_of(e, q);
                    self.lemma_takes_own(q, kept, e, list[i]);
                }
            }
            self.lemma_others_keep(q, kept, e, list, chain, done);
        }
    }

    /// Page `u` of store `e` loses a step.
    spec fn takes_from(self, q: int, kept: int, e: int, u: u32) -> bool {
        exists|c: int|
            kept - self.first(e, q) * self.sizes()[e] <= c < self.stores().store(e).list(q).len()
                * self.sizes()[e] && #[trigger] self.stores().store(e).list(q)[c / (
            self.sizes()[e] as int)] == u
    }

    /// Such a page is the request slot's alone.
    proof fn lemma_takes_own(self, q: int, kept: int, e: int, u: u32)
        requires
            self.right() && 0 <= q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some && 0 <= e < self.stores().count()
                && 0 < self.sizes()[e],
            self.first(e, q) * self.sizes()[e] <= kept && (self.first(e, q)
                + self.stores().request_slot_holders()[q]->0.first_open_pages[e]) * self.sizes()[e]
                <= kept,
            self.takes_from(q, kept, e, u),
        ensures
            self.stores().store(e).pool().owner(u as int) == (PageOwner::SoleWriter {
                holder: self.stores().request_slot_holders()[q]->0.holder_id,
            }),
    {
        let (list, size) = (self.stores().store(e).list(q), self.sizes()[e] as int);
        let (first, open) = (
            self.first(e, q) as int,
            self.stores().request_slot_holders()[q]->0.first_open_pages[e],
        );
        let c = choose|c: int|
            kept - first * size <= c < list.len() * size && #[trigger] list[c / size] == u;
        lemma_mul_is_distributive_add_other_way(size, first, open);
        lemma_quotient_between(c, open, list.len() as int, size);
        lemma_mul_basics(size);
        lemma_quotient_between(c, 0, list.len() as int, size);
        self.stores.lemma_request_slot(e, q);
        reveal(holds_pages);
        let i = c / size;
        assert(self.stores().request_slot_holders()[q]->0.first_open_pages[e] <= i < list.len()
            && list[i] == u);
        assert(self.stores().store(e).pool().owner(list[i] as int) == (PageOwner::SoleWriter {
            holder: self.stores().request_slot_holders()[q]->0.holder_id,
        }));
    }

    /// Pages that lose no step hold what they held.
    proof fn lemma_others_keep(
        self,
        q: int,
        kept: int,
        e: int,
        list: Seq<u32>,
        chain: Seq<StepId>,
        done: int,
    )
        requires
            0 <= e < self.stores().count() && 0 < self.sizes()[e] && has_cells(
                self.log().held,
                e,
                self.sizes()[e] as int,
                list,
                chain,
                done,
            ),
            forall|i: int| 0 <= i < list.len() ==> !self.takes_from(q, kept, e, #[trigger] list[i]),
        ensures
            has_cells(
                self.log().emptied(self.request_cells_after(q, kept)).held,
                e,
                self.sizes()[e] as int,
                list,
                chain,
                done,
            ),
    {
        let (size, mine, gone) = (
            self.sizes()[e] as int,
            self.stores().store(e).list(q),
            self.request_cells_after(q, kept),
        );
        let after = self.log().emptied(gone).held;
        reveal(list_cells_after);
        assert forall|c: int| 0 <= c < list.len() * size implies #[trigger] after(
            cell_of(e, list, c, size),
        ) == (self.log().held)(cell_of(e, list, c, size)) by {
            let at = cell_of(e, list, c, size);
            if gone(at) {
                let d = choose|d: int|
                    kept - self.first(e, q) * size <= d < mine.len() * size && at
                        == #[trigger] cell_of(e, mine, d, size);
                assert(mine[d / size] == list[c / size]);
                lemma_mul_basics(size);
                lemma_quotient_between(c, 0, list.len() as int, size);
                assert(self.takes_from(q, kept, e, list[c / size]));
            }
        }
        lemma_same_cells(self.log().held, after, e, size, list, chain, done);
    }

    /// After the move every request slot's cells are right.
    proof fn lemma_back(self, now: RequestSlotPages, q: int, kept: int, e: int, x: int)
        requires
            self.right() && 0 <= q < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is Some && self.judged_to(q) <= kept
                <= self.chains@[q].len(),
            now.stores == self.stores && now.sizes == self.sizes && now.good == self.good
                && now.backs == self.backs && now.log@ == self.log@.emptied(
                self.request_cells_after(q, kept),
            ),
            now.chains@ == self.chains@.insert(q, self.chains@[q].take(kept)) && !self.moved(q)
                && now.ends == self.ends,
            forall|t: int|
                0 <= t < self.ran@.len() ==> (#[trigger] now.ran@[t]).moved == self.ran@[t].moved
                    && now.ran@[t].bare == self.ran@[t].bare && now.ran@[t].out == self.ran@[t].out,
            0 <= e < self.stores.count() && 0 <= x < self.stores.request_slot_holders().len(),
        ensures
            now.cells_right(e, x),
    {
        assert(self.cells_right(e, x));
        assert(now.ran@[x].out == self.ran@[x].out);
        if self.stores.request_slot_holders()[x] is Some && 0 < self.sizes@[e] && !self.out(x) {
            let (size, list, chain, held) = (
                self.sizes@[e] as int,
                self.stores.store(e).list(x),
                self.chains@[x],
                self.log@.held,
            );
            assert(self.cells_right(e, q));
            assert(self.ran_right(self.ran@[q], q));
            self.lemma_cells_of(e, q);
            self.stores.lemma_request_slot(e, x);
            self.stores.lemma_numbers();
            reveal(holder_ids_distinct);
            reveal(holds_pages);
            if x == q {
                let (first, open) = (
                    self.first(e, q) as int,
                    self.stores.request_slot_holders()[q]->0.first_open_pages[e],
                );
                let off = first * size;
                let cut = kept - off;
                let one = |at: StoreCell|
                    if list_cells_after(e, size, list, cut)(at) {
                        None
                    } else {
                        held(at)
                    };
                lemma_mul_is_distributive_add_other_way(size, first, open);
                vstd::arithmetic::mul::lemma_mul_nonnegative(open, size);
                lemma_taken_back(held, e, size, list, chain.skip(off), chain.len() - off, cut);
                lemma_same_cells(one, now.log@.held, e, size, list, chain.skip(off), cut);
                lemma_chain_goes_on(
                    now.log@.held,
                    e,
                    size,
                    list,
                    chain.skip(off),
                    chain.take(kept).skip(off),
                    cut,
                );
                if let Some(b) = self.back(e) {
                    lemma_gone_rises(self.good@[q] as int, kept, b as int, size);
                }
            } else {
                assert forall|i: int| 0 <= i < list.len() implies !self.takes_from(
                    q,
                    kept,
                    e,
                    #[trigger] list[i],
                ) by {
                    if self.takes_from(q, kept, e, list[i]) {
                        self.lemma_takes_own(q, kept, e, list[i]);
                        assert(self.stores().store(e).pool().owner(
                            list[i] as int,
                        ).holders().contains(self.stores().request_slot_holders()[x]->0.holder_id));
                    }
                }
                let off = self.first(e, x) * size;
                self.lemma_others_keep(q, kept, e, list, chain.skip(off), self.filled(e, x) - off);
            }
        }
    }
}

/// Two values of the cells that agree on a list say the same of the list.
proof fn lemma_same_cells(
    a: CellContents,
    b: CellContents,
    g: int,
    size: int,
    list: Seq<u32>,
    chain: Seq<StepId>,
    done: int,
)
    requires
        has_cells(a, g, size, list, chain, done),
        forall|c: int|
            0 <= c < list.len() * size ==> #[trigger] b(cell_of(g, list, c, size)) == a(
                cell_of(g, list, c, size),
            ),
    ensures
        has_cells(b, g, size, list, chain, done),
{
    reveal(has_cells);
}

} // verus!
