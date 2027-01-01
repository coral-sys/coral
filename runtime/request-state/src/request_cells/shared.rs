//! **What the request slots' pages share with the prefix cache.** The cache holds pages of the same
//! pools, and requests begin after them. So a call that moves a request slot has to leave alone
//! what the cache rests on (`RequestSlotPages::keeps_cache`): which pages it holds, what is in
//! their cells, and which states are its own.
//!
//! The cache's own calls move the stores and no cell. They borrow the stores
//! ([`RequestSlotPages::lend`]). Afterwards the request slots are as they were
//! (`RequestSlotPages::lemma_lent`), or one request slot begins after pages of the cache
//! ([`RequestSlotPages::begins`]).
#[cfg(verus_keep_ghost)]
use super::{covers, tied::lemma_units_twice};
#[cfg(verus_keep_ghost)]
use super::state_units::{lemma_pages_still_match, lemma_slot_moved, lemma_units_still_match};
use super::{host_transfers, RequestSlotPages, RequestProgress};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::held::{moves_on, rises, pass_positions_stay, holder_unaffected};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::pool::{cache_holder, PagePool};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{
    lemma_same_slots_facts, lemma_same_slots_itself, same_slots, same_states, stays_cached,
    units_stand, ways::lemma_but_twice,
};
use coral_memory_pools::request_slots::Stores;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::{
    gone, has_cells, lemma_none_left, lemma_page_emptied, none_too_early, of_page, window_cells,
    PagedChain,
};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_is_ordered, lemma_div_multiples_vanish, lemma_div_pos_is_pos,
        lemma_fundamental_div_mod,
    },
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_is_distributive_sub_other_way, lemma_mul_strict_inequality,
        lemma_mul_strictly_positive,
    },
};
use vstd::prelude::*;

verus! {

/// The prefix cache has no page and no state.
#[verifier::opaque]
pub open spec fn none_cached(s: Stores, us: Option<RecurrentStatePool>) -> bool {
    &&& forall|e: int, p: int|
        0 <= e < s.count() && 0 <= p < s.store(e).pool().pages() ==> !(#[trigger] s.store(
            e,
        ).pool().owner(p)).holders().contains(cache_holder())
    &&& us matches Some(u) ==> forall|n: nat| !#[trigger] u.claimed(n)
}

/// In new stores the cache has none: each page is free or reserved.
pub(super) proof fn lemma_new_cached(s: Stores, us: Option<RecurrentStatePool>)
    requires
        forall|e: int, p: int|
            0 <= e < s.count() && 0 <= p < s.store(e).pool().pages() ==> (#[trigger] s.store(
                e,
            ).pool().owner(p)) is Free || s.store(e).pool().owner(p) is Reserved,
        us matches Some(u) ==> forall|n: nat| !#[trigger] u.claimed(n),
    ensures
        none_cached(s, us),
{
    reveal(none_cached);
}

/// Every page of `list` is one of the prefix cache's.
#[verifier::opaque]
pub open spec fn all_cached(p: PagePool, list: Seq<u32>) -> bool {
    forall|i: int|
        0 <= i < list.len() ==> list[i] < p.pages() && p.owner(
            #[trigger] list[i] as int,
        ).holders().contains(cache_holder())
}

/// The cache has no state that it did not have before.
#[verifier::opaque]
pub open spec fn claims_stay(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
) -> bool {
    match (was, now) {
        (Some(a), Some(b)) => forall|n: nat| #[trigger] b.claimed(n) ==> a.claimed(n),
        (None, None) => true,
        _ => false,
    }
}

/// **A list of pages that the cache holds still holds the same steps.**
#[verifier::opaque]
pub open spec fn cached_cells_stay(was: RequestSlotPages, now: RequestSlotPages) -> bool {
    forall|e: int, list: Seq<u32>, chain: Seq<StepId>, done: int|
        #![trigger has_cells(now.log().held, e, now.sizes()[e] as int, list, chain, done)]
        0 <= e < was.stores().count() && has_cells(
            was.log().held,
            e,
            was.sizes()[e] as int,
            list,
            chain,
            done,
        ) && all_cached(was.stores().store(e).pool(), list) ==> has_cells(
            now.log().held,
            e,
            now.sizes()[e] as int,
            list,
            chain,
            done,
        )
}

/// Pages that were the cache's are so still.
proof fn lemma_all_cached(a: PagePool, b: PagePool, list: Seq<u32>)
    requires
        holder_unaffected(a, b, cache_holder()) && all_cached(a, list),
    ensures
        all_cached(b, list),
{
    reveal(holder_unaffected);
    reveal(all_cached);
}

/// If the same states are offered, the cache has claimed no new one.
pub proof fn lemma_claims_stay(was: Option<RecurrentStatePool>, now: Option<RecurrentStatePool>)
    requires
        was == now || was is Some && now is Some && same_states(was, now),
    ensures
        claims_stay(was, now),
{
    reveal(claims_stay);
    reveal(RecurrentStatePool::same_offers);
}

/// It holds of stores whose pages kept their holders.
pub(super) proof fn lemma_owners_cached(was: Stores, now: Stores)
    requires
        now.count() == was.count(),
        forall|e: int|
            0 <= e < was.count() ==> rises(was.store(e).pool(), (#[trigger] now.store(e)).pool()),
        forall|e: int, p: int|
            0 <= e < was.count() && 0 <= p < was.store(e).pool().pages() ==> #[trigger] now.store(
                e,
            ).pool().owner(p) == was.store(e).pool().owner(p),
    ensures
        stays_cached(was, now),
{
    reveal(stays_cached);
    assert forall|e: int| 0 <= e < was.count() implies holder_unaffected(
        was.store(e).pool(),
        (#[trigger] now.store(e)).pool(),
        cache_holder(),
    ) by {
        reveal(holder_unaffected);
        reveal(moves_on);
        assert(moves_on(was.store(e).pool(), now.store(e).pool()));
    }
}

/// The same stores.
pub proof fn lemma_same_cached(was: Stores, now: Stores)
    requires
        now.count() == was.count() && forall|e: int|
            0 <= e < was.count() ==> #[trigger] now.store(e) == was.store(e),
    ensures
        stays_cached(was, now),
{
    reveal(stays_cached);
    reveal(holder_unaffected);
}

impl RequestSlotPages {
    /// **What the prefix cache rests on is as it was**: it holds the same pages in each store,
    /// these hold the same steps, and it has no state that it did not have before.
    #[verifier::opaque]
    pub open spec fn keeps_cache(self, was: RequestSlotPages) -> bool {
        &&& stays_cached(was.stores(), self.stores()) && self.sizes() == was.sizes()
            && self.same_read_windows(was)
        &&& cached_cells_stay(was, self)
        &&& claims_stay(was.units(), self.units())
    }

    /// The prefix cache has nothing here.
    // verus-lint: allow(no-new-open-spec): one word for `none_cached` of the request slots' stores
    pub open spec fn nothing_cached(self) -> bool {
        none_cached(self.stores(), self.units())
    }

    /// It still has nothing after a call that is not one of its own.
    pub proof fn lemma_nothing_kept(self, was: RequestSlotPages)
        requires
            was.nothing_cached() && self.keeps_cache(was),
        ensures
            self.nothing_cached(),
    {
        reveal(none_cached);
        reveal(RequestSlotPages::keeps_cache);
        reveal(stays_cached);
        reveal(claims_stay);
        let (a, b) = (was.stores(), self.stores());
        assert forall|e: int, p: int|
            0 <= e < b.count() && 0 <= p < b.store(e).pool().pages() implies !(#[trigger] b.store(
            e,
        ).pool().owner(p)).holders().contains(cache_holder()) by {
            assert(holder_unaffected(a.store(e).pool(), b.store(e).pool(), cache_holder()));
            reveal(holder_unaffected);
            assert(!a.store(e).pool().owner(p).holders().contains(cache_holder()));
        }
    }

    /// **Whether a prefix cache can be built over these request slots**: the first store keeps
    /// every page and has cells, and steps read only the last positions of each other store, which
    /// has as many cells in a page. Returns the number of cells in a page, the number of those
    /// other stores, and how many of a request's last pages the longest window can reach.
    pub fn reusable_prefix_shape(&self) -> (r: Option<(usize, usize, usize)>)
        requires
            self.inv(),
        ensures
            r matches Some((n, near, back)) ==> {
                &&& self.stores().count() == 1 + near && self.sizes()[0] == n && 0 < n && self.back(
                    0,
                ) is None && 0 < back
                &&& forall|e: int|
                    1 <= e < self.stores().count() ==> self.store_window_within(e, back as int)
            },
    {
        let stores = self.cells.len();
        if stores == 0 || self.backs[0].is_some() || self.cells[0] == 0 {
            return None;
        }
        let n = self.cells[0];
        let mut back: usize = 1;
        let mut e: usize = 1;
        while e < stores
            invariant
                self.inv() && 1 <= e <= stores && stores == self.stores().count() && stores
                    == self.cells@.len() && stores == self.backs@.len() && self.sizes()[0] == n && 0
                    < n && 0 < back,
                forall|x: int| 1 <= x < e ==> self.store_window_within(x, back as int),
            decreases stores - e,
        {
            let b = self.backs[e]?;
            if self.cells[e] != n || b == 0 {
                return None;
            }
            let ghost had = back;
            let need = (b as usize - 1) / n;
            if back <= need {
                back = need + 1;
            }
            proof {
                lemma_fundamental_div_mod(b as int - 1, n as int);
                lemma_mul_is_commutative(n as int, need as int);
                lemma_mul_is_distributive_add_other_way(n as int, need as int, 1);
                lemma_mul_inequality(need as int + 1, back as int, n as int);
                assert forall|x: int| 1 <= x < e + 1 implies self.store_window_within(
                    x,
                    back as int,
                ) by {
                    if x < e {
                        assert(self.store_window_within(x, had as int));
                        lemma_mul_inequality(had as int, back as int, n as int);
                    }
                }
            }
            e += 1;
        }
        Some((n, stores - 1, back))
    }

    /// Store `e` has pages like the first store's, and no step reads it more than `back` pages
    /// back.
    // verus-lint: allow(no-new-open-spec): two numbers of one store
    pub open spec fn store_window_within(self, e: int, back: int) -> bool {
        self.sizes()[e] == self.sizes()[0] && (self.back(e) matches Some(b) && 0 < b <= back
            * self.sizes()[0])
    }

    /// Steps read each store as far back as before. No call changes that.
    // verus-lint: allow(no-new-open-spec): one equation
    pub open spec fn same_read_windows(self, was: RequestSlotPages) -> bool {
        self.all_backs() == was.all_backs()
    }

    /// What `same_read_windows` says.
    pub proof fn lemma_same_backs(self, was: RequestSlotPages)
        requires
            self.same_read_windows(was),
        ensures
            forall|e: int| #[trigger] self.back(e) == was.back(e),
    {
    }

    /// If nothing moved, `keeps_cache` holds.
    pub proof fn lemma_keeps_itself(self)
        ensures
            self.keeps_cache(self),
    {
        reveal(RequestSlotPages::keeps_cache);
        reveal(stays_cached);
        reveal(holder_unaffected);
        reveal(cached_cells_stay);
        reveal(claims_stay);
    }

    /// Two such moves, one after the other.
    pub proof fn lemma_keeps_twice(a: RequestSlotPages, b: RequestSlotPages, c: RequestSlotPages)
        requires
            b.keeps_cache(a) && c.keeps_cache(b),
        ensures
            c.keeps_cache(a),
    {
        reveal(RequestSlotPages::keeps_cache);
        reveal(stays_cached);
        reveal(claims_stay);
        assert(stays_cached(a.stores(), c.stores())) by {
            assert forall|e: int| 0 <= e < a.stores().count() implies holder_unaffected(
                a.stores().store(e).pool(),
                (#[trigger] c.stores().store(e)).pool(),
                cache_holder(),
            ) by {
                reveal(holder_unaffected);
                assert(holder_unaffected(
                    a.stores().store(e).pool(),
                    b.stores().store(e).pool(),
                    cache_holder(),
                ));
                assert(holder_unaffected(
                    b.stores().store(e).pool(),
                    c.stores().store(e).pool(),
                    cache_holder(),
                ));
            }
        }
        assert(cached_cells_stay(a, c)) by {
            reveal(cached_cells_stay);
            assert forall|e: int, list: Seq<u32>, chain: Seq<StepId>, done: int|
                #![trigger has_cells(c.log().held, e, c.sizes()[e] as int, list, chain, done)]
                0 <= e < a.stores().count() && has_cells(
                    a.log().held,
                    e,
                    a.sizes()[e] as int,
                    list,
                    chain,
                    done,
                ) && all_cached(a.stores().store(e).pool(), list) implies has_cells(
                c.log().held,
                e,
                c.sizes()[e] as int,
                list,
                chain,
                done,
            ) by {
                assert(holder_unaffected(
                    a.stores().store(e).pool(),
                    b.stores().store(e).pool(),
                    cache_holder(),
                ));
                lemma_all_cached(a.stores().store(e).pool(), b.stores().store(e).pool(), list);
                assert(has_cells(b.log().held, e, b.sizes()[e] as int, list, chain, done));
            }
        }
    }

    /// It holds after a move of the stores that leaves the cache's pages alone and touches no cell.
    pub proof fn lemma_keeps_by_log(self, was: RequestSlotPages)
        requires
            stays_cached(was.stores(), self.stores()) && self.sizes() == was.sizes() && self.log()
                == was.log() && self.same_read_windows(was),
            claims_stay(was.units(), self.units()),
        ensures
            self.keeps_cache(was),
    {
        reveal(RequestSlotPages::keeps_cache);
        reveal(cached_cells_stay);
    }

    /// It holds after a move that says nothing new of the cells, whatever the log says of units.
    pub proof fn lemma_keeps_beside_units(self, was: RequestSlotPages)
        requires
            stays_cached(was.stores(), self.stores()) && self.sizes() == was.sizes()
                && self.log().held == was.log().held && self.same_read_windows(was),
            claims_stay(was.units(), self.units()),
        ensures
            self.keeps_cache(was),
    {
        reveal(RequestSlotPages::keeps_cache);
        reveal(cached_cells_stay);
    }

    /// It holds after a move that leaves the kept pages' cells as they were
    /// (`RequestSlotPages::kept_stay`), when a record goes or steps are taken back. Each page of
    /// the cache is a kept one.
    pub proof fn lemma_keeps_by_kept(self, was: RequestSlotPages)
        requires
            was.inv() && self.kept_stay(was),
            stays_cached(was.stores(), self.stores()) && self.sizes() == was.sizes()
                && self.same_read_windows(was),
            claims_stay(was.units(), self.units()),
        ensures
            self.keeps_cache(was),
    {
        reveal(RequestSlotPages::kept_stay);
        self.lemma_kept_cached(was);
    }

    /// The same, whatever is in the units.
    pub(super) proof fn lemma_kept_cached(self, was: RequestSlotPages)
        requires
            was.stores.inv() && self.kept_stay(was),
            stays_cached(was.stores(), self.stores()) && self.sizes() == was.sizes()
                && self.same_read_windows(was),
            claims_stay(was.units(), self.units()),
        ensures
            self.keeps_cache(was),
    {
        reveal(RequestSlotPages::kept_stay);
        reveal(RequestSlotPages::keeps_cache);
        reveal(cached_cells_stay);
        assert forall|e: int, list: Seq<u32>, chain: Seq<StepId>, done: int|
            #![trigger has_cells(self.log().held, e, self.sizes()[e] as int, list, chain, done)]
            0 <= e < was.stores().count() && has_cells(
                was.log().held,
                e,
                was.sizes()[e] as int,
                list,
                chain,
                done,
            ) && all_cached(was.stores().store(e).pool(), list) implies has_cells(
            self.log().held,
            e,
            self.sizes()[e] as int,
            list,
            chain,
            done,
        ) by {
            reveal(all_cached);
            was.stores.lemma_records();
            assert forall|i: int| 0 <= i < list.len() implies was.stores().store(e).pool().owner(
                #[trigger] list[i] as int,
            ) is SharedPage by {
                was.stores.store(e).pool().lemma_cached_kept(list[i] as int);
            }
        }
    }

    /// Page `u` of store `d` was free and is emptied, so it was not the cache's.
    pub proof fn lemma_keeps_by_free(self, was: RequestSlotPages, d: int, u: u32)
        requires
            stays_cached(was.stores(), self.stores()) && self.sizes() == was.sizes()
                && self.same_read_windows(was),
            claims_stay(was.units(), self.units()),
            0 <= d < was.stores().count() && u < was.stores().store(d).pool().pages()
                && !was.stores().store(d).pool().owner(u as int).holders().contains(cache_holder()),
            self.log().held == was.log().emptied(of_page(d, u)).held,
        ensures
            self.keeps_cache(was),
    {
        reveal(RequestSlotPages::keeps_cache);
        reveal(cached_cells_stay);
        assert forall|e: int, list: Seq<u32>, chain: Seq<StepId>, done: int|
            #![trigger has_cells(self.log().held, e, self.sizes()[e] as int, list, chain, done)]
            0 <= e < was.stores().count() && has_cells(
                was.log().held,
                e,
                was.sizes()[e] as int,
                list,
                chain,
                done,
            ) && all_cached(was.stores().store(e).pool(), list) implies has_cells(
            self.log().held,
            e,
            self.sizes()[e] as int,
            list,
            chain,
            done,
        ) by {
            reveal(all_cached);
            if d == e && list.contains(u) {
                let i = choose|i: int| 0 <= i < list.len() && list[i] == u;
                assert(was.stores().store(e).pool().owner(list[i] as int).holders().contains(
                    cache_holder(),
                ));
            }
            lemma_page_emptied(
                was.log().held,
                u,
                d,
                PagedChain { g: e, size: was.sizes()[e] as int, list, chain, done },
            );
        }
    }

    /// **Lends the stores** to a call of the prefix cache. What came back is checked afterwards.
    pub fn lend(&mut self) -> (s: &mut Stores)
        ensures
            *s == old(self).stores() && final(self).over_stores(*old(self), *final(s))
                && final(self).stores() == *final(s),
            final(self).state_units() == old(self).state_units() && final(self).units() == old(
                self,
            ).units(),
    {
        &mut self.stores
    }

    /// The stores, to read.
    pub fn stores_now(&self) -> (s: &Stores)
        ensures
            *s == self.stores(),
    {
        &self.stores
    }

    /// With the same stores nothing has changed.
    pub proof fn lemma_over_same(self, was: RequestSlotPages)
        requires
            self.over_stores(was, was.stores()),
        ensures
            self == was,
    {
    }

    /// How many steps of the request in request slot `q` are judged. 0: the request slot has no
    /// holder.
    pub fn judged_step_count(&self, q: usize) -> (n: usize)
        requires
            self.inv(),
        ensures
            q < self.stores().request_slot_holders().len() ==> n == self.judged_to(q as int),
            q >= self.stores().request_slot_holders().len() ==> n == 0,
    {
        if q >= self.ran.len() {
            return 0;
        }
        assert(self.ran_right(self.ran@[q as int], q as int));
        self.ran[q].good
    }

    /// How many steps of the request in request slot `q` were submitted.
    pub fn steps_of(&self, q: usize) -> (n: usize)
        requires
            self.inv() && q < self.stores().request_slot_holders().len(),
        ensures
            n == self.chain(q as int).len(),
    {
        assert(self.ran_right(self.ran@[q as int], q as int));
        self.ran[q].steps
    }

    /// The number of step `j` of the request in request slot `q`, if it belongs to the last batched
    /// request there. `None`: it belongs to an earlier one, whose numbers nobody keeps.
    pub fn number_at(&self, q: usize, j: usize) -> (n: Option<u64>)
        requires
            self.inv() && q < self.stores().request_slot_holders().len(),
        ensures
            n matches Some(n) ==> j < self.chain(q as int).len() && self.chain(q as int)[j as int]
                == StepId(n as nat),
    {
        let r = self.ran[q];
        assert(self.ran_right(self.ran@[q as int], q as int));
        if j >= r.steps || j < r.steps - r.run {
            return None;
        }
        let less = (r.steps - 1 - j) as u64;
        assert(self.chains@[q as int][j as int].0 + (r.steps - 1 - j) == r.last);
        Some(r.last - less)
    }

    /// The open page of a request slot is the page of its first step that is not judged, unless a
    /// copy moved the request slot.
    pub proof fn lemma_open_is(self, e: int, q: int)
        requires
            self.inv() && 0 <= e < self.stores().count() && 0 <= q
                < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some && 0 < self.sizes()[e],
        ensures
            !self.moved(q) ==> {
                let (first, open, size) = (
                    self.first(e, q),
                    self.stores().request_slot_holders()[q]->0.first_open_pages[e],
                    self.sizes()[e] as int,
                );
                0 <= open && (first + open) * size <= self.judged_to(q) < (first + open + 1) * size
            },
    {
        assert(self.cells_right(e, q));
    }

    /// **The pages before a request slot's open one are full**, in each store of the steps that it
    /// has there.
    pub proof fn lemma_open_full(self, e: int, q: int)
        requires
            self.inv() && 0 <= e < self.stores().count() && 0 <= q
                < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some && 0 < self.sizes()[e]
                && self.chain(q).len() > 0,
        ensures
            0 <= self.stores().request_slot_holders()[q]->0.first_open_pages[e] && (self.first(e, q)
                + self.stores().request_slot_holders()[q]->0.first_open_pages[e]) * self.sizes()[e]
                <= self.filled(e, q) <= self.chain(q).len(),
    {
        assert(self.cells_right(e, q));
        assert(self.ran_right(self.ran@[q], q));
    }

    /// No more steps are judged than there are.
    pub proof fn lemma_judged(self, q: int)
        requires
            self.inv() && 0 <= q < self.stores().request_slot_holders().len(),
        ensures
            self.judged_to(q) <= self.chain(q).len(),
    {
        assert(self.good@[q] <= self.chains@[q].len());
    }

    /// The first page of a request slot, as the stores count it.
    pub proof fn lemma_first(self, e: int, q: int)
        requires
            self.stores().store(e).first(q) >= 0,
        ensures
            self.first(e, q) == self.stores().store(e).first(q),
    {
    }

    /// A request slot with a holder has an open page in each store.
    pub proof fn lemma_open_there(self, q: int)
        requires
            self.inv() && 0 <= q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some && self.stores().count() > 0,
        ensures
            self.stores().request_slot_holders()[q]->0.first_open_pages.len()
                == self.stores().count(),
    {
        assert(self.cells_right(0, q));
    }

    /// **After a call of the cache that names no request slot the request slots are as they were**
    /// (`RequestSlotPages::lend`: the stores alone moved).
    pub proof fn lemma_lent(self, was: RequestSlotPages)
        requires
            was.inv() && self.over_stores(was, self.stores()),
            self.stores().inv() && self.stores().unchanged_except(was.stores(), -1)
                && self.stores().request_slot_holders() == was.stores().request_slot_holders(),
            units_stand(was.units(), self.units(), -1),
        ensures
            self.inv() && self.same_sizes(was) && self.sizes() == was.sizes() && self.log()
                == was.log(),
            forall|x: int| #[trigger] self.chain(x) == was.chain(x),
            forall|x: int| #[trigger] self.judged_to(x) == was.judged_to(x),
            forall|e: int| #[trigger] self.back(e) == was.back(e),
            self.adds_no_state(was),
            self.same_read_windows(was),
    {
        was.lemma_units_ready();
        lemma_same_slots_itself(was.units());
        assert(self.over_both(was, self.stores(), self.state_units()));
        self.lemma_lent_both(was);
    }

    /// The same after `RequestSlotPages::lend_both`: the stores and the units moved, and no request
    /// slot got a unit or lost one (`same_slots`, which every units call that names no request slot
    /// says).
    pub proof fn lemma_lent_both(self, was: RequestSlotPages)
        requires
            was.inv() && self.over_both(was, self.stores(), self.state_units()),
            self.stores().inv() && self.stores().unchanged_except(was.stores(), -1)
                && self.stores().request_slot_holders() == was.stores().request_slot_holders(),
            self.state_units().inv() && units_stand(was.units(), self.units(), -1) && same_slots(
                was.units(),
                self.units(),
            ),
        ensures
            self.inv() && self.same_sizes(was) && self.sizes() == was.sizes() && self.log()
                == was.log(),
            forall|x: int| #[trigger] self.chain(x) == was.chain(x),
            forall|x: int| #[trigger] self.judged_to(x) == was.judged_to(x),
            forall|e: int| #[trigger] self.back(e) == was.back(e),
            self.adds_no_state(was),
            self.same_read_windows(was),
    {
        self.lemma_lent_form(was);
        self.lemma_same_sizes(was, -1, -1);
    }

    /// The same after `RequestSlotPages::lend_units`: the units alone moved.
    pub proof fn lemma_lent_units(self, was: RequestSlotPages)
        requires
            was.inv() && self.over_units(was, self.state_units()),
            self.state_units().inv() && units_stand(was.units(), self.units(), -1) && same_slots(
                was.units(),
                self.units(),
            ),
        ensures
            self.inv() && self.same_sizes(was) && self.sizes() == was.sizes() && self.log()
                == was.log(),
            forall|x: int| #[trigger] self.chain(x) == was.chain(x),
            forall|x: int| #[trigger] self.judged_to(x) == was.judged_to(x),
            forall|e: int| #[trigger] self.back(e) == was.back(e),
            self.adds_no_state(was),
            self.same_read_windows(was),
    {
        was.stores().lemma_itself_but(-1);
        assert(self.over_both(was, self.stores(), self.state_units()));
        self.lemma_lent_both(was);
    }

    /// The same without the positions that passes made, so it holds after a pass too.
    pub(super) proof fn lemma_lent_form(self, was: RequestSlotPages)
        requires
            was.inv() && self.over_both(was, self.stores(), self.state_units()),
            self.stores().inv() && self.stores().slots_unchanged_except(was.stores(), -1)
                && self.stores().request_slot_holders() == was.stores().request_slot_holders(),
            units_stand(was.units(), self.units(), -1) && same_slots(was.units(), self.units()),
        ensures
            self.inv() && self.same_form(was) && was.copy_holds().subset_of(self.copy_holds())
                && self.sizes() == was.sizes() && self.log() == was.log(),
            forall|x: int| #[trigger] self.chain(x) == was.chain(x),
            forall|x: int| #[trigger] self.judged_to(x) == was.judged_to(x),
            forall|e: int| #[trigger] self.back(e) == was.back(e),
            self.adds_no_state(was),
            self.same_read_windows(was),
    {
        self.lemma_no_state_stands(was, -1);
        self.lemma_same_form(was, -1, -1);
        self.lemma_unjudged_kept(was, -1);
        reveal(Stores::slots_unchanged_except);
        was.lemma_units_ready();
        lemma_pages_still_match(was.stores, self.stores, was.units());
        lemma_same_slots_facts(was.units(), self.units());
        lemma_units_still_match(self.stores, was.units(), self.units());
        self.lemma_ties_stay(was, -1);
        self.lemma_stamps_stay(was);
        self.lemma_only_copies_after_move(was, -1);
        self.numbers.lemma_same_lists(was.stores, self.stores);
        assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
            #[trigger] self.ran@[x],
            x,
        ) by {
            assert(was.ran_right(was.ran@[x], x));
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
        assert forall|e: int, x: int|
            0 <= e < self.stores.count() && 0 <= x
                < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
            e,
            x,
        ) by {
            assert(was.cells_right(e, x));
        }
    }

    /// **The request in request slot `q`, which ran nothing yet, goes on from the last of the
    /// `steps` steps `chain`.** Its pages are the cache's, and in each store they hold exactly
    /// these steps. All of them were judged for the request that ran them, so all are judged here.
    /// `was`: the request slots before their stores moved. `last`: the number of that step.
    ///
    /// `bare`: only the pages are there, and the state after the last step is not on the GPU. No
    /// batched request goes from there before a record brought the state
    /// ([`RequestSlotPages::launch_restore`]).
    pub fn begins(
        &mut self,
        q: usize,
        steps: usize,
        last: u64,
        bare: bool,
        Ghost(was): Ghost<RequestSlotPages>,
        Ghost(chain): Ghost<Seq<StepId>>,
    )
        requires
            was.inv() && old(self).over_both(was, old(self).stores(), old(self).state_units())
                && !was.follows_rounds(),
            // No copy is in flight for the request slot.
            !was.copy_in_flight(q as int),
            old(self).stores().inv() && old(self).stores().unchanged_except(was.stores(), q as int)
                && units_stand(was.units(), old(self).units(), q as int) && same_slots(
                was.units(),
                old(self).units(),
            ),
            q < was.stores().request_slot_holders().len()
                && was.stores().request_slot_holders()[q as int] is Some && was.chain(
                q as int,
            ).len() == 0,
            old(self).stores().request_slot_holders()[q as int] matches Some(s)
                && s.first_open_pages.len() == was.stores().count() && old(
                self,
            ).state_units().unjudged(q as int) == 0,
            0 < steps == chain.len() && chain.last().0 == last,
            // Where the model keeps states the request slot goes on from the one after that step
            // (`Stores::begin_state`).
            !bare ==> (old(self).units() matches Some(u) ==> u.prior_step(q as int) == Some(
                last as nat,
            )),
            forall|e: int|
                0 <= e < was.stores().count() && was.sizes()[e] == 0 ==> (#[trigger] old(
                    self,
                ).stores().store(e)).first(q as int) == was.stores().store(e).first(q as int),
            forall|e: int|
                0 <= e < was.stores().count() && 0 < was.sizes()[e] ==> #[trigger] was.goes_on_from(
                    old(self).stores(),
                    e,
                    q as int,
                    chain,
                ),
        ensures
            final(self).inv() && final(self).same_sizes(was) && final(self).sizes() == was.sizes()
                && final(self).log() == was.log(),
            final(self).stores() == old(self).stores() && final(self).state_units() == old(
                self,
            ).state_units(),
            forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() ==> #[trigger] final(self).chain(
                    x,
                ) == if x == q {
                    chain
                } else {
                    was.chain(x)
                },
            forall|x: int|
                0 <= x < was.stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == if x == q {
                    steps as nat
                } else {
                    was.judged_to(x)
                },
            forall|e: int| #[trigger] final(self).back(e) == was.back(e),
            final(self).adds_no_state(was),
            final(self).same_read_windows(was) && final(self).moved(q as int) == bare,
            forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).moved(x) == was.moved(x),
    {
        proof {
            assert(was.transfers_right(was.transfers@[q as int], q as int));
            self.lemma_no_state_stands(was, q as int);
            self.lemma_units_after_lend(was, q as int);
        }
        let stepped = self.ran[q].stepped;
        self.ran.set(
            q,
            RequestProgress {
                here: true,
                steps,
                last,
                good: steps,
                waits: 0,
                run: 0,
                before: 0,
                moved: bare,
                bare,
                out: false,
                stepped,
            },
        );
        self.ends.set(q, host_transfers::StepsThere::same(self.cells.len(), steps));
        proof {
            reveal(Stores::slots_unchanged_except);
        }
        self.numbers.moved_all(q, Ghost(was.stores), Ghost(self.stores));
        proof {
            self.lemma_same_sizes(was, q as int, q as int);
            reveal(Stores::slots_unchanged_except);
            self.chains@ = was.chains@.insert(q as int, chain);
            self.good@ = was.good@.update(q as int, steps as nat);
            self.lemma_unjudged_kept(was, q as int);
            lemma_same_slots_facts(was.units(), self.units());
            self.lemma_ties_stay(was, q as int);
            was.lemma_no_rounds(*self);
            self.lemma_stamps_stay(was);
            self.lemma_only_copies_after_move(was, q as int);
            self.lemma_ties_all(q as int);
            assert(was.ran_right(was.ran@[q as int], q as int));
            assert(self.state_units().unjudged(q as int) == 0);
            assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
                #[trigger] self.ran@[x],
                x,
            ) by {
                assert(was.ran_right(was.ran@[x], x));
                if x != q {
                    assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
                }
            }
            assert forall|x: int| 0 <= x < self.stores.request_slot_holders().len() implies covers(
                #[trigger] self.state_units().unjudged(x) as int,
                self.chains@[x].len() - self.good@[x],
            ) by {
                assert(covers(
                    was.state_units().unjudged(x) as int,
                    was.chains@[x].len() - was.good@[x],
                ));
                if x != q {
                    assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
                }
            }
            assert forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x
                    < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
                e,
                x,
            ) by {
                assert(was.cells_right(e, x));
                if x == q && 0 < self.sizes@[e] {
                    was.lemma_begun(*self, q as int, e);
                }
            }
            self.lemma_same_sizes(was, q as int, q as int);
        }
    }

    /// **Request slot `q`, which ran nothing, is empty again**: it got only some of the pages that
    /// it was to begin after, and gives them back. `was`: the request slots before their stores
    /// moved.
    pub fn undo_begin(&mut self, q: usize, Ghost(was): Ghost<RequestSlotPages>)
        requires
            was.inv() && old(self).over_both(was, old(self).stores(), old(self).state_units())
                && !was.follows_rounds(),
            // No copy is in flight for the request slot.
            !was.copy_in_flight(q as int),
            old(self).stores().inv() && old(self).stores().unchanged_except(was.stores(), q as int)
                && units_stand(was.units(), old(self).units(), q as int) && same_slots(
                was.units(),
                old(self).units(),
            ),
            old(self).stores().marks() == was.stores().marks(),
            q < was.stores().request_slot_holders().len()
                && was.stores().request_slot_holders()[q as int] is Some && was.chain(
                q as int,
            ).len() == 0 && old(self).stores().request_slot_holders()[q as int] is Some,
            0 < was.stores().count() && was.stores().store(0).list(q as int).len() == 0,
        ensures
            final(self).inv() && final(self).same_sizes(was) && final(self).sizes() == was.sizes()
                && final(self).log() == was.log(),
            final(self).stores().request_slot_holders()[q as int] is None
                && final(self).stores().marks() == was.stores().marks()
                && final(self).stores().last_invocations() == was.stores().last_invocations(),
            stays_cached(old(self).stores(), final(self).stores()) && claims_stay(
                old(self).units(),
                final(self).units(),
            ),
            final(self).stores().unchanged_except(old(self).stores(), q as int),
            forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() ==> #[trigger] final(self).chain(
                    x,
                ) == was.chain(x) && final(self).judged_to(x) == was.judged_to(x),
            forall|e: int| #[trigger] final(self).back(e) == was.back(e),
            final(self).adds_no_state(was),
            final(self).same_read_windows(was),
    {
        proof {
            assert(was.transfers_right(was.transfers@[q as int], q as int));
            self.lemma_units_after_lend(was, q as int);
            crate::request_cells::state_units::lemma_units_match_facts(self.stores, self.units());
            reveal(Stores::slots_unchanged_except);
            reveal(claims_stay);
            // A request slot without a page has none that waits.
            assert forall|i: int| 0 <= i < self.stores.marks().len() implies (
            #[trigger] self.stores.marks()[i]).request_slot != q by {
                was.stores.lemma_mark(i);
                assert(was.stores.may_wait(was.stores.marks()[i], 0));
            }
        }
        let ghost mid = self.stores;
        let ghost mid_units = self.units;
        self.stores.release_whole_request_slot(q);
        self.units.release(q);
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
            lemma_but_twice(was.stores, mid, self.stores, q as int, q as int);
            reveal(Stores::slots_unchanged_except);
        }
        self.numbers.moved_all(q, Ghost(was.stores), Ghost(self.stores));
        proof {
            lemma_units_twice(was.units(), mid_units.units(), self.units(), q as int);
            lemma_slot_moved((mid, mid_units.units()), (self.stores, self.units()), q as int);
            self.lemma_same_sizes(was, q as int, q as int);
            self.lemma_unjudged_kept(was, q as int);
            self.lemma_no_state_stands(was, q as int);
            self.lemma_ties_stay(was, q as int);
            was.lemma_no_rounds(*self);
            self.lemma_stamps_stay(was);
            self.lemma_only_copies_after_move(was, q as int);
            self.lemma_ties_all(q as int);
            assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
                #[trigger] self.ran@[x],
                x,
            ) by {
                assert(was.ran_right(was.ran@[x], x));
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
            assert forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x
                    < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
                e,
                x,
            ) by {
                assert(was.cells_right(e, x));
            }
        }
    }

    /// **In store `e` of `s` the list of request slot `q` holds the last of the steps `chain`, and
    /// no page is missing that a later step reads.** Page `first` of the text comes first in the
    /// list; it is 0 in a store that keeps every page.
    #[verifier::opaque]
    pub open spec fn goes_on_from(self, s: Stores, e: int, q: int, chain: Seq<StepId>) -> bool {
        let (first, list, size) = (s.store(e).first(q), s.store(e).list(q), self.sizes()[e] as int);
        &&& 0 <= first <= u32::MAX && s.request_slot_holders()[q]->0.first_open_pages[e]
            == list.len() && (first + list.len()) * size == chain.len()
        &&& window_cells(self.log().held, e, size, first as nat, list, chain, chain.len() as int)
            && none_too_early(first as nat, chain.len() as int, self.back(e), size)
    }

    /// This holds if the list has all pages of the steps.
    pub proof fn lemma_goes_on_whole(self, s: Stores, e: int, q: int, chain: Seq<StepId>)
        requires
            0 < self.sizes()[e] && s.store(e).first(q) == 0
                && s.request_slot_holders()[q]->0.first_open_pages[e] == s.store(e).list(q).len()
                && s.store(e).list(q).len() * self.sizes()[e] == chain.len(),
            has_cells(
                self.log().held,
                e,
                self.sizes()[e] as int,
                s.store(e).list(q),
                chain,
                chain.len() as int,
            ),
        ensures
            self.goes_on_from(s, e, q, chain),
    {
        reveal(RequestSlotPages::goes_on_from);
        let (size, good) = (self.sizes()[e] as int, chain.len() as int);
        lemma_none_left(self.log().held, e, size, s.store(e).list(q), chain, good);
        if let Some(b) = self.back(e) {
            if good > b {
                lemma_div_pos_is_pos(good - b as int, size);
            }
            assert(0 <= gone(good, b as int, size));
        }
    }

    /// It also holds if the list has only the last pages, as far back as the longest window
    /// reaches.
    pub proof fn lemma_resumes_windowed(
        self,
        s: Stores,
        e: int,
        q: int,
        chain: Seq<StepId>,
        n: int,
        back: int,
    )
        requires
            0 < self.sizes()[e] && self.sizes()[e] == self.sizes()[0] && self.store_window_within(
                e,
                back,
            ) && 0 <= n <= u32::MAX && 0 <= back,
            s.store(e).first(q) == (if n < back {
                0
            } else {
                n - back
            }) && s.request_slot_holders()[q]->0.first_open_pages[e] == s.store(e).list(q).len(),
            s.store(e).first(q) + s.store(e).list(q).len() == n && n * self.sizes()[e]
                == chain.len(),
            window_cells(
                self.log().held,
                e,
                self.sizes()[e] as int,
                s.store(e).first(q) as nat,
                s.store(e).list(q),
                chain,
                chain.len() as int,
            ),
        ensures
            self.goes_on_from(s, e, q, chain),
    {
        reveal(RequestSlotPages::goes_on_from);
        let (size, first, b) = (
            self.sizes()[e] as int,
            s.store(e).first(q) as int,
            self.back(e)->0 as int,
        );
        if n * size > b {
            if first > 0 {
                lemma_mul_is_distributive_sub_other_way(size, n, back);
                lemma_div_is_ordered((n - back) * size, n * size - b, size);
                lemma_mul_is_commutative(n - back, size);
                lemma_div_multiples_vanish(n - back, size);
            } else {
                lemma_div_pos_is_pos(n * size - b, size);
            }
        } else if first > 0 {
            lemma_mul_strict_inequality(back, n, size);
            assert(false);
        }
    }

    /// In store `e` the cells of the request slot that begins are right.
    proof fn lemma_begun(self, now: RequestSlotPages, q: int, e: int)
        requires
            self.inv() && 0 <= q < self.stores.request_slot_holders().len(),
            0 <= e < self.stores.count() && 0 < self.sizes@[e] && self.sizes == now.sizes
                && self.backs == now.backs && self.log == now.log && now.stores.count()
                == self.stores.count(),
            now.stores.request_slot_holders()[q] matches Some(s) && s.first_open_pages.len()
                == now.stores.count(),
            now.good@[q] == now.chains@[q].len() && self.goes_on_from(
                now.stores,
                e,
                q,
                now.chains@[q],
            ) && !now.out(q) && now.filled(e, q) == now.chains@[q].len(),
        ensures
            now.cells_right(e, q),
    {
        reveal(RequestSlotPages::goes_on_from);
        let (first, size, n) = (
            now.stores.store(e).first(q),
            self.sizes@[e] as int,
            now.stores.store(e).list(q).len() as int,
        );
        lemma_mul_is_distributive_add_other_way(size, first + n, 1);
    }
}

} // verus!
