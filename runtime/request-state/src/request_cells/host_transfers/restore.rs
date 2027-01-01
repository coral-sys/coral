//! **What comes back from the host's memory** (`RequestSlotPages::launch_restore`): exactly what
//! the request slot lacks, into its own places. None of it counts before the copy's end was seen.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::moved::CopiedPages;
#[cfg(verus_keep_ghost)]
use super::super::states_seen::{lemma_stamps_twice, stamps_rise};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    request_slots::{lemma_same_slots_facts, same_slots, units_stand},
    units::RecurrentStatePool,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_nonincreasing;

verus! {

/// **No two of the moves have the same place on the GPU.**
#[verifier::opaque]
pub open spec fn device_places_distinct(moves: Seq<KeptMove>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < moves.len() ==> (#[trigger] moves[i]).kind != (#[trigger] moves[j]).kind
            || moves[i].device_place != moves[j].device_place
}

/// One more move, whose place none of the others has.
proof fn lemma_apart_push(moves: Seq<KeptMove>, one: KeptMove)
    requires
        device_places_distinct(moves) && forall|j: int|
            0 <= j < moves.len() ==> (#[trigger] moves[j]).kind != one.kind || moves[j].device_place
                != one.device_place,
    ensures
        device_places_distinct(moves.push(one)),
{
    reveal(device_places_distinct);
    let all = moves.push(one);
    assert forall|i: int, j: int| 0 <= i < j < all.len() implies (#[trigger] all[i]).kind != (
    #[trigger] all[j]).kind || all[i].device_place != all[j].device_place by {
        assert(all[i] == moves[i]);
        if j < moves.len() {
            assert(all[j] == moves[j]);
        }
    }
}

/// The prefix cache holds place `p` of kind `k` in the host cache, so a value lies there.
// verus-lint: allow(no-new-open-spec): who holds one place
pub open spec fn in_host_cache(host_pools: HostCachePools, k: int, p: int) -> bool {
    host_pools.has(k, p) && host_pools.kinds()[k].owner(p).holders().contains(cache_holder())
}

impl RequestSlotPages {
    /// Checks whether a restore may go for request slot `q`, and lists what it brings: the device
    /// place of each value, from the request slot's own list, and its place in the host cache. The
    /// state's device place is not named yet.
    fn plan_restore_moves(
        &self,
        q: usize,
        b: &RestoreRequest<'_>,
        host_pools: &HostCachePools,
        moves: &mut Vec<KeptMove>,
    ) -> (r: Result<(), RestoreRefused>)
        requires
            self.inv() && host_pools.inv() && old(moves)@.len() == 0,
        ensures
            r is Ok ==> !self.failed_or_cancelled(q as int) && self.may_fill(q as int)
                && self.waits_for(q as int, *b) && self.restores_pages(
                *host_pools,
                q as int,
                *b.pages,
                final(moves)@,
            ) && (b.recurrent_state matches Some(p) ==> in_host_cache(
                *host_pools,
                self.stores().count() as int,
                p as int,
            )),
            r is Ok ==> device_places_distinct(final(moves)@) && forall|j: int|
                0 <= j < final(moves)@.len() ==> (#[trigger] final(moves)@[j]).kind
                    < self.stores().count(),
            r is Ok ==> self.places_for(q as int, *b.pages, b.steps as int) && self.own_places(
                q as int,
                final(moves)@,
            ) && (!b.more ==> self.all_there(q as int, *b.pages, b.steps as int)),
    {
        if q >= self.ran.len() {
            return Err(RestoreRefused::NotHere);
        }
        let r = self.ran[q];
        proof {
            assert(self.ran_right(r, q as int));
        }
        if !r.here || r.waits > 0 || r.stepped || r.out || b.steps == 0
            || self.transfers[q].failed_or_cancelled || r.moved && !r.bare || !r.bare && b.steps
            < r.steps {
            return Err(RestoreRefused::NotHere);
        }
        if !r.bare && b.steps == r.steps {
            return Err(RestoreRefused::Nothing);
        }
        // If the request slot's own unit has the state after a step of its own, the request already
        // ran here.

        if self.units.keeps_states() {
            proof {
                self.lemma_units_ready();
            }
            let w = self.units.read_next_unit_words(q);
            if w.has_prior_state && w.read_unit == w.write_unit {
                return Err(RestoreRefused::NotHere);
            }
        }
        proof {
            assert(self.ready(q as int) && self.may_fill(q as int));
        }
        let n = self.cells.len();
        if b.pages.rows() != n {
            return Err(
                RestoreRefused::Pages {
                    store: if b.pages.rows() < n {
                        b.pages.rows()
                    } else {
                        n
                    },
                },
            );
        }
        let (had, some) = self.had_of(q, b.pages)?;
        if had > b.steps {
            return Err(RestoreRefused::NotHere);
        }
        let mut e: usize = 0;
        proof {
            self.lemma_back_none(*host_pools, q as int, *b.pages, moves@);
        }
        while e < n
            invariant
                self.inv() && host_pools.inv() && e <= n == b.pages@.len() == self.stores.count()
                    == self.cells@.len() && self.ready(q as int) && self.may_fill(q as int) && 0
                    < b.steps && had == self.filled_before_copy(q as int, *b.pages) && had
                    <= b.steps && !self.failed_or_cancelled(q as int),
                some == (exists|x: int| Self::store_gets_page(*b.pages, x)) && forall|x: int|
                 #[trigger]
                    Self::store_gets_page(*b.pages, x) ==> self.filled(x, q as int) == had,
                !some && had < b.steps ==> forall|x: int|
                    0 <= x < e ==> #[trigger] self.sizes@[x] == 0,
                self.back_till(*host_pools, q as int, *b.pages, moves@, e as int, 0),
                forall|x: int|
                    0 <= x < e ==> #[trigger] self.lists_all(q as int, *b.pages, b.steps as int, x),
            decreases n - e,
        {
            assert(self.cells@[e as int] == self.sizes@[e as int]);
            // Where no page comes, no store may lack one: only a model that keeps nothing but
            // states can gain a step without a page.
            if !some && had < b.steps && self.cells[e] > 0 {
                return Err(RestoreRefused::Pages { store: e });
            }
            self.lacks_in(e, q, had, b, host_pools, moves)?;
            e += 1;
        }
        proof {
            self.lemma_back_all(*host_pools, q as int, *b.pages, moves@);
            assert(self.places_for(q as int, *b.pages, b.steps as int)) by {
                reveal(RequestSlotPages::places_for);
            }
            self.lemma_own_places(*host_pools, q as int, *b.pages, b.steps as int, moves@);
        }
        // The state goes with the steps: where one comes, the one after the last comes too.
        if !b.more {
            self.check_restore_completes(q, b)?;
        } else if moves.is_empty() {
            return Err(RestoreRefused::Nothing);
        }
        if (self.units.keeps_states() && !b.more) != b.recurrent_state.is_some()
            || !self.units.units_fit() || b.recurrent_state.is_some() && b.steps < r.steps {
            return Err(RestoreRefused::State);
        }
        if let Some(p) = b.recurrent_state {
            if !host_pools.cache_holds(n, p) {
                return Err(RestoreRefused::NotKept { kind: n, place: p });
            }
        }
        Ok(())
    }

    /// How many steps request slot `q` has where the pages come (`filled_before_copy`), and whether
    /// any page comes. Refused: two stores that get pages do not have the same number of steps.
    fn had_of(&self, q: usize, pages: &Ragged<u32>) -> (r: Result<(usize, bool), RestoreRefused>)
        requires
            self.inv() && q < self.stores().request_slot_holders().len() && pages@.len()
                == self.stores().count(),
        ensures
            r matches Ok(n) ==> n.0 == self.filled_before_copy(q as int, *pages) && n.1 == (exists|
                e: int,
            |
                Self::store_gets_page(*pages, e)) && forall|e: int| #[trigger]
                Self::store_gets_page(*pages, e) ==> self.filled(e, q as int) == n.0,
    {
        let mut had: Option<usize> = None;
        let mut e: usize = 0;
        while e < pages.rows()
            invariant
                self.inv() && q < self.stores().request_slot_holders().len() && e <= pages@.len()
                    == self.stores().count(),
                had is Some == (exists|x: int|
                    x < e && #[trigger] Self::store_gets_page(*pages, x)),
                had matches Some(n) ==> forall|x: int|
                    x < e && #[trigger] Self::store_gets_page(*pages, x) ==> self.filled(
                        x,
                        q as int,
                    ) == n,
            decreases pages@.len() - e,
        {
            if !pages.row(e).is_empty() {
                assert(Self::store_gets_page(*pages, e as int));
                let n = self.filled_of(e, q);
                if let Some(m) = had {
                    if m != n {
                        return Err(RestoreRefused::Pages { store: e });
                    }
                }
                had = Some(n);
            }
            e += 1;
        }
        assert(self.ran_right(self.ran@[q as int], q as int));
        match had {
            Some(n) => {
                proof {
                    self.lemma_had(q as int, *pages);
                }
                Ok((n, true))
            },
            None => {
                proof {
                    self.lemma_had(q as int, *pages);
                    assert(forall|x: int| #[trigger] Self::store_gets_page(*pages, x) ==> x < e);
                }
                Ok((self.ran[q].steps, false))
            },
        }
    }

    /// The same check for store `e`, which has `filled_before_copy` steps where the pages come.
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn lacks_in(
        &self,
        e: usize,
        q: usize,
        had: usize,
        b: &RestoreRequest<'_>,
        host_pools: &HostCachePools,
        moves: &mut Vec<KeptMove>,
    ) -> (r: Result<(), RestoreRefused>)
        requires
            self.inv() && host_pools.inv() && e < self.stores().count() == b.pages@.len() && q
                < self.stores().request_slot_holders().len() && self.ready(q as int) && 0 < b.steps,
            had == self.filled_before_copy(q as int, *b.pages) && (Self::store_gets_page(
                *b.pages,
                e as int,
            ) ==> self.filled(e as int, q as int) == had),
            self.back_till(*host_pools, q as int, *b.pages, old(moves)@, e as int, 0),
        ensures
            r is Ok ==> self.back_till(*host_pools, q as int, *b.pages, final(moves)@, e + 1, 0)
                && self.lists_all(q as int, *b.pages, b.steps as int, e as int),
    {
        let (to, pages) = (b.steps, b.pages);
        let (size, n) = (self.cells[e], pages.row(e).len());
        assert(size == self.sizes@[e as int]);
        // Such a store stays as it is.
        if n == 0 {
            proof {
                self.lemma_restored_store(*host_pools, q as int, *b.pages, moves@, e as int);
                reveal(RequestSlotPages::lists_all);
            }
            return Ok(());
        }
        // A store without cells keeps nothing. And no page is missing before a step that is there,
        // or after one in the middle of a page.

        if size == 0 || to <= had || had % size != 0 {
            return Err(RestoreRefused::Pages { store: e });
        }
        proof {
            lemma_div_nonincreasing(to - 1, size as int);
            lemma_fundamental_div_mod(to - 1, size as int);
            lemma_mod_bound(to - 1, size as int);
        }
        let (first, list) = (self.first_of(e, q) as usize, self.stores.pages_of(e, q));
        let (done, all) = (had / size, (to - 1) / size + 1);
        if all < done || n != all - done {
            return Err(RestoreRefused::Pages { store: e });
        }
        if done < first || all - first > list.len() {
            return Err(RestoreRefused::NoPlace { store: e });
        }
        proof {
            self.stores.lemma_request_slot(e as int, q as int);
            reveal(holds_pages);
            // The pages up to `all` have room for the steps up to `to`.
            lemma_mul_is_distributive_add_other_way(size as int, (to - 1) / size as int, 1);
            lemma_mul_is_commutative(size as int, (to - 1) / size as int);
            lemma_mul_inequality(all as int, first + list@.len(), size as int);
        }
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv() && host_pools.inv() && pages@ == b.pages@ && e < pages@.len()
                    == self.stores.count() && i <= n == pages@[e as int].len() && n == all - done
                    && first <= done && all - first <= list@.len(),
                list@ == self.stores.store(e as int).list(q as int) && list@.no_duplicates()
                    && first == self.first(e as int, q as int) && done == self.filled(
                    e as int,
                    q as int,
                ) / (self.sizes@[e as int] as int),
                self.back_till(*host_pools, q as int, *b.pages, moves@, e as int, i as int),
            decreases n - i,
        {
            let p = pages.row(e)[i];
            if !host_pools.cache_holds(e, p) {
                return Err(RestoreRefused::NotKept { kind: e, place: p });
            }
            let one = KeptMove { kind: e, device_place: list[done - first + i], host_place: p };
            proof {
                assert(one == self.page_restore(q as int, *b.pages, e as int, i as int));
                self.lemma_back_one(*host_pools, q as int, *b.pages, moves@, (e as int, i as int));
            }
            moves.push(one);
            i += 1;
        }
        proof {
            self.lemma_restored_store(*host_pools, q as int, *b.pages, moves@, e as int);
            self.lemma_lists_all(q as int, *b.pages, to as int, e as int);
        }
        Ok(())
    }

    /// How many steps request slot `q` has after a copy that brings those up to `steps`.
    // verus-lint: allow(no-new-open-spec): the greater of two numbers
    pub open spec fn steps_then(self, q: int, steps: int) -> int {
        if steps < self.chain(q).len() {
            self.chain(q).len() as int
        } else {
            steps
        }
    }

    /// **After the copy nothing is missing**: each store has all steps of the text, and no page
    /// that the next step reads has left it.
    #[verifier::opaque]
    pub open spec fn all_there(self, q: int, pages: Ragged<u32>, steps: int) -> bool {
        forall|e: int|
            0 <= e < self.stores().count() && 0 < #[trigger] self.sizes()[e] ==> {
                &&& (if Self::store_gets_page(pages, e) {
                    steps
                } else {
                    self.filled(e, q)
                }) == self.steps_then(q, steps)
                &&& none_too_early(
                    self.first(e, q),
                    self.steps_then(q, steps),
                    self.back(e),
                    self.sizes()[e] as int,
                )
            }
    }

    /// Whether `all_there` holds after this copy.
    #[allow(clippy::manual_checked_ops, reason = "a store without cells is asked for nothing, not only not divided")]
    fn check_restore_completes(&self, q: usize, b: &RestoreRequest<'_>) -> (r: Result<
        (),
        RestoreRefused,
    >)
        requires
            self.inv() && self.ready(q as int) && b.pages@.len() == self.stores().count(),
        ensures
            r is Ok ==> self.all_there(q as int, *b.pages, b.steps as int),
    {
        assert(self.ran_right(self.ran@[q as int], q as int));
        let had = self.ran[q].steps;
        let all = if b.steps < had {
            had
        } else {
            b.steps
        };
        let mut e: usize = 0;
        while e < self.cells.len()
            invariant
                self.inv() && self.ready(q as int) && e <= self.cells@.len()
                    == self.stores().count() == b.pages@.len() && all == self.steps_then(
                    q as int,
                    b.steps as int,
                ),
                forall|x: int|
                    0 <= x < e && 0 < #[trigger] self.sizes()[x] ==> {
                        &&& (if Self::store_gets_page(*b.pages, x) {
                            b.steps as int
                        } else {
                            self.filled(x, q as int)
                        }) == all
                        &&& none_too_early(
                            self.first(x, q as int),
                            all as int,
                            self.back(x),
                            self.sizes()[x] as int,
                        )
                    },
            decreases self.cells@.len() - e,
        {
            let size = self.cells[e];
            assert(size == self.sizes()[e as int]);
            if size > 0 {
                let there = if !b.pages.row(e).is_empty() {
                    b.steps
                } else {
                    self.filled_of(e, q)
                };
                if there != all {
                    return Err(RestoreRefused::Pages { store: e });
                }
                assert(self.cells_right(e as int, q as int));
                if let Some(back) = self.backs[e] {
                    let left = if all <= back as usize {
                        0
                    } else {
                        (all - back as usize) / size
                    };
                    if self.first_of(e, q) as usize > left {
                        return Err(RestoreRefused::NoPlace { store: e });
                    }
                }
            }
            e += 1;
        }
        proof {
            reveal(RequestSlotPages::all_there);
        }
        Ok(())
    }

    /// The number of pages that `lacks_in` checked is the number of missing pages.
    proof fn lemma_lists_all(self, q: int, pages: Ragged<u32>, steps: int, e: int)
        requires
            ({
                let (had, size, first) = (
                    self.filled(e, q),
                    self.sizes()[e] as int,
                    self.first(e, q) as int,
                );
                let all = (steps - 1) / size + 1;
                &&& 0 < size && 0 <= had < steps && had % size == 0 && first <= had / size && had
                    == self.filled_before_copy(q, pages)
                &&& pages@[e].len() == all - had / size && all <= first + self.stores().store(
                    e,
                ).list(q).len()
            }),
        ensures
            self.lists_all(q, pages, steps, e),
    {
        reveal(RequestSlotPages::lists_all);
        let (size, all) = (self.sizes()[e] as int, (steps - 1) / (self.sizes()[e] as int) + 1);
        lemma_fundamental_div_mod(steps - 1, size);
        lemma_mod_bound(steps - 1, size);
        lemma_mul_is_commutative(size, all - 1);
        lemma_mul_is_distributive_add_other_way(size, all - 1, 1);
        lemma_mul_inequality(
            all,
            (self.first(e, q) + self.stores().store(e).list(q).len()) as int,
            size,
        );
        assert(self.filled(e, q) / size + pages@[e].len() == all);
    }

    /// **Request slot `q` alone holds each page of the GPU that a move names**: neither another
    /// request slot nor the prefix cache does.
    #[verifier::opaque]
    pub open spec fn own_places(self, q: int, moves: Seq<KeptMove>) -> bool {
        forall|j: int|
            0 <= j < moves.len() && (#[trigger] moves[j]).kind < self.stores().count() ==> {
                let pool = self.stores().store(moves[j].kind as int).pool();
                moves[j].device_place < pool.pages() && pool.owner(moves[j].device_place as int)
                    == (PageOwner::SoleWriter {
                    holder: self.stores().request_slot_holders()[q]->0.holder_id,
                })
            }
    }

    /// This is true of the pages that come: they go after the steps that are there, and the pages
    /// that the request slot shares are full of such steps.
    proof fn lemma_own_places(
        self,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        steps: int,
        moves: Seq<KeptMove>,
    )
        requires
            self.inv() && self.ready(q) && self.places_for(q, pages, steps) && self.restores_pages(
                host_pools,
                q,
                pages,
                moves,
            ) && self.stores().count() <= usize::MAX,
        ensures
            self.own_places(q, moves),
    {
        reveal(RequestSlotPages::own_places);
        reveal(RequestSlotPages::restores_pages);
        reveal(RequestSlotPages::one_back);
        reveal(RequestSlotPages::places_for);
        reveal(RequestSlotPages::lists_all);
        assert forall|j: int|
            0 <= j < moves.len() && (#[trigger] moves[j]).kind < self.stores().count() implies ({
            let pool = self.stores().store(moves[j].kind as int).pool();
            moves[j].device_place < pool.pages() && pool.owner(moves[j].device_place as int) == (
            PageOwner::SoleWriter { holder: self.stores().request_slot_holders()[q]->0.holder_id })
        }) by {
            assert(self.one_back(host_pools, q, pages, moves[j]));
            let (e, i) = choose|e: int, i: int|
                0 <= e < pages@.len() && 0 <= i < pages@[e].len() && moves[j]
                    == #[trigger] self.page_restore(q, pages, e, i);
            self.stores.lemma_records();
            self.lemma_units_ready();
            assert(moves[j].kind == e);
            assert(self.lists_all(q, pages, steps, e));
            assert(self.cells_right(e, q));
            let (st, s, size, first, had) = (
                self.stores.store(e),
                self.stores.request_slot_holders()[q]->0,
                self.sizes()[e] as int,
                self.first(e, q) as int,
                self.filled(e, q),
            );
            self.stores.lemma_request_slot(e, q);
            lemma_div_nonincreasing(had, size);
            vstd::arithmetic::div_mod::lemma_div_is_ordered(
                (first + s.first_open_pages[e]) * size,
                had,
                size,
            );
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(
                first + s.first_open_pages[e],
                size,
            );
            lemma_mul_is_commutative(first + s.first_open_pages[e], size);
            self.stores.lemma_list_there(e, q, had / size - first + i);
            lemma_own(
                st.pool(),
                s.holder_id,
                st.list(q),
                s.first_open_pages[e],
                had / size - first + i,
            );
        }
    }

    /// The moves bring the first `i` pages that are named for store `e`, all pages of the stores
    /// before it, and nothing else.
    #[verifier::opaque]
    spec fn back_till(
        self,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        moves: Seq<KeptMove>,
        e: int,
        i: int,
    ) -> bool {
        &&& forall|j: int|
            0 <= j < moves.len() ==> self.one_back(host_pools, q, pages, #[trigger] moves[j])
        &&& forall|x: int, y: int|
            0 <= x < pages@.len() && 0 <= y < pages@[x].len() && (x < e || x == e && y < i)
                ==> moves.contains(#[trigger] self.page_restore(q, pages, x, y))
        &&& device_places_distinct(moves) && forall|j: int|
            0 <= j < moves.len() ==> self.goes_before(q, #[trigger] moves[j], e, i)
    }

    /// The place in the request slot's list of the first page that is missing in store `e`.
    spec fn lacks_from(self, q: int, e: int) -> int {
        self.filled(e, q) / (self.sizes()[e] as int) - self.first(e, q)
    }

    /// The move is for an earlier store, or for one of the first `i` missing pages of this one.
    spec fn goes_before(self, q: int, m: KeptMove, e: int, i: int) -> bool {
        m.kind < e || m.kind == e && exists|y: int|
            0 <= y < i && m.device_place == self.stores().store(e).list(q)[#[trigger] (
            self.lacks_from(q, e) + y)]
    }

    /// `back_till` holds at the start, with no move.
    proof fn lemma_back_none(
        self,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        moves: Seq<KeptMove>,
    )
        requires
            moves.len() == 0,
        ensures
            self.back_till(host_pools, q, pages, moves, 0, 0),
    {
        reveal(RequestSlotPages::back_till);
        reveal(device_places_distinct);
    }

    /// It holds after one more move. `at`: its store, and its place among the pages named for that
    /// store.
    proof fn lemma_back_one(
        self,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        moves: Seq<KeptMove>,
        at: (int, int),
    )
        requires
            self.back_till(host_pools, q, pages, moves, at.0, at.1) && 0 <= at.0 < pages@.len()
                && at.0 <= usize::MAX && 0 <= at.1 < pages@[at.0].len() && in_host_cache(
                host_pools,
                at.0,
                pages@[at.0][at.1] as int,
            ),
            0 <= self.lacks_from(q, at.0) && self.lacks_from(q, at.0) + at.1 < self.stores().store(
                at.0,
            ).list(q).len() && self.stores().store(at.0).list(q).no_duplicates(),
        ensures
            self.back_till(
                host_pools,
                q,
                pages,
                moves.push(self.page_restore(q, pages, at.0, at.1)),
                at.0,
                at.1 + 1,
            ),
    {
        reveal(RequestSlotPages::back_till);
        reveal(RequestSlotPages::one_back);
        let one = self.page_restore(q, pages, at.0, at.1);
        let all = moves.push(one);
        assert(all[moves.len() as int] == one);
        let (h, list) = (self.lacks_from(q, at.0), self.stores().store(at.0).list(q));
        assert(one.device_place == list[h + at.1]);
        assert forall|j: int| 0 <= j < moves.len() implies (#[trigger] moves[j]).kind != one.kind
            || moves[j].device_place != one.device_place by {
            assert(self.goes_before(q, moves[j], at.0, at.1));
            if moves[j].kind == at.0 {
                let y = choose|y: int|
                    0 <= y < at.1 && moves[j].device_place == list[#[trigger] (h + y)];
                assert(list[h + y] != list[h + at.1]);
            }
        }
        lemma_apart_push(moves, one);
        assert forall|j: int| 0 <= j < all.len() implies self.goes_before(
            q,
            #[trigger] all[j],
            at.0,
            at.1 + 1,
        ) by {
            if j < moves.len() {
                assert(all[j] == moves[j]);
                assert(self.goes_before(q, moves[j], at.0, at.1));
                if moves[j].kind == at.0 {
                    let y = choose|y: int|
                        0 <= y < at.1 && moves[j].device_place == list[#[trigger] (h + y)];
                    assert(all[j].device_place == list[h + y]);
                }
            } else {
                assert(all[j].device_place == list[h + at.1]);
            }
        }
        assert(self.one_back(host_pools, q, pages, one));
        assert forall|j: int| 0 <= j < all.len() implies self.one_back(
            host_pools,
            q,
            pages,
            #[trigger] all[j],
        ) by {
            if j < moves.len() {
                assert(all[j] == moves[j]);
            }
        }
        assert forall|x: int, y: int|
            0 <= x < pages@.len() && 0 <= y < pages@[x].len() && (x < at.0 || x == at.0 && y < at.1
                + 1) implies all.contains(#[trigger] self.page_restore(q, pages, x, y)) by {
            if x < at.0 || y < at.1 {
                let m = self.page_restore(q, pages, x, y);
                let j = choose|j: int| 0 <= j < moves.len() && moves[j] == m;
                assert(all[j] == m);
            }
        }
    }

    /// It holds at the end of a store.
    proof fn lemma_restored_store(
        self,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        moves: Seq<KeptMove>,
        e: int,
    )
        requires
            0 <= e < pages@.len() && self.back_till(
                host_pools,
                q,
                pages,
                moves,
                e,
                pages@[e].len() as int,
            ),
        ensures
            self.back_till(host_pools, q, pages, moves, e + 1, 0),
    {
        reveal(RequestSlotPages::back_till);
        assert forall|j: int| 0 <= j < moves.len() implies self.goes_before(
            q,
            #[trigger] moves[j],
            e + 1,
            0,
        ) by {
            assert(self.goes_before(q, moves[j], e, pages@[e].len() as int));
        }
    }

    /// At the end it says that all named pages come.
    proof fn lemma_back_all(
        self,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        moves: Seq<KeptMove>,
    )
        requires
            self.back_till(host_pools, q, pages, moves, pages@.len() as int, 0),
        ensures
            self.restores_pages(host_pools, q, pages, moves) && device_places_distinct(moves)
                && forall|j: int|
                0 <= j < moves.len() ==> (#[trigger] moves[j]).kind < pages@.len(),
    {
        reveal(RequestSlotPages::back_till);
        assert forall|j: int| 0 <= j < moves.len() implies (#[trigger] moves[j]).kind
            < pages@.len() by {
            assert(self.goes_before(q, moves[j], pages@.len() as int, 0));
        }
        reveal(RequestSlotPages::restores_pages);
    }

    /// Request slot `q` has a holder, waits for no verdict, is not held for a copy out, and has no
    /// state in its own unit.
    spec fn ready(self, q: int) -> bool {
        &&& 0 <= q < self.stores.request_slot_holders().len()
            && self.stores.request_slot_holders()[q] is Some && self.state_units().unjudged(q) == 0
            && !self.out(q)
        &&& self.units() matches Some(u) ==> u.prior_step(q) is None || u.next_unit_words(
            q,
        ).read_unit != u.next_unit_words(q).write_unit
    }

    /// No record in flight uses the unit of such a request slot.
    proof fn lemma_unit_rests(self, q: int)
        requires
            self.inv() && self.ready(q) && self.units() is Some,
        ensures
            self.settled_unit((self.units()->0).next_unit_words(q).write_unit as int),
    {
        reveal(RequestSlotPages::settled_unit);
        self.stores.lemma_records();
        self.lemma_units_ready();
        (self.units()->0).lemma_own_rests(q);
    }

    /// The request slot may get what `b` names: nothing runs there meanwhile, and its unit has no
    /// state of its own. A state comes after all of its steps.
    spec fn waits_for(self, q: int, b: RestoreRequest<'_>) -> bool {
        &&& self.ready(q) && (self.units() matches Some(u) ==> u.units() <= u32::MAX)
        &&& 0 < b.steps && b.pages@.len() == self.stores.count() && b.recurrent_state is Some == (
        self.units() is Some && !b.more) && (b.recurrent_state is Some ==> self.chains@[q].len()
            <= b.steps)
    }

    /// The move for page `i` of those that `pages` names for store `e`. It goes into the request
    /// slot's list there, `i` places after the pages that hold its steps (`filled`).
    // verus-lint: allow(no-new-open-spec): one move by its parts
    pub open spec fn page_restore(self, q: int, pages: Ragged<u32>, e: int, i: int) -> KeptMove {
        KeptMove {
            kind: e as usize,
            device_place: self.stores().store(e).list(q)[self.filled(e, q) / (
            self.sizes()[e] as int) - self.first(e, q) + i],
            host_place: pages@[e][i],
        }
    }

    /// **The page that such a move names exists in the store**: the request slot has a place for
    /// each page that comes.
    pub proof fn lemma_restore_place_exists(
        self,
        q: int,
        pages: Ragged<u32>,
        e: int,
        i: int,
        steps: int,
    )
        requires
            self.inv() && self.places_for(q, pages, steps) && 0 <= q
                < self.stores().request_slot_holders().len(),
            0 <= e < pages@.len() && 0 <= i < pages@[e].len(),
        ensures
            self.page_restore(q, pages, e, i).device_place < self.stores().store(e).pool().pages(),
    {
        self.lemma_parts();
        reveal(RequestSlotPages::places_for);
        assert(self.lists_all(q, pages, steps, e));
        reveal(RequestSlotPages::lists_all);
        self.stores().lemma_list_there(
            e,
            q,
            self.filled(e, q) / (self.sizes()[e] as int) - self.first(e, q) + i,
        );
    }

    /// Move `m` is one of these, and the prefix cache holds its place in the host cache.
    #[verifier::opaque]
    pub open spec fn one_back(
        self,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        m: KeptMove,
    ) -> bool {
        &&& in_host_cache(host_pools, m.kind as int, m.host_place as int)
        &&& exists|e: int, i: int|
            0 <= e < pages@.len() && 0 <= i < pages@[e].len() && m == #[trigger] self.page_restore(
                q,
                pages,
                e,
                i,
            )
    }

    /// **The moves bring the pages that `pages` names, each into its own place of request slot `q`,
    /// and nothing else.** `self`: the request slots before the copy went.
    #[verifier::opaque]
    pub open spec fn restores_pages(
        self,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        moves: Seq<KeptMove>,
    ) -> bool {
        &&& forall|j: int|
            0 <= j < moves.len() ==> self.one_back(host_pools, q, pages, #[trigger] moves[j])
        &&& forall|e: int, i: int|
            0 <= e < pages@.len() && 0 <= i < pages@[e].len() ==> moves.contains(
                #[trigger] self.page_restore(q, pages, e, i),
            )
    }

    /// The state in place `p` of the host cache comes into the unit of request slot `q`, as the
    /// last move, and no record in flight uses the unit.
    // verus-lint: allow(no-new-open-spec): one move
    pub open spec fn state_restored(
        self,
        host_pools: HostCachePools,
        q: int,
        p: u32,
        moves: Seq<KeptMove>,
    ) -> bool {
        &&& moves.len() > 0 && self.units() is Some && in_host_cache(
            host_pools,
            self.stores().count() as int,
            p as int,
        )
        &&& self.settled_unit((self.units()->0).next_unit_words(q).write_unit as int)
        &&& moves.last() == (KeptMove {
            kind: self.stores().count() as usize,
            device_place: (self.units()->0).next_unit_words(q).write_unit as u32,
            host_place: p,
        })
    }

    /// **The named pages come, and the state, if one is named, comes into the request slot's own
    /// unit** (`state_restored`). The request slot has a place for each page (`places_for`), and no
    /// batched request went from there (`may_fill`). So of the records in flight only copies list a
    /// page that comes (`lemma_fills_own`), in whichever store it is.
    // verus-lint: allow(no-new-open-spec): the same with the state
    pub open spec fn restore_moves_match(
        self,
        host_pools: HostCachePools,
        q: int,
        b: RestoreRequest<'_>,
        moves: Seq<KeptMove>,
    ) -> bool {
        self.may_fill(q) && self.places_for(q, *b.pages, b.steps as int)
            && match b.recurrent_state {
            Some(p) => self.state_restored(host_pools, q, p, moves) && self.restores_pages(
                host_pools,
                q,
                *b.pages,
                moves.drop_last(),
            ),
            None => self.restores_pages(host_pools, q, *b.pages, moves),
        }
    }

    /// **Copy `copy` goes and brings the chat at request slot `q` back**, or a piece of what it
    /// lacks. `text` is what the chat took in, and `b.steps` how many of its steps lie afterwards
    /// in the request slot's pages of each store that gets some. The copy brings just what the
    /// request slot lacks there up to that step: the pages after those that it has, and with the
    /// last piece the state after the last step. They go into the request slot's own places, which
    /// `moves` names. A store for which `b.pages` names nothing stays as it was: each store has a
    /// count of its own (`filled`), and the last piece goes only once every store has all.
    ///
    /// **No batched request goes from the request slot before the end of its last copy was seen**
    /// (`RequestSlotPages::transfer_ended`). Until then the request slot keeps all its places, even
    /// if the request is given up.
    ///
    /// Before the call the request slot was given out, it begins after the pages that are on the
    /// GPU, and it has a page for each that is missing.
    ///
    /// `numbers`: each is above every one of its kind that went before.
    ///
    /// # Errors
    /// `RestoreRefused`. Nothing changed then, and `moves` is empty.
    pub fn launch_restore(
        &mut self,
        numbers: CopyNumbers,
        q: usize,
        b: &RestoreRequest<'_>,
        host_pools: &mut HostCachePools,
        moves: &mut Vec<KeptMove>,
        Ghost(text): Ghost<Seq<StepId>>,
    ) -> (r: Result<(), RestoreRefused>)
        requires
            old(self).inv() && old(host_pools).inv() && numbers.record > old(
                self,
            ).stores().last_invocations().0,
            forall|k: int|
                0 <= k < old(host_pools).kinds().len() ==> numbers.copy > (#[trigger] old(
                    host_pools,
                ).kinds()[k]).last_launched_invocation(),
            // The rest of the chat's own text, and the step that it stands after then.
            0 < b.steps <= text.len() && text[b.steps - 1].0 == b.last && forall|j: int|
                0 <= j < b.steps ==> (#[trigger] text[j]).0 <= u64::MAX,
            q < old(self).stores().request_slot_holders().len() ==> old(self).chain(
                q as int,
            ).is_prefix_of(text),
        ensures
            final(self).inv() && final(host_pools).inv(),
            r is Err ==> *final(self) == *old(self) && *final(host_pools) == *old(host_pools)
                && final(moves)@.len() == 0,
            r is Ok ==> q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).restore_moves_match(*old(host_pools), q as int, *b, final(moves)@),
            r is Ok ==> final(self).copies(q as int) == old(self).copies(q as int).push(
                numbers.copy,
            ),
            // **Each page that the record writes is held for the copy** until its end is told, and
            // no batched request goes from there.
            r is Ok ==> final(self).record_pages_held(numbers.copy, numbers.record - 1),
            // Until the last piece went the request slot is `bare`, and `transfer_ended` lets it
            // wait. Nothing more goes for a transfer that has failed.
            r is Ok ==> final(self).bare(q as int) == b.more && !old(self).failed_or_cancelled(
                q as int,
            ) && !final(self).failed_or_cancelled(q as int),
            r is Ok ==> forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).failed_or_cancelled(x) == old(
                    self,
                ).failed_or_cancelled(x),
            r is Ok ==> forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).copies(x) == old(self).copies(x),
            // No two values go to one place, and none goes to a page that anybody else holds.
            r is Ok ==> device_places_distinct(final(moves)@) && old(self).own_places(
                q as int,
                final(moves)@,
            ),
            // The record has its entry in the log, also if only the state comes. The places in the
            // host cache keep their holders.
            r is Ok ==> final(self).restore_logged(
                *old(self),
                q as int,
                *b.pages,
                text,
                b.steps as int,
                numbers.record,
            ) && final(self).log().taken.len() == numbers.record,
            r is Ok ==> forall|k: int, p: int|
                old(host_pools).has(k, p) ==> #[trigger] final(host_pools).kinds()[k].owner(p)
                    == old(host_pools).kinds()[k].owner(p),
            // The next copy's number has to be above this one.
            r is Ok ==> final(host_pools).kinds().len() == old(host_pools).kinds().len(),
            r is Ok ==> forall|k: int|
                0 <= k < old(host_pools).kinds().len() ==> (
                #[trigger] final(host_pools).kinds()[k]).last_launched_invocation() == numbers.copy
                    && final(host_pools).kinds()[k].pages() == old(host_pools).kinds()[k].pages(),
            r is Ok ==> final(self).chain(q as int) == text.take(
                old(self).steps_then(q as int, b.steps as int),
            ) && final(self).moved(q as int) && final(self).copy_in_flight(q as int),
            // Each store by itself: those that got something have the steps up to there, and the
            // others what they had.
            r is Ok ==> forall|e: int|
                0 <= e < old(self).stores().count() && 0 < old(self).sizes()[e]
                    ==> #[trigger] final(self).filled(e, q as int) == if Self::store_gets_page(
                    *b.pages,
                    e,
                ) {
                    b.steps as int
                } else {
                    old(self).filled(e, q as int)
                },
            r is Ok ==> forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).list(x) == old(self).stores().store(e).list(x) && final(self).stores().store(
                    e,
                ).first(x) == old(self).stores().store(e).first(x),
            r is Ok ==> final(self).stores().last_invocations() == (
                numbers.record as nat,
                old(self).stores().last_invocations().1,
            ) && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders(),
            r is Ok ==> final(self).keeps_cache(*old(self)) && final(self).same_sizes(*old(self))
                && final(self).stores().marks() == old(self).stores().marks(),
            // No state came but the one that is named, into the request slot's own unit.
            r is Ok && b.recurrent_state is None ==> final(self).adds_no_state(*old(self)),
            r is Ok && b.recurrent_state is Some ==> final(self).one_state_came(
                *old(self),
                q as int,
                b.last as nat,
            ),
            // And that unit is held for the copy as the pages are.
            r is Ok && b.recurrent_state is Some ==> final(moves)@.len() > 0
                && final(self).copy_holds().contains(
                CopyHold {
                    copy: numbers.copy,
                    store: -1,
                    page: final(moves)@.last().device_place,
                    alone: true,
                },
            ),
            r is Ok ==> forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            r is Ok ==> forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            r is Ok ==> forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
    {
        moves.clear();
        proof {
            assert(moves@ =~= Seq::<KeptMove>::empty());
        }
        // No copy goes for request slots that follow rounds.
        if self.by_round {
            return Err(RestoreRefused::NotHere);
        }
        if let Err(why) = self.plan_restore_moves(q, b, host_pools, moves) {
            moves.clear();
            assert(moves@ =~= Seq::<KeptMove>::empty());
            return Err(why);
        }
        let ghost was = *self;
        let ghost its = moves@;
        proof {
            if b.recurrent_state is Some {
                was.lemma_unit_rests(q as int);
            }
        }
        host_pools.launch_copy(numbers.copy);
        self.restore(numbers.record, q, b, moves, Ghost(text));
        let ghost whole = *self;
        self.notes_copy(q, numbers.copy);
        proof {
            Self::lemma_keeps_twice(was, whole, *self);
            Self::lemma_sizes_twice(was, whole, *self);
            assert(b.recurrent_state is Some ==> moves@.drop_last() =~= its);
            assert(self.restore_logged(
                was,
                q as int,
                *b.pages,
                text,
                b.steps as int,
                numbers.record,
            )) by {
                reveal(RequestSlotPages::restore_logged);
            }
            assert(self.copies(q as int)[was.copies(q as int).len() as int] == numbers.copy);
            self.lemma_record_pages_held(
                was,
                numbers.copy,
                CopiedPages { q: q as int, pages: *b.pages, text, steps: b.steps as int },
                numbers.record,
            );
            assert(!was.failed_or_cancelled(q as int) && whole.failed_or_cancelled(q as int)
                == was.failed_or_cancelled(q as int) && whole.copies(q as int) == was.copies(
                q as int,
            ));
            assert forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x
                    != q implies #[trigger] self.failed_or_cancelled(x) == was.failed_or_cancelled(
                x,
            ) by {
                assert(whole.failed_or_cancelled(x) == was.failed_or_cancelled(x));
            }
            assert forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x
                    != q implies #[trigger] self.copies(x) == was.copies(x) by {
                assert(whole.copies(x) == was.copies(x));
            }
            if b.recurrent_state is Some {
                reveal(RequestSlotPages::one_state_came);
                assert(whole.one_state_came(was, q as int, b.last as nat));
                self.stores.lemma_records();
                crate::request_cells::state_units::lemma_units_match_facts(
                    self.stores,
                    self.units(),
                );
                self.lemma_hold_unit(numbers.copy, q as int, moves@.last().device_place, true);
            }
            assert forall|e: int|
                0 <= e < was.stores().count() && 0 < was.sizes()[e] implies #[trigger] self.filled(
                e,
                q as int,
            ) == if Self::store_gets_page(*b.pages, e) {
                b.steps as int
            } else {
                was.filled(e, q as int)
            } by {
                assert(self.filled(e, q as int) == whole.filled(e, q as int));
            }
            assert forall|x: int|
                0 <= x
                    < was.stores().request_slot_holders().len() implies #[trigger] self.judged_to(x)
                == was.judged_to(x) by {
                assert(whole.judged_to(x) == was.judged_to(x));
            }
            assert forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x
                    != q implies #[trigger] self.chain(x) == was.chain(x) by {
                assert(whole.chain(x) == was.chain(x));
            }
            assert forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x
                    != q implies #[trigger] self.moved(x) == was.moved(x) by {
                assert(whole.moved(x) == was.moved(x));
            }
        }
        Ok(())
    }

    /// Makes what copy `record` brings the request slot's: the pages, then the state. After the
    /// last piece nothing is missing. That a copy is in flight for them is not noted yet
    /// (`notes_copy`). `moves` has the moves of the pages, and gets the state's.
    fn restore(
        &mut self,
        record: u64,
        q: usize,
        b: &RestoreRequest<'_>,
        moves: &mut Vec<KeptMove>,
        Ghost(text): Ghost<Seq<StepId>>,
    )
        requires
            old(self).inv() && !old(self).by_round && record > old(
                self,
            ).stores().last_invocations().0 && q < old(self).stores().request_slot_holders().len(),
            0 < b.steps <= text.len() && text[b.steps - 1].0 == b.last && forall|j: int|
                0 <= j < b.steps ==> (#[trigger] text[j]).0 <= u64::MAX,
            old(self).chain(q as int).is_prefix_of(text) && old(self).waits_for(q as int, *b)
                && old(self).places_for(q as int, *b.pages, b.steps as int),
            !b.more ==> old(self).all_there(q as int, *b.pages, b.steps as int),
            device_places_distinct(old(moves)@) && old(self).own_places(q as int, old(moves)@)
                && forall|j: int|
                0 <= j < old(moves)@.len() ==> (#[trigger] old(moves)@[j]).kind < old(
                    self,
                ).stores().count(),
        ensures
            final(self).inv() && final(self).moved(q as int) && final(self).bare(q as int) == b.more
                && !final(self).out(q as int),
            match b.recurrent_state {
                Some(p) => old(self).units() is Some && final(moves)@ == old(moves)@.push(
                    KeptMove {
                        kind: old(self).stores().count() as usize,
                        device_place: (old(self).units()->0).next_unit_words(
                            q as int,
                        ).write_unit as u32,
                        host_place: p,
                    },
                ),
                None => final(moves)@ == old(moves)@,
            },
            device_places_distinct(final(moves)@) && old(self).own_places(q as int, final(moves)@),
            final(self).restore_logged(*old(self), q as int, *b.pages, text, b.steps as int, record)
                && final(self).log().taken.len() == record,
            forall|x: int| #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int| #[trigger]
                final(self).failed_or_cancelled(x) == old(self).failed_or_cancelled(x),
            final(self).chain(q as int) == text.take(
                old(self).steps_then(q as int, b.steps as int),
            ),
            forall|e: int|
                0 <= e < old(self).stores().count() && 0 < old(self).sizes()[e]
                    ==> #[trigger] final(self).filled(e, q as int) == if Self::store_gets_page(
                    *b.pages,
                    e,
                ) {
                    b.steps as int
                } else {
                    old(self).filled(e, q as int)
                },
            forall|e: int, x: int|
                0 <= e < old(self).stores().count() && 0 <= x < old(
                    self,
                ).stores().request_slot_holders().len() ==> #[trigger] final(self).stores().store(
                    e,
                ).list(x) == old(self).stores().store(e).list(x) && final(self).stores().store(
                    e,
                ).first(x) == old(self).stores().store(e).first(x),
            final(self).stores().last_invocations() == (
                record as nat,
                old(self).stores().last_invocations().1,
            ) && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders(),
            final(self).keeps_cache(*old(self)) && final(self).same_sizes(*old(self))
                && final(self).stores().marks() == old(self).stores().marks(),
            b.recurrent_state is None ==> final(self).adds_no_state(*old(self)),
            b.recurrent_state is Some ==> final(self).one_state_came(
                *old(self),
                q as int,
                b.last as nat,
            ),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
    {
        let ghost was = *self;
        let ghost its = moves@;
        self.launch_moved_anew(record, q, b.pages, b.steps, b.last, Ghost(text));
        let ghost mid = *self;
        if let Some(p) = b.recurrent_state {
            proof {
                was.lemma_unit_stands(mid, q as int);
            }
            let device_place = self.state_in(q, b.last);
            let ghost pages = moves@;
            let recurrent_state = KeptMove { kind: self.cells.len(), device_place, host_place: p };
            moves.push(recurrent_state);
            proof {
                lemma_apart_push(pages, recurrent_state);
                assert(moves@.drop_last() =~= pages);
                Self::lemma_keeps_twice(was, mid, *self);
                Self::lemma_sizes_twice(was, mid, *self);
            }
        }
        let ghost there = *self;
        if !b.more {
            let r = self.ran[q];
            self.ran.set(q, RequestProgress { bare: false, ..r });
            proof {
                assert(there.chain(q as int).len() == was.steps_then(q as int, b.steps as int));
                assert forall|e: int| 0 <= e < was.stores.count() implies (
                #[trigger] there.stores.store(e)).first(q as int) == was.stores.store(e).first(
                    q as int,
                ) by {
                    assert(mid.stores.store(e).first(q as int) == was.stores.store(e).first(
                        q as int,
                    ));
                }
                assert forall|e: int| 0 <= e < was.stores.count() implies #[trigger] there.filled(
                    e,
                    q as int,
                ) == if Self::store_gets_page(*b.pages, e) {
                    b.steps as int
                } else {
                    was.filled(e, q as int)
                } by {
                    assert(there.filled(e, q as int) == mid.filled(e, q as int));
                }
                was.lemma_all_filled(there, q as int, *b.pages, b.steps as int);
                self.lemma_all_came(there, q as int);
                Self::lemma_keeps_twice(was, there, *self);
                Self::lemma_sizes_twice(was, there, *self);
            }
        }
        proof {
            if b.more {
                there.lemma_no_state_itself();
            }
        }
        proof {
            assert(was.own_places(q as int, moves@)) by {
                reveal(RequestSlotPages::own_places);
                assert forall|j: int|
                    0 <= j < moves@.len() && (#[trigger] moves@[j]).kind
                        < was.stores().count() implies j < its.len() && moves@[j] == its[j] by {}
            }
            assert(self.log() == mid.log());
            assert(self.restore_logged(was, q as int, *b.pages, text, b.steps as int, record)
                && self.log().taken.len() == record) by {
                reveal(RequestSlotPages::restore_logged);
            }
            assert(there.bare(q as int) == mid.bare(q as int));
            assert forall|x: int| #[trigger] self.copies(x) == was.copies(x) by {
                assert(mid.copies(x) == was.copies(x));
            }
            assert forall|x: int| #[trigger]
                self.failed_or_cancelled(x) == was.failed_or_cancelled(x) by {
                assert(mid.failed_or_cancelled(x) == was.failed_or_cancelled(x));
            }
            if b.recurrent_state is Some {
                was.lemma_unit_stands(mid, q as int);
                self.lemma_state_came_by(there, mid, was, q as int, b.last as nat);
            } else {
                Self::lemma_no_state_twice(was, there, *self);
            }
            assert(self.chain(q as int) == text.take(was.steps_then(q as int, b.steps as int)));
            assert forall|e: int|
                0 <= e < was.stores().count() && 0 < was.sizes()[e] implies #[trigger] self.filled(
                e,
                q as int,
            ) == if Self::store_gets_page(*b.pages, e) {
                b.steps as int
            } else {
                was.filled(e, q as int)
            } by {
                assert(mid.filled(e, q as int) == if Self::store_gets_page(*b.pages, e) {
                    b.steps as int
                } else {
                    was.filled(e, q as int)
                });
                assert(there.filled(e, q as int) == mid.filled(e, q as int));
                if !b.more {
                    reveal(RequestSlotPages::all_there);
                    assert(0 < was.sizes()[e]);
                }
            }
            assert forall|e: int, x: int|
                0 <= e < was.stores().count() && 0 <= x
                    < was.stores().request_slot_holders().len() implies #[trigger] self.stores().store(
            e).list(x) == was.stores().store(e).list(x) && self.stores().store(e).first(x)
                == was.stores().store(e).first(x) by {
                assert(mid.stores().store(e).list(x) == was.stores().store(e).list(x)
                    && mid.stores().store(e).first(x) == was.stores().store(e).first(x));
                assert(self.stores().store(e) == mid.stores().store(e));
            }
            assert(self.moved(q as int));
            assert forall|x: int|
                0 <= x
                    < was.stores().request_slot_holders().len() implies #[trigger] self.judged_to(x)
                == was.judged_to(x) by {
                assert(mid.judged_to(x) == was.judged_to(x));
            }
            assert forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x
                    != q implies #[trigger] self.chain(x) == was.chain(x) by {
                assert(mid.chain(x) == was.chain(x));
                assert(mid.chain(x) == was.chain(x));
            }
            assert forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x
                    != q implies #[trigger] self.moved(x) == was.moved(x) by {
                assert(mid.chain(x) == was.chain(x));
                assert(mid.moved(x) == was.moved(x));
            }
        }
    }

    /// Notes that copy `copy` is in flight for request slot `q`, after those that already are.
    /// Nothing else changes.
    fn notes_copy(&mut self, q: usize, copy: u64)
        requires
            old(self).inv() && q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).moved(q as int),
        ensures
            final(self).inv() && *final(self) == (RequestSlotPages {
                transfers: final(self).transfers,
                ..*old(self)
            }) && final(self).copy_in_flight(q as int),
            final(self).copies(q as int) == old(self).copies(q as int).push(copy)
                && final(self).failed_or_cancelled(q as int) == old(self).failed_or_cancelled(
                q as int,
            ),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).failed_or_cancelled(x) == old(
                    self,
                ).failed_or_cancelled(x),
            final(self).same_sizes(*old(self)) && final(self).adds_no_state(*old(self))
                && final(self).keeps_cache(*old(self)),
    {
        let ghost was = *self;
        self.transfers[q].copies.push(copy);
        proof {
            self.lemma_noted(was, q as int, copy);
        }
    }

    /// Afterwards all is right, and each copy that was in flight holds what it held.
    proof fn lemma_noted(self, was: RequestSlotPages, q: int, copy: u64)
        requires
            was.inv() && 0 <= q < was.transfers@.len() && was.moved(q) && self == (
            RequestSlotPages { transfers: self.transfers, ..was }) && self.transfers@.len()
                == was.transfers@.len(),
            self.transfers@[q].copies@ == was.transfers@[q].copies@.push(copy)
                && self.transfers@[q].failed_or_cancelled == was.transfers@[q].failed_or_cancelled,
            forall|x: int|
                0 <= x < was.transfers@.len() && x != q ==> #[trigger] self.transfers@[x]
                    == was.transfers@[x],
        ensures
            self.inv() && self.same_sizes(was) && self.adds_no_state(was) && self.keeps_cache(was),
    {
        assert forall|x: int| 0 <= x < self.transfers@.len() implies self.transfers_right(
            #[trigger] self.transfers@[x],
            x,
        ) by {
            assert(was.transfers_right(was.transfers@[x], x));
        }
        self.lemma_transfers_alone(was);
        assert forall|x: int|
            0 <= x
                < was.stores().request_slot_holders().len() implies #[trigger] self.copy_holds_kept(
            was,
            x,
            None,
        ) by {
            assert(was.transfers_right(was.transfers@[x], x));
            assert forall|c: u64| #[trigger] was.copies(x).contains(c) implies self.copies(
                x,
            ).contains(c) by {
                let j = choose|j: int| 0 <= j < was.copies(x).len() && was.copies(x)[j] == c;
                assert(self.copies(x)[j] == c);
            }
            self.lemma_copy_holds_itself(was, x);
        }
        self.lemma_copy_holds_kept(was, None);
    }

    /// After the last piece every store has all steps (`all_there`), whatever it had before.
    proof fn lemma_all_filled(self, there: RequestSlotPages, q: int, pages: Ragged<u32>, steps: int)
        requires
            self.all_there(q, pages, steps) && there.sizes() == self.sizes()
                && there.same_read_windows(self) && there.stores.count() == self.stores.count()
                && there.chain(q).len() == self.steps_then(q, steps),
            forall|e: int|
                0 <= e < self.stores.count() ==> #[trigger] there.filled(e, q)
                    == if Self::store_gets_page(pages, e) {
                    steps
                } else {
                    self.filled(e, q)
                },
            forall|e: int|
                0 <= e < self.stores.count() ==> (#[trigger] there.stores.store(e)).first(q)
                    == self.stores.store(e).first(q),
        ensures
            there.whole(q),
    {
        reveal(RequestSlotPages::all_there);
        assert forall|e: int|
            0 <= e < there.stores.count() && 0 < #[trigger] there.sizes@[e] implies there.filled(
            e,
            q,
        ) == there.chains@[q].len() && none_too_early(
            there.first(e, q),
            there.chains@[q].len() as int,
            there.back(e),
            there.sizes@[e] as int,
        ) by {
            assert(0 < self.sizes()[e]);
            assert(there.stores.store(e).first(q) == self.stores.store(e).first(q));
        }
    }

    /// Each store has all steps of request slot `q`, and no page that the next step reads has left
    /// it.
    spec fn whole(self, q: int) -> bool {
        forall|e: int|
            0 <= e < self.stores.count() && 0 < #[trigger] self.sizes@[e] ==> self.filled(e, q)
                == self.chains@[q].len() && none_too_early(
                self.first(e, q),
                self.chains@[q].len() as int,
                self.back(e),
                self.sizes@[e] as int,
            )
    }

    /// The unit of the request slot is as it was after a record without a batched request.
    proof fn lemma_unit_stands(self, now: RequestSlotPages, q: int)
        requires
            self.inv() && now.inv() && 0 <= q < self.stores.request_slot_holders().len()
                && units_stand(self.units(), now.units(), -1),
        ensures
            now.state_units().unjudged(q) == self.state_units().unjudged(q),
            (self.units(), now.units()) matches (Some(a), Some(b)) ==> b.units() == a.units()
                && b.prior_step(q) == a.prior_step(q) && b.next_unit_words(q) == a.next_unit_words(
                q,
            ),
    {
        reveal(RecurrentStatePool::unchanged_except);
        self.stores.lemma_records();
        self.lemma_units_ready();
        if let (Some(a), Some(b)) = (self.units(), now.units()) {
            assert(b.slot_unchanged(a, q));
        }
    }

    /// **Brings the state after step `last` into the request slot's own unit**
    /// (`Stores::restore_state`), and returns the unit's number.
    fn state_in(&mut self, q: usize, last: u64) -> (u: u32)
        requires
            old(self).inv() && q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && old(self).state_units().unjudged(
                q as int,
            ) == 0 && old(self).ran@[q as int].bare && !old(self).out(q as int),
            old(self).units() matches Some(u) && u.units() <= u32::MAX && (u.prior_step(
                q as int,
            ) is None || u.next_unit_words(q as int).read_unit != u.next_unit_words(
                q as int,
            ).write_unit),
        ensures
            final(self).inv() && u == (old(self).units()->0).next_unit_words(
                q as int,
            ).write_unit as u32,
            *final(self) == (RequestSlotPages { units: final(self).units, ..*old(self) }),
            final(self).units() matches Some(u) && u.prior_step(q as int) == Some(last as nat)
                && final(self).state_units().unjudged(q as int) == 0,
            final(self).stores().request_slot_holders() == old(self).stores().request_slot_holders()
                && final(self).stores().last_invocations() == old(self).stores().last_invocations()
                && final(self).stores().marks() == old(self).stores().marks(),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> #[trigger] final(self).stores().store(e)
                    == old(self).stores().store(e),
            final(self).keeps_cache(*old(self)) && final(self).same_sizes(*old(self))
                && final(self).one_state_came(*old(self), q as int, last as nat),
    {
        let ghost was = *self;
        proof {
            was.lemma_units_ready();
        }
        let own = self.units.read_next_unit_words(q).write_unit;
        let _unit = self.units.restore_state(q, last);
        proof {
            self.stores.lemma_records();
            lemma_same_slots_facts(was.units(), self.units());
            crate::request_cells::state_units::lemma_units_still_match(
                self.stores,
                was.units(),
                self.units(),
            );
            crate::request_cells::state_units::lemma_units_match_facts(self.stores, self.units());
            (self.units()->0).lemma_reads(q as int);
            was.stores.lemma_itself_but(-1);
            self.lemma_state_in(was, q as int);
            reveal(RequestSlotPages::one_state_came);
            reveal(RecurrentStatePool::unchanged_except);
            reveal(stamps_rise);
        }
        own as u32
    }

    /// **The state after step `last` came into the own unit of request slot `q`**, whose number
    /// fits 32 bits. It is there, the request slot goes on from it, no other unit holds a state
    /// that it did not hold before, and no unit forgot the last record that used it.
    #[verifier::opaque]
    pub open spec fn one_state_came(self, was: RequestSlotPages, q: int, last: nat) -> bool {
        &&& was.units() is Some && self.units() is Some && (self.units()->0).units() == (
        was.units()->0).units()
        &&& (self.units()->0).no_state_new(
            was.units()->0,
            (was.units()->0).next_unit_words(q).write_unit as int,
        ) && (self.units()->0).prior_step(q) == Some(last)
        &&& (self.units()->0).state_in((was.units()->0).next_unit_words(q).write_unit as int)
            == Some(last) && 0 < (was.units()->0).next_unit_words(q).write_unit < (
        was.units()->0).units() <= u32::MAX
        &&& stamps_rise(was.units()->0, self.units()->0)
        &&& (self.units()->0).next_unit_words(q).read_unit == (was.units()->0).next_unit_words(
            q,
        ).write_unit && (self.units()->0).next_unit_words(q).write_unit == (
        was.units()->0).next_unit_words(q).write_unit
    }

    /// It is still true after a move of only the request slots' own words, following a record that
    /// names no unit.
    proof fn lemma_state_came_by(
        self,
        there: RequestSlotPages,
        mid: RequestSlotPages,
        was: RequestSlotPages,
        q: int,
        last: nat,
    )
        requires
            there.one_state_came(mid, q, last) && self.units() == there.units()
                && mid.adds_no_state(was),
            (was.units(), mid.units()) matches (Some(a), Some(b)) ==> b.next_unit_words(q)
                == a.next_unit_words(q),
        ensures
            self.one_state_came(was, q, last),
    {
        reveal(RequestSlotPages::one_state_came);
        reveal(RecurrentStatePool::no_state_new);
        lemma_stamps_twice(was.units()->0, mid.units()->0, self.units()->0);
    }

    /// Afterwards only the request slot's unit is another, and the request slot says nothing of it
    /// yet.
    proof fn lemma_state_in(self, was: RequestSlotPages, q: int)
        requires
            same_slots(was.units(), self.units()),
            was.inv() && 0 <= q < was.stores.request_slot_holders().len()
                && was.stores.request_slot_holders()[q] is Some && was.ran@[q].bare && !was.out(q)
                && self == (RequestSlotPages { units: self.units, ..was }),
            // The request slot has no state in its own unit, so no copy holds that yet.
            was.units() matches Some(u) ==> u.prior_step(q) is None || u.next_unit_words(
                q,
            ).read_unit != u.next_unit_words(q).write_unit,
            self.stores.inv() && self.stores.unchanged_except(was.stores, -1)
                && self.stores.request_slot_holders() == was.stores.request_slot_holders()
                && self.stores.marks() == was.stores.marks() && self.stores.next()
                == was.stores.next(),
            forall|e: int|
                0 <= e < was.stores.count() ==> #[trigger] self.stores.store(e) == was.stores.store(
                    e,
                ),
            (was.units(), self.units()) matches (Some(a), Some(b)) && b.unchanged_except(a, q)
                && b.same_offers(a) && b.unjudged_step_count(q) == 0 && a.unjudged_step_count(q)
                == 0,
        ensures
            self.inv() && self.keeps_cache(was) && self.same_sizes(was)
                && self.stores.last_invocations() == was.stores.last_invocations(),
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
        reveal(RecurrentStatePool::unchanged_except);
        let (a, b) = (was.units()->0, self.units()->0);
        was.stores.lemma_records();
        was.lemma_units_ready();
        assert forall|x: int|
            0 <= x
                < self.stores.request_slot_holders().len() implies #[trigger] self.state_units().unjudged(
        x) == was.state_units().unjudged(x) by {
            if x != q {
                assert(b.slot_unchanged(a, x));
            }
        }
        self.numbers.lemma_same_lists(was.stores, self.stores);
        assert(self.unit_kept(was, q));
        self.lemma_rounds_stay(was, -1);
        self.lemma_same_sizes(was, -1, q);
        self.lemma_stamps_stay(was);
        self.lemma_only_copies_after_move(was, -1);
        lemma_same_cached(was.stores, self.stores);
        lemma_claims_stay(was.units(), self.units());
        self.lemma_keeps_by_log(was);
        assert forall|x: int|
            0 <= x < self.stores.request_slot_holders().len() implies #[trigger] self.tied(x) by {
            reveal(RequestSlotPages::tied_but);
            assert(was.tied(x));
            if x != q {
                assert(b.slot_unchanged(a, x));
                self.lemma_tie_stays(was, x);
            }
        }
        assert(self.tied_but(-1)) by {
            reveal(RequestSlotPages::tied_but);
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
        assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
            #[trigger] self.ran@[x],
            x,
        ) by {
            assert(was.ran_right(was.ran@[x], x));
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

    /// Everything that the request slot lacked is in flight: its unit has the state after its last
    /// step, or the model keeps none.
    proof fn lemma_all_came(self, was: RequestSlotPages, q: int)
        requires
            was.inv() && 0 <= q < was.ran@.len() && was.moved(q) && !was.out(q) && self == (
            RequestSlotPages { ran: self.ran, ..was }) && self.ran@ == was.ran@.update(
                q,
                RequestProgress { bare: false, ..was.ran@[q] },
            ),
            was.chain(q).len() > 0 && was.state_units().unjudged(q) == 0 && was.whole(q),
            was.units() matches Some(u) ==> u.prior_step(q) == Some(was.chain(q).last().0),
        ensures
            self.inv() && self.keeps_cache(was) && self.same_sizes(was) && self.adds_no_state(was),
    {
        was.lemma_units_ready();
        assert forall|x: int|
            0 <= x
                < was.stores().request_slot_holders().len() implies #[trigger] self.copy_holds_kept(
            was,
            x,
            None,
        ) by {
            assert(was.transfers_right(was.transfers@[x], x));
            self.lemma_copy_holds_itself(was, x);
        }
        self.lemma_copy_holds_kept(was, None);
        self.lemma_sizes_itself(was);
        lemma_same_cached(was.stores, self.stores);
        lemma_claims_stay(was.units(), self.units());
        self.lemma_keeps_by_log(was);
        was.lemma_moved_follows_none(q);
        was.lemma_no_rounds(self);
        self.lemma_ties_stay(was, q);
        self.lemma_ties_all(q);
        self.lemma_only_copies_same_stores(was);
        assert forall|x: int| 0 <= x < self.transfers@.len() implies self.transfers_right(
            #[trigger] self.transfers@[x],
            x,
        ) by {
            assert(was.transfers_right(was.transfers@[x], x));
        }
        assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
            #[trigger] self.ran@[x],
            x,
        ) by {
            assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
            assert(was.ran_right(was.ran@[x], x));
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
        self.lemma_all_came_cells(was, q);
    }

    /// The pages stay right: every store has all of the request slot's steps, so its count is
    /// theirs.
    proof fn lemma_all_came_cells(self, was: RequestSlotPages, q: int)
        requires
            was.inv() && 0 <= q < was.ran@.len() && was.moved(q) && !was.out(q) && self == (
            RequestSlotPages { ran: self.ran, ..was }) && self.ran@ == was.ran@.update(
                q,
                RequestProgress { bare: false, ..was.ran@[q] },
            ),
            was.whole(q),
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
            assert(0 < was.sizes@[e] ==> x != q || was.filled(e, x) == was.chains@[x].len());
        }
    }
}

} // verus!
