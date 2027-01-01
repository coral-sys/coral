//! What becomes of a page that a request offers: it is inserted, a double of it goes, and the
//! states of steps that left are given back.
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::{pool_right, states_right};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::held::{holds_pages, moves_on, pass_positions_stay};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{
    lemma_same_slots_itself, lemma_same_slots_twice, marked_page_shared, same_slots, same_states,
    units_stand,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::ways::{no_front_released, lemma_fronts_stay, pools_right};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{StepFact, StepHandle, all_handles_claimed};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use super::{
    all_steps_in_use, cached_parent_of, has_pages, is_step_in_use, lemma_no_eviction_to_record,
    lemma_recorded_evictions_compose, lemma_waits, maps, slot_page_matches_mark, is_evicted_step,
};
#[cfg(verus_keep_ghost)]
use super::lemmas::{*, lemma_units_same};
#[cfg(verus_keep_ghost)]
use super::super::marks::{parent_mark, entry_of, has_token_ids, kept_less, kept_more, marks_subset};
use coral_memory_pools::request_slots::{PageToOffer, StateUnits, Stores};
use coral_runtime_session_tables::lineage::{ClaimedStep, Lineage};
use super::{MOST_EQUAL, OfferedPage, PrefixCacheCoordinator, PrefixHit, is_among};
use super::super::marks::{PrefixMarkFacts, CachedPageId, PagePut, PrefixMarks};
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

impl<C: PrefixMarks> PrefixCacheCoordinator<C> {
    /// The same pages and states of the cache are right for a cache that differs only in its times.
    pub(super) proof fn lemma_same_cache_preserves_invariant(
        &self,
        before: &Self,
        was: Stores,
        now: Stores,
        run: Loc,
    )
        requires
            before.right(was, run) && now.count() == was.count() && now.request_slot_holders().len()
                == was.request_slot_holders().len(),
            self.full_store_count == before.full_store_count && self.cache.same(&before.cache)
                && self.generation == before.generation && self.snapshots == before.snapshots
                && self.late == before.late,
            forall|e: int| 0 <= e < was.count() ==> #[trigger] now.store(e) == was.store(e),
        ensures
            self.right(now, run) && self.keeps_hits(before),
    {
        reveal(pools_right);
        reveal(no_front_released);
        let (c, b) = (self.cache, before.cache);
        c.lemma_same(&b);
        assert forall|e: int, q: int|
            0 <= e < c.stores_per_mark() && 0 <= q
                < now.request_slot_holders().len() implies #[trigger] now.store(e).first(q)
            == 0 by {
            assert(now.store(e) == was.store(e) && was.store(e).first(q) == 0);
        }
        assert forall|e: int| 0 <= e < c.stores_per_mark() implies pool_right(
            #[trigger] now.store(e).pool(),
            maps(c)[e],
        ) by {
            assert(pool_right(was.store(e).pool(), maps(b)[e]));
            assert(maps(c)[e] == c.cached(e) && maps(b)[e] == b.cached(e) && c.cached(e)
                == b.cached(e));
        }
        if let Some(n) = self.generation {
            c.lemma_same_on(&b, &self.snapshots@[n]);
        }
    }

    /// The units keep the states of a cache that differs only in its times, where they offer the
    /// same states as before.
    pub(super) proof fn lemma_same_cache_keeps_states(
        &self,
        before: &Self,
        was: Option<RecurrentStatePool>,
        now: Option<RecurrentStatePool>,
    )
        requires
            before.states_kept(was) && before.cache().stores_per_mark() > 0 && self.cache().same(
                &before.cache(),
            ),
            now == was || (now is Some == was is Some && same_states(was, now)),
        ensures
            self.states_kept(now),
    {
        reveal(states_right);
        reveal(RecurrentStatePool::same_offers);
        self.cache().lemma_same(&before.cache());
        assert(self.cache().cached(0) == before.cache().cached(0));
    }

    /// `matches_lineage` still holds if the marks are the same.
    pub(super) proof fn lemma_same_marks_match_lineage(&self, before: &Self, line: Lineage)
        requires
            before.matches_lineage(line),
            self.cache().marks_by_page() == before.cache().marks_by_page() && kept_less(
                self.cache(),
                before.cache(),
            ),
        ensures
            self.matches_lineage(line),
    {
        reveal(marks_subset);
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(kept_less);
    }

    /// `matches_lineage` with one more mark: the run says that its step took in exactly its tokens,
    /// and only the cache holds that step.
    pub(super) proof fn lemma_insert_preserves_lineage(
        &self,
        before: &Self,
        was: Lineage,
        now: Lineage,
        n: int,
    )
        requires
            before.matches_lineage(was) && now.same_run(was) && (forall|s: StepId| #[trigger]
                all_handles_claimed(was, s) ==> all_handles_claimed(now, s)),
            self.cache().marks_by_page().contains_key(n) && self.cache().marks_by_page()
                == before.cache().marks_by_page().insert(n, self.cache().marks_by_page()[n]),
            ({
                let f = self.cache().marks_by_page()[n].fact;
                f.step is Some && f.token_ids is Some && now.says((f.step->0).0, f.token_ids->0)
                    && all_handles_claimed(now, f.step->0) && kept_more(
                    self.cache(),
                    before.cache(),
                    f,
                )
            }),
        ensures
            self.matches_lineage(now),
    {
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(kept_more);
        assert forall|k: int| #[trigger] self.cache().marks_by_page().contains_key(k) implies {
            let f = self.cache().marks_by_page()[k].fact;
            f.step is Some && f.token_ids is Some && now.says((f.step->0).0, f.token_ids->0)
        } by {
            if k != n {
                assert(before.cache().marks_by_page().contains_key(k));
                let f = before.cache().marks_by_page()[k].fact;
                Lineage::lemma_says_kept(was, now, (f.step->0).0, f.token_ids->0);
            }
        }
        assert forall|f: StepFact| #[trigger] self.cache().kept(f) implies f.step is Some
            && all_handles_claimed(now, f.step->0) by {
            if f != self.cache().marks_by_page()[n].fact {
                assert(before.cache().kept(f) && all_handles_claimed(was, f.step->0));
            }
        }
    }

    /// `matches_lineage` still holds in a later state of the same run, if the marks are the same.
    pub(super) proof fn lemma_matches_later_lineage(
        &self,
        before: &Self,
        was: Lineage,
        now: Lineage,
    )
        requires
            before.matches_lineage(was) && now.same_run(was) && (forall|s: StepId| #[trigger]
                all_handles_claimed(was, s) ==> all_handles_claimed(now, s)),
            self.cache().marks_by_page() == before.cache().marks_by_page() && kept_less(
                self.cache(),
                before.cache(),
            ),
        ensures
            self.matches_lineage(now),
    {
        reveal(marks_subset);
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(kept_less);
        assert forall|k: int| #[trigger] self.cache().marks_by_page().contains_key(k) implies {
            let f = self.cache().marks_by_page()[k].fact;
            f.step is Some && f.token_ids is Some && now.says((f.step->0).0, f.token_ids->0)
        } by {
            assert(before.cache().marks_by_page().contains_key(k));
            let f = before.cache().marks_by_page()[k].fact;
            Lineage::lemma_says_kept(was, now, (f.step->0).0, f.token_ids->0);
        }
        assert forall|f: StepFact| #[trigger] self.cache().kept(f) implies f.step is Some
            && all_handles_claimed(now, f.step->0) by {
            assert(before.cache().kept(f) && all_handles_claimed(was, f.step->0));
        }
    }

    /// Inserts the offered page into the tree after the page before it, which ends at the place of
    /// `at` (with the time of `at`), and then into the pools. `Err`: the step is returned. In both
    /// cases the page does not wait any longer.
    pub(super) fn insert_offered_page(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        page: &OfferedPage<'_>,
        at: (&C::Place, u64),
        step: ClaimedStep,
        Ghost(line): Ghost<Lineage>,
    ) -> (r: Result<(), ClaimedStep>)
        requires
            old(self).right(*old(s), line.name()) && old(s).inv() && old(self).matches_lineage(
                line,
            ),
            old(self).states_kept(old(u).units()) && old(u).inv(),
            old(s).marks().len() > 0 && old(s).marks()[0] == (PageToOffer {
                request_slot: page.request_slot,
                page_index: page.page,
            }),
            page.tokens_end_with_page(old(self).cache().page_token_bytes()),
            page.page > 0 ==> has_pages(
                old(self).cache(),
                *old(s),
                page.request_slot as int,
                page.text@,
                page.page - 1,
            ),
            cached_parent_of(*old(s), *page) matches Some(b) ==> old(
                self,
            ).cache().marks_by_page()[b].fact.chain.is_prefix_of(step.fact().chain),
            old(self).cache().at(*at.0, cached_parent_of(*old(s), *page)),
            step.name() == line.name() && step.fact().token_ids == Some(page.text@)
                && step.fact().step == Some(StepId(page.number as nat)),
            line.says(page.number as nat, page.text@),
            // The step was free when it was claimed, so it belongs to no mark.
            forall|f: StepFact| #[trigger] old(self).cache().kept(f) ==> f.step != step.fact().step,
        ensures
            final(self).right(*final(s), line.name()) && final(s).inv(),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            final(s).unchanged_except(*old(s), -1) && final(s).request_slot_holders() == old(
                s,
            ).request_slot_holders() && final(s).marks() == old(s).marks().drop_first(),
            units_stand(old(u).units(), final(u).units(), -1) && same_slots(
                old(u).units(),
                final(u).units(),
            ),
            final(self).cache().page_token_bytes() == old(self).cache().page_token_bytes()
                && final(self).cache().stores_per_mark() == old(self).cache().stores_per_mark()
                && final(self).late() == old(self).late() && final(self).keeps_hits(old(self)),
            r is Ok ==> forall|e: int|
                old(self).cache().stores_per_mark() <= e < old(s).count() ==> marked_page_shared(
                    old(s).store(e),
                    #[trigger] final(s).store(e),
                    old(s).marks()[0],
                ),
            r is Err ==> forall|e: int|
                0 <= e < old(s).count() ==> #[trigger] final(s).store(e) == old(s).store(e),
            final(self).records_evictions() == old(self).records_evictions()
                && final(self).untaken_evicted_marks() == old(self).untaken_evicted_marks(),
            match r {
                Ok(_) => {
                    let n = old(s).store(0).list(page.request_slot as int)[page.page as int] as int;
                    &&& !old(self).cache().marks_by_page().contains_key(n)
                        && final(self).cache().marks_by_page().contains_key(n)
                        && final(self).cache().marks_by_page() == old(
                        self,
                    ).cache().marks_by_page().insert(n, final(self).cache().marks_by_page()[n])
                    &&& final(self).cache().marks_by_page()[n].fact == step.fact()
                        && final(self).cache().marks_by_page()[n].recurrent_state
                        == page.recurrent_state && final(self).cache().marks_by_page()[n].before
                        == cached_parent_of(*old(s), *page)
                    &&& kept_more(final(self).cache(), old(self).cache(), step.fact())
                    &&& has_pages(
                        final(self).cache(),
                        *final(s),
                        page.request_slot as int,
                        page.text@,
                        page.page as int,
                    )
                },
                Err(back) => back == step && kept_less(final(self).cache(), old(self).cache())
                    && final(self).cache().marks_by_page() == old(self).cache().marks_by_page(),
            },
    {
        let (ahead, now) = at;
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
            reveal(PrefixCacheCoordinator::matches_lineage);
        }
        let ghost (own, first, w) = (*self, *s, page.text@);
        let ghost (d, m, fact) = (
            self.cache,
            PageToOffer { request_slot: page.request_slot, page_index: page.page },
            step.fact(),
        );
        proof {
            first.lemma_mark(0);
            first.lemma_request_slot(0, page.request_slot as int);
            lemma_units_same(u.units(), -1);
            lemma_same_slots_itself(u.units());
        }
        self.collect_offered_pages(s, page);
        let ghost (given, before) = (self.pages@, cached_parent_of(first, *page));
        proof {
            lemma_offered_pages_uncached(d, first, page.request_slot, page.page, given);
            lemma_token_ids_before(d, first, *page);
        }
        let new = PagePut {
            tail: page.tail,
            number: page.number,
            pages: self.pages.as_slice(),
            recurrent_state: page.recurrent_state,
            diverges: page.diverges,
            now,
        };
        match self.cache.put(Ghost(w), ahead, Ghost(before), step, &new) {
            Ok(()) => {
                let ghost x = PrefixMarkFacts {
                    fact,
                    pages: Seq::new(given.len(), |e: int| given[e] as int),
                    recurrent_state: page.recurrent_state,
                    before,
                };
                assert(x.pages =~= Seq::new(
                    d.stores_per_mark() as nat,
                    |e: int| first.store(e).list(page.request_slot as int)[page.page as int] as int,
                ));
                let ghost took = *self;
                assert(took.keeps_hits(&own));
                proof {
                    if x.recurrent_state {
                        lemma_no_such_state(d, page.number as nat);
                    }
                }
                self.retain_inserted_pages(s, u, page, Ghost(x), Ghost(d), Ghost(line.name()));
                assert(self.keeps_hits(&own));
                Ok(())
            },
            Err(step) => {
                s.skip();
                proof {
                    lemma_as_many(first, *s);
                    self.lemma_same_cache_preserves_invariant(&own, first, *s, line.name());
                    self.lemma_same_cache_keeps_states(&own, u.units(), u.units());
                    self.cache.lemma_same(&d);
                }
                Err(step)
            },
        }
    }

    /// Collects the offered page of each store.
    pub(super) fn collect_offered_pages(&mut self, s: &Stores, page: &OfferedPage<'_>)
        requires
            s.inv() && page.request_slot < s.request_slot_holders().len() && old(
                self,
            ).full_store_count <= s.count() && no_front_released(
                *s,
                old(self).full_store_count as int,
            ),
            forall|e: int|
                0 <= e < s.count() ==> #[trigger] s.may_wait(
                    PageToOffer { request_slot: page.request_slot, page_index: page.page },
                    e,
                ),
        ensures
            *final(self) == (PrefixCacheCoordinator { pages: final(self).pages, ..*old(self) }),
            final(self).pages@.len() == old(self).full_store_count,
            forall|e: int|
                0 <= e < old(self).full_store_count ==> #[trigger] final(self).pages@[e] == s.store(
                    e,
                ).list(page.request_slot as int)[page.page as int],
    {
        proof {}
        self.pages.clear();
        let ghost ready = *self;
        let ghost m = PageToOffer { request_slot: page.request_slot, page_index: page.page };
        let stores = self.full_store_count;
        while self.pages.len() < stores
            invariant
                stores == ready.full_store_count <= s.count() && no_front_released(
                    *s,
                    stores as int,
                ) && s.inv() && page.request_slot < s.request_slot_holders().len() && m == (
                PageToOffer { request_slot: page.request_slot, page_index: page.page }),
                *self == (PrefixCacheCoordinator { pages: self.pages, ..ready }),
                self.pages@.len() <= stores,
                forall|e: int| 0 <= e < s.count() ==> #[trigger] s.may_wait(m, e),
                forall|e: int|
                    0 <= e < self.pages@.len() ==> #[trigger] self.pages@[e] == s.store(e).list(
                        page.request_slot as int,
                    )[page.page as int],
            decreases stores - self.pages@.len(),
        {
            proof {}
            let e = self.pages.len();
            assert(s.may_wait(m, e as int));
            assert(s.store(e as int).first(page.request_slot as int) == 0) by {
                reveal(no_front_released);
            }
            self.pages.push(s.pages_of(e, page.request_slot)[page.page]);
        }
    }

    /// **After the tree took the offered page as `x`, the pools hold it for the cache, and the
    /// units its state.** `was`: the tree before.
    pub(super) fn retain_inserted_pages(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        page: &OfferedPage<'_>,
        Ghost(x): Ghost<PrefixMarkFacts>,
        Ghost(was): Ghost<C>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(s).inv() && old(s).marks().len() > 0 && old(s).marks()[0] == (PageToOffer {
                request_slot: page.request_slot,
                page_index: page.page,
            }),
            was.inv() && 0 < was.stores_per_mark() <= old(s).count() && old(self).full_store_count
                == was.stores_per_mark() && no_front_released(*old(s), was.stores_per_mark())
                && pools_right(*old(s), maps(was)),
            old(u).inv() && (old(u).units() matches Some(y) ==> states_right(y, was.cached(0))),
            page.tokens_end_with_page(was.page_token_bytes()),
            page.page > 0 ==> has_pages(
                was,
                *old(s),
                page.request_slot as int,
                page.text@,
                page.page - 1,
            ),
            x.pages == Seq::new(
                was.stores_per_mark() as nat,
                |e: int| old(s).store(e).list(page.request_slot as int)[page.page as int] as int,
            ),
            x.fact.step == Some(StepId(page.number as nat)) && x.recurrent_state
                == page.recurrent_state,
            x.recurrent_state ==> forall|p: int| #[trigger]
                was.cached(0).contains_key(p) ==> was.cached(0)[p].state_step != Some(
                    page.number as nat,
                ),
            old(self).cache.inv() && old(self).cache.run() == run && old(self).cache.evicted_count()
                == 0 && old(self).cache.stores_per_mark() == was.stores_per_mark(),
            old(self).cache.page_token_bytes() == was.page_token_bytes() && was.page_token_bytes()
                % 4 == 0 && old(self).cache.marks_by_page() == was.marks_by_page().insert(
                x.pages[0],
                x,
            ) && x.fact.token_ids == Some(page.text@) && x.before == cached_parent_of(
                *old(s),
                *page,
            ),
            forall|e: int|
                0 <= e < was.stores_per_mark() ==> #[trigger] old(self).cache.cached(e)
                    == was.cached(e).insert(
                    x.pages[e],
                    entry_of(parent_mark(old(self).cache.marks_by_page(), x.pages[0]), x, e),
                ),
            old(self).generation matches Some(n) ==> forall|k: u64| #[trigger]
                old(self).snapshots@.contains_key(k) ==> k <= n,
            forall|i: int|
                0 <= i < old(self).late@.len() ==> (#[trigger] old(self).late@[i]).name() == run,
        ensures
            final(self).right(*final(s), run) && final(s).inv(),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            final(s).unchanged_except(*old(s), -1) && final(s).request_slot_holders() == old(
                s,
            ).request_slot_holders() && final(s).marks() == old(s).marks().drop_first(),
            units_stand(old(u).units(), final(u).units(), -1) && same_slots(
                old(u).units(),
                final(u).units(),
            ),
            forall|e: int|
                was.stores_per_mark() <= e < old(s).count() ==> marked_page_shared(
                    old(s).store(e),
                    #[trigger] final(s).store(e),
                    old(s).marks()[0],
                ),
            final(self).records_evictions == old(self).records_evictions && final(self).went == old(
                self,
            ).went,
            final(self).cache == old(self).cache && final(self).late == old(self).late
                && final(self).keeps_hits(old(self)),
            has_pages(
                final(self).cache,
                *final(s),
                page.request_slot as int,
                page.text@,
                page.page as int,
            ),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {}
        let ghost (first, first_u, w, m) = (
            *s,
            *u,
            page.text@,
            PageToOffer { request_slot: page.request_slot, page_index: page.page },
        );
        proof {
            first.lemma_mark(0);
            first.lemma_request_slot(0, page.request_slot as int);
            lemma_units_same(first_u.units(), -1);
            lemma_same_slots_itself(first_u.units());
            lemma_cached_parent_in_all_stores(was, first, m, w);
        }
        self.advance_generation();
        let _went = s.offer(self.full_store_count);
        let ghost mid = *s;
        if page.recurrent_state {
            u.claim_state(page.number);
        }
        proof {
            assert(s.unchanged_except(first, -1)) by {
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                reveal(moves_on);
                reveal(pass_positions_stay);
            }
            lemma_as_many(first, mid);
            assert forall|e: int| 0 <= e < first.count() implies marked_page_shared(
                first.store(e),
                #[trigger] s.store(e),
                m,
            ) by {
                assert(marked_page_shared(first.store(e), mid.store(e), m));
            }
            assert(s.count() == first.count()) by {
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
            }
            lemma_fronts_stay(first, *s, was.stores_per_mark(), -1);
            lemma_insert_preserves_pool_agreement(
                was,
                self.cache,
                (first, first_u.units()),
                (*s, u.units()),
                m,
                w,
                x,
            );
            lemma_inserted_mark_has_request_slot_pages(self.cache, first, *s, m, w, x);
        }
    }

    /// The place in the tree where the page before the offered one ends, found by its number, since
    /// the cache may have a page with equal tokens. `None`: that page is not in the cache.
    pub(super) fn find_cached_parent(
        &self,
        s: &Stores,
        page: &OfferedPage<'_>,
        Ghost(run): Ghost<Loc>,
    ) -> (r: Option<C::Place>)
        requires
            self.right(*s, run) && s.inv() && page.request_slot < s.request_slot_holders().len()
                && page.tokens_end_with_page(self.cache().page_token_bytes()),
            s.may_wait(PageToOffer { request_slot: page.request_slot, page_index: page.page }, 0),
            page.page > 0 ==> slot_page_matches_mark(
                self.cache(),
                *s,
                page.request_slot as int,
                page.text@,
                page.page - 1,
            ),
        ensures
            r matches Some(f) ==> self.cache().at(f, cached_parent_of(*s, *page)) && (page.page > 0
                ==> has_pages(
                self.cache(),
                *s,
                page.request_slot as int,
                page.text@,
                page.page - 1,
            )),
    {
        let ghost c = self.cache;
        if page.page == 0 {
            return Some(self.cache.root());
        }
        proof {
            reveal(pools_right);
            reveal(pool_right);
            reveal(no_front_released);
            reveal(holds_pages);
            assert(s.store(0).first(page.request_slot as int) == 0);
        }
        let ahead = s.pages_of(0, page.request_slot)[page.page - 1];
        proof {
            assert(maps(c)[0] == c.cached(0) && pool_right(s.store(0).pool(), maps(c)[0]));
            s.lemma_request_slot(0, page.request_slot as int);
        }
        if !s.in_cache(ahead) {
            return None;
        }
        proof {
            assert(s.store(0).list(page.request_slot as int)[page.page - 1] == ahead);
            assert(has_pages(c, *s, page.request_slot as int, page.text@, page.page - 1));
        }
        self.cache.place(ahead)
    }

    /// **The hit of the way that ends with page `last` of the first store**, with all its `pages`
    /// pages. `text`: its tokens. A caller that knows the mark names it and does not search by
    /// tokens again. `None`: the mark was removed.
    pub fn front_of(
        &self,
        last: u32,
        pages: usize,
        text: Ghost<Seq<u8>>,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    ) -> (hit: Option<PrefixHit<C::Place>>)
        requires
            self.right(s, run) && pages > 0 && pages * self.cache().page_token_bytes()
                <= text@.len() <= usize::MAX,
            has_token_ids(
                self.cache().marks_by_page(),
                Some(last as int),
                text@.subrange(0, (pages * self.cache().page_token_bytes()) as int),
            ),
        ensures
            hit matches Some(hit) ==> self.found(hit, text@) && hit.last == Some(last)
                && hit.resumable_pages == pages,
    {
        proof {
            if let Some(n) = self.generation {
                self.cache.lemma_same(&self.snapshots@[n]);
            }
        }
        let place = self.cache.place(last)?;
        let found = pages * self.cache.page_bytes();
        Some(
            PrefixHit {
                place,
                last: Some(last),
                matched_bytes: found,
                resumable_pages: pages,
                generation: self.generation,
                state_step: None,
                longest_match_bytes: found,
                diverges: false,
            },
        )
    }

    /// **Evicts copies that serve nobody at once**, not only when room is short. Otherwise a
    /// request that sends its own answer again would look like token sequences that diverge, and
    /// its older states would never be freed. Page `at` of a request slot was just inserted. A mark
    /// with the same tokens is evicted if no mark follows it, only the cache holds it and it has no
    /// state. Then the page before is checked in the same way, since a token sequence is evicted
    /// from its end. The request slot's own page stays and serves later requests.
    pub fn evict_duplicates(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        at: PageToOffer,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).states_kept(old(u).units()) && old(u).inv(),
            old(self).right(*old(s), run) && old(s).inv() && at.request_slot < old(
                s,
            ).request_slot_holders().len() && at.page_index < old(s).store(0).list(
                at.request_slot as int,
            ).len(),
        ensures
            final(self).right(*final(s), run) && final(s).inv(),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            final(s).unchanged_except(*old(s), -1) && final(s).request_slot_holders() == old(
                s,
            ).request_slot_holders() && final(s).marks() == old(s).marks(),
            units_stand(old(u).units(), final(u).units(), -1) && same_slots(
                old(u).units(),
                final(u).units(),
            ) && final(self).evictions_recorded(old(self)),
            forall|e: int|
                old(self).cache().stores_per_mark() <= e < old(s).count()
                    ==> #[trigger] final(s).store(e) == old(s).store(e),
            marks_subset(final(self).cache().marks_by_page(), old(self).cache().marks_by_page())
                && kept_less(final(self).cache(), old(self).cache()),
            final(self).cache().page_token_bytes() == old(self).cache().page_token_bytes()
                && final(self).cache().stores_per_mark() == old(self).cache().stores_per_mark()
                && final(self).keeps_hits(old(self)),
    {
        proof {
            reveal(marks_subset);
        }
        let ghost (was, first, first_u) = (*self, *s, *u);
        proof {
            lemma_units_same(first_u.units(), -1);
            lemma_same_slots_itself(first_u.units());
            lemma_same_stores(first);
            reveal(kept_less);
            lemma_no_eviction_to_record(was.went@, was.cache.cached(0), was.cache.cached(0));
        }
        let mut k = at.page_index;
        loop
            invariant
                self.right(*s, run) && s.inv() && self.keeps_hits(&was) && self.evictions_recorded(
                    &was,
                ) && was == *old(self) && first == *old(s) && first_u == *old(u),
                self.states_kept(u.units()) && u.inv(),
                s.unchanged_except(first, -1) && s.request_slot_holders()
                    == first.request_slot_holders() && s.marks() == first.marks() && units_stand(
                    first_u.units(),
                    u.units(),
                    -1,
                ) && same_slots(first_u.units(), u.units()),
                forall|e: int|
                    was.cache.stores_per_mark() <= e < first.count() ==> #[trigger] s.store(e)
                        == first.store(e),
                marks_subset(self.cache.marks_by_page(), was.cache.marks_by_page()) && kept_less(
                    self.cache,
                    was.cache,
                ),
                self.cache.page_token_bytes() == was.cache.page_token_bytes()
                    && self.cache.stores_per_mark() == was.cache.stores_per_mark() && 0
                    < was.cache.stores_per_mark() <= first.count(),
                at.request_slot < first.request_slot_holders().len() && k <= at.page_index
                    < first.store(0).list(at.request_slot as int).len(),
            decreases k,
        {
            proof {
                reveal(marks_subset);
            }
            proof {
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                assert(s.store(0).list(at.request_slot as int) == first.store(0).list(
                    at.request_slot as int,
                ));
            }
            let n = s.pages_of(0, at.request_slot)[k];
            let ghost (mid, t, tu) = (*self, *s, *u);
            let went = self.evict_unshared_duplicate(s, u, n, Ghost(run));
            proof {
                reveal(kept_less);
                reveal(moves_on);
                reveal(pass_positions_stay);
                lemma_units_twice(first_u.units(), tu.units(), u.units(), -1);
                lemma_same_slots_twice(first_u.units(), tu.units(), u.units());
                lemma_as_many(first, t);
                if self.records_evictions {
                    lemma_recorded_evictions_compose(
                        was.went@,
                        mid.went@,
                        self.went@,
                        was.cache.cached(0),
                        mid.cache.cached(0),
                        self.cache.cached(0),
                    );
                }
                assert forall|e: int|
                    was.cache.stores_per_mark() <= e < first.count() implies #[trigger] s.store(e)
                    == first.store(e) by {
                    assert(t.store(e) == first.store(e));
                }
            }
            if !went || k == 0 {
                return;
            }
            k -= 1;
        }
    }

    /// Evicts the first copy of mark `n` that only the cache holds, that has no kept state, and
    /// that the tree can remove.
    pub(super) fn evict_unshared_duplicate(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        n: u32,
        Ghost(run): Ghost<Loc>,
    ) -> (went: bool)
        requires
            old(self).right(*old(s), run) && old(s).inv(),
            old(self).states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && final(s).inv(),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            final(s).unchanged_except(*old(s), -1) && final(s).request_slot_holders() == old(
                s,
            ).request_slot_holders() && final(s).marks() == old(s).marks(),
            units_stand(old(u).units(), final(u).units(), -1) && same_slots(
                old(u).units(),
                final(u).units(),
            ) && final(self).evictions_recorded(old(self)),
            forall|e: int|
                old(self).cache().stores_per_mark() <= e < old(s).count()
                    ==> #[trigger] final(s).store(e) == old(s).store(e),
            marks_subset(final(self).cache().marks_by_page(), old(self).cache().marks_by_page())
                && kept_less(final(self).cache(), old(self).cache()),
            final(self).cache().page_token_bytes() == old(self).cache().page_token_bytes()
                && final(self).cache().stores_per_mark() == old(self).cache().stores_per_mark()
                && final(self).keeps_hits(old(self)),
    {
        proof {
            reveal(marks_subset);
        }
        let ghost (was, first, first_u) = (*self, *s, *u);
        proof {
            lemma_units_same(first_u.units(), -1);
            lemma_same_slots_itself(first_u.units());
            lemma_same_stores(first);
            lemma_no_eviction_to_record(was.went@, was.cache.cached(0), was.cache.cached(0));
            reveal(kept_less);
        }
        let mut next = self.cache.next_equal(n);
        let mut most = MOST_EQUAL;
        while let Some(x) = next
            invariant
                *self == was && *s == first && *u == first_u && was == *old(self) && first == *old(
                    s,
                ) && first_u == *old(u) && was.right(first, run) && first.inv(),
                was.states_kept(first_u.units()) && first_u.inv(),
                was.evictions_recorded(&was) && first.unchanged_except(first, -1) && units_stand(
                    first_u.units(),
                    first_u.units(),
                    -1,
                ) && kept_less(was.cache, was.cache),
                same_slots(first_u.units(), first_u.units()),
            decreases most,
        {
            proof {
                reveal(marks_subset);
            }
            if x == n || most == 0 {
                return false;
            }
            most -= 1;
            next = self.cache.next_equal(x);
            if self.is_unshared_without_retained_state(s, u, x, Ghost(run)) {
                let ghost before = self.cache;
                if self.cache.remove_leaf_mark(x) {
                    let ghost cut = *self;
                    proof {
                        reveal(pools_right);
                        reveal(kept_less);
                        self.cache.lemma_left(&before);
                        assert(cut.keeps_hits(&was));
                    }
                    self.apply_evictions(s, u, Ghost(before), Ghost(run));
                    assert(self.keeps_hits(&cut));
                    return true;
                }
            }
        }
        false
    }

    /// Whether mark `n` is held by the cache alone and has no kept state, on the GPU or in the
    /// host's memory. Advice.
    pub(super) fn is_unshared_without_retained_state(
        &self,
        s: &Stores,
        units: &StateUnits,
        n: u32,
        Ghost(run): Ghost<Loc>,
    ) -> (b: bool)
        requires
            self.right(*s, run) && s.inv() && units.inv(),
    {
        let Some((_, number, recurrent_state)) = self.cache.mark(n) else {
            return false;
        };
        proof {
            let c = self.cache;
            reveal(pools_right);
            reveal(pool_right);
            c.lemma_end(n as int);
            assert(c.cached(0).contains_key(c.marks_by_page()[n as int].pages[0]));
            assert(maps(c)[0] == c.cached(0) && pool_right(s.store(0).pool(), maps(c)[0]));
        }
        s.in_cache(n) && s.only_cache_holds_page(0, n) && !(recurrent_state && (
        units.is_state_offered(number) || self.cache.has_offloaded_state(CachedPageId(n))))
    }

    /// How many steps were removed from the tree and are still held.
    pub fn evicted_steps_held(&self) -> (n: usize)
        ensures
            n == self.late().len(),
    {
        self.late.len()
    }

    /// **Releases the steps that were removed from the tree**, once a scheduler iteration, after
    /// the launch, except those that a request resumes from: `on` has their numbers, and they stay
    /// held. Every other step is unchanged.
    ///
    /// The caller says which steps requests resume from. If it leaves one out, that step is
    /// released while its request still needs it, and the request's next record is refused because
    /// the step's name is gone.
    pub fn release_evicted_steps(
        &mut self,
        line: &mut Lineage,
        on: &[usize],
        Ghost(s): Ghost<Stores>,
    )
        requires
            old(line).inv() && old(self).right(s, old(line).name()) && old(self).matches_lineage(
                *old(line),
            ),
        ensures
            final(line).inv() && final(line).same_run(*old(line)),
            final(self).right(s, final(line).name()) && final(self).matches_lineage(*final(line))
                && final(self).keeps_hits(old(self)),
            final(self).cache() == old(self).cache() && final(self).records_evictions() == old(
                self,
            ).records_evictions() && final(self).untaken_evicted_marks() == old(
                self,
            ).untaken_evicted_marks(),
            all_steps_in_use(final(self).late(), on@),
            forall|u: StepHandle| #[trigger]
                old(line).fact(u) is Some && (!old(line).is_claimed(u) || !is_evicted_step(
                    old(self).late(),
                    u,
                ) || is_step_in_use(on@, old(line).fact(u)->0)) ==> final(line).keeps(
                    *old(line),
                    u,
                ),
    {
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
        }
        let ghost (first, all) = (*line, self.late@);
        let mut i = self.late.len();
        while i > 0
            invariant
                i <= self.late@.len(),
                line.inv() && line.same_run(first) && self.cache == old(self).cache
                    && self.generation == old(self).generation && self.snapshots == old(
                    self,
                ).snapshots && self.full_store_count == old(self).full_store_count
                    && self.records_evictions == old(self).records_evictions && self.went == old(
                    self,
                ).went,
                forall|k: int|
                    0 <= k < self.late@.len() ==> (#[trigger] self.late@[k]).name() == first.name(),
                forall|k: int| 0 <= k < self.late@.len() ==> all.contains(#[trigger] self.late@[k]),
                forall|k: int|
                    i <= k < self.late@.len() ==> is_step_in_use(
                        on@,
                        (#[trigger] self.late@[k]).fact(),
                    ),
                forall|u: StepHandle| #[trigger]
                    first.fact(u) is Some && (!first.is_claimed(u) || !is_evicted_step(all, u)
                        || is_step_in_use(on@, first.fact(u)->0)) ==> line.keeps(first, u),
                forall|x: StepId| #[trigger]
                    all_handles_claimed(first, x) ==> all_handles_claimed(*line, x),
            decreases i,
        {
            i -= 1;
            let held = &self.late[i];
            proof {
                line.lemma_held(held);
            }
            let stays = match line.step_number(held.step_handle()) {
                Some(n) => is_among(on, n),
                None => false,
            };
            if !stays {
                let ghost (before, had) = (*line, self.late@);
                let step = self.late.swap_remove(i);
                proof {
                    assert(had[i as int] == step && all.contains(had[i as int]));
                    assert forall|k: int| 0 <= k < self.late@.len() implies had.contains(
                        #[trigger] self.late@[k],
                    ) && self.late@[k] == had[if k == i {
                        had.len() - 1
                    } else {
                        k
                    }] by {}
                    line.lemma_held(&step);
                }
                let t = line.release(step);
                let ghost mid = *line;
                let _gone = line.forget_live_step(t);
                proof {
                    assert forall|u: StepHandle| #[trigger]
                        first.fact(u) is Some && (!first.is_claimed(u) || !is_evicted_step(all, u)
                            || is_step_in_use(on@, first.fact(u)->0)) implies line.keeps(
                        first,
                        u,
                    ) by {
                        assert(before.keeps(first, u));
                        if u.place() == t.place() {
                            before.lemma_same_place(u, t);
                            lemma_waits(all, step, u);
                        }
                        assert(mid.keeps(before, u) && line.keeps(mid, u));
                    }
                    Lineage::lemma_let_go_frees_none(before, mid, *line, t);
                    assert forall|x: StepId| #[trigger]
                        all_handles_claimed(first, x) implies all_handles_claimed(*line, x) by {
                        Lineage::lemma_none_freed(before, *line, x);
                    }
                }
            }
        }
        proof {
            assert forall|k: int| #[trigger] self.cache().marks_by_page().contains_key(k) implies {
                let f = self.cache().marks_by_page()[k].fact;
                f.step is Some && f.token_ids is Some && line.says((f.step->0).0, f.token_ids->0)
            } by {
                let f = old(self).cache().marks_by_page()[k].fact;
                Lineage::lemma_says_kept(first, *line, (f.step->0).0, f.token_ids->0);
            }
        }
    }
}

} // verus!
