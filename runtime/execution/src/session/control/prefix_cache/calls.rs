//! **The session's prefix cache, called through the engine's handle.** The running session owns the
//! cache beside the handle; the handle owns the steps and the pages, including those that the cache
//! holds. So each call here is a method of the handle that borrows the cache, and after each call
//! the two agree (`cache_right`).
//!
//! No call here gives a request tokens or changes them. A request that resumes after pages of the
//! cache has a chain of the run's own steps, and the step that it resumes from says that these
//! steps took in exactly its tokens.
#[cfg(verus_keep_ghost)]
use super::super::apart_rows::chain_true;
use super::super::marks::order::WindowedPageOrder;
use super::super::marks::PrefixMarks;
#[cfg(verus_keep_ghost)]
use super::super::marks::{
    as_mark, marks_subset, has_token_ids, kept_less, kept_more, way_of, way_to, PrefixMarkFacts,
};
#[cfg(verus_keep_ghost)]
use super::super::full::{lemma_same_steps, lemma_steps_began, waiting_page_matches, WaitingPage};
use super::super::seen::SeenThere;
#[cfg(verus_keep_ghost)]
use super::super::seen::{pages_since, SeenLast};
use super::super::SessionName;
use super::super::EngineHandle;
#[cfg(verus_keep_ghost)]
use super::cells::{
    cells_kept, chain_matches_lineage, chains_true, lemma_cells_begin, lemma_chain_there,
    lemma_chains_later, lemma_chains_less, lemma_chains_more, lemma_cells_fewer, lemma_cells_none,
    lemma_cells_stay, lemma_cells_log, lemma_cells_more, lemma_mark_place, lemma_mark_step,
    lemma_page_full, InsertedPage,
};
#[cfg(verus_keep_ghost)]
use super::{
    no_front_released, has_pages, hit_mark, hit_of, hit_right, joins_on, lemma_units_same,
    lemma_path_mark_matches_prefix, maps, slot_page_matches_mark, way_pages,
    worth::only_states_freed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::shared::{
    claims_stay, lemma_claims_stay, lemma_same_cached, none_cached,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    cached::{states_distinct, pool_right, rooted, states_right, CachedPages},
    units::RecurrentStatePool,
    held::holder_unaffected,
    request_slots::{
        stays_cached,
        ways::{lemma_pools_stay, pools_right},
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::has_cells;
#[cfg(verus_keep_ghost)]
use super::either::{
    begins_after_windowed_pages, got_pages, lemma_windowed_came, lemma_windowed_goes_on,
    lemma_windowed_kept_on, lemma_windowed_less, lemma_windowed_new, less, windowed_pages_right,
    marks_only_removed,
};
use super::either::MarksKept;
use super::windowed_pages::WindowedPages;
#[cfg(verus_keep_ghost)]
use super::windowed_pools::windowed_pools;
#[cfg(verus_keep_ghost)]
use super::windowed::fewer;
use super::windowed::Windowed;
use super::worth::StateEviction;
use super::{PrefixHit, ReuseRefused, OfferedPage, PrefixCacheCoordinator};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::RequestSlotPages;
use coral_memory_pools::request_slots::PageToOffer;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::Stores;
use coral_runtime_session_tables::lineage::StepHandle;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    ClaimedStep, input_edge, lemma_chain_low, lemma_chain_take, lemma_chain_unique, Lineage,
    StepFact,
};
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_associative};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

pub(super) mod restore;
mod copies;
pub(super) mod run;

verus! {

/// **What holds between the handle and the cache between any two calls.** The pools and the units
/// agree with the tree, the run says of each mark's step what the mark says, and the pages on the
/// way to each mark hold its chain. For every mark, wherever its page is, the run confirms the
/// chain. A token has four bytes, and a page of the tree is a page of the first store, which keeps
/// every page. The other stores are windowed, and what the cache has of them is in a table beside
/// the tree ([`windowed_pages_right`]).
#[verifier::opaque]
pub open spec fn cache_right<C: PrefixMarks>(h: SeenLast, f: MarksKept<C>) -> bool {
    let c = f.prefix_cache().cache();
    h.lineage.width() == 4 && ({
        let x = h.pages;
        &&& f.right(x.stores(), h.lineage.name()) && f.prefix_cache().matches_lineage(h.lineage)
            && c.stores_per_mark() == 1 && f.states_kept(x.units())
        &&& chains_true(c, h.lineage) && cells_kept(
            c,
            x,
            h.lineage.step_graph(),
            h.lineage.schema(),
        ) && first_kept(x, c.page_token_bytes()) && windowed_pages_right(f, x)
    })
}

/// Steps do not read the first store through a window, and `bytes` bytes of tokens fill one of its
/// pages.
// verus-lint: allow(no-new-open-spec): two numbers of one store
pub open spec fn first_kept(x: RequestSlotPages, bytes: nat) -> bool {
    0 < x.stores().count() && x.back(0) is None && 0 < x.sizes()[0] && x.sizes()[0] * 4 == bytes
}

/// **The session's prefix cache**: the tree with what belongs to it, and the last state of the
/// handle that it saw (`SeenLast`). An owner of the handle and of this knows that they fit,
/// whatever the handle did between two calls.
pub struct Cache<C: PrefixMarks> {
    pub(super) prefix_cache: MarksKept<C>,
    there: SeenThere,
}

impl<C: PrefixMarks> Cache<C> {
    /// How many steps left the tree and are not released yet.
    pub fn evicted_steps_held(&self) -> (n: usize)
        ensures
            n == self.evicted_steps().len(),
    {
        self.prefix_cache.evicted_steps_held()
    }

    /// It belongs to the session with these names, and is right for the last state that it saw.
    pub closed spec fn inv(&self, session: SessionName) -> bool {
        self.there.name() == session.cache && self.there.seen().lineage.name() == session.steps
            && cache_right(self.there.seen(), self.prefix_cache)
    }

    /// The tree.
    pub closed spec fn tree(&self) -> C {
        self.prefix_cache.prefix_cache().cache()
    }

    /// The table of the windowed pages, for a model with windowed stores.
    pub closed spec fn windowed_pages(&self) -> Option<WindowedPages> {
        self.prefix_cache.windowed_pages()
    }

    /// The steps that left the tree and are not released yet.
    pub closed spec fn evicted_steps(&self) -> Seq<ClaimedStep> {
        self.prefix_cache.prefix_cache().late()
    }

    /// `PrefixCacheCoordinator::found`.
    pub closed spec fn found(&self, hit: PrefixHit<C::Place>, text: Seq<u8>) -> bool {
        self.prefix_cache.prefix_cache().found(hit, text)
    }

    /// `PrefixCacheCoordinator::keeps_hits`.
    pub closed spec fn keeps_hits(&self, was: &Self) -> bool {
        self.prefix_cache.prefix_cache().keeps_hits(&was.prefix_cache.prefix_cache())
    }

    /// If the cache keeps its hits, each hit that was found stays valid.
    pub proof fn lemma_hits(&self, was: &Self, hit: PrefixHit<C::Place>, text: Seq<u8>)
        requires
            self.keeps_hits(was) && was.found(hit, text),
        ensures
            self.found(hit, text),
    {
        self.prefix_cache.prefix_cache().lemma_hits(&was.prefix_cache.prefix_cache(), hit, text);
    }
}

/// **`page` is the first waiting page, and `t` the step at its end**: the handle's list gives its
/// number (`full::waiting_page_matches`), and the run gives what it took in. `size`: the number of
/// bytes of a page's tokens.
// verus-lint: allow(no-new-open-spec): one page and one step
pub open spec fn waits_first(h: SeenLast, t: StepHandle, page: OfferedPage<'_>, size: nat) -> bool {
    let (x, m) = (h.pages, PageToOffer { request_slot: page.request_slot, page_index: page.page });
    &&& x.stores().marks().len() > 0 && x.stores().marks()[0] == m && waiting_page_matches(
        x,
        m,
        WaitingPage { position: m, number: page.number },
    )
    &&& page.tokens_end_with_page(size) && h.lineage.fact(t) is Some && h.lineage.fact(t)->0.step
        == Some(StepId(page.number as nat)) && h.lineage.fact(t)->0.token_ids == Some(page.text@)
}

/// The handle `now` is `was` with other owners of pages; the cells hold the same steps.
spec fn same_cells<O: OpList, R: StepRule<O>>(
    was: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
) -> bool {
    &&& now.steps == was.steps
    &&& ({
        let (x, y) = (was.pages, now.pages);
        &&& y.log() == x.log() && y.sizes() == x.sizes() && y.stores().count() == x.stores().count()
        &&& forall|e: int| #[trigger] y.back(e) == x.back(e)
    })
}

/// `cache_right` holds after marks are removed, or if none is.
proof fn lemma_cache_less<O: OpList, R: StepRule<O>, C: PrefixMarks>(
    was: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    f: MarksKept<C>,
    g: MarksKept<C>,
)
    requires
        cache_right(was.now(), f) && same_cells(was, now) && g.right(
            now.pages.stores(),
            now.steps.name(),
        ) && less(g, f) && g.states_kept(now.pages.units()),
        g.prefix_cache().cache().page_token_bytes() == f.prefix_cache().cache().page_token_bytes()
            && g.prefix_cache().cache().stores_per_mark()
            == f.prefix_cache().cache().stores_per_mark(),
        marks_subset(
            g.prefix_cache().cache().marks_by_page(),
            f.prefix_cache().cache().marks_by_page(),
        ),
        kept_less(g.prefix_cache().cache(), f.prefix_cache().cache()),
    ensures
        cache_right(now.now(), g),
{
    reveal(marks_subset);
    reveal(kept_less);
    reveal(kept_more);
    reveal(PrefixCacheCoordinator::matches_lineage);
    reveal(cache_right);
    let (x, y, d, r) = (was.pages, now.pages, was.steps.step_graph(), was.steps.schema());
    let (a, b) = (f.prefix_cache(), g.prefix_cache());
    g.lemma_right(y.stores(), now.steps.name());
    assert(b.cache().inv());
    lemma_chains_less(a.cache(), b.cache(), was.steps);
    lemma_cells_fewer(a.cache(), b.cache(), x, d, r);
    lemma_cells_log(b.cache(), x, y, d, r);
    lemma_windowed_less(f, g, x, y);
    assert(y.back(0) == x.back(0));
    assert(b.matches_lineage(now.steps)) by {
        assert(a.matches_lineage(was.steps));
        assert forall|n: int| #[trigger]
            b.cache().marks_by_page().contains_key(n) implies b.cache().marks_by_page()[n]
            == a.cache().marks_by_page()[n] && a.cache().marks_by_page().contains_key(n) by {}
    }
}

/// In the first store, which is not read through a window, every request slot still has its first
/// page.
proof fn lemma_none_left_now(x: RequestSlotPages)
    requires
        x.inv() && x.stores().inv() && 0 < x.stores().count() && 0 < x.sizes()[0] && x.back(
            0,
        ) is None,
    ensures
        no_front_released(x.stores(), 1),
{
    reveal(no_front_released);
    assert forall|e: int, q: int|
        0 <= e < 1 && 0 <= q
            < x.stores().request_slot_holders().len() implies #[trigger] x.stores().store(e).first(
        q,
    ) == 0 by {
        x.stores().lemma_request_slot(e, q);
        if x.stores().request_slot_holders()[q] is Some {
            x.lemma_request_slot_cells(0, q);
            assert(x.first(0, q) == 0);
            x.stores().lemma_first(0, q);
            x.lemma_first(0, q);
        }
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **How much of `text` the cache has** (`PrefixCacheCoordinator::look`), within its first
    /// `upto` bytes.
    pub fn cache_lookup<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<C>,
        text: &[u8],
        upto: usize,
        now: u64,
    ) -> (hit: PrefixHit<C::Place>)
        requires
            old(self).inv() && old(f).inv(old(self).name()) && upto <= text@.len(),
        ensures
            final(self).only_pages(*old(self)) && final(self).pages() == old(self).pages(),
            final(f).inv(final(self).name()) && final(f).keeps_hits(old(f))
                && final(f).tree().page_token_bytes() == old(f).tree().page_token_bytes(),
            final(f).found(hit, text@) && hit_right(final(f).tree(), hit, text@)
                && hit.matched_bytes <= hit.longest_match_bytes <= upto,
            forall|n: usize|
                n * final(f).tree().page_token_bytes() <= hit.matched_bytes ==> final(f).found(
                    #[trigger] hit_of(hit, n),
                    text@,
                ),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
        }
        let ghost was = f.prefix_cache;
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            self.pages.lemma_parts();
            self.pages.lemma_units_ready();
        }
        let hit = f.prefix_cache.look(
            self.pages.stores_now(),
            self.pages.units_now(),
            text,
            upto,
            now,
            Ghost(self.steps.name()),
        );
        proof {
            f.prefix_cache.prefix_cache().cache().lemma_same(&was.prefix_cache().cache());
            lemma_cache_less(*self, *self, was, f.prefix_cache);
        }
        self.seen.see(&mut f.there, Ghost(self.now()), Ghost(self.steps), Ghost(self.pages));
        hit
    }

    /// **Evicts pages of the cache until `want` pages of the first store are free or will be, and
    /// `windowed_pages` pages of each windowed store** (`MarksKept::make_room`). Returns how many
    /// were evicted, and how many are free or will be, first for the stores that keep every page
    /// and then for the windowed ones, each for the store that has the fewest. For a kind without a
    /// store that number is `usize::MAX`.
    pub fn cache_room<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<C>,
        want: usize,
        windowed_pages: usize,
    ) -> (n: (usize, (usize, usize)))
        requires
            old(self).inv() && old(f).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)),
            final(self).cache_moved(*old(self)),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
        }
        let ghost (was, prefix_cache, run) = (*self, f.prefix_cache, self.steps.name());
        proof {
            self.lemma_catch_up(f);
            reveal(marks_only_removed);
            reveal(cache_right);
            was.lemma_pages();
            was.pages.lemma_parts();
        }
        let x = &mut self.pages;
        let ghost before = *x;
        proof {
            before.lemma_units_ready();
        }
        let (lent, units) = x.lend_both();
        proof {
            f.prefix_cache.lemma_right(*lent, run);
        }
        // A page that is evicted while a record runs is free only after that record. So the number
        // evicted is counted from the pages that are free or will be.
        let had = f.prefix_cache.short_of_all(lent);
        let _all = f.prefix_cache.make_room(lent, units, want, windowed_pages, Ghost(run));
        proof {
            f.prefix_cache.lemma_right(*lent, run);
        }
        let has = f.prefix_cache.short_of_all(lent);
        proof {
            x.lemma_lent_both(before);
        }
        proof {
            self.lemma_cache_moved(was);
            lemma_cache_less(was, *self, prefix_cache, f.prefix_cache);
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
        let went = had.0.saturating_sub(has.0).saturating_add(had.1.saturating_sub(has.1));
        (went, (usize::MAX - has.0, usize::MAX - has.1))
    }

    /// **Frees the states that serve no request any more** (`worth::needless_go`), or the oldest
    /// one if a place is wanted (`worth::evict_states_for_places`), so that their units can be used
    /// again. The tree and its pages are unchanged.
    pub fn cache_tidy<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<C>,
        worth: &mut C::States,
        which: StateEviction,
    )
        requires
            old(self).inv() && old(f).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)) && final(f).tree() == old(f).tree(),
            final(self).cache_moved(*old(self)),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
            reveal(only_states_freed);
        }
        let ghost (was, run) = (*self, self.steps.name());
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            was.lemma_pages();
            was.pages.lemma_parts();
        }
        let x = &mut self.pages;
        let ghost before = *x;
        proof {
            before.lemma_units_ready();
            f.prefix_cache.lemma_right(before.stores(), run);
        }
        f.prefix_cache.tidy(worth, which, x.lend_units(), Ghost(before.stores()), Ghost(run));
        proof {
            x.lemma_lent_units(before);
            lemma_same_cached(before.stores(), x.stores());
            // The stores did not move.
            before.stores().lemma_itself_but(-1);
        }
        proof {
            self.lemma_cache_moved(was);
            f.prefix_cache.prefix_cache().lemma_hits_kept(
                &f.prefix_cache.prefix_cache(),
                &f.prefix_cache.prefix_cache(),
            );
            reveal(fewer);
            lemma_cache_less(was, *self, f.prefix_cache, f.prefix_cache);
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
    }

    /// How many states are only on the GPU (`worth::device_only_state_count`).
    pub fn cache_alone<C: PrefixMarks>(&self, f: &Cache<C>, worth: &C::States) -> (n: usize)
        requires
            self.inv() && f.inv(self.name()),
    {
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            self.pages.lemma_parts();
        }
        f.prefix_cache.alone(
            worth,
            self.pages.units_now(),
            Ghost(self.pages.stores()),
            Ghost(self.steps.name()),
        )
    }

    /// **The request in slot `q` had a fault: removes from the cache all its pages and every page
    /// that follows one of them** (`PrefixCacheCoordinator::invalidate`).
    pub fn cache_invalidate<C: PrefixMarks>(&mut self, f: &mut Cache<C>, q: usize)
        requires
            old(self).inv() && old(f).inv(old(self).name()),
            q < old(self).pages().stores().request_slot_holders().len(),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)),
            final(self).cache_moved(*old(self)),
            ({
                let x = old(self).pages();
                forall|i: int|
                    0 <= i < x.stores().store(0).list(q as int).len() ==> !final(f).tree().cached(
                        0,
                    ).contains_key(#[trigger] x.stores().store(0).list(q as int)[i] as int)
            }),
            // None of its windowed pages is in the cache either.
            final(f).windowed_pages() matches Some(t) ==> ({
                let x = old(self).pages();
                forall|i: int, k: int|
                    #![trigger x.stores().store(1 + i).list(q as int)[k]]
                    0 <= i < t.stores() && 0 <= k < x.stores().store(1 + i).list(q as int).len()
                        ==> !t.cached(i).contains_key(
                        x.stores().store(1 + i).list(q as int)[k] as int,
                    )
            }),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
            reveal(has_pages);
        }
        let ghost (was, prefix_cache, run) = (*self, f.prefix_cache, self.steps.name());
        proof {
            self.lemma_catch_up(f);
            reveal(marks_only_removed);
            reveal(cache_right);
            was.lemma_pages();
            was.pages.lemma_parts();
        }
        let x = &mut self.pages;
        let ghost before = *x;
        proof {
            before.lemma_units_ready();
        }
        let (lent, units) = x.lend_both();
        f.prefix_cache.invalidate(lent, units, q, Ghost(run));
        proof {
            x.lemma_lent_both(before);
        }
        proof {
            self.lemma_cache_moved(was);
            lemma_cache_less(was, *self, prefix_cache, f.prefix_cache);
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
    }

    /// Only the owners of pages changed: every request slot is unchanged, and so are the cells.
    pub closed spec fn cache_moved(&self, was: Self) -> bool {
        same_cells(was, *self) && self.pages.stores().marks() == was.pages.stores().marks() && (
        forall|q: int| #[trigger] self.pages.judged_to(q) == was.pages.judged_to(q))
            && self.pages.inv() && self.pages.same_sizes(was.pages)
            && self.pages.stores().request_slot_holders()
            == was.pages.stores().request_slot_holders() && self.pages.stores().unchanged_except(
            was.pages.stores(),
            -1,
        ) && self.pages.adds_no_state(was.pages) && forall|q: int| #[trigger]
            self.pages.chain(q) == was.pages.chain(q)
    }

    /// After such a change the handle is right, and only its pages changed.
    proof fn lemma_cache_moved(&self, was: Self)
        requires
            was.inv() && self.cache_moved(was) && *self == (EngineHandle {
                pages: self.pages,
                ..was
            }),
        ensures
            self.pages_stand() && self.full.right(self.pages) && self.recurrent_states.since(
                self.pages.units(),
            ),
            self.same_session(was),
    {
        broadcast use crate::session::control::pass_positions::group_names;

        self.recurrent_states.lemma_stay(was.pages, self.pages);
        reveal(Stores::slots_unchanged_except);
        assert(self.pages.stores().last_invocations() == was.pages.stores().last_invocations());
        was.lemma_pages_waited(*self);
        lemma_same_steps(was.pages, self.pages);
        self.full.lemma_stays(was.pages, self.pages);
    }

    /// The step at the end of page `n` of request slot `q`. The slot's chain has it at that place,
    /// so the step's own chain is a prefix of the slot's.
    proof fn lemma_page_chain(&self, t: StepHandle, q: int, n: int)
        requires
            self.inv() && (0 <= q < self.pages().stores().request_slot_holders().len() && 1 <= n
                <= self.pages().chain(q).len()),
            self.steps().fact(t) matches Some(a) && a.step == Some(self.pages().chain(q)[n - 1]),
        ensures
            ({
                let (chain, d, g) = (
                    self.pages().chain(q),
                    self.steps().step_graph(),
                    self.steps().schema(),
                );
                self.steps().fact(t)->0.chain == chain.take(n) && chain_true(d, g, chain)
                    && chain_true(d, g, chain.take(n))
            }),
    {
        let (chain, d, g) = (
            self.pages().chain(q),
            self.steps().step_graph(),
            self.steps().schema(),
        );
        self.lemma_request_slot_chain(q);
        let e = input_edge(g)->0;
        self.steps.lemma_fact_chain(t);
        lemma_chain_take(d, chain.last(), e, chain, n - 1);
        lemma_chain_unique(d, chain[n - 1], e, self.steps().fact(t)->0.chain, chain.take(n));
    }

    /// **Inserts a full page whose tokens are all checked into the cache**
    /// (`PrefixCacheCoordinator::offer`): the first of the waiting ones. `t`: the step at its end,
    /// which the cache holds from then on. `Err`: the step is returned, and the page stays the
    /// request's alone.
    pub fn cache_offer<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<C>,
        t: StepHandle,
        page: &OfferedPage<'_>,
        now: u64,
    ) -> (r: Result<(), StepHandle>)
        requires
            old(self).inv() && old(f).inv(old(self).name()),
            waits_first(old(self).now(), t, *page, old(f).tree().page_token_bytes()),
        ensures
            final(self).inv() && final(self).same_session(*old(self))
                && final(self).steps().same_run(old(self).steps()),
            final(f).inv(final(self).name()) && final(f).keeps_hits(old(f))
                && final(f).tree().page_token_bytes() == old(f).tree().page_token_bytes(),
            forall|u: StepHandle| #[trigger]
                old(self).steps().fact(u) is Some && u.place() != t.place()
                    ==> final(self).steps().keeps(old(self).steps(), u),
            ({
                let (x, y) = (old(self).pages(), final(self).pages());
                y.stores().marks() == x.stores().marks().drop_first()
                    && y.stores().request_slot_holders() == x.stores().request_slot_holders()
                    && y.stores().unchanged_except(x.stores(), -1)
            }),
            forall|q: int| #[trigger] final(self).pages().chain(q) == old(self).pages().chain(q),
            r matches Err(back) ==> back == t && final(self).steps().fact(t) == old(
                self,
            ).steps().fact(t),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
            reveal(has_pages);
        }
        let ghost (was, prefix_cache, run, w) = (*self, f.prefix_cache, self.steps, page.text@);
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            was.lemma_offered(prefix_cache, t, page);
        }
        let x = &mut self.pages;
        let ghost before = *x;
        proof {
            before.lemma_units_ready();
        }
        let (lent, units) = x.lend_both();
        let r = f.prefix_cache.offer(lent, units, &mut self.steps, t, page, now);
        proof {
            x.lemma_lent_both(before);
            lemma_same_steps(before, *x);
            reveal(Stores::slots_unchanged_except);
        }
        self.full.pop_waiting_page(Ghost(before), Ghost(*x));
        proof {
            let (y, d, g) = (self.pages, run.step_graph(), run.schema());
            run.lemma_went_on_itself();
            Lineage::lemma_went_on_same(run, run, self.steps);
            lemma_chains_later(prefix_cache.prefix_cache().cache(), run, self.steps);
            if r is Ok {
                run.lemma_says(t);
                was.lemma_offered_chain(t, page);
                assert(chain_matches_lineage(self.steps, run.fact(t)->0)) by {
                    Lineage::lemma_says_kept(run, self.steps, page.number as nat, w);
                }
                lemma_chains_more(
                    prefix_cache.prefix_cache().cache(),
                    f.prefix_cache.prefix_cache().cache(),
                    self.steps,
                    run.fact(t)->0,
                );
                f.prefix_cache.lemma_right(y.stores(), run.name());
                was.lemma_offered_cells(f.prefix_cache.prefix_cache(), prefix_cache, t, page, y);
                was.lemma_offered_windowed(f.prefix_cache, prefix_cache, t, page, y);
            } else {
                f.prefix_cache.lemma_right(y.stores(), run.name());
                assert(f.prefix_cache.prefix_cache().cache().inv());
                lemma_chains_less(
                    prefix_cache.prefix_cache().cache(),
                    f.prefix_cache.prefix_cache().cache(),
                    self.steps,
                );
                lemma_cells_fewer(
                    prefix_cache.prefix_cache().cache(),
                    f.prefix_cache.prefix_cache().cache(),
                    before,
                    d,
                    g,
                );
                lemma_windowed_less(prefix_cache, f.prefix_cache, before, y);
            }
            lemma_cells_log(f.prefix_cache.prefix_cache().cache(), before, y, d, g);
            assert(y.back(0) == before.back(0));
            let mid = EngineHandle { pages: self.pages, ..was };
            was.lemma_pages_waited(mid);
            assert(mid.pages_stand());
            self.recurrent_states.lemma_stay(was.pages, self.pages);
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
        r
    }

    /// **Evicts duplicate pages that serve no request at once**
    /// (`PrefixCacheCoordinator::evict_duplicates`), after an offer that was accepted. `at` is the
    /// page that was just inserted.
    pub fn cache_evict_duplicates<C: PrefixMarks>(&mut self, f: &mut Cache<C>, at: PageToOffer)
        requires
            old(self).inv() && old(f).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)) && final(f).tree().page_token_bytes() == old(
                f,
            ).tree().page_token_bytes(),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
            reveal(PrefixCacheCoordinator::matches_lineage);
            self.lemma_catch_up(f);
            reveal(marks_only_removed);
            reveal(cache_right);
            self.lemma_pages();
            self.pages.lemma_parts();
        }
        if !self.pages.is_assigned(at.request_slot) || at.page_index >= self.pages.pages_of(
            0,
            at.request_slot,
        ).len() {
            return;
        }
        let ghost (was, prefix_cache, run) = (*self, f.prefix_cache, self.steps.name());
        let x = &mut self.pages;
        let ghost before = *x;
        proof {
            before.lemma_units_ready();
        }
        let (lent, units) = x.lend_both();
        f.prefix_cache.evict_duplicates(lent, units, at, Ghost(run));
        proof {
            x.lemma_lent_both(before);
        }
        proof {
            self.lemma_cache_moved(was);
            lemma_cache_less(was, *self, prefix_cache, f.prefix_cache);
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
    }

    /// The hit whose path ends with page `last` of the first store
    /// (`PrefixCacheCoordinator::front_of`): a restored request resumes after the marks that were
    /// found, and not after others with the same tokens.
    pub fn cache_front<C: PrefixMarks>(
        &self,
        f: &Cache<C>,
        last: u32,
        pages: usize,
        text: Ghost<Seq<u8>>,
    ) -> (hit: Option<PrefixHit<C::Place>>)
        requires
            self.inv() && f.inv(self.name()) && pages > 0 && pages * f.tree().page_token_bytes()
                <= text@.len() <= usize::MAX,
            has_token_ids(
                f.tree().marks_by_page(),
                Some(last as int),
                text@.subrange(0, (pages * f.tree().page_token_bytes()) as int),
            ),
        ensures
            hit matches Some(hit) ==> f.found(hit, text@) && hit.resumable_pages == pages,
    {
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            self.pages.lemma_parts();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        match &f.prefix_cache {
            MarksKept::Whole(s) => s.front_of(
                last,
                pages,
                text,
                Ghost(self.pages.stores()),
                Ghost(self.steps.name()),
            ),
            MarksKept::Windowed(_) => None,
        }
    }

    /// **The page before the offered one, if the cache has it, is where the request slot's tokens
    /// say.** No caller has to track this: the mark's step and the slot's step are in the same
    /// cell, so the mark's chain is a prefix of the slot's, and the run says of both what they took
    /// in.
    proof fn lemma_page_before<C: PrefixMarks>(
        &self,
        f: MarksKept<C>,
        t: StepHandle,
        page: &OfferedPage<'_>,
    )
        requires
            self.inv() && cache_right(self.now(), f) && page.page > 0,
            waits_first(self.now(), t, *page, f.prefix_cache().cache().page_token_bytes()),
            self.pages().stores().request_slot_holders()[page.request_slot as int] is Some
                && page.page <= self.pages().stores().store(0).list(page.request_slot as int).len(),
        ensures
            slot_page_matches_mark(
                f.prefix_cache().cache(),
                self.pages().stores(),
                page.request_slot as int,
                page.text@,
                page.page - 1,
            ),
            joins_on(
                f.prefix_cache().cache(),
                self.pages().stores(),
                *page,
                self.steps().fact(t)->0.chain,
            ),
    {
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(has_pages);
        reveal(joins_on);
        reveal(cache_right);
        self.lemma_pages();
        f.lemma_right(self.pages().stores(), self.steps().name());
        let (c, x, w, q, k) = (
            f.prefix_cache().cache(),
            self.pages(),
            page.text@,
            page.request_slot as int,
            page.page as int,
        );
        let (d, g, size) = (self.steps().step_graph(), self.steps().schema(), x.sizes()[0] as int);
        let n = (k + 1) * size;
        let list = x.stores().store(0).list(q);
        if c.cached(0).contains_key(list[k - 1] as int) {
            self.lemma_pages();
            self.lemma_page_chain(t, q, n);
            assert(x.back(0) is None);
            x.lemma_request_slot_cells(0, q);
            vstd::arithmetic::mul::lemma_mul_inequality(k, k + 1, size);
            // The mark with that page is the one that has its number.
            let p = list[k - 1] as int;
            let n0 = c.lemma_page_end(0, p);
            c.lemma_end(n0);
            assert(n0 == p);
            lemma_mark_place(c, x, d, g, p, q, k - 1);
            let (a, b) = (c.marks_by_page()[p].fact, self.steps().fact(t)->0);
            let v = a.token_ids->0;
            assert(self.steps().says((a.step->0).0, v));
            lemma_mark_step(c, x, d, g, p);
            self.steps.lemma_says(t);
            self.steps.lemma_fact_chain(t);
            assert(a.chain =~= b.chain.take(a.chain.len() as int));
            self.steps.lemma_says_front((a.step->0).0, v, page.number as nat, w, a.chain, b.chain);
            assert(w.subrange(0, (k - 1 + 1) * c.page_token_bytes()) =~= v);
            assert(b.chain.take(a.chain.len() as int).is_prefix_of(b.chain));
        } else if has_pages(c, x.stores(), q, w, k - 1) {
            // A mark's page is in the cache.
            c.lemma_end(list[k - 1] as int);
        }
    }

    /// The step at the end of the first waiting page ends its own chain, which is a request's.
    proof fn lemma_offered_chain(&self, t: StepHandle, page: &OfferedPage<'_>)
        requires
            self.inv() && self.steps.fact(t) is Some && self.steps.fact(t)->0.step == Some(
                StepId(page.number as nat),
            ) && self.steps.fact(t)->0.token_ids == Some(page.text@),
        ensures
            ({
                let f = self.steps.fact(t)->0;
                chain_true(self.steps.step_graph(), self.steps.schema(), f.chain) && f.step == Some(
                    f.chain.last(),
                )
            }),
    {
        self.steps.lemma_fact_chain(t);
        self.steps.lemma_chain_parents(t);
        let c = self.steps.fact(t)->0.chain;
        assert(c[c.len() - 1] == c.last());
    }

    /// After the insertion, the tree's pages hold the right cells for the new page too, since they
    /// are the request slot's own.
    proof fn lemma_offered_cells<C: PrefixMarks>(
        &self,
        f: PrefixCacheCoordinator<C>,
        kept: MarksKept<C>,
        t: StepHandle,
        page: &OfferedPage<'_>,
        y: RequestSlotPages,
    )
        requires
            self.inv() && cache_right(self.now(), kept),
            waits_first(self.now(), t, *page, kept.prefix_cache().cache().page_token_bytes()),
            ({
                let (x, w, prefix_cache) = (self.pages(), page.text@, kept.prefix_cache());
                let n = x.stores().store(0).list(page.request_slot as int)[page.page as int] as int;
                &&& x.stores().request_slot_holders()[page.request_slot as int] is Some
                    && y.stores().unchanged_except(x.stores(), -1) && f.right(
                    y.stores(),
                    self.steps().name(),
                )
                &&& f.cache().page_token_bytes() == prefix_cache.cache().page_token_bytes()
                    && f.cache().stores_per_mark() == prefix_cache.cache().stores_per_mark()
                &&& !prefix_cache.cache().marks_by_page().contains_key(n)
                    && f.cache().marks_by_page().contains_key(n) && f.cache().marks_by_page()
                    == prefix_cache.cache().marks_by_page().insert(n, f.cache().marks_by_page()[n])
                &&& f.cache().marks_by_page()[n].fact == self.steps().fact(t)->0
                    && f.cache().marks_by_page()[n].before == super::cached_parent_of(
                    x.stores(),
                    *page,
                )
                &&& super::has_pages(
                    f.cache(),
                    y.stores(),
                    page.request_slot as int,
                    w,
                    page.page as int,
                )
                &&& page.page > 0 ==> super::has_pages(
                    prefix_cache.cache(),
                    x.stores(),
                    page.request_slot as int,
                    w,
                    page.page - 1,
                )
            }),
        ensures
            cells_kept(f.cache(), self.pages(), self.steps().step_graph(), self.steps().schema()),
    {
        reveal(InsertedPage::right);
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(has_pages);
        reveal(cache_right);
        reveal(Stores::slots_unchanged_except);
        let prefix_cache = kept.prefix_cache();
        kept.lemma_right(self.pages().stores(), self.steps().name());
        let (x, w, q, k) = (self.pages(), page.text@, page.request_slot as int, page.page as int);
        let n = (k + 1) * x.sizes()[0];
        let (d, g, c, now) = (
            self.steps().step_graph(),
            self.steps().schema(),
            prefix_cache.cache(),
            f.cache(),
        );
        self.lemma_pages();
        assert(x.back(0) is None);
        // Four bytes a token.
        lemma_mul_is_associative(k + 1, x.sizes()[0] as int, 4);
        self.lemma_page_chain(t, q, n);
        let p = x.stores().store(0).list(q)[k] as int;
        now.lemma_end(p);
        let a = InsertedPage { was: c, mark: now.marks_by_page()[p], request_slot: q, page: k };
        assert(now.marks_by_page() == c.marks_by_page().insert(a.mark.pages[0], a.mark));
        self.steps.lemma_says(t);
        assert(w.subrange(0, (k + 1) * now.page_token_bytes()) =~= w);
        assert forall|e: int|
            0 <= e < c.stores_per_mark() && 0 < #[trigger] x.sizes()[e] implies a.in_store(
            x,
            e,
        ) by {
            assert(x.back(e) is None);
            x.lemma_request_slot_cells(e, q);
            // A waiting page is no longer open.
            assert((k + 1) * x.sizes()[e] <= x.filled(e, q) <= x.chain(q).len()) by {
                let m = x.stores().marks()[0];
                x.lemma_parts();
                x.stores().lemma_mark(0);
                assert(x.stores().may_wait(m, e));
                lemma_mul_inequality(1, k + 1, x.sizes()[0] as int);
                lemma_page_full(x, m, e);
            }
            assert(now.marks_by_page()[p].pages[e] == y.stores().store(e).list(q)[k]);
            assert(y.stores().store(e).list(q) == x.stores().store(e).list(q));
        }
        assert(a.right(now, x, d, g));
        lemma_cells_more(a, now, x, d, g);
    }

    /// The table has the windowed pages of the inserted page, with the right cells.
    proof fn lemma_offered_windowed<C: PrefixMarks>(
        &self,
        f: MarksKept<C>,
        kept: MarksKept<C>,
        t: StepHandle,
        page: &OfferedPage<'_>,
        y: RequestSlotPages,
    )
        requires
            self.inv() && cache_right(self.now(), kept),
            waits_first(self.now(), t, *page, kept.prefix_cache().cache().page_token_bytes()),
            f.prefix_cache().cache().inv() && f.prefix_cache().cache().stores_per_mark() == 1
                && f.prefix_cache().cache().page_token_bytes()
                == kept.prefix_cache().cache().page_token_bytes(),
            ({
                let (x, w, c, d, q, k) = (
                    self.pages(),
                    page.text@,
                    kept.prefix_cache().cache(),
                    f.prefix_cache().cache(),
                    page.request_slot as int,
                    page.page as int,
                );
                let n = x.stores().store(0).list(q)[k] as int;
                &&& y.stores().unchanged_except(x.stores(), -1) && y.log() == x.log() && y.sizes()
                    == x.sizes() && forall|e: int| #[trigger] y.back(e) == x.back(e)
                &&& !c.marks_by_page().contains_key(n) && d.marks_by_page().contains_key(n)
                    && d.marks_by_page() == c.marks_by_page().insert(n, d.marks_by_page()[n])
                &&& d.marks_by_page()[n].fact == self.steps().fact(t)->0
                    && d.marks_by_page()[n].before == super::cached_parent_of(x.stores(), *page)
                &&& super::has_pages(d, y.stores(), q, w, k)
                &&& match (kept, f) {
                    (MarksKept::Whole(_), MarksKept::Whole(_)) => true,
                    (MarksKept::Windowed(a), MarksKept::Windowed(b)) => a.back() == b.back()
                        && got_pages(
                        b.windowed_pages(),
                        a.windowed_pages(),
                        x.stores().store(0).list(q)[k] as int,
                        y.stores(),
                        1,
                        q,
                        k,
                    ),
                    _ => false,
                }
            }),
        ensures
            windowed_pages_right(f, y),
    {
        reveal(cache_right);
        reveal(Stores::slots_unchanged_except);
        let (x, m) = (
            self.pages(),
            PageToOffer { request_slot: page.request_slot, page_index: page.page },
        );
        self.lemma_pages();
        x.lemma_parts();
        x.stores().lemma_mark(0);
        self.lemma_page_chain(t, page.request_slot as int, (page.page + 1) * x.sizes()[0]);
        lemma_windowed_came(kept, f, x, y, page.text@, m);
    }

    /// What is known about the first waiting page: its request slot, that it has tokens, and where
    /// the page before it is.
    proof fn lemma_offered<C: PrefixMarks>(
        &self,
        prefix_cache: MarksKept<C>,
        t: StepHandle,
        page: &OfferedPage<'_>,
    )
        requires
            self.inv() && cache_right(self.now(), prefix_cache),
            waits_first(
                self.now(),
                t,
                *page,
                prefix_cache.prefix_cache().cache().page_token_bytes(),
            ),
        ensures
            self.pages().inv() && self.pages().stores().inv(),
            page.request_slot < self.pages().stores().request_slot_holders().len()
                && self.pages().stores().request_slot_holders()[page.request_slot as int] is Some,
            page.page > 0 ==> slot_page_matches_mark(
                prefix_cache.prefix_cache().cache(),
                self.pages().stores(),
                page.request_slot as int,
                page.text@,
                page.page - 1,
            ),
            joins_on(
                prefix_cache.prefix_cache().cache(),
                self.pages().stores(),
                *page,
                self.steps().fact(t)->0.chain,
            ),
    {
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(has_pages);
        reveal(cache_right);
        self.lemma_pages();
        self.pages.lemma_parts();
        let s = self.pages.stores();
        s.lemma_mark(0);
        prefix_cache.lemma_right(s, self.steps().name());
        reveal(no_front_released);
        assert(s.may_wait(s.marks()[0], 0) && s.store(0).first(page.request_slot as int) == 0);
        if page.page > 0 {
            self.lemma_page_before(prefix_cache, t, page);
        } else {
            reveal(joins_on);
        }
    }

    /// **Releases the steps of evicted pages** (`PrefixCacheCoordinator::release_evicted_steps`),
    /// once per scheduler iteration, after the launch, except those with a number in `on`: a
    /// request resumes from each of these.
    pub fn cache_settle<C: PrefixMarks>(&mut self, f: &mut Cache<C>, on: &[usize])
        requires
            old(self).inv() && old(f).inv(old(self).name()),
        ensures
            final(self).inv() && final(self).same_session(*old(self)) && final(self).pages() == old(
                self,
            ).pages(),
            final(self).steps().same_run(old(self).steps()) && final(f).inv(final(self).name())
                && final(f).tree() == old(f).tree() && final(f).keeps_hits(old(f))
                && super::all_steps_in_use(final(f).evicted_steps(), on@),
            forall|u: StepHandle| #[trigger]
                old(self).steps().fact(u) is Some && (!old(self).steps().is_claimed(u)
                    || !super::is_evicted_step(old(f).evicted_steps(), u) || super::is_step_in_use(
                    on@,
                    old(self).steps().fact(u)->0,
                )) ==> final(self).steps().keeps(old(self).steps(), u),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(marks_subset);
        }
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
        }
        let ghost was = *self;
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
        }
        let ghost had = f.prefix_cache;
        f.prefix_cache.release_evicted_steps(&mut self.steps, on, Ghost(self.pages.stores()));
        proof {
            lemma_windowed_less(had, f.prefix_cache, self.pages, self.pages);
            was.steps.lemma_went_on_itself();
            Lineage::lemma_went_on_same(was.steps, was.steps, self.steps);
            lemma_chains_later(had.prefix_cache().cache(), was.steps, self.steps);
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
    }

    /// **The request in slot `q`, which has run nothing and has no page, resumes after the pages of
    /// its hit** (`PrefixCacheCoordinator::begin`). Returns the step that it resumes from, that
    /// step's number, and how many tokens precede it. `Stale`: look up again, nothing changed.
    /// `TooManyHolders`: the slot is empty, and its request runs its whole input. `bare`: without
    /// the state after the last page, which a copy brings later (`RequestSlotPages::begins`); the
    /// request runs nothing before that.
    pub fn cache_resume<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<C>,
        q: usize,
        hit: &PrefixHit<C::Place>,
        bare: bool,
        Ghost(text): Ghost<Seq<u8>>,
    ) -> (r: Result<(StepHandle, u64, usize), ReuseRefused>)
        requires
            old(self).inv() && old(f).inv(old(self).name()) && old(f).found(*hit, text)
                && hit.resumable_pages > 0,
            ({
                let x = old(self).pages();
                &&& q < x.stores().request_slot_holders().len()
                    && x.stores().request_slot_holders()[q as int] is Some && x.chain(
                    q as int,
                ).len() == 0 && x.state_units().unjudged(q as int) == 0 && !x.copy_in_flight(
                    q as int,
                )
                &&& x.units() matches Some(u) ==> u.prior_step(q as int) is None
                &&& forall|e: int|
                    0 <= e < x.stores().count()
                        ==> #[trigger] x.stores().holds_exactly_closed_pages(
                        e,
                        q as int,
                        Seq::empty(),
                    )
            }),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)) && final(f).tree() == old(f).tree(),
            r matches Err(ReuseRefused::Stale) ==> final(self).pages() == old(self).pages(),
            ({
                let (x, y) = (old(self).pages(), final(self).pages());
                y.stores().marks() == x.stores().marks() && y.stores().request_slot_holders().len()
                    == x.stores().request_slot_holders().len() && forall|p: int|
                    0 <= p < x.stores().request_slot_holders().len() && p != q
                        ==> #[trigger] y.chain(p) == x.chain(p)
            }),
            r matches Err(ReuseRefused::TooManyHolders)
                ==> final(self).pages().stores().request_slot_holders()[q as int] is None,
            r matches Ok((t, number, n)) ==> {
                let (y, w) = (
                    final(self).pages(),
                    text.subrange(
                        0,
                        (hit.resumable_pages * old(f).tree().page_token_bytes()) as int,
                    ),
                );
                &&& final(self).steps().is_claimed(t)
                &&& final(self).steps().fact(t) matches Some(a) && a.step == Some(
                    StepId(number as nat),
                ) && a.token_ids == Some(w) && y.chain(q as int) == a.chain
                &&& n * 4 == w.len() && y.chain(q as int).len() == n && y.judged_to(q as int) == n
                &&& !bare ==> (y.units() matches Some(u) ==> u.prior_step(q as int) == Some(
                    number as nat,
                ))
                &&& y.stores().holds_exactly_closed_pages(
                    0,
                    q as int,
                    way_pages(old(f).tree(), as_mark(hit.last), hit.resumable_pages as int, 0),
                )
            },
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
        }
        let ghost (was, prefix_cache) = (*self, f.prefix_cache);
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            was.lemma_pages();
            was.pages.lemma_parts();
            was.pages.lemma_open_there(q as int);
            prefix_cache.lemma_right(was.pages.stores(), was.steps.name());
            prefix_cache.prefix_cache().cache().lemma_page();
        }
        // No request begins after a step of another one where the states follow rounds.
        if self.pages.follows_rounds_now() {
            return Err(ReuseRefused::Stale);
        }
        let size = f.prefix_cache.page_bytes() / 4;
        let x = &mut self.pages;
        let ghost before = *x;
        proof {
            lemma_slot_has_unit(before, q as int);
        }
        let (lent, units) = x.lend_both();
        let r = f.prefix_cache.begin(lent, units, &self.steps, q, (hit, bare), Ghost(text));
        let r = match r {
            Ok((t, number)) => {
                let ghost chain = self.steps.fact(t)->0.chain;
                proof {
                    was.lemma_begins(prefix_cache, text, *hit, size as int);
                }
                let n = hit.resumable_pages * size;
                proof {
                    assert(prefix_cache.prefix_cache().cache().marks_by_page()[hit_mark(
                        prefix_cache.prefix_cache().cache(),
                        *hit,
                    )].fact == self.steps.fact(t)->0);
                    assert(chain.len() == hit.resumable_pages * size);
                    assert(before.chain(q as int).len() == 0);
                    lemma_mul_is_associative(hit.resumable_pages as int, size as int, 4);
                }
                proof {
                    let (a, b) = (before.stores(), x.stores());
                    assert(b.count() == a.count() && b.request_slot_holders().len()
                        == a.request_slot_holders().len() && b.last_invocations()
                        == a.last_invocations()) by {
                        reveal(Stores::slots_unchanged_except);
                    }
                    was.lemma_begins_all(
                        prefix_cache,
                        f.prefix_cache,
                        b,
                        text,
                        *hit,
                        size as int,
                        q as int,
                    );
                }
                let ghost mid = *x;
                x.begins(q, n, number, bare, Ghost(before), Ghost(chain));
                proof {
                    // `begins` leaves the units as the cache's begin left them.
                    assert(x.units() == mid.units());
                    lemma_began(was, *self, prefix_cache, f.prefix_cache, q as int);
                }
                Ok((t, number, n))
            },
            Err(ReuseRefused::TooManyHolders) => {
                let ghost (mid, mid_u) = (x.stores(), x.units());
                assert(before.stores().holds_exactly_closed_pages(0, q as int, Seq::empty()));
                x.undo_begin(q, Ghost(before));
                let ghost after = *x;
                proof {
                    assert(was.pages == before && self.pages == after);
                    // `undo_begin` states both facts about a request slot in terms of its chain. So
                    // each slot is named here; otherwise the solver may start from the second fact
                    // and never unfold the statement.
                    assert forall|p: int|
                        0 <= p
                            < before.stores().request_slot_holders().len() implies #[trigger] after.judged_to(
                    p) == before.judged_to(p) by {
                        assert(after.chain(p) == before.chain(p));
                    }
                    lemma_began_not(
                        was,
                        *self,
                        prefix_cache,
                        f.prefix_cache,
                        (mid, mid_u),
                        after,
                        q as int,
                    );
                }
                Err(ReuseRefused::TooManyHolders)
            },
            Err(ReuseRefused::Stale) => {
                proof {
                    x.lemma_over_same_both(before);
                    lemma_cache_less(was, *self, prefix_cache, f.prefix_cache);
                    was.lemma_pages_waited(*self);
                    assert(self.pages == was.pages);
                }
                Err(ReuseRefused::Stale)
            },
        };
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
        r
    }

    /// The bytes of a page's tokens.
    pub fn cache_page<C: PrefixMarks>(&self, f: &Cache<C>) -> (n: usize)
        requires
            self.inv() && f.inv(self.name()),
        ensures
            n == f.tree().page_token_bytes(),
    {
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
            reveal(cache_right);
            f.prefix_cache.lemma_right(
                f.there.seen().pages.stores(),
                f.there.seen().lineage.name(),
            );
        }
        f.prefix_cache.page_bytes()
    }

    /// The number of the step `t`. `None`: there is no such step, or it is a request's root.
    pub fn number_of_step(&self, t: &StepHandle) -> (n: Option<usize>)
        requires
            self.inv(),
        ensures
            n matches Some(n) ==> self.steps().fact(*t) is Some && self.steps().fact(*t)->0.step
                == Some(StepId(n as nat)),
    {
        self.steps.step_number(t)
    }

    /// `t` is step `number` of the run.
    pub fn is_step(&self, t: &StepHandle, number: u64) -> (b: bool)
        requires
            self.inv(),
        ensures
            b ==> self.steps().fact(*t) is Some && self.steps().fact(*t)->0.step == Some(
                StepId(number as nat),
            ),
    {
        match self.steps.step_number(t) {
            Some(n) => n as u64 == number,
            None => false,
        }
    }

    /// Whether the model keeps states, and the request slots have them.
    pub fn request_slots_keep_states(&self) -> (b: bool)
        requires
            self.inv(),
    {
        proof {
            self.lemma_pages();
        }
        self.pages.keeps_states()
    }

    /// The unit of the state after step `number`, if that state is kept and the cache may have it.
    /// Always `None` if the model keeps no states.
    pub fn state_kept(&self, number: u64) -> (u: Option<usize>)
        requires
            self.inv(),
    {
        proof {
            self.lemma_pages();
        }
        proof {
            self.pages.lemma_parts();
        }
        self.pages.units_now().state_unit(number)
    }

    /// The first waiting page is still the first after a call that changed no request slot.
    pub proof fn lemma_waits_still(
        &self,
        was: Self,
        t: StepHandle,
        page: OfferedPage<'_>,
        size: nat,
    )
        requires
            was.inv() && waits_first(was.now(), t, page, size) && self.cache_moved(was)
                && self.pages().stores().marks() == was.pages().stores().marks(),
        ensures
            waits_first(self.now(), t, page, size),
    {
        reveal(Stores::slots_unchanged_except);
    }

    /// **Removes the first page from the waiting ones**; it stays its request slot's alone. If none
    /// waits, nothing is done.
    pub fn drop_first_waiting_page(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

        }
        let ghost was = *self;
        proof {
            was.lemma_pages();
        }
        let waits = self.full.first(Ghost(self.pages)).is_some();
        let x = &mut self.pages;
        if !waits {
            return;
        }
        let ghost before = *x;
        proof {
            before.lemma_parts();
            lemma_units_same(before.units(), -1);
        }
        x.lend().skip();
        proof {
            x.lemma_lent(before);
            lemma_same_cached(before.stores(), x.stores());
            lemma_claims_stay(before.units(), x.units());
            x.lemma_keeps_by_log(before);
            lemma_same_steps(before, *x);
        }
        self.full.pop_waiting_page(Ghost(before), Ghost(*x));
        proof {
            self.seen.lemma_pages_kept(self.steps, was.pages, self.pages);
            assert(self.pages.stores().last_invocations() == before.stores().last_invocations())
                by {
                reveal(Stores::slots_unchanged_except);
            }
            let mid = EngineHandle { pages: self.pages, ..was };
            was.lemma_pages_waited(mid);
            assert(mid.pages_stand());
            self.recurrent_states.lemma_stay(was.pages, self.pages);
        }
    }

    /// `only_pages` is reflexive.
    pub proof fn lemma_only_itself(&self)
        requires
            self.inv(),
        ensures
            self.only_pages(*self),
    {
        broadcast use crate::session::control::pass_positions::group_names;

    }

    /// The current run and pages.
    pub closed spec fn now(&self) -> SeenLast {
        SeenLast { lineage: self.steps, pages: self.pages }
    }

    /// The parts of `now`.
    pub proof fn lemma_now(&self)
        ensures
            self.now().lineage == self.steps() && self.now().pages == self.pages(),
    {
    }

    /// **The cache is right for the handle's current state**, whatever happened since the cache's
    /// last call: the two halves of the record say which state it saw, and the handle's invariant
    /// says what can have changed since.
    proof fn lemma_catch_up<C: PrefixMarks>(tracked &self, tracked f: &Cache<C>)
        requires
            self.inv() && f.inv(self.name()),
        ensures
            cache_right(self.now(), f.prefix_cache),
    {
        reveal(PrefixCacheCoordinator::matches_lineage);
        self.seen.lemma_agree(&f.there);
        self.seen.lemma_since(self.steps, self.pages);
        let (v, now, g) = (f.there.seen(), self.now(), f.prefix_cache);
        reveal(cache_right);
        reveal(pages_since);
        self.lemma_pages();
        let (x, y) = (v.pages, now.pages);
        reveal(RequestSlotPages::keeps_cache);
        reveal(stays_cached);
        y.lemma_same_backs(x);
        y.lemma_parts();
        assert(y.back(0) == x.back(0));
        lemma_none_left_now(y);
        g.lemma_right(x.stores(), v.lineage.name());
        g.lemma_right_kept(x.stores(), y.stores(), v.lineage.name());
        g.lemma_states_kept_stay(x.units(), y.units());
        reveal(Lineage::is_later_lineage_of);
        let c = g.prefix_cache().cache();
        lemma_chains_later(c, v.lineage, now.lineage);
        lemma_cells_stay(
            c,
            x,
            y,
            v.lineage.step_graph(),
            now.lineage.step_graph(),
            now.lineage.schema(),
        );
        lemma_windowed_kept_on(g, x, y, v.lineage.name());
        assert(g.prefix_cache().matches_lineage(now.lineage)) by {
            assert forall|n: int| #[trigger] c.marks_by_page().contains_key(n) implies ({
                let f = c.marks_by_page()[n].fact;
                f.step is Some && f.token_ids is Some && now.lineage.says(
                    (f.step->0).0,
                    f.token_ids->0,
                )
            }) by {
                let f = c.marks_by_page()[n].fact;
                Lineage::lemma_says_later(v.lineage, now.lineage, (f.step->0).0, f.token_ids->0);
            }
            assert forall|f: StepFact| #[trigger] c.kept(f) implies f.step is Some
                && super::all_handles_claimed(now.lineage, f.step->0) by {
                // The run already had the mark's step when the cache last saw it, and no old step
                // was freed since.
                lemma_chain_there(c, v.lineage, f);
                assert((f.step->0).0 < v.lineage.step_graph().steps.len());
                Lineage::lemma_none_freed(v.lineage, now.lineage, f.step->0);
            }
        }
    }

    /// **Creates the session's cache** over an empty tree. `None`: the session has one already, or
    /// its request slots do not allow a cache. They do not if steps read the first store through a
    /// window or keep every page of another one, if the tree's pages have another size than the
    /// stores', if a token does not have four bytes, or if the model keeps states and also reads a
    /// store through a window. `pages`: how many pages the first store has, so that no list here
    /// grows later. `prompt_ends_offloaded`: the windowed pages before the end of a prompt are
    /// copied to the host's memory ([`WindowedPageOrder`]).
    pub fn cache_new<C: PrefixMarks>(
        &mut self,
        tree: C,
        pages: usize,
        prompt_ends_offloaded: bool,
    ) -> (f: Option<Cache<C>>)
        requires
            old(self).inv(),
            tree.inv() && tree.run() == old(self).name().steps && tree.evicted_count() == 0
                && tree.stores_per_mark() == 1 && tree.cached(0) == CachedPages::empty(),
            tree.marks_by_page() == Map::<int, PrefixMarkFacts>::empty() && forall|f: StepFact|
                !#[trigger] tree.kept(f),
        ensures
            final(self).only_pages(*old(self)) && final(self).pages() == old(self).pages(),
            f matches Some(f) ==> f.inv(final(self).name()) && f.tree() == tree
                && f.evicted_steps().len() == 0,
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(PrefixCacheCoordinator::matches_lineage);
            reveal(only_states_freed);
        }
        let ghost was = *self;
        proof {
            self.lemma_pages();
        }
        let x = &self.pages;
        let (n, more, back) = x.reusable_prefix_shape()?;
        if self.steps.step_input_bytes() != 4 || !tree.page_bytes().is_multiple_of(4)
            || tree.page_bytes() / 4 != n {
            return None;
        }
        let marks = x.stores_now().size(0);
        let beside = if more == 0 {
            None
        } else if x.units_now().keeps_states() {
            return None;
        } else {
            Some(
                (
                    WindowedPages::new(marks, more)?,
                    C::WindowedOrder::new(marks, prompt_ends_offloaded)?,
                ),
            )
        };
        let mut there = self.seen.give(Ghost(self.steps), Ghost(self.pages))?;
        let ghost s = self.pages.stores();
        proof {
            let x = self.pages;
            x.lemma_parts();
            lemma_none_left_now(x);
            reveal(none_cached);
            reveal(pools_right);
            reveal(pool_right);
            reveal(rooted);
            reveal(states_right);
            reveal(states_distinct);
            assert(pool_right(s.store(0).pool(), maps(tree)[0]));
            assert(pools_right(s, maps(tree)));
        }
        let prefix_cache = PrefixCacheCoordinator::new(
            tree,
            pages,
            1,
            more > 0,
            Ghost(s),
            Ghost(self.steps.name()),
        );
        let prefix_cache = match beside {
            None => {
                proof {
                    assert(windowed_pages_right(MarksKept::Whole(prefix_cache), self.pages)) by {
                        reveal(windowed_pages_right);
                    }
                }
                MarksKept::Whole(prefix_cache)
            },
            Some((windowed_pages, order)) => {
                proof {
                    assert(windowed_pools(windowed_pages, s, 1)) by {
                        reveal(windowed_pools);
                        assert forall|i: int| 0 <= i < windowed_pages.stores() implies pool_right(
                            s.store(1 + i).pool(),
                            #[trigger] windowed_pages.cached(i),
                        ) by {
                            assert(windowed_pages.cached(i) == CachedPages::empty());
                        }
                    }
                }
                let w = Windowed::new(
                    prefix_cache,
                    windowed_pages,
                    order,
                    back,
                    pages,
                    Ghost(s),
                    Ghost(self.steps.name()),
                );
                proof {
                    lemma_windowed_new(w, self.pages);
                }
                MarksKept::Windowed(w)
            },
        };
        proof {
            reveal(cache_right);
            reveal(none_cached);
            reveal(states_right);
            reveal(states_distinct);
            // A new cache has no state yet, and a windowed one is only made where the model keeps
            // none.
            assert(prefix_cache.states_kept(self.pages.units()));
            assert(prefix_cache.prefix_cache().matches_lineage(self.steps));
            assert(chains_true(tree, self.steps)) by {
                reveal(chains_true);
            }
            lemma_cells_none(tree, self.pages, self.steps.step_graph(), self.steps.schema());
        }
        self.seen.see(&mut there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
        Some(Cache { prefix_cache, there })
    }

    /// **What the request slot gets when it resumes**: the first store's pages of its hit hold the
    /// chain of the step that it resumes from.
    proof fn lemma_begins<C: PrefixMarks>(
        &self,
        kept: MarksKept<C>,
        text: Seq<u8>,
        hit: PrefixHit<C::Place>,
        size: int,
    )
        requires
            self.inv() && cache_right(self.now(), kept) && hit.resumable_pages > 0 && size * 4
                == kept.prefix_cache().cache().page_token_bytes() && hit_right(
                kept.prefix_cache().cache(),
                hit,
                text,
            ),
        ensures
            ({
                let (c, x, d, g, n) = (
                    kept.prefix_cache().cache(),
                    self.pages(),
                    self.steps().step_graph(),
                    self.steps().schema(),
                    hit.resumable_pages as int,
                );
                let (m, way) = (hit_mark(c, hit), way_pages(c, as_mark(hit.last), n, 0));
                let chain = c.marks_by_page()[m].fact.chain;
                &&& c.marks_by_page().contains_key(m) && chain.len() == n * size && n * size
                    <= hit.matched_bytes && chain_true(d, g, chain)
                    && c.marks_by_page()[m].fact.step == Some(chain.last())
                &&& c.marks_by_page()[m].fact.token_ids == Some(
                    text.subrange(0, n * c.page_token_bytes()),
                )
                &&& way.len() * x.sizes()[0] == chain.len() && has_cells(
                    x.log().held,
                    0,
                    x.sizes()[0] as int,
                    way,
                    chain,
                    chain.len() as int,
                )
            }),
    {
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(cache_right);
        let (c, x, d, g, n) = (
            kept.prefix_cache().cache(),
            self.pages(),
            self.steps().step_graph(),
            self.steps().schema(),
            hit.resumable_pages as int,
        );
        kept.lemma_right(x.stores(), self.steps().name());
        assert(c.inv() && c.stores_per_mark() <= x.stores().count());
        c.lemma_page();
        let (last, m) = (as_mark(hit.last), hit_mark(c, hit));
        lemma_path_mark_matches_prefix(c, last, text, hit.matched_bytes as int, n - 1);
        assert((n - 1 + 1) * c.page_token_bytes() == n * c.page_token_bytes());
        lemma_mul_is_associative(n, size, 4);
        lemma_mark_step(c, x, d, g, m);
        self.lemma_pages();
        lemma_cells_begin(c, x, d, g, m, 0);
        // The way to that mark is a prefix of the way to the last one.
        let (whole, front) = (way_of(c.marks_by_page(), last), way_to(c.marks_by_page(), m));
        assert(front == whole.take(n));
        assert(way_pages(c, Some(m), n, 0) =~= way_pages(c, last, n, 0)) by {
            assert forall|i: int| 0 <= i < n implies #[trigger] way_pages(c, Some(m), n, 0)[i]
                == way_pages(c, last, n, 0)[i] by {
                assert(front[i] == whole[i]);
            }
        }
    }

    /// So the request slot's first list holds the steps of its chain. `b`: the stores after the
    /// request resumed.
    proof fn lemma_begins_cells<C: PrefixMarks>(
        &self,
        kept: MarksKept<C>,
        b: Stores,
        text: Seq<u8>,
        hit: PrefixHit<C::Place>,
        size: int,
        q: int,
    )
        requires
            self.inv() && cache_right(self.now(), kept) && hit.resumable_pages > 0 && b.count()
                == self.pages().stores().count() && size * 4
                == kept.prefix_cache().cache().page_token_bytes() && hit_right(
                kept.prefix_cache().cache(),
                hit,
                text,
            ),
            b.holds_exactly_closed_pages(
                0,
                q,
                way_pages(
                    kept.prefix_cache().cache(),
                    as_mark(hit.last),
                    hit.resumable_pages as int,
                    0,
                ),
            ),
        ensures
            ({
                let (list, first, chain) = (
                    b.store(0).list(q),
                    self.pages().sizes()[0],
                    kept.prefix_cache().cache().marks_by_page()[hit_mark(
                        kept.prefix_cache().cache(),
                        hit,
                    )].fact.chain,
                );
                &&& b.request_slot_holders()[q]->0.first_open_pages[0] == list.len() && list.len()
                    * first == hit.resumable_pages * size
                &&& has_cells(
                    self.pages().log().held,
                    0,
                    first as int,
                    list,
                    chain,
                    hit.resumable_pages * size,
                )
            }),
    {
        reveal(cache_right);
        self.lemma_begins(kept, text, hit, size);
    }

    /// **Each store has what the request needs to continue**: the first one holds the whole chain,
    /// a windowed one its last pages. `now`: the cache after the request resumed, `b`: the stores.
    proof fn lemma_begins_all<C: PrefixMarks>(
        &self,
        kept: MarksKept<C>,
        now: MarksKept<C>,
        b: Stores,
        text: Seq<u8>,
        hit: PrefixHit<C::Place>,
        size: int,
        q: int,
    )
        requires
            self.inv() && cache_right(self.now(), kept) && hit.resumable_pages > 0 && now.right(
                b,
                self.steps().name(),
            ),
            0 <= q < self.pages().stores().request_slot_holders().len()
                && self.pages().stores().request_slot_holders()[q] is Some && self.pages().chain(
                q,
            ).len() == 0 && b.unchanged_except(self.pages().stores(), q),
            size * 4 == kept.prefix_cache().cache().page_token_bytes() && hit_right(
                kept.prefix_cache().cache(),
                hit,
                text,
            ),
            b.holds_exactly_closed_pages(
                0,
                q,
                way_pages(
                    kept.prefix_cache().cache(),
                    as_mark(hit.last),
                    hit.resumable_pages as int,
                    0,
                ),
            ),
            kept matches MarksKept::Windowed(w) ==> hit.resumable_pages <= u32::MAX
                && begins_after_windowed_pages(
                w,
                b,
                as_mark(hit.last),
                hit.resumable_pages as int,
                q,
            ),
        ensures
            forall|e: int|
                0 <= e < self.pages().stores().count() ==> 0 < #[trigger] self.pages().sizes()[e],
            forall|e: int|
                0 <= e < self.pages().stores().count() ==> #[trigger] self.pages().goes_on_from(
                    b,
                    e,
                    q,
                    kept.prefix_cache().cache().marks_by_page()[hit_mark(
                        kept.prefix_cache().cache(),
                        hit,
                    )].fact.chain,
                ),
    {
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(cache_right);
        let (x, d, g) = (self.pages(), self.steps().step_graph(), self.steps().schema());
        let a = x.stores();
        let c = kept.prefix_cache().cache();
        let chain = c.marks_by_page()[hit_mark(c, hit)].fact.chain;
        self.lemma_pages();
        x.lemma_parts();
        x.lemma_open_there(q);
        kept.lemma_right(a, self.steps().name());
        kept.prefix_cache().cache().lemma_page();
        assert(b.count() == a.count()) by {
            reveal(Stores::slots_unchanged_except);
        }
        now.lemma_right(b, self.steps().name());
        assert(b.store(0).first(q) == 0) by {
            reveal(Stores::slots_unchanged_except);
            reveal(no_front_released);
        }
        self.lemma_begins(kept, text, hit, size);
        self.lemma_begins_cells(kept, b, text, hit, size, q);
        lemma_path_mark_matches_prefix(
            c,
            as_mark(hit.last),
            text,
            hit.matched_bytes as int,
            hit.resumable_pages - 1,
        );
        if hit.last is Some {
            c.lemma_at(hit.place, hit.last->0 as int);
        }
        assert forall|e: int| 0 <= e < a.count() implies 0 < #[trigger] x.sizes()[e] by {
            reveal(windowed_pages_right);
            if let MarksKept::Windowed(w) = kept {
                assert(e > 0 ==> x.store_window_within(e, w.back()));
            }
        }
        assert forall|e: int| 0 <= e < a.count() implies #[trigger] x.goes_on_from(
            b,
            e,
            q,
            chain,
        ) by {
            assert(0 < x.sizes()[e]);
            if e == 0 {
                x.lemma_goes_on_whole(b, e, q, chain);
            } else if let MarksKept::Windowed(w) = kept {
                w.lemma_right(a, self.steps().name());
                lemma_windowed_goes_on(
                    w,
                    x,
                    d,
                    g,
                    b,
                    as_mark(hit.last),
                    hit.resumable_pages as int,
                    q,
                    e,
                );
            } else {
                reveal(windowed_pages_right);
            }
        }
    }
}

/// After a request slot that could not resume and is empty again. `mid`: the stores before the slot
/// returned the pages that it got.
proof fn lemma_began_not<O: OpList, R: StepRule<O>, C: PrefixMarks>(
    was: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    f: MarksKept<C>,
    g: MarksKept<C>,
    mid: (Stores, Option<RecurrentStatePool>),
    after: RequestSlotPages,
    q: int,
)
    requires
// The request slots as `RequestSlotPages::undo_begin` left them.

        now.pages == after,
        was.inv() && cache_right(was.now(), f) && same_cells(was, now) && now == (EngineHandle {
            pages: now.pages,
            ..was
        }),
        now.pages.inv() && now.pages.adds_no_state(was.pages) && now.pages.same_sizes(was.pages)
            && now.pages.stores().last_invocations() == was.pages.stores().last_invocations(),
        now.pages.stores().request_slot_holders()[q] is None && now.pages.stores().marks()
            == was.pages.stores().marks(),
        g.right(mid.0, was.steps.name()) && g.prefix_cache().cache() == f.prefix_cache().cache()
            && less(g, f) && now.pages.stores().unchanged_except(mid.0, q)
            && mid.0.unchanged_except(was.pages.stores(), q),
        stays_cached(mid.0, now.pages.stores()) && claims_stay(mid.1, now.pages.units())
            && g.states_kept(mid.1),
        0 <= q < was.pages.stores().request_slot_holders().len() && was.pages.chain(q).len() == 0,
        // Each fact has its own trigger: with one statement for both, the solver may not unfold the
        // second half.
        forall|p: int|
            0 <= p < was.pages.stores().request_slot_holders().len() ==> #[trigger] after.chain(p)
                == was.pages.chain(p),
        forall|p: int|
            0 <= p < was.pages.stores().request_slot_holders().len() ==> #[trigger] after.judged_to(
                p,
            ) == was.pages.judged_to(p),
    ensures
        now.pages_stand() && cache_right(now.now(), g) && now.full.right(now.pages)
            && now.recurrent_states.since(now.pages.units()),
{
    let (mid, mid_u) = (mid.0, mid.1);
    reveal(PrefixCacheCoordinator::matches_lineage);
    assert(mid.count() == was.pages.stores().count()) by {
        reveal(Stores::slots_unchanged_except);
    }
    let t = now.pages.stores();
    now.pages.lemma_parts();
    assert(t.count() == mid.count()) by {
        reveal(Stores::slots_unchanged_except);
    }
    assert forall|e: int| 0 <= e < mid.count() implies (#[trigger] t.store(e)).first(q) == 0 by {
        t.lemma_request_slot(e, q);
    }
    g.lemma_right(mid, was.steps.name());
    assert(no_front_released(t, 1)) by {
        reveal(cache_right);
        assert(no_front_released(mid, 1));
        assert(mid.store(0).first(q) == 0) by {
            reveal(no_front_released);
            reveal(Stores::slots_unchanged_except);
        }
        coral_memory_pools::request_slots::ways::lemma_fronts_stay(mid, t, 1, q);
    }
    assert(g.prefix_cache().cache().stores_per_mark() == 1) by {
        reveal(cache_right);
    }
    g.lemma_right_kept(mid, t, was.steps.name());
    g.lemma_states_kept_stay(mid_u, now.pages.units());
    lemma_began(was, now, f, g, q);
}

/// What the units' `begin_state` asks of request slot `q`, which has a holder: the units are well
/// formed and give the slot a unit. Kept apart from `cache_resume`, whose proof is large already.
proof fn lemma_slot_has_unit(x: RequestSlotPages, q: int)
    requires
        x.inv() && 0 <= q < x.stores().request_slot_holders().len()
            && x.stores().request_slot_holders()[q] is Some,
    ensures
        x.state_units().inv() && x.state_units().allocated(q),
{
    x.lemma_units_ready();
}

/// **After a request slot resumed, or could not, the handle and the cache are right.**
proof fn lemma_began<O: OpList, R: StepRule<O>, C: PrefixMarks>(
    was: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    f: MarksKept<C>,
    g: MarksKept<C>,
    q: int,
)
    requires
        was.inv() && cache_right(was.now(), f) && same_cells(was, now) && now == (EngineHandle {
            pages: now.pages,
            ..was
        }),
        now.pages.inv() && now.pages.adds_no_state(was.pages) && now.pages.same_sizes(was.pages)
            && now.pages.stores().last_invocations() == was.pages.stores().last_invocations(),
        forall|p: int|
            0 <= p < was.pages.stores().request_slot_holders().len() ==> (
            #[trigger] now.pages.chain(p)) == was.pages.chain(p) || (p == q && chain_true(
                was.steps.step_graph(),
                was.steps.schema(),
                now.pages.chain(p),
            )),
        g.right(now.pages.stores(), was.steps.name()) && g.prefix_cache().cache()
            == f.prefix_cache().cache() && less(g, f) && g.states_kept(now.pages.units()),
        now.pages.stores().marks() == was.pages.stores().marks() && was.pages.chain(q).len() == 0,
        forall|p: int|
            0 <= p < was.pages.stores().request_slot_holders().len() && p != q
                ==> #[trigger] now.pages.judged_to(p) == was.pages.judged_to(p),
    ensures
        now.pages_stand() && cache_right(now.now(), g) && now.full.right(now.pages)
            && now.recurrent_states.since(now.pages.units()),
{
    reveal(marks_subset);
    reveal(kept_less);
    reveal(kept_more);
    reveal(PrefixCacheCoordinator::matches_lineage);
    let (x, y) = (was.pages, now.pages);
    was.lemma_pages();
    assert(y.sizes() == x.sizes() && y.stores().request_slot_holders().len()
        == x.stores().request_slot_holders().len());
    lemma_steps_began(x, y, q);
    now.full.lemma_stays(was.pages, now.pages);
    lemma_cache_less(was, now, f, g);
    was.lemma_pages_began(now, q);
}

impl<C: PrefixMarks> PrefixCacheCoordinator<C> {
    /// **A change of the request slots keeps this invariant**: the cache holds the same pages.
    pub proof fn lemma_right_kept(&self, was: Stores, now: Stores, run: Loc)
        requires
            self.right(was, run) && stays_cached(was, now) && no_front_released(
                now,
                self.cache().stores_per_mark(),
            ),
        ensures
            self.right(now, run),
    {
        reveal(stays_cached);
        reveal(holder_unaffected);
        lemma_pools_stay(was, now, maps(self.cache));
    }

    /// **A change of the units keeps the cache's states** if the cache owns no state that it did
    /// not own before.
    pub proof fn lemma_states_kept_stay(
        &self,
        was: Option<RecurrentStatePool>,
        now: Option<RecurrentStatePool>,
    )
        requires
            self.states_kept(was) && claims_stay(was, now),
        ensures
            self.states_kept(now),
    {
        reveal(claims_stay);
        reveal(states_right);
    }
}

} // verus!
