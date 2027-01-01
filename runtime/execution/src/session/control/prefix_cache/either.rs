//! **What the cache's handle holds** ([`MarksKept`]): the tree alone, for a model whose stores keep
//! every page, or the tree with the table of windowed pages, for one whose steps read some stores a
//! window back ([`Windowed`]). Each call is one of the two, and says the same of the stores that
//! keep every page. What it says beside that of the pages behind the window stands in two
//! sentences: `windowed_pages_right`, what the table and the pages have to do with each other
//! between two calls, and `less`, that no mark got other pages.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use super::super::marks::states::MayGive;
use super::super::marks::PrefixMarks;
#[cfg(verus_keep_ghost)]
use super::super::marks::{
    as_mark, marks_subset, kept_less, kept_more, lemma_way_to, way_of, path_page, way_to,
};
#[cfg(verus_keep_ghost)]
use super::cells::{cells_kept, pages_to};
#[cfg(verus_keep_ghost)]
use super::windowed_pages::window_page_count;
#[cfg(verus_keep_ghost)]
use super::windowed_pages::WindowedPages;
#[cfg(verus_keep_ghost)]
use super::windowed_cells::{
    lemma_windowed_begin, lemma_windowed_fewer, lemma_windowed_log, lemma_windowed_more,
    lemma_windowed_stay, windowed_pages_kept,
};
use super::windowed::Windowed;
#[cfg(verus_keep_ghost)]
use super::windowed::fewer;
use super::worth::StateEviction;
#[cfg(verus_keep_ghost)]
use super::{
    lemma_units_same, all_steps_in_use, no_front_released, cached_parent_of, has_pages, hit_mark,
    hit_of, hit_right, joins_on, slot_page_matches_mark, is_step_in_use, is_evicted_step,
    way_pages, page_inserted,
};
use super::{PrefixHit, ReuseRefused, OfferedPage, PrefixCacheCoordinator};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{shared::claims_stay, RequestSlotPages};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{
    lemma_same_slots_itself, same_slots, same_states, stays_cached, units_stand,
    ways::lemma_but_itself,
};
use coral_memory_pools::request_slots::{PageToOffer, StateUnits, Stores};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepSchema;
use coral_runtime_session_tables::lineage::{Lineage, StepHandle};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepGraph, StepId};
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// The marks of the prefix cache, with or without a table of windowed pages.
pub enum MarksKept<C: PrefixMarks> {
    /// Every store keeps every page.
    Whole(PrefixCacheCoordinator<C>),
    /// The first store keeps every page, and steps read the others through a window.
    Windowed(Windowed<C>),
}

/// No mark of `now` has windowed pages that it did not have in `was`.
// verus-lint: allow(no-new-open-spec): one sentence for each of the two kinds
pub open spec fn less<C: PrefixMarks>(now: MarksKept<C>, was: MarksKept<C>) -> bool {
    match (now, was) {
        (MarksKept::Whole(_), MarksKept::Whole(_)) => true,
        (MarksKept::Windowed(a), MarksKept::Windowed(b)) => fewer(
            a.windowed_pages(),
            b.windowed_pages(),
        ) && a.back() == b.back(),
        _ => false,
    }
}

/// **What holds between the windowed pages and the table between any two calls**: there are as many
/// windowed stores as the table has, steps read none of them farther back than the table's window,
/// and each mark's page there holds the last steps of its chain.
#[verifier::opaque]
pub open spec fn windowed_pages_right<C: PrefixMarks>(
    f: MarksKept<C>,
    x: RequestSlotPages,
) -> bool {
    match f {
        MarksKept::Whole(_) => x.stores().count() == 1,
        MarksKept::Windowed(w) => {
            &&& x.stores().count() == 1 + w.windowed_pages().stores() && windowed_pages_kept(
                w.windowed_pages(),
                w.prefix_cache().cache(),
                x,
            )
            &&& forall|e: int|
                1 <= e < x.stores().count() ==> #[trigger] x.store_window_within(e, w.back())
        },
    }
}

/// **Marks and pages were removed, or none was**: the cache has nothing that it did not have
/// before, and each hit stays valid.
#[verifier::opaque]
pub open spec fn marks_only_removed<C: PrefixMarks>(
    now: MarksKept<C>,
    was: MarksKept<C>,
    s: Stores,
    t: Stores,
) -> bool {
    let (c, d) = (was.prefix_cache().cache(), now.prefix_cache().cache());
    &&& t.inv() && t.unchanged_except(s, -1) && t.request_slot_holders() == s.request_slot_holders()
        && t.marks() == s.marks()
    &&& d.page_token_bytes() == c.page_token_bytes() && d.stores_per_mark() == c.stores_per_mark()
        && marks_subset(d.marks_by_page(), c.marks_by_page())
    &&& kept_less(d, c)
    &&& now.prefix_cache().keeps_hits(&was.prefix_cache()) && less(now, was)
}

/// Mark `n` has request slot `q`'s windowed pages for page `k`, the one that was just inserted
/// ([`Windowed::offer`]).
#[verifier::opaque]
pub open spec fn got_pages(
    now: WindowedPages,
    was: WindowedPages,
    n: int,
    s: Stores,
    full: int,
    q: int,
    k: int,
) -> bool {
    &&& now.but(&was, n)
    &&& now.mark_pages(n) matches Some(ps) && forall|i: int|
        0 <= i < ps.len() ==> #[trigger] ps[i] == s.store(full + i).list(q)[k - s.store(
            full + i,
        ).first(q)]
}

/// Request slot `q` resumes after the windowed pages of the first `n` marks on the way to `last`
/// ([`Windowed::begin`]).
#[verifier::opaque]
pub open spec fn begins_after_windowed_pages<C: PrefixMarks>(
    w: Windowed<C>,
    s: Stores,
    last: Option<int>,
    n: int,
    q: int,
) -> bool {
    let (c, t) = (w.prefix_cache().cache(), w.windowed_pages());
    &&& t.goes_on(way_pages(c, last, n, 0), n, w.back())
    &&& forall|i: int|
        0 <= i < t.stores() ==> s.holds_exactly_closed_pages(
            c.stores_per_mark() + i,
            q,
            #[trigger] t.list_of(way_pages(c, last, n, 0), n, w.back(), i),
        )
    &&& forall|e: int|
        c.stores_per_mark() <= e < s.count() ==> #[trigger] s.store(e).first(q) == n
            - window_page_count(n, w.back())
}

impl<C: PrefixMarks> MarksKept<C> {
    /// The tree and what belongs to it.
    // verus-lint: allow(no-new-open-spec): the part that the two kinds share
    pub open spec fn prefix_cache(&self) -> PrefixCacheCoordinator<C> {
        match self {
            MarksKept::Whole(f) => *f,
            MarksKept::Windowed(w) => w.prefix_cache(),
        }
    }

    /// The table of windowed pages.
    // verus-lint: allow(no-new-open-spec): the part that one kind has
    pub open spec fn windowed_pages(&self) -> Option<WindowedPages> {
        match self {
            MarksKept::Whole(_) => None,
            MarksKept::Windowed(w) => Some(w.windowed_pages()),
        }
    }

    /// `PrefixCacheCoordinator::right`, or `Windowed::right`.
    // verus-lint: allow(no-new-open-spec): one name for each of the two
    pub open spec fn right(&self, s: Stores, run: Loc) -> bool {
        match self {
            MarksKept::Whole(f) => f.right(s, run) && s.inv(),
            MarksKept::Windowed(w) => w.right(s, run),
        }
    }

    /// `PrefixCacheCoordinator::states_kept`. A model whose steps read a store through a window
    /// keeps no states.
    // verus-lint: allow(no-new-open-spec): one sentence for each of the two kinds
    pub open spec fn states_kept(&self, units: Option<RecurrentStatePool>) -> bool {
        match self {
            MarksKept::Whole(f) => f.states_kept(units),
            MarksKept::Windowed(_) => units is None,
        }
    }

    /// The invariant of the tree holds in both variants.
    pub proof fn lemma_right(&self, s: Stores, run: Loc)
        requires
            self.right(s, run),
        ensures
            self.prefix_cache().right(s, run) && s.inv(),
    {
        if let MarksKept::Windowed(w) = self {
            w.lemma_right(s, run);
        }
    }

    /// **A change of the request slots keeps this invariant**: the cache holds the same pages.
    pub proof fn lemma_right_kept(&self, was: Stores, now: Stores, run: Loc)
        requires
            self.right(was, run) && now.inv() && stays_cached(was, now) && no_front_released(
                now,
                self.prefix_cache().cache().stores_per_mark(),
            ),
        ensures
            self.right(now, run),
    {
        match self {
            MarksKept::Whole(f) => f.lemma_right_kept(was, now, run),
            MarksKept::Windowed(w) => w.lemma_right_kept(was, now, run),
        }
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
        if let MarksKept::Whole(f) = self {
            f.lemma_states_kept_stay(was, now);
        }
    }

    /// The bytes of a page's tokens.
    pub fn page_bytes(&self) -> (n: usize)
        requires
            self.prefix_cache().cache().inv(),
        ensures
            n == self.prefix_cache().cache().page_token_bytes(),
    {
        match self {
            MarksKept::Whole(f) => f.page_bytes(),
            MarksKept::Windowed(w) => w.prefix_cache_ref().page_bytes(),
        }
    }

    /// `PrefixCacheCoordinator::look`, or `Windowed::look`.
    pub fn look(
        &mut self,
        s: &Stores,
        units: &StateUnits,
        text: &[u8],
        upto: usize,
        now: u64,
        Ghost(run): Ghost<Loc>,
    ) -> (hit: PrefixHit<C::Place>)
        requires
            old(self).right(*s, run) && units.inv() && upto <= text@.len(),
        ensures
            final(self).right(*s, run) && final(self).prefix_cache().cache().same(
                &old(self).prefix_cache().cache(),
            ) && less(*final(self), *old(self)),
            forall|x: Option<RecurrentStatePool>| #[trigger]
                final(self).states_kept(x) == old(self).states_kept(x),
            final(self).prefix_cache().found(hit, text@) && final(self).prefix_cache().keeps_hits(
                &old(self).prefix_cache(),
            ) && hit_right(final(self).prefix_cache().cache(), hit, text@) && hit.matched_bytes
                <= hit.longest_match_bytes <= upto,
            forall|n: usize|
                n * final(self).prefix_cache().cache().page_token_bytes() <= hit.matched_bytes
                    ==> final(self).prefix_cache().found(#[trigger] hit_of(hit, n), text@),
    {
        proof {
            self.lemma_right(*s, run);
            reveal(fewer);
        }
        match self {
            MarksKept::Whole(f) => f.look(s, units, text, upto, now, Ghost(run)),
            MarksKept::Windowed(w) => w.look(s, text, upto, now, Ghost(run)),
        }
    }

    /// **Evicts pages until `want` are free in the first store, and `windowed_pages` in each
    /// windowed store** (`PrefixCacheCoordinator::make_room`, `Windowed::make_all_room`). `false`:
    /// too few could be evicted.
    pub fn make_room(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        want: usize,
        windowed_pages: usize,
        Ghost(run): Ghost<Loc>,
    ) -> (ok: bool)
        requires
            old(self).right(*old(s), run),
            old(self).states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && marks_only_removed(
                *final(self),
                *old(self),
                *old(s),
                *final(s),
            ),
            final(self).states_kept(final(u).units()) && final(u).inv() && units_stand(
                old(u).units(),
                final(u).units(),
                -1,
            ) && same_slots(old(u).units(), final(u).units()),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            self.lemma_right(*s, run);
            reveal(marks_only_removed);
        }
        let ghost (me, first) = (*self, *s);
        proof {
            lemma_units_same(u.units(), -1);
            lemma_same_slots_itself(u.units());
        }
        match self {
            MarksKept::Whole(f) => f.make_room(s, u, want, Ghost(run)),
            MarksKept::Windowed(w) => w.make_all_room(s, want, windowed_pages, Ghost(run)),
        }
    }

    /// How many pages are missing to `usize::MAX` free ones, where a page that will be free counts
    /// as free: first for the stores that keep every page, then for the windowed ones, each for the
    /// store that lacks the most, and 0 if there is no such store. So `usize::MAX` less this is how
    /// many are free or will be, and the amount by which it falls in a call of `make_room` is how
    /// many were evicted.
    pub fn short_of_all(&self, s: &Stores) -> (n: (usize, usize))
        requires
            s.inv(),
    {
        let stores = s.stores();
        let full = match self {
            MarksKept::Whole(_) => stores,
            MarksKept::Windowed(w) => w.prefix_cache_ref().full_stores(),
        };
        let full = if full < stores {
            full
        } else {
            stores
        };
        (s.lacks(0, full, usize::MAX), s.lacks(full, stores, usize::MAX))
    }

    /// `PrefixCacheCoordinator::invalidate`, or `Windowed::invalidate`.
    pub fn invalidate(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        q: usize,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(*old(s), run) && q < old(s).request_slot_holders().len() && old(
                self,
            ).prefix_cache().cache().stores_per_mark() == 1,
            old(self).states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && marks_only_removed(
                *final(self),
                *old(self),
                *old(s),
                *final(s),
            ),
            final(self).states_kept(final(u).units()) && final(u).inv() && units_stand(
                old(u).units(),
                final(u).units(),
                -1,
            ) && same_slots(old(u).units(), final(u).units()),
            forall|i: int|
                0 <= i < old(s).store(0).list(q as int).len()
                    ==> !final(self).prefix_cache().cache().cached(0).contains_key(
                    #[trigger] old(s).store(0).list(q as int)[i] as int,
                ),
            final(self).windowed_pages() matches Some(t) ==> forall|i: int, k: int|
                #![trigger old(s).store(1 + i).list(q as int)[k]]
                0 <= i < t.stores() && 0 <= k < old(s).store(1 + i).list(q as int).len()
                    ==> !t.cached(i).contains_key(old(s).store(1 + i).list(q as int)[k] as int),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            self.lemma_right(*s, run);
            reveal(marks_only_removed);
            reveal(fewer);
        }
        proof {
            lemma_units_same(u.units(), -1);
            lemma_same_slots_itself(u.units());
        }
        match self {
            MarksKept::Whole(f) => f.invalidate(s, u, q, Ghost(Seq::empty()), Ghost(run)),
            MarksKept::Windowed(w) => w.invalidate(s, q, Ghost(Seq::empty()), Ghost(run)),
        }
    }

    /// `worth::needless_go`, or `worth::evict_states_for_places` if a place is wanted. A model
    /// whose steps read a store through a window keeps no states.
    pub fn tidy(
        &self,
        worth: &mut C::States,
        which: StateEviction,
        u: &mut StateUnits,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            self.right(s, run) && self.states_kept(old(u).units()) && old(u).inv(),
        ensures
            self.states_kept(final(u).units()) && super::worth::only_states_freed(
                *old(u),
                *final(u),
            ),
    {
        proof {
            self.lemma_right(s, run);
            reveal(super::worth::only_states_freed);
        }
        match self {
            MarksKept::Whole(f) => {
                match which {
                    StateEviction::Needless => super::worth::needless_go(
                        worth,
                        f,
                        u,
                        Ghost(s),
                        Ghost(run),
                    ),
                    StateEviction::ForStates(n) => super::worth::evict_states_for_places(
                        worth,
                        f,
                        u,
                        (false, MayGive::Any),
                        n,
                        Ghost(s),
                        Ghost(run),
                    ),
                    StateEviction::ForIntermediateStates(
                        n,
                    ) => super::worth::evict_states_for_places(
                        worth,
                        f,
                        u,
                        (false, MayGive::Intermediate),
                        n,
                        Ghost(s),
                        Ghost(run),
                    ),
                    StateEviction::ForProposed(n) => super::worth::evict_states_for_places(
                        worth,
                        f,
                        u,
                        (false, MayGive::Copied),
                        n,
                        Ghost(s),
                        Ghost(run),
                    ),
                    StateEviction::ForRequestSlot => super::worth::evict_states_for_places(
                        worth,
                        f,
                        u,
                        (true, MayGive::Any),
                        1,
                        Ghost(s),
                        Ghost(run),
                    ),
                }
            },
            MarksKept::Windowed(_) => {
                proof {
                    super::worth::lemma_only_states_freed_reflexive(*u);
                }
            },
        }
    }

    /// `worth::device_only_state_count`. A model whose steps read a store through a window keeps no
    /// states.
    pub fn alone(
        &self,
        worth: &C::States,
        u: &StateUnits,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    ) -> (n: usize)
        requires
            self.right(s, run),
    {
        proof {
            self.lemma_right(s, run);
        }
        match self {
            MarksKept::Whole(f) => super::worth::device_only_state_count(
                worth,
                f,
                u,
                Ghost(s),
                Ghost(run),
            ),
            MarksKept::Windowed(_) => 0,
        }
    }

    /// `PrefixCacheCoordinator::evicted_steps_held`.
    pub fn evicted_steps_held(&self) -> (n: usize)
        ensures
            n == self.prefix_cache().late().len(),
    {
        match self {
            MarksKept::Whole(f) => f.evicted_steps_held(),
            MarksKept::Windowed(w) => w.prefix_cache_ref().evicted_steps_held(),
        }
    }

    /// `PrefixCacheCoordinator::release_evicted_steps`, or `Windowed::release_evicted_steps`.
    pub fn release_evicted_steps(
        &mut self,
        line: &mut Lineage,
        on: &[usize],
        Ghost(s): Ghost<Stores>,
    )
        requires
            old(line).inv() && old(self).right(s, old(line).name()) && old(
                self,
            ).prefix_cache().matches_lineage(*old(line)),
        ensures
            final(line).inv() && final(line).same_run(*old(line)),
            final(self).right(s, final(line).name()) && final(self).prefix_cache().matches_lineage(
                *final(line),
            ) && final(self).prefix_cache().keeps_hits(&old(self).prefix_cache()),
            final(self).prefix_cache().cache() == old(self).prefix_cache().cache()
                && all_steps_in_use(final(self).prefix_cache().late(), on@) && less(
                *final(self),
                *old(self),
            ),
            forall|u: StepHandle| #[trigger]
                old(line).fact(u) is Some && (!old(line).is_claimed(u) || !is_evicted_step(
                    old(self).prefix_cache().late(),
                    u,
                ) || is_step_in_use(on@, old(line).fact(u)->0)) ==> final(line).keeps(
                    *old(line),
                    u,
                ),
    {
        proof {
            reveal(fewer);
        }
        match self {
            MarksKept::Whole(f) => f.release_evicted_steps(line, on, Ghost(s)),
            MarksKept::Windowed(w) => w.release_evicted_steps(line, on, Ghost(s)),
        }
    }

    /// `PrefixCacheCoordinator::offer`, or `Windowed::offer`: the page is inserted in every store,
    /// or in none.
    pub fn offer(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        line: &mut Lineage,
        t: StepHandle,
        page: &OfferedPage<'_>,
        now: u64,
    ) -> (r: Result<(), StepHandle>)
        requires
            old(self).right(*old(s), old(line).name()) && old(line).inv() && old(line).width() == 4
                && old(self).prefix_cache().matches_lineage(*old(line)),
            old(self).states_kept(old(u).units()) && old(u).inv(),
            old(s).marks().len() > 0 && old(s).marks()[0] == (PageToOffer {
                request_slot: page.request_slot,
                page_index: page.page,
            }),
            page.tokens_end_with_page(old(self).prefix_cache().cache().page_token_bytes()),
            page.page > 0 ==> slot_page_matches_mark(
                old(self).prefix_cache().cache(),
                *old(s),
                page.request_slot as int,
                page.text@,
                page.page - 1,
            ),
            joins_on(old(self).prefix_cache().cache(), *old(s), *page, old(line).fact(t)->0.chain),
            old(line).fact(t) matches Some(f) && f.step == Some(StepId(page.number as nat))
                && f.token_ids == Some(page.text@),
        ensures
            final(self).right(*final(s), final(line).name()) && final(line).inv()
                && final(self).prefix_cache().matches_lineage(*final(line)),
            final(line).same_run(*old(line)) && forall|u: StepHandle| #[trigger]
                old(line).fact(u) is Some && u.place() != t.place() ==> final(line).keeps(
                    *old(line),
                    u,
                ),
            final(s).inv() && final(s).unchanged_except(*old(s), -1)
                && final(s).request_slot_holders() == old(s).request_slot_holders()
                && final(s).marks() == old(s).marks().drop_first(),
            final(self).states_kept(final(u).units()) && final(u).inv() && units_stand(
                old(u).units(),
                final(u).units(),
                -1,
            ) && same_slots(old(u).units(), final(u).units()),
            final(self).prefix_cache().cache().page_token_bytes() == old(
                self,
            ).prefix_cache().cache().page_token_bytes()
                && final(self).prefix_cache().cache().stores_per_mark() == old(
                self,
            ).prefix_cache().cache().stores_per_mark(),
            final(self).prefix_cache().keeps_hits(&old(self).prefix_cache()),
            match r {
                Ok(_) => {
                    let (c, d, w, q) = (
                        old(self).prefix_cache().cache(),
                        final(self).prefix_cache().cache(),
                        page.text@,
                        page.request_slot as int,
                    );
                    let n = old(s).store(0).list(q)[page.page as int] as int;
                    &&& !c.marks_by_page().contains_key(n) && d.marks_by_page().contains_key(n)
                        && d.marks_by_page() == c.marks_by_page().insert(n, d.marks_by_page()[n])
                    &&& d.marks_by_page()[n].fact == old(line).fact(t)->0
                        && d.marks_by_page()[n].before == cached_parent_of(*old(s), *page)
                    &&& kept_more(d, c, old(line).fact(t)->0)
                    &&& has_pages(d, *final(s), q, w, page.page as int)
                    &&& page.page > 0 ==> has_pages(c, *old(s), q, w, page.page - 1)
                    &&& match (*old(self), *final(self)) {
                        (MarksKept::Whole(_), MarksKept::Whole(_)) => true,
                        (MarksKept::Windowed(a), MarksKept::Windowed(b)) => a.back() == b.back()
                            && got_pages(
                            b.windowed_pages(),
                            a.windowed_pages(),
                            old(s).store(0).list(q)[page.page as int] as int,
                            *final(s),
                            c.stores_per_mark(),
                            q,
                            page.page as int,
                        ),
                        _ => false,
                    }
                },
                Err(back) => {
                    &&& back == t && final(line).fact(t) == old(line).fact(t) && less(
                        *final(self),
                        *old(self),
                    )
                    &&& kept_less(
                        final(self).prefix_cache().cache(),
                        old(self).prefix_cache().cache(),
                    ) && final(self).prefix_cache().cache().marks_by_page() == old(
                        self,
                    ).prefix_cache().cache().marks_by_page()
                },
            },
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            self.lemma_right(*s, line.name());
            reveal(fewer);
            reveal(page_inserted);
            reveal(got_pages);
        }
        proof {
            lemma_units_same(u.units(), -1);
            lemma_same_slots_itself(u.units());
        }
        match self {
            MarksKept::Whole(f) => f.offer(s, u, line, t, page, now),
            MarksKept::Windowed(w) => w.offer(s, line, t, page, now),
        }
    }

    /// `PrefixCacheCoordinator::evict_duplicates`, or `Windowed::evict_duplicates`: duplicates of
    /// the page that was just inserted, and of those before it, are evicted if they serve no
    /// request.
    pub fn evict_duplicates(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        at: PageToOffer,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(*old(s), run) && old(s).inv() && at.request_slot < old(
                s,
            ).request_slot_holders().len() && at.page_index < old(s).store(0).list(
                at.request_slot as int,
            ).len() && old(self).prefix_cache().cache().stores_per_mark() == 1,
            old(self).states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && marks_only_removed(
                *final(self),
                *old(self),
                *old(s),
                *final(s),
            ),
            final(self).states_kept(final(u).units()) && final(u).inv() && units_stand(
                old(u).units(),
                final(u).units(),
                -1,
            ) && same_slots(old(u).units(), final(u).units()),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            self.lemma_right(*s, run);
            reveal(marks_only_removed);
            reveal(fewer);
        }
        proof {
            lemma_units_same(u.units(), -1);
            lemma_same_slots_itself(u.units());
        }
        match self {
            MarksKept::Whole(f) => f.evict_duplicates(s, u, at, Ghost(run)),
            MarksKept::Windowed(w) => w.evict_duplicates(s, at, Ghost(run)),
        }
    }

    /// `PrefixCacheCoordinator::begin`, or `Windowed::begin`.
    pub fn begin(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        line: &Lineage,
        q: usize,
        from: (&PrefixHit<C::Place>, bool),
        Ghost(text): Ghost<Seq<u8>>,
    ) -> (r: Result<(StepHandle, u64), ReuseRefused>)
        requires
            old(self).right(*old(s), line.name()) && line.inv() && old(self).prefix_cache().found(
                *from.0,
                text,
            ) && from.0.resumable_pages > 0,
            q < old(s).request_slot_holders().len() && old(
                s,
            ).request_slot_holders()[q as int] is Some && old(
                s,
            ).request_slot_holders()[q as int]->0.first_open_pages.len() == old(s).count(),
            old(self).states_kept(old(u).units()) && old(u).inv() && old(u).allocated(q as int)
                && old(u).unjudged(q as int) == 0,
            old(u).units() matches Some(x) ==> x.prior_step(q as int) is None,
            0 < old(s).count() && forall|e: int|
                0 <= e < old(s).count() ==> #[trigger] old(s).holds_exactly_closed_pages(
                    e,
                    q as int,
                    Seq::empty(),
                ),
        ensures
            final(self).right(*final(s), line.name()) && final(self).prefix_cache().cache() == old(
                self,
            ).prefix_cache().cache() && final(self).prefix_cache().keeps_hits(
                &old(self).prefix_cache(),
            ) && less(*final(self), *old(self)),
            final(s).inv() && final(s).unchanged_except(*old(s), q as int) && final(s).marks()
                == old(s).marks(),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            units_stand(old(u).units(), final(u).units(), q as int) && same_slots(
                old(u).units(),
                final(u).units(),
            ) && same_states(old(u).units(), final(u).units()),
            final(s).request_slot_holders()[q as int] is Some
                && final(s).request_slot_holders()[q as int]->0.holder_id == old(
                s,
            ).request_slot_holders()[q as int]->0.holder_id && final(u).unjudged(q as int) == 0
                && final(u).allocated(q as int)
                && final(s).request_slot_holders()[q as int]->0.first_open_pages.len() == old(
                s,
            ).count(),
            r matches Err(ReuseRefused::Stale) ==> *final(s) == *old(s) && *final(u) == *old(u),
            from.1 ==> *final(u) == *old(u),
            r matches Ok((t, number)) ==> {
                let (c, n) = (old(self).prefix_cache().cache(), from.0.resumable_pages as int);
                let (w, m) = (text.subrange(0, n * c.page_token_bytes()), hit_mark(c, *from.0));
                &&& line.is_claimed(t) && line.fact(t) is Some && line.fact(t)->0.step == Some(
                    StepId(number as nat),
                ) && line.fact(t)->0.token_ids == Some(w)
                &&& c.marks_by_page().contains_key(m) && c.marks_by_page()[m].fact == line.fact(
                    t,
                )->0 && hit_right(c, *from.0, text)
                &&& !from.1 ==> (final(u).units() matches Some(x) ==> x.prior_step(q as int)
                    == Some(number as nat))
                &&& forall|e: int|
                    0 <= e < c.stores_per_mark() ==> #[trigger] final(s).holds_exactly_closed_pages(
                        e,
                        q as int,
                        way_pages(c, as_mark(from.0.last), n, e),
                    )
                &&& *old(self) matches MarksKept::Windowed(w) ==> n <= u32::MAX
                    && begins_after_windowed_pages(w, *final(s), as_mark(from.0.last), n, q as int)
            },
    {
        let (hit, bare) = from;
        proof {
            self.lemma_right(*s, line.name());
            reveal(fewer);
            reveal(begins_after_windowed_pages);
            reveal(Stores::slots_unchanged_except);
            // A request slot without a page has no waiting page.
            assert forall|i: int| 0 <= i < s.marks().len() implies (
            #[trigger] s.marks()[i]).request_slot != q by {
                s.lemma_mark(i);
                assert(s.may_wait(s.marks()[i], 0));
                assert(s.holds_exactly_closed_pages(0, q as int, Seq::empty()));
            }
        }
        proof {
            lemma_units_same(u.units(), q as int);
            lemma_same_slots_itself(u.units());
        }
        match self {
            MarksKept::Whole(f) => f.begin(s, u, line, q, (hit, bare), Ghost(text)),
            MarksKept::Windowed(w) => w.begin(s, line, q, hit, Ghost(text)),
        }
    }
}

/// `windowed_pages_right` holds after marks or pages are removed, if no cell is written.
pub proof fn lemma_windowed_less<C: PrefixMarks>(
    f: MarksKept<C>,
    g: MarksKept<C>,
    x: RequestSlotPages,
    y: RequestSlotPages,
)
    requires
        windowed_pages_right(f, x) && less(g, f) && g.prefix_cache().cache().stores_per_mark()
            == f.prefix_cache().cache().stores_per_mark(),
        marks_subset(
            g.prefix_cache().cache().marks_by_page(),
            f.prefix_cache().cache().marks_by_page(),
        ),
        y.log() == x.log() && y.sizes() == x.sizes() && y.stores().count() == x.stores().count()
            && forall|e: int| #[trigger] y.back(e) == x.back(e),
    ensures
        windowed_pages_right(g, y),
{
    reveal(marks_subset);
    reveal(windowed_pages_right);
    if let (MarksKept::Windowed(a), MarksKept::Windowed(b)) = (f, g) {
        lemma_windowed_fewer(
            a.windowed_pages(),
            b.windowed_pages(),
            a.prefix_cache().cache(),
            b.prefix_cache().cache(),
            x,
        );
        lemma_windowed_log(b.windowed_pages(), b.prefix_cache().cache(), x, y);
        assert(b.windowed_pages().stores() == a.windowed_pages().stores()) by {
            reveal(fewer);
        }
        assert forall|e: int| 1 <= e < y.stores().count() implies #[trigger] y.store_window_within(
            e,
            b.back(),
        ) by {
            assert(x.store_window_within(e, a.back()));
            assert(y.back(e) == x.back(e));
        }
    }
}

/// `windowed_pages_right` holds after every change of the request slots, whatever they write: they
/// write no cell of a page of the cache.
pub proof fn lemma_windowed_kept_on<C: PrefixMarks>(
    f: MarksKept<C>,
    x: RequestSlotPages,
    y: RequestSlotPages,
    run: Loc,
)
    requires
        windowed_pages_right(f, x) && f.right(x.stores(), run) && y.keeps_cache(x)
            && f.prefix_cache().cache().inv() && 0 < f.prefix_cache().cache().stores_per_mark(),
    ensures
        windowed_pages_right(f, y),
{
    reveal(windowed_pages_right);
    reveal(RequestSlotPages::keeps_cache);
    reveal(stays_cached);
    y.lemma_same_backs(x);
    if let MarksKept::Windowed(w) = f {
        w.lemma_right(x.stores(), run);
        lemma_windowed_stay(w.windowed_pages(), w.prefix_cache().cache(), x, y);
        assert forall|e: int| 1 <= e < y.stores().count() implies #[trigger] y.store_window_within(
            e,
            w.back(),
        ) by {
            assert(x.store_window_within(e, w.back()));
            assert(y.back(e) == x.back(e));
        }
    }
}

/// **`windowed_pages_right` holds after a page is inserted**: `m` is the first waiting page, page
/// `k` of request slot `q`, and the slot's first `k + 1` pages of steps are the chain of the new
/// mark.
pub proof fn lemma_windowed_came<C: PrefixMarks>(
    f: MarksKept<C>,
    g: MarksKept<C>,
    x: RequestSlotPages,
    y: RequestSlotPages,
    w: Seq<u8>,
    m: PageToOffer,
)
    requires
        windowed_pages_right(f, x) && g.prefix_cache().cache().inv()
            && g.prefix_cache().cache().stores_per_mark() == 1
            && f.prefix_cache().cache().stores_per_mark() == 1,
        x.inv() && x.stores().inv() && x.stores().marks().len() > 0 && x.stores().marks()[0] == m
            && y.stores().unchanged_except(x.stores(), -1),
        y.log() == x.log() && y.sizes() == x.sizes() && y.stores().count() == x.stores().count()
            && forall|e: int| #[trigger] y.back(e) == x.back(e),
        ({
            let (c, d, n) = (
                f.prefix_cache().cache(),
                g.prefix_cache().cache(),
                x.stores().store(0).list(m.request_slot as int)[m.page_index as int] as int,
            );
            &&& !c.marks_by_page().contains_key(n) && d.marks_by_page().contains_key(n)
                && d.marks_by_page() == c.marks_by_page().insert(n, d.marks_by_page()[n])
            &&& d.marks_by_page()[n].fact.chain == x.chain(m.request_slot as int).take(
                (m.page_index + 1) * x.sizes()[0],
            )
        }),
        has_pages(
            g.prefix_cache().cache(),
            y.stores(),
            m.request_slot as int,
            w,
            m.page_index as int,
        ) && (m.page_index + 1) * g.prefix_cache().cache().page_token_bytes() == w.len(),
        (m.page_index + 1) * x.sizes()[0] <= x.chain(m.request_slot as int).len(),
        match (f, g) {
            (MarksKept::Whole(_), MarksKept::Whole(_)) => true,
            (MarksKept::Windowed(a), MarksKept::Windowed(b)) => a.back() == b.back() && got_pages(
                b.windowed_pages(),
                a.windowed_pages(),
                x.stores().store(0).list(m.request_slot as int)[m.page_index as int] as int,
                y.stores(),
                1,
                m.request_slot as int,
                m.page_index as int,
            ),
            _ => false,
        },
    ensures
        windowed_pages_right(g, y),
{
    reveal(windowed_pages_right);
    reveal(got_pages);
    reveal(has_pages);
    if let (MarksKept::Windowed(a), MarksKept::Windowed(b)) = (f, g) {
        let (c, d, q, k) = (
            a.prefix_cache().cache(),
            b.prefix_cache().cache(),
            m.request_slot as int,
            m.page_index as int,
        );
        let (s, t) = (x.stores(), y.stores());
        reveal(WindowedPages::but);
        reveal(Stores::slots_unchanged_except);
        b.windowed_pages().lemma_inv();
        s.lemma_mark(0);
        assert(t.store(0).list(q) == s.store(0).list(q));
        assert(s.may_wait(m, 0));
        let n = s.store(0).list(q)[k] as int;
        assert forall|i: int|
            0 <= i < b.windowed_pages().stores() && 0 < #[trigger] x.sizes()[c.stores_per_mark()
                + i] implies {
            let (e, size) = (c.stores_per_mark() + i, x.sizes()[c.stores_per_mark() + i]);
            &&& x.first(e, q) <= k < x.first(e, q) + s.store(e).list(q).len() && (k + 1) * size
                <= x.filled(e, q) <= x.chain(q).len()
            &&& d.marks_by_page()[n].fact.chain == x.chain(q).take((k + 1) * size)
                && b.windowed_pages().mark_pages(n)->0[i] == s.store(e).list(q)[k - x.first(e, q)]
        } by {
            let (e, size) = (c.stores_per_mark() + i, x.sizes()[c.stores_per_mark() + i]);
            assert(s.may_wait(m, e));
            assert(x.store_window_within(e, a.back()));
            s.lemma_first(e, q);
            x.lemma_first(e, q);
            assert(0 < x.chain(q).len()) by {
                vstd::arithmetic::mul::lemma_mul_inequality(1, k + 1, x.sizes()[0] as int);
            }
            x.lemma_open_full(e, q);
            assert((k + 1) * size <= x.filled(e, q)) by {
                vstd::arithmetic::mul::lemma_mul_inequality(
                    k + 1,
                    x.first(e, q) + s.request_slot_holders()[q]->0.first_open_pages[e],
                    size as int,
                );
            }
            assert(t.store(e).list(q) == s.store(e).list(q) && t.store(e).first(q) == s.store(
                e,
            ).first(q));
            b.windowed_pages().lemma_inv();
            assert(b.windowed_pages().mark_pages(n)->0[i] == t.store(1 + i).list(q)[k - t.store(
                1 + i,
            ).first(q)]);
        }
        lemma_windowed_more(a.windowed_pages(), b.windowed_pages(), c, d, x, n, q, k);
        lemma_windowed_log(b.windowed_pages(), d, x, y);
        assert forall|e: int| 1 <= e < y.stores().count() implies #[trigger] y.store_window_within(
            e,
            b.back(),
        ) by {
            assert(x.store_window_within(e, a.back()));
            assert(y.back(e) == x.back(e));
        }
    }
}

/// **What a request slot that resumed has in the windowed stores**: in each the last pages of its
/// chain, and no page is missing that a later step reads. `s`: the stores after it resumed. `last`
/// and `n`: the way that it resumed after, and how many of its marks.
pub proof fn lemma_windowed_goes_on<C: PrefixMarks>(
    f: Windowed<C>,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    s: Stores,
    last: Option<int>,
    n: int,
    q: int,
    e: int,
)
    requires
        windowed_pages_right(MarksKept::Windowed(f), x) && f.prefix_cache().cache().inv()
            && f.prefix_cache().cache().stores_per_mark() == 1 && cells_kept(
            f.prefix_cache().cache(),
            x,
            d,
            g,
        ) && 0 < x.sizes()[0] && 0 < f.back(),
        1 <= n <= u32::MAX && n <= way_of(f.prefix_cache().cache().marks_by_page(), last).len() && (
        last matches Some(m) && f.prefix_cache().cache().marks_by_page().contains_key(m)),
        begins_after_windowed_pages(f, s, last, n, q) && s.count() == x.stores().count() && 1 <= e
            < s.count(),
    ensures
        x.goes_on_from(
            s,
            e,
            q,
            f.prefix_cache().cache().marks_by_page()[way_of(
                f.prefix_cache().cache().marks_by_page(),
                last,
            )[n - 1]].fact.chain,
        ),
{
    reveal(windowed_pages_right);
    reveal(begins_after_windowed_pages);
    let (c, t, i, back) = (f.prefix_cache().cache(), f.windowed_pages(), e - 1, f.back());
    let way = way_of(c.marks_by_page(), last);
    let b = way[n - 1];
    lemma_way_to(c, last->0);
    assert(c.marks_by_page().contains_key(b) && way_to(c.marks_by_page(), b) == way.take(n)
        && pages_to(c, b) == n);
    assert(way_pages(c, last, n, 0) =~= way_pages(c, Some(b), n, 0)) by {
        assert forall|k: int| 0 <= k < n implies path_page(c, last, k, 0) == path_page(
            c,
            Some(b),
            k,
            0,
        ) by {
            assert(way.take(n)[k] == way[k]);
        }
    }
    let list = t.list_of(way_pages(c, last, n, 0), n, back, i);
    assert(x.store_window_within(e, back));
    assert(s.holds_exactly_closed_pages(c.stores_per_mark() + i, q, list));
    assert(s.store(e).first(q) == n - window_page_count(n, back));
    lemma_windowed_begin(t, c, x, d, g, b, back, i);
    x.lemma_resumes_windowed(s, e, q, c.marks_by_page()[b].fact.chain, n, back);
}

/// `windowed_pages_right` holds for an empty table over new stores.
pub proof fn lemma_windowed_new<C: PrefixMarks>(w: Windowed<C>, x: RequestSlotPages)
    requires
        x.stores().count() == 1 + w.windowed_pages().stores() && (forall|n: int| #[trigger]
            w.windowed_pages().mark_pages(n) is None),
        forall|e: int|
            1 <= e < x.stores().count() ==> #[trigger] x.store_window_within(e, w.back()),
    ensures
        windowed_pages_right(MarksKept::Windowed(w), x),
{
    reveal(windowed_pages_right);
    super::windowed_cells::lemma_windowed_none(w.windowed_pages(), w.prefix_cache().cache(), x);
}

} // verus!
