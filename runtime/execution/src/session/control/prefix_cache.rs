//! **The engine's own calls of the prefix cache** ([`PrefixCacheCoordinator`]). A policy has the
//! tree of marks ([`PrefixMarks`], one mark at the end of each cached page). Each call here applies
//! a change of the tree to the page pools and the state units as well, so that the three agree
//! between any two calls (`PrefixCacheCoordinator::right`). A caller names a request slot or a
//! number of pages, never a page or a step.
//!
//! A step whose page was removed from the tree stays held until no request resumes from it
//! ([`PrefixCacheCoordinator::release_evicted_steps`]): a request that reuses a cached prefix may
//! not have run yet when the last page of that prefix is evicted.
#[cfg(verus_keep_ghost)]
use super::marks::PrefixMarkFacts;
use super::marks::{CachedPageId, PrefixMarks};
#[cfg(verus_keep_ghost)]
use super::marks::{
    parent_mark, as_mark, marks_subset, entry_of, has_token_ids, kept_less, kept_more, way_of,
    path_page,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::{
    pages_never_change, lemma_page_comes, is_evicted, is_subset_unchanged, pool_right,
    eviction_entry_ok, states_right, cache_after_eviction,
};
use coral_memory_pools::cached::{EvictedPage, CachedPages};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::held::{moves_on, pass_positions_stay, holder_unaffected, holds_pages};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::pool::cache_holder;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::ways::{
    no_front_released, lemma_cached_twice, lemma_fronts_stay, lemma_offered, lemma_pools_stay,
    pools_right, cached_path_ok,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::states::claimed_now;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{
    lemma_same_slots_itself, lemma_same_slots_twice, marked_page_shared, same_slots, same_states,
    stays_cached, units_stand,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::PageToOffer;
use coral_memory_pools::request_slots::{StateUnits, Stores};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{all_handles_claimed, StepFact};
use coral_runtime_session_tables::lineage::{ClaimedStep, Lineage, StepHandle};
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_is_distributive_sub_other_way, lemma_mul_nonnegative,
        lemma_mul_strict_inequality,
    },
};
use vstd::prelude::*;
use vstd::resource::Loc;

pub mod asks;
pub mod calls;
pub mod cells;
pub mod either;
pub mod tiered_marks;
mod home;
mod transfer_requests;
mod lemmas;
pub mod windowed_pages;
pub mod windowed_cells;
pub mod windowed_pools;
pub mod transfers;
pub mod windowed;
mod offered;
pub mod worth;

#[cfg(verus_keep_ghost)]
use lemmas::*;
#[cfg(verus_keep_ghost)]
pub(super) use lemmas::lemma_units_same;

verus! {

/// The most equal marks that one search for an unused copy goes through.
const MOST_EQUAL: usize = 64;

/// The prefix cache and its scratch buffers.
pub struct PrefixCacheCoordinator<C: PrefixMarks> {
    cache: C,
    /// In how many stores a mark has a page: the stores that keep every page of a token sequence.
    /// They come first.
    full_store_count: usize,
    /// Whether removed marks are recorded for a caller that keeps something beside the tree. Their
    /// pages in the first store are added to `went` until that caller takes them.
    records_evictions: bool,
    went: Vec<u32>,
    /// Steps whose pages were removed from the tree, still held.
    late: Vec<ClaimedStep>,
    /// Empty between two calls.
    gone: Vec<EvictedPage>,
    /// Scratch list of pages: one in each store, or those of a way in one store.
    pages: Vec<u32>,
    /// The pages of a way in each store, while a request begins.
    ways: Ragged<u32>,
    /// How often pages were inserted or removed. `None`: more often than can be counted, and no hit
    /// is valid any more.
    generation: Option<u64>,
    /// Ghost snapshots used to validate hits against the generation that produced them.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    snapshots: Ghost<IMap<u64, C>>,
}

/// A page that is offered: the first one that waits ([`Stores::offer`]).
pub struct OfferedPage<'a> {
    /// All tokens up to the page's end, as bytes: what the step there took in.
    pub text: Ghost<Seq<u8>>,
    /// The page's own tokens.
    pub tail: &'a [u8],
    /// Its request slot.
    pub request_slot: usize,
    /// The index of the page in the request slot's list.
    pub page: usize,
    /// The number of the step that took in its last token.
    pub number: u64,
    /// The request slot left its state there for others.
    pub recurrent_state: bool,
    /// Advice: token sequences diverge at its end ([`super::marks::PagePut::diverges`]).
    pub diverges: bool,
}

impl OfferedPage<'_> {
    /// Its tokens are available and end with the page, which has `size` bytes of them.
    // verus-lint: allow(no-new-open-spec): where one page's tokens stand
    pub open spec fn tokens_end_with_page(self, size: nat) -> bool {
        (self.page + 1) * size == self.text@.len() <= usize::MAX && self.tail@
            == self.text@.subrange(self.page * size, self.text@.len() as int)
    }
}

/// Where a token sequence was found in the cache: one way with its tokens.
pub struct PrefixHit<P> {
    /// The place at the end of that way.
    pub place: P,
    /// The mark there, by its page in the first store. `None`: nothing was found.
    pub last: Option<u32>,
    /// The length of that way in bytes.
    pub matched_bytes: usize,
    /// After how many of its pages a request can continue: all of them, or for a model that keeps
    /// states, those up to the farthest state that is still kept.
    pub resumable_pages: usize,
    /// The cache's generation when it was found. `None`: the hit is not valid any more.
    pub generation: Option<u64>,
    /// The number of the step whose state the request would begin from. Advice: which state is
    /// used.
    pub state_step: Option<u64>,
    /// The most bytes of the token sequence that any way has, wherever its pages are. Advice: where
    /// token sequences diverge.
    pub longest_match_bytes: usize,
    /// Other tokens continued from there. Advice: a state there serves all requests that begin with
    /// the same tokens.
    pub diverges: bool,
}

/// `hit` with only its first `n` pages.
// verus-lint: allow(no-new-open-spec): a hit with another number
pub open spec fn hit_of<P>(hit: PrefixHit<P>, n: usize) -> PrefixHit<P> {
    PrefixHit { resumable_pages: n, ..hit }
}

/// The mark after which a request begins that takes the pages of `hit`, at least one.
// verus-lint: allow(no-new-open-spec): the name of one mark
pub open spec fn hit_mark<C: PrefixMarks>(c: C, hit: PrefixHit<C::Place>) -> int {
    way_of(c.marks_by_page(), as_mark(hit.last))[hit.resumable_pages - 1]
}

/// **A request can continue after the pages of `hit`**: all that were found, or for a model that
/// keeps states, those up to a mark whose state is kept with it and is offered.
// verus-lint: allow(no-new-open-spec): what a hit promises to whoever begins after it
pub open spec fn hit_is_resumable<C: PrefixMarks>(
    c: C,
    units: Option<RecurrentStatePool>,
    hit: PrefixHit<C::Place>,
) -> bool {
    match units {
        None => hit.resumable_pages == hit.matched_bytes as nat / c.page_token_bytes(),
        Some(u) => hit.resumable_pages > 0 ==> {
            let m = c.marks_by_page()[hit_mark(c, hit)];
            c.marks_by_page().contains_key(hit_mark(c, hit)) && m.recurrent_state
                && m.fact.step is Some && u.offers((m.fact.step->0).0)
        },
    }
}

/// Why a request does not begin after its hit.
pub enum ReuseRefused {
    /// Pages were inserted or removed since the hit was found: look it up again.
    Stale,
    /// One of the pages has more holders than can be counted.
    TooManyHolders,
}

/// `hit` says what `c` has of `text`: a way in the tree, with the token sequence's own tokens.
// verus-lint: allow(no-new-open-spec): what a hit says of one token sequence
pub open spec fn hit_right<C: PrefixMarks>(c: C, hit: PrefixHit<C::Place>, text: Seq<u8>) -> bool {
    &&& hit.matched_bytes <= text.len() && hit.resumable_pages * c.page_token_bytes()
        <= hit.matched_bytes && c.at(hit.place, as_mark(hit.last))
    &&& has_token_ids(
        c.marks_by_page(),
        as_mark(hit.last),
        text.subrange(0, hit.matched_bytes as int),
    )
}

/// The cache's pages in each store.
// verus-lint: allow(no-new-open-spec): the cache's pages, store by store
pub open spec fn maps<C: PrefixMarks>(c: C) -> Seq<CachedPages> {
    Seq::new(c.stores_per_mark() as nat, |e: int| c.cached(e))
}

/// The first `n` pages of store `e` on the way to the mark `last`.
// verus-lint: allow(no-new-open-spec): a list of named pages
pub open spec fn way_pages<C: PrefixMarks>(c: C, last: Option<int>, n: int, e: int) -> Seq<u32> {
    Seq::new(n as nat, |i: int| path_page(c, last, i, e) as u32)
}

/// **A request slot's pages have the same order in the cache as in its lists**: page `i` of each
/// store belongs to the mark that has page `i` of the first store. That mark took in the first `i +
/// 1` pages of the request slot's tokens, `text` as bytes, and has page `i` of every store. Nothing
/// is said of a page that is not in the cache.
#[verifier::opaque]
pub open spec fn slot_pages_match_marks<C: PrefixMarks>(
    c: C,
    s: Stores,
    q: int,
    text: Seq<u8>,
) -> bool {
    forall|e: int, i: int|
        0 <= e < c.stores_per_mark() && 0 <= i < s.store(e).list(q).len() && c.cached(
            e,
        ).contains_key(#[trigger] s.store(e).list(q)[i] as int) ==> (i + 1) * c.page_token_bytes()
            <= text.len() && has_pages(c, s, q, text, i)
}

/// `slot_pages_match_marks` for page `i`: if the first store's page is in the cache, the mark there
/// has all of them.
// verus-lint: allow(no-new-open-spec): one page of one request slot
pub open spec fn slot_page_matches_mark<C: PrefixMarks>(
    c: C,
    s: Stores,
    q: int,
    text: Seq<u8>,
    i: int,
) -> bool {
    c.cached(0).contains_key(s.store(0).list(q)[i] as int) ==> has_pages(c, s, q, text, i)
}

/// The mark with page `i` of request slot `q` in the first store took in the first `i + 1` pages of
/// `text`, and has page `i` of each list of the request slot.
#[verifier::opaque]
pub open spec fn has_pages<C: PrefixMarks>(c: C, s: Stores, q: int, text: Seq<u8>, i: int) -> bool {
    let n = s.store(0).list(q)[i] as int;
    &&& has_token_ids(c.marks_by_page(), Some(n), text.subrange(0, (i + 1) * c.page_token_bytes()))
    &&& forall|x: int|
        0 <= x < c.stores_per_mark() ==> i < (#[trigger] s.store(x)).list(q).len()
            && c.marks_by_page()[n].pages[x] == s.store(x).list(q)[i]
}

/// **If the request slot's page before the offered one belongs to a mark, `chain` continues that
/// mark's chain**: up to there, both are the steps of one request.
#[verifier::opaque]
pub open spec fn joins_on<C: PrefixMarks>(
    c: C,
    s: Stores,
    page: OfferedPage<'_>,
    chain: Seq<StepId>,
) -> bool {
    page.page > 0 && has_pages(c, s, page.request_slot as int, page.text@, page.page - 1)
        ==> c.marks_by_page()[s.store(0).list(page.request_slot as int)[page.page
        - 1] as int].fact.chain.is_prefix_of(chain)
}

/// The mark after which the offered page is inserted: that of the request slot's page before it.
// verus-lint: allow(no-new-open-spec): the name of one mark
pub open spec fn cached_parent_of(s: Stores, page: OfferedPage<'_>) -> Option<int> {
    if page.page > 0 {
        Some(s.store(0).list(page.request_slot as int)[page.page - 1] as int)
    } else {
        None
    }
}

/// **The offered page was inserted**: `had` and `s` before, `now` and `t` after. `fact`: what the
/// run says of the step at its end. The cache may have an equal page beside it.
#[verifier::opaque]
pub open spec fn page_inserted<C: PrefixMarks>(
    had: C,
    now: C,
    s: Stores,
    t: Stores,
    page: OfferedPage<'_>,
    fact: StepFact,
) -> bool {
    let (w, q) = (page.text@, page.request_slot as int);
    let n = s.store(0).list(q)[page.page as int] as int;
    &&& !had.marks_by_page().contains_key(n) && now.marks_by_page().contains_key(n)
        && now.marks_by_page() == had.marks_by_page().insert(n, now.marks_by_page()[n])
    &&& now.marks_by_page()[n].fact == fact && now.marks_by_page()[n].recurrent_state
        == page.recurrent_state && now.marks_by_page()[n].before == cached_parent_of(s, page)
    &&& kept_more(now, had, fact)
    &&& has_pages(now, t, q, w, page.page as int)
    &&& page.page > 0 ==> has_pages(had, s, q, w, page.page - 1)
}

/// Page `p` is in the list.
#[verifier::opaque]
pub open spec fn has_page(list: Seq<u32>, p: int) -> bool {
    exists|i: int| 0 <= i < list.len() && #[trigger] list[i] == p
}

/// The list grew from `was` to `now` and lost nothing, and every page that `a` has and `b` does not
/// is in it.
#[verifier::opaque]
pub open spec fn recorded_between(
    was: Seq<u32>,
    now: Seq<u32>,
    a: CachedPages,
    b: CachedPages,
) -> bool {
    was.is_prefix_of(now) && forall|p: int| #[trigger]
        a.contains_key(p) && !b.contains_key(p) ==> has_page(now, p)
}

/// The index of a removed page in the list.
proof fn lemma_evicted_page_index(gone: Seq<EvictedPage>, p: int) -> (k: int)
    requires
        is_evicted(gone, p),
    ensures
        0 <= k < gone.len() && gone[k].page == p,
{
    reveal(is_evicted);
    choose|k: int| 0 <= k < gone.len() && (#[trigger] gone[k]).page == p
}

/// Evictions recorded over two changes are those of both together.
pub proof fn lemma_recorded_evictions_compose(
    x: Seq<u32>,
    y: Seq<u32>,
    z: Seq<u32>,
    a: CachedPages,
    b: CachedPages,
    c: CachedPages,
)
    requires
        recorded_between(x, y, a, b) && recorded_between(y, z, b, c),
    ensures
        recorded_between(x, z, a, c),
{
    reveal(recorded_between);
    assert forall|p: int| #[trigger] a.contains_key(p) && !c.contains_key(p) implies has_page(
        z,
        p,
    ) by {
        if !b.contains_key(p) {
            reveal(has_page);
            let i = choose|i: int| 0 <= i < y.len() && #[trigger] y[i] == p;
            assert(z[i] == p);
        }
    }
}

/// If no page was removed, nothing is recorded.
pub proof fn lemma_no_eviction_to_record(x: Seq<u32>, a: CachedPages, b: CachedPages)
    requires
        forall|p: int| #[trigger] a.contains_key(p) ==> b.contains_key(p),
    ensures
        recorded_between(x, x, a, b),
{
    reveal(recorded_between);
}

/// The generation and its snapshots are the same, and so are the steps that wait to be released.
pub closed spec fn same_generation_and_steps<C: PrefixMarks>(
    a: PrefixCacheCoordinator<C>,
    b: PrefixCacheCoordinator<C>,
) -> bool {
    a.generation == b.generation && a.snapshots == b.snapshots && a.late == b.late
}

impl<C: PrefixMarks> PrefixCacheCoordinator<C> {
    /// A coordinator around an empty cache whose marks have pages in the first `stores` stores.
    /// `pages`: how many pages the first store has, so that no list here has to grow later.
    /// `records_evictions`: the caller reads which marks were evicted
    /// ([`PrefixCacheCoordinator::next_evicted`]).
    pub fn new(
        cache: C,
        pages: usize,
        stores: usize,
        records_evictions: bool,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    ) -> (r: Self)
        requires
            cache.inv() && cache.run() == run && cache.evicted_count() == 0 && 0
                < cache.stores_per_mark() <= s.count() && stores == cache.stores_per_mark()
                && cache.page_token_bytes() % 4 == 0,
            no_front_released(s, cache.stores_per_mark()) && pools_right(s, maps(cache)),
        ensures
            r.right(s, run) && r.cache() == cache && r.late().len() == 0 && r.records_evictions()
                == records_evictions && r.untaken_evicted_marks().len() == 0,
    {
        proof {
            cache.lemma_same_self();
        }
        PrefixCacheCoordinator {
            cache,
            full_store_count: stores,
            records_evictions,
            went: Vec::with_capacity(
                if records_evictions {
                    pages
                } else {
                    0
                },
            ),
            late: Vec::with_capacity(pages),
            gone: Vec::with_capacity(pages),
            pages: Vec::with_capacity(pages),
            ways: Ragged::with_capacity(stores, pages),
            generation: Some(0),
            snapshots: Ghost(IMap::empty().insert(0u64, cache)),
        }
    }

    /// The number of bytes of a page's tokens.
    pub fn page_bytes(&self) -> (n: usize)
        requires
            self.cache().inv(),
        ensures
            n == self.cache().page_token_bytes(),
    {
        self.cache.page_bytes()
    }

    /// The cache.
    pub closed spec fn cache(&self) -> C {
        self.cache
    }

    /// Removed marks are recorded for a caller.
    pub closed spec fn records_evictions(&self) -> bool {
        self.records_evictions
    }

    /// Marks that were removed and that no caller took yet, by their pages in the first store.
    pub closed spec fn untaken_evicted_marks(&self) -> Seq<u32> {
        self.went@
    }

    /// **Every mark that `was` had and the tree does not have any more is recorded**, and no
    /// earlier entry was lost.
    // verus-lint: allow(no-new-open-spec): one name for a promise of three calls
    pub open spec fn evictions_recorded(&self, was: &Self) -> bool {
        self.records_evictions() == was.records_evictions() && (self.records_evictions()
            ==> recorded_between(
            was.untaken_evicted_marks(),
            self.untaken_evicted_marks(),
            was.cache().cached(0),
            self.cache().cached(0),
        ))
    }

    /// In how many stores a mark has a page.
    pub fn full_stores(&self) -> (n: usize)
        ensures
            forall|s: Stores, run: Loc| #[trigger]
                self.right(s, run) ==> n == self.cache().stores_per_mark(),
    {
        self.full_store_count
    }

    /// Whether `hit` is still valid: no page was inserted or removed since it was found.
    pub fn holds(
        &self,
        hit: &PrefixHit<C::Place>,
        Ghost(text): Ghost<Seq<u8>>,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    ) -> (b: bool)
        requires
            self.right(s, run) && self.found(*hit, text),
        ensures
            b ==> hit_right(self.cache(), *hit, text),
    {
        let b = match (self.generation, hit.generation) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        };
        proof {
            if b {
                self.cache.lemma_same(&self.snapshots@[self.generation->0]);
            }
        }
        b
    }

    /// The pages of the first store on the way of a valid hit, in order.
    pub fn way(
        &self,
        hit: &PrefixHit<C::Place>,
        Ghost(text): Ghost<Seq<u8>>,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
        out: &mut Vec<u32>,
    )
        requires
            self.right(s, run) && hit_right(self.cache(), *hit, text),
        ensures
            final(out)@ == way_pages(
                self.cache(),
                as_mark(hit.last),
                hit.resumable_pages as int,
                0,
            ),
    {
        proof {
            lemma_hit_pages_fit_path(self.cache, *hit, text);
        }
        out.clear();
        self.cache.way(&hit.place, Ghost(as_mark(hit.last)), hit.resumable_pages, 0, out);
        assert(out@ =~= way_pages(self.cache, as_mark(hit.last), hit.resumable_pages as int, 0))
            by {
            assert forall|i: int| 0 <= i < out@.len() implies out@[i] == #[trigger] way_pages(
                self.cache,
                as_mark(hit.last),
                hit.resumable_pages as int,
                0,
            )[i] by {
                assert(out@[0 + i] == path_page(self.cache, as_mark(hit.last), i, 0));
            }
        }
    }

    /// **`right` still holds after every change that keeps the cache's pages, the state units and
    /// the first page numbers of the first stores**: a launch, a record that is over, a request
    /// slot that grows, is vacated, or frees pages behind a window.
    pub proof fn lemma_right_stays(&self, was: Stores, now: Stores, q: int, run: Loc)
        requires
            self.right(was, run) && now.unchanged_except(was, q) && stays_cached(was, now),
            0 <= q < was.request_slot_holders().len() ==> forall|e: int|
                0 <= e < self.cache().stores_per_mark() ==> (#[trigger] now.store(e)).first(q)
                    == was.store(e).first(q),
            forall|e: int|
                0 <= e < was.count() ==> (#[trigger] now.store(e)).pool().pages() == was.store(
                    e,
                ).pool().pages(),
        ensures
            self.right(now, run),
    {
        reveal(Stores::slots_unchanged_except);
        reveal(Stores::pass_positions_stay);
        lemma_fronts_stay(was, now, self.cache.stores_per_mark(), q);
        lemma_pools_stay(was, now, maps(self.cache));
    }

    /// **`right` asks nothing of the stores after its own**, so a change of those alone does not
    /// affect it.
    pub proof fn lemma_right_first(&self, was: Stores, now: Stores, run: Loc)
        requires
            self.right(was, run) && now.unchanged_except(was, -1),
            forall|e: int|
                0 <= e < self.cache().stores_per_mark() ==> #[trigger] now.store(e) == was.store(e),
        ensures
            self.right(now, run),
    {
        reveal(Stores::slots_unchanged_except);
        reveal(Stores::pass_positions_stay);
        reveal(pools_right);
        lemma_fronts_stay(was, now, self.cache.stores_per_mark(), -1);
        assert forall|e: int| 0 <= e < self.cache.stores_per_mark() implies pool_right(
            #[trigger] now.store(e).pool(),
            maps(self.cache)[e],
        ) by {
            assert(now.store(e) == was.store(e));
        }
    }

    /// What a layer above needs of `right`.
    pub proof fn lemma_some(&self, s: Stores, run: Loc)
        requires
            self.right(s, run),
        ensures
            self.cache().inv() && self.cache().run() == run && 0 < self.cache().stores_per_mark()
                <= s.count(),
            forall|e: int, q: int|
                0 <= e < self.cache().stores_per_mark() && 0 <= q < s.request_slot_holders().len()
                    ==> #[trigger] s.store(e).first(q) == 0,
    {
        reveal(no_front_released);
    }

    /// The part of `right` about the pools.
    pub proof fn lemma_pools(&self, s: Stores, run: Loc)
        requires
            self.right(s, run),
        ensures
            pools_right(s, maps(self.cache())),
    {
    }

    /// A hit with fewer pages is a hit too.
    pub proof fn lemma_shorter(&self, hit: PrefixHit<C::Place>, n: usize, text: Seq<u8>)
        requires
            self.found(hit, text) && n <= hit.resumable_pages,
        ensures
            self.found(PrefixHit { resumable_pages: n, ..hit }, text),
    {
        if let Some(k) = hit.generation {
            let c = self.snapshots@[k];
            c.lemma_page();
            lemma_mul_inequality(n as int, hit.resumable_pages as int, c.page_token_bytes() as int);
        }
    }

    /// Takes the next mark that was removed, by its page in the first store.
    pub fn next_evicted(&mut self) -> (n: Option<u32>)
        ensures
            final(self).cache() == old(self).cache() && final(self).late() == old(self).late()
                && final(self).records_evictions() == old(self).records_evictions()
                && final(self).keeps_hits(old(self)),
            forall|s: Stores, run: Loc| #[trigger]
                old(self).right(s, run) ==> final(self).right(s, run),
            n is None <==> old(self).untaken_evicted_marks().len() == 0,
            n is None ==> final(self).untaken_evicted_marks() == old(self).untaken_evicted_marks(),
            n matches Some(n) ==> old(self).untaken_evicted_marks()
                == final(self).untaken_evicted_marks().push(n),
    {
        let n = self.went.pop();
        proof {
            if n is Some {
                assert(old(self).went@ =~= self.went@.push(n->0));
            }
        }
        n
    }

    /// Records what was just removed from the first store, if a caller asks for it.
    fn record_evicted_pages(&mut self, Ghost(a): Ghost<CachedPages>, Ghost(b): Ghost<CachedPages>)
        requires
            cache_after_eviction(a, b, old(self).gone@),
        ensures
            *final(self) == (PrefixCacheCoordinator { went: final(self).went, ..*old(self) }),
            old(self).records_evictions ==> recorded_between(
                old(self).went@,
                final(self).went@,
                a,
                b,
            ),
    {
        if !self.records_evictions {
            return;
        }
        let ghost was = *self;
        let mut i: usize = 0;
        while i < self.gone.len()
            invariant
                i <= self.gone@.len() && *self == (PrefixCacheCoordinator {
                    went: self.went,
                    ..was
                }),
                was.went@.is_prefix_of(self.went@) && self.went@.len() == was.went@.len() + i,
                forall|k: int|
                    0 <= k < i ==> self.went@[was.went@.len() + k] == (
                    #[trigger] self.gone@[k]).page,
            decreases self.gone@.len() - i,
        {
            self.went.push(self.gone[i].page);
            i += 1;
        }
        proof {
            reveal(recorded_between);
            reveal(cache_after_eviction);
            reveal(is_evicted);
            assert forall|p: int| #[trigger]
                a.contains_key(p) && !b.contains_key(p) implies has_page(self.went@, p) by {
                let k = lemma_evicted_page_index(self.gone@, p);
                reveal(has_page);
                assert(self.went@[was.went@.len() + k] == p);
            }
        }
    }

    /// The steps that wait to be released.
    pub closed spec fn late(&self) -> Seq<ClaimedStep> {
        self.late@
    }

    /// **What holds between any two calls, of the pages**: the pools hold for the cache exactly the
    /// pages of its marks. What holds of the units is `states_kept`.
    pub closed spec fn right(&self, s: Stores, run: Loc) -> bool {
        &&& self.cache.inv() && self.cache.run() == run && self.cache.evicted_count() == 0
            && self.full_store_count == self.cache.stores_per_mark()
            && self.cache.page_token_bytes() % 4 == 0
        &&& 0 < self.full_store_count <= s.count() && no_front_released(
            s,
            self.full_store_count as int,
        ) && pools_right(s, maps(self.cache))
        &&& self.generation_matches_cache()
        &&& forall|i: int| 0 <= i < self.late@.len() ==> (#[trigger] self.late@[i]).name() == run
    }

    /// **What holds between any two calls, of the units**: they have a state of the cache only for
    /// one of its marks. A model without states has nothing to keep.
    // verus-lint: allow(no-new-open-spec): the units there or not there
    pub open spec fn states_kept(&self, units: Option<RecurrentStatePool>) -> bool {
        units matches Some(u) ==> states_right(u, self.cache().cached(0))
    }

    /// The snapshot of the current generation is the cache as it is, except for times. No later
    /// generation exists yet.
    spec fn generation_matches_cache(&self) -> bool {
        self.generation matches Some(n) ==> {
            &&& self.snapshots@.contains_key(n) && self.snapshots@[n].inv() && self.cache.same(
                &self.snapshots@[n],
            )
            &&& forall|k: u64| #[trigger] self.snapshots@.contains_key(k) ==> k <= n
        }
    }

    /// **`hit` was found in `text` when the cache had the generation that it names.** This stays
    /// true whatever is inserted or removed later.
    pub closed spec fn found(&self, hit: PrefixHit<C::Place>, text: Seq<u8>) -> bool {
        hit.generation matches Some(n) ==> self.snapshots@.contains_key(n)
            && self.snapshots@[n].inv() && hit_right(self.snapshots@[n], hit, text)
    }

    /// Every hit of `was` is a hit of `self`.
    pub closed spec fn keeps_hits(&self, was: &Self) -> bool {
        forall|n: u64| #[trigger]
            was.snapshots@.contains_key(n) ==> self.snapshots@.contains_key(n) && self.snapshots@[n]
                == was.snapshots@[n]
    }

    /// `keeps_hits` is reflexive and transitive.
    pub proof fn lemma_hits_kept(&self, mid: &Self, was: &Self)
        ensures
            self.keeps_hits(self),
            self.keeps_hits(mid) && mid.keeps_hits(was) ==> self.keeps_hits(was),
    {
    }

    /// If the hits are kept, `found` still holds.
    pub proof fn lemma_hits(&self, was: &Self, hit: PrefixHit<C::Place>, text: Seq<u8>)
        requires
            self.keeps_hits(was) && was.found(hit, text),
        ensures
            self.found(hit, text),
    {
    }

    /// Makes all earlier hits invalid, after pages were inserted or removed.
    fn advance_generation(&mut self)
        requires
            old(self).cache.inv(),
            old(self).generation matches Some(n) ==> forall|k: u64| #[trigger]
                old(self).snapshots@.contains_key(k) ==> k <= n,
        ensures
            final(self).generation_matches_cache() && final(self).keeps_hits(old(self)),
            *final(self) == (PrefixCacheCoordinator {
                generation: final(self).generation,
                snapshots: final(self).snapshots,
                ..*old(self)
            }),
    {
        self.generation = match self.generation {
            Some(n) if n < u64::MAX => Some(n + 1),
            _ => None,
        };
        proof {
            self.cache.lemma_same_self();
            if let Some(n) = self.generation {
                self.snapshots@ = self.snapshots@.insert(n, self.cache);
            }
        }
    }

    /// **The run says of each mark's step what the mark says**: it took in exactly the mark's
    /// tokens. And no step of a mark has a free name, on the GPU or in the host cache. So the step
    /// of an offered page belongs to no mark, and a state is kept with one page only.
    #[verifier::opaque]
    pub open spec fn matches_lineage(&self, line: Lineage) -> bool {
        &&& forall|n: int| #[trigger]
            self.cache().marks_by_page().contains_key(n) ==> {
                let f = self.cache().marks_by_page()[n].fact;
                f.step is Some && f.token_ids is Some && line.says((f.step->0).0, f.token_ids->0)
            }
        &&& forall|f: StepFact| #[trigger]
            self.cache().kept(f) ==> f.step is Some && all_handles_claimed(line, f.step->0)
    }

    /// Releases the cache's claims on the pages and states of evicted marks, and queues their held
    /// steps for release.
    fn apply_evictions(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        Ghost(was): Ghost<C>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(s).inv() && no_front_released(*old(s), was.stores_per_mark()) && old(
                self,
            ).full_store_count == was.stores_per_mark(),
            was.inv() && 0 < was.stores_per_mark() <= old(s).count() && was.run() == run
                && pools_right(*old(s), maps(was)) && was.page_token_bytes() % 4 == 0,
            old(u).inv() && (old(u).units() matches Some(x) ==> states_right(x, was.cached(0))),
            old(self).cache.marks_removed_from(&was),
            old(self).generation matches Some(n) ==> forall|k: u64| #[trigger]
                old(self).snapshots@.contains_key(k) ==> k <= n,
            forall|i: int|
                0 <= i < old(self).late@.len() ==> (#[trigger] old(self).late@[i]).name() == run,
        ensures
            final(s).inv() && final(s).unchanged_except(*old(s), -1)
                && final(s).request_slot_holders() == old(s).request_slot_holders()
                && final(s).marks() == old(s).marks(),
            final(u).inv() && units_stand(old(u).units(), final(u).units(), -1) && same_slots(
                old(u).units(),
                final(u).units(),
            ),
            final(self).right(*final(s), run) && final(self).states_kept(final(u).units()),
            forall|e: int|
                was.stores_per_mark() <= e < old(s).count() ==> #[trigger] final(s).store(e) == old(
                    s,
                ).store(e),
            final(self).records_evictions == old(self).records_evictions && (old(
                self,
            ).records_evictions ==> recorded_between(
                old(self).went@,
                final(self).went@,
                was.cached(0),
                final(self).cache.cached(0),
            )),
            final(self).cache.marks_by_page() == old(self).cache.marks_by_page(),
            kept_less(final(self).cache, old(self).cache),
            forall|e: int| #[trigger] final(self).cache.cached(e) == old(self).cache.cached(e),
            final(self).cache.page_token_bytes() == was.page_token_bytes()
                && final(self).cache.stores_per_mark() == was.stores_per_mark()
                && final(self).keeps_hits(old(self)),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(pools_right);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(RecurrentStatePool::unchanged_except);
            reveal(RecurrentStatePool::same_offers);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost (now, first, first_u, n) = (self.cache, *s, *u, was.stores_per_mark());
        proof {
            now.lemma_left(&was);
            lemma_units_same(first_u.units(), -1);
            lemma_same_slots_itself(first_u.units());
        }
        let stores = self.full_store_count;
        let mut e: usize = 0;
        while e < stores
            invariant
                e <= stores == n <= first.count() && s.count() == first.count() && n
                    == now.stores_per_mark() == was.stores_per_mark() && self.full_store_count
                    == stores,
                self.records_evictions == old(self).records_evictions && (e == 0 ==> self.went
                    == old(self).went),
                e > 0 && self.records_evictions ==> recorded_between(
                    old(self).went@,
                    self.went@,
                    was.cached(0),
                    now.cached(0),
                ),
                self.cache == now && now.marks_removed_from(&was) && self.generation == old(
                    self,
                ).generation && self.snapshots == old(self).snapshots,
                forall|i: int|
                    0 <= i < self.late@.len() ==> (#[trigger] self.late@[i]).name() == run,
                s.inv() && s.unchanged_except(first, -1) && s.request_slot_holders()
                    == first.request_slot_holders() && s.marks() == first.marks(),
                u.inv() && units_stand(first_u.units(), u.units(), -1) && same_slots(
                    first_u.units(),
                    u.units(),
                ),
                pools_right(first, maps(was)),
                forall|x: int|
                    0 <= x < e ==> pool_right(#[trigger] s.store(x).pool(), now.cached(x)),
                forall|x: int| e <= x < first.count() ==> #[trigger] s.store(x) == first.store(x),
                e == 0 ==> *u == first_u && (first_u.units() matches Some(x) ==> states_right(
                    x,
                    was.cached(0),
                )),
                e > 0 ==> (u.units() matches Some(x) ==> states_right(x, now.cached(0))),
            decreases stores - e,
        {
            proof {
                reveal(marks_subset);
            }
            proof {
                reveal(pools_right);
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                reveal(RecurrentStatePool::unchanged_except);
                reveal(moves_on);
                reveal(pass_positions_stay);
            }
            let ghost before = *s;
            self.cache.gone(e, &mut self.gone, Ghost(was));
            assert(maps(was)[e as int] == was.cached(e as int));
            assert(pool_right(first.store(e as int).pool(), maps(was)[e as int]));
            s.release_evicted_from_store(
                e,
                self.gone.as_slice(),
                Ghost(was.cached(e as int)),
                Ghost(now.cached(e as int)),
            );
            if e == 0 {
                self.record_evicted_pages(Ghost(was.cached(0)), Ghost(now.cached(0)));
                u.release_states_of_evicted(
                    self.gone.as_slice(),
                    Ghost(was.cached(0)),
                    Ghost(now.cached(0)),
                );
            }
            e += 1;
        }
        self.gone.clear();
        while let Some(step) = self.cache.next_evicted_step()
            invariant
                self.cache.inv() && self.cache.run() == run && self.cache.stores_per_mark() == n
                    && self.cache.page_token_bytes() == was.page_token_bytes()
                    && self.full_store_count == n && self.records_evictions == old(
                    self,
                ).records_evictions,
                self.records_evictions ==> recorded_between(
                    old(self).went@,
                    self.went@,
                    was.cached(0),
                    now.cached(0),
                ),
                self.generation == old(self).generation && self.snapshots == old(self).snapshots,
                self.cache.marks_by_page() == now.marks_by_page(),
                // `kept_less`.
                forall|f: StepFact| #[trigger] self.cache.kept(f) ==> now.kept(f),
                forall|x: int| #[trigger] self.cache.cached(x) == now.cached(x),
                forall|i: int|
                    0 <= i < self.late@.len() ==> (#[trigger] self.late@[i]).name() == run,
            ensures
                self.cache.evicted_count() == 0,
            decreases self.cache.evicted_count(),
        {
            proof {
                reveal(marks_subset);
            }
            self.late.push(step);
        }
        self.advance_generation();
        assert(maps(self.cache) =~= maps(now));
        proof {
            lemma_fronts_stay(first, *s, n, -1);
            assert(self.cache.cached(0) == now.cached(0));
        }
    }

    /// **The request in slot `q` had a fault: removes from the cache every page that it holds,
    /// every page after one of them, and the states of these pages.** Requests that read one of
    /// these pages keep reading it.
    pub fn invalidate(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        q: usize,
        Ghost(text): Ghost<Seq<u8>>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(*old(s), run) && old(s).inv(),
            old(self).states_kept(old(u).units()) && old(u).inv(),
            q < old(s).request_slot_holders().len() && (old(self).cache().stores_per_mark() > 1
                ==> slot_pages_match_marks(old(self).cache(), *old(s), q as int, text)),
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
            marks_subset(final(self).cache().marks_by_page(), old(self).cache().marks_by_page()),
            kept_less(final(self).cache(), old(self).cache()),
            final(self).cache().page_token_bytes() == old(self).cache().page_token_bytes()
                && final(self).cache().stores_per_mark() == old(self).cache().stores_per_mark(),
            forall|e: int, i: int|
                0 <= e < old(self).cache().stores_per_mark() && 0 <= i < old(s).store(e).list(
                    q as int,
                ).len() ==> !final(self).cache().cached(e).contains_key(
                    #[trigger] old(s).store(e).list(q as int)[i] as int,
                ),
            forall|e: int|
                0 <= e < old(self).cache().stores_per_mark() ==> #[trigger] pages_never_change(
                    old(self).cache().cached(e),
                    final(self).cache().cached(e),
                ),
            final(self).keeps_hits(old(self)),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(has_pages);
            reveal(slot_pages_match_marks);
            reveal(pools_right);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(RecurrentStatePool::unchanged_except);
            reveal(RecurrentStatePool::same_offers);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost (was, first) = (self.cache, *s);
        self.cache.invalidate(s.pages_of(0, q));
        let ghost now = self.cache;
        let ghost mid = *self;
        assert(mid.keeps_hits(old(self)));
        proof {
            reveal(is_subset_unchanged);
            reveal(pages_never_change);
            now.lemma_left(&was);
            assert forall|e: int, i: int|
                0 <= e < was.stores_per_mark() && 0 <= i < first.store(e).list(
                    q as int,
                ).len() implies !now.cached(e).contains_key(
                #[trigger] first.store(e).list(q as int)[i] as int,
            ) by {
                now.lemma_part(&was, e);
                if e > 0 && now.cached(e).contains_key(first.store(e).list(q as int)[i] as int) {
                    // The page belongs to a mark that stayed, and that mark has the request slot's
                    // page of the first store.
                    let n = now.lemma_page_end(e, first.store(e).list(q as int)[i] as int);
                    let k = first.store(0).list(q as int)[i] as int;
                    assert(has_pages(was, first, q as int, text, i));
                    assert(was.marks_by_page()[n].pages[e] == was.marks_by_page()[k].pages[e]);
                    was.lemma_one_end(n, k, e);
                    now.lemma_end(n);
                    assert(now.marks_by_page()[n].pages[0] == first.store(0).list(q as int)[i]);
                }
            }
            assert forall|e: int|
                0 <= e < was.stores_per_mark() implies #[trigger] pages_never_change(
                was.cached(e),
                now.cached(e),
            ) by {
                now.lemma_part(&was, e);
            }
        }
        self.apply_evictions(s, u, Ghost(was), Ghost(run));
        assert(self.keeps_hits(&mid));
    }

    /// **Evicts pages from the cache until `want` of each store are free or will be**: the token
    /// sequence used longest ago first, from its end, and never a leaf whose page a request slot
    /// holds. If a token sequence is partly evicted, the next call continues with it, before an
    /// older one that a request slot released meanwhile. `false`: too few could be evicted.
    pub fn make_room(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        want: usize,
        Ghost(run): Ghost<Loc>,
    ) -> (ok: bool)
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
            marks_subset(final(self).cache().marks_by_page(), old(self).cache().marks_by_page()),
            kept_less(final(self).cache(), old(self).cache()),
            final(self).cache().page_token_bytes() == old(self).cache().page_token_bytes()
                && final(self).cache().stores_per_mark() == old(self).cache().stores_per_mark(),
            ok ==> forall|e: int|
                0 <= e < final(self).cache().stores_per_mark() ==> #[trigger] final(s).lack(
                    e,
                    want as int,
                ) <= 0,
            final(self).keeps_hits(old(self)),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(pools_right);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(RecurrentStatePool::unchanged_except);
            reveal(RecurrentStatePool::same_offers);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost (was, first, first_u, hits) = (self.cache, *s, *u, *self);
        proof {
            lemma_units_same(first_u.units(), -1);
            lemma_same_slots_itself(first_u.units());
        }
        // Each evicted leaf has at least one page, so `want` rounds are enough.
        let mut round: usize = 0;
        proof {
            lemma_no_eviction_to_record(hits.went@, was.cached(0), was.cached(0));
        }
        while round < want && s.lacks(0, self.full_store_count, want) > 0
            invariant
                self.right(*s, run) && s.inv() && self.keeps_hits(&hits),
                self.states_kept(u.units()) && u.inv(),
                first == *old(s) && first_u == *old(u) && was == old(self).cache && hits == *old(
                    self,
                ),
                s.unchanged_except(first, -1) && s.request_slot_holders()
                    == first.request_slot_holders() && s.marks() == first.marks(),
                units_stand(first_u.units(), u.units(), -1) && same_slots(
                    first_u.units(),
                    u.units(),
                ),
                marks_subset(self.cache.marks_by_page(), was.marks_by_page()),
                kept_less(self.cache, was),
                self.cache.page_token_bytes() == was.page_token_bytes(),
                self.cache.stores_per_mark() == was.stores_per_mark() && self.evictions_recorded(
                    &hits,
                ),
                forall|e: int|
                    was.stores_per_mark() <= e < first.count() ==> #[trigger] s.store(e)
                        == first.store(e),
            decreases want - round,
        {
            proof {
                reveal(marks_subset);
            }
            proof {
                reveal(kept_less);
                reveal(pools_right);
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                reveal(RecurrentStatePool::unchanged_except);
                reveal(moves_on);
                reveal(pass_positions_stay);
            }
            let ghost before = self.cache;
            let ghost mid = *self;
            let ghost (units, had) = (u.units(), *s);
            let pool: &Stores = s;
            assert(maps(before)[0] == before.cached(0));
            assert forall|p: int| #[trigger] before.cached(0).contains_key(p) implies p
                < pool.store(0).pool().pages() by {
                assert(pool_right(pool.store(0).pool(), maps(before)[0]));
                reveal(pool_right);
            }
            let ok = self.cache.evict(
                |p: u32| -> (b: bool)
                    requires
                        p < pool.store(0).pool().pages(),
                    { pool.only_cache_holds_page(0, p) },
            );
            proof {
                self.cache.lemma_left(&before);
            }
            let ghost cut = *self;
            assert(cut.keeps_hits(&mid));
            self.apply_evictions(s, u, Ghost(before), Ghost(run));
            assert(self.keeps_hits(&cut));
            proof {
                if self.records_evictions {
                    lemma_recorded_evictions_compose(
                        hits.went@,
                        mid.went@,
                        self.went@,
                        was.cached(0),
                        before.cached(0),
                        self.cache.cached(0),
                    );
                }
                lemma_as_many(first, had);
                assert forall|e: int|
                    was.stores_per_mark() <= e < first.count() implies #[trigger] s.store(e)
                    == first.store(e) by {
                    assert(had.store(e) == first.store(e));
                }
            }
            proof {
                lemma_units_twice(first_u.units(), units, u.units(), -1);
                lemma_same_slots_twice(first_u.units(), units, u.units());
            }
            if !ok {
                return false;
            }
            round += 1;
        }
        s.lacks(0, self.full_store_count, want) == 0
    }

    /// **What the cache has of `text`**, within its first `upto` bytes. Of several ways with these
    /// tokens it is the one that a request can continue the farthest. A request always runs its
    /// last token itself, so its caller passes less than its length. It only changes times, so it
    /// may be called at any point, and its answer is valid until a page is inserted or removed.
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
            old(self).right(*s, run) && s.inv() && units.inv() && upto <= text@.len(),
        ensures
            final(self).records_evictions() == old(self).records_evictions()
                && final(self).untaken_evicted_marks() == old(self).untaken_evicted_marks(),
            final(self).right(*s, run) && final(self).cache().same(&old(self).cache())
                && final(self).late() == old(self).late(),
            forall|x: Option<RecurrentStatePool>| #[trigger]
                final(self).states_kept(x) == old(self).states_kept(x),
            final(self).found(hit, text@) && final(self).keeps_hits(old(self)) && hit_right(
                final(self).cache(),
                hit,
                text@,
            ) && hit.matched_bytes <= hit.longest_match_bytes <= upto,
            hit_is_resumable(final(self).cache(), units.units(), hit),
            forall|n: usize|
                n * final(self).cache().page_token_bytes() <= hit.matched_bytes
                    ==> final(self).found(#[trigger] hit_of(hit, n), text@),
    {
        if units.keeps_states() {
            self.look_with(
                (s, units),
                text,
                upto,
                now,
                (
                    1,
                    |_p: u32, number: u64, recurrent_state: bool| -> (b: bool)
                        requires
                            units.inv(),
                        { recurrent_state && units.is_state_offered(number) },
                ),
                Ghost(run),
            )
        } else {
            self.look_with(
                (s, units),
                text,
                upto,
                now,
                (0, |_p: u32, _number: u64, _state: bool| -> (b: bool) { true }),
                Ghost(run),
            )
        }
    }

    /// An offload may begin at the mark with page `p`, although its token sequence is still in use
    /// ([`PrefixMarks::copy_may_begin`]).
    pub(super) fn copy_may_begin(&mut self, s: &Stores, p: u32, Ghost(run): Ghost<Loc>)
        requires
            old(self).right(*s, run) && s.inv(),
        ensures
            final(self).records_evictions() == old(self).records_evictions()
                && final(self).untaken_evicted_marks() == old(self).untaken_evicted_marks(),
            final(self).right(*s, run) && final(self).cache().same(&old(self).cache())
                && final(self).late() == old(self).late() && final(self).keeps_hits(old(self)),
            forall|x: Option<RecurrentStatePool>| #[trigger]
                final(self).states_kept(x) == old(self).states_kept(x),
    {
        proof {
            reveal(pools_right);
        }
        let ghost was = self.cache;
        self.cache.copy_may_begin(CachedPageId(p));
        proof {
            self.cache.lemma_same(&was);
            assert(maps(self.cache) =~= maps(was));
            assert(self.cache.cached(0) == was.cached(0));
            if let Some(n) = self.generation {
                self.cache.lemma_same_on(&was, &self.snapshots@[n]);
                self.cache.lemma_same(&self.snapshots@[n]);
            }
        }
    }

    /// [`Self::look`] for a caller that says what a request needs of the marks that it begins after
    /// (`needs`: `back` and `can` of [`PrefixMarks::look`]), such as the windowed pages of the last
    /// ones.
    pub(super) fn look_with<F: Fn(u32, u64, bool) -> bool>(
        &mut self,
        held: (&Stores, &StateUnits),
        text: &[u8],
        upto: usize,
        now: u64,
        needs: (usize, F),
        Ghost(run): Ghost<Loc>,
    ) -> (hit: PrefixHit<C::Place>)
        requires
            old(self).right(*held.0, run) && held.0.inv() && held.1.inv() && upto <= text@.len(),
            forall|p: u32, n: u64, b: bool| #[trigger] needs.1.requires((p, n, b)),
        ensures
            final(self).records_evictions() == old(self).records_evictions()
                && final(self).untaken_evicted_marks() == old(self).untaken_evicted_marks(),
            final(self).right(*held.0, run) && final(self).cache().same(&old(self).cache())
                && final(self).late() == old(self).late(),
            forall|x: Option<RecurrentStatePool>| #[trigger]
                final(self).states_kept(x) == old(self).states_kept(x),
            final(self).found(hit, text@) && final(self).keeps_hits(old(self)) && hit_right(
                final(self).cache(),
                hit,
                text@,
            ) && hit.matched_bytes <= hit.longest_match_bytes <= upto,
            hit_is_resumable(final(self).cache(), held.1.units(), hit),
            forall|n: usize|
                n * final(self).cache().page_token_bytes() <= hit.matched_bytes
                    ==> final(self).found(#[trigger] hit_of(hit, n), text@),
    {
        let units = held.1;
        proof {
            reveal(pools_right);
        }
        let ghost was = self.cache;
        let (back, can) = needs;
        let r = self.cache.look(text, upto, now, back, can);
        let (last, found) = (r.last, r.matched_bytes);
        let at: Ghost<Option<int>> = Ghost(as_mark(last));
        proof {
            self.cache.lemma_same(&was);
            assert(maps(self.cache) =~= maps(was));
            assert(self.cache.cached(0) == was.cached(0));
            if let Some(n) = self.generation {
                self.cache.lemma_same_on(&was, &self.snapshots@[n]);
                self.cache.lemma_same(&self.snapshots@[n]);
            }
            self.cache.lemma_page();
            lemma_path_length_matches_prefix(self.cache, at@, text@, found as int);
        }
        let pages = if units.keeps_states() {
            self.cache.farthest(
                &r.place,
                at,
                |step: u64| -> (b: bool)
                    requires
                        units.inv(),
                    ensures
                        b == (units.units() matches Some(u) && u.offers(step as nat)),
                    { units.is_state_offered(step) },
            )
        } else {
            self.cache.pages_in(found)
        };
        proof {
            let (len, p) = (
                way_of(self.cache.marks_by_page(), at@).len() as int,
                self.cache.page_token_bytes() as int,
            );
            if units.units() is Some {
                lemma_mul_inequality(pages as int, len, p);
                if pages > 0 {
                    lemma_path_mark_matches_prefix(self.cache, at@, text@, found as int, pages - 1);
                }
            } else {
                lemma_mul_is_commutative(pages as int, p);
            }
        }
        let from = if pages > 0 && units.keeps_states() {
            self.cache.step(&r.place, at, pages).map(|x: (&ClaimedStep, u64, bool, u32)| x.1)
        } else {
            None
        };
        PrefixHit {
            place: r.place,
            last,
            matched_bytes: found,
            resumable_pages: pages,
            generation: self.generation,
            state_step: from,
            longest_match_bytes: r.longest_match_bytes,
            diverges: r.diverges,
        }
    }

    /// **The request in slot `q`, which has no page yet, resumes after the pages of its hit**, at
    /// least one, and from the state that is kept there if the model has states. It gets the step
    /// that it resumes from, and that step's number. `Stale`: pages were inserted or evicted since
    /// the hit was found, or the state is gone, and nothing changed. `TooManyHolders`: one of the
    /// pages has more holders than can be counted; the slot may have some of them, and the caller
    /// empties it. `bare`: without the state, which is restored later. Then no state unit changes.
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
            old(self).right(*old(s), line.name()) && old(s).inv() && line.inv(),
            old(self).found(*from.0, text) && from.0.resumable_pages > 0,
            q < old(s).request_slot_holders().len() && old(
                s,
            ).request_slot_holders()[q as int] is Some && old(
                s,
            ).request_slot_holders()[q as int]->0.first_open_pages.len() == old(s).count(),
            old(self).states_kept(old(u).units()) && old(u).inv() && old(u).allocated(q as int),
            old(u).units() matches Some(x) ==> x.prior_step(q as int) is None,
            old(u).unjudged(q as int) == 0,
            forall|e: int|
                0 <= e < old(s).count() ==> #[trigger] old(s).holds_exactly_closed_pages(
                    e,
                    q as int,
                    Seq::empty(),
                ),
        ensures
            final(self).right(*final(s), line.name()) && final(s).inv() && final(self).cache()
                == old(self).cache() && final(self).late() == old(self).late()
                && final(self).keeps_hits(old(self)),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            final(s).unchanged_except(*old(s), q as int) && final(s).marks() == old(s).marks(),
            units_stand(old(u).units(), final(u).units(), q as int) && same_slots(
                old(u).units(),
                final(u).units(),
            ) && same_states(old(u).units(), final(u).units()),
            // The request still has the slot, whatever the result.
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
            final(s).request_slot_holders()[q as int] is Some
                && final(s).request_slot_holders()[q as int]->0.first_open_pages.len() == old(
                s,
            ).count(),
            stays_cached(*old(s), *final(s)) && final(self).records_evictions() == old(
                self,
            ).records_evictions() && final(self).untaken_evicted_marks() == old(
                self,
            ).untaken_evicted_marks(),
            forall|e: int|
                old(self).cache().stores_per_mark() <= e < old(s).count()
                    ==> #[trigger] final(s).untouched(*old(s), e, q as int),
            r matches Ok((t, number)) ==> {
                let (w, n) = (
                    text.subrange(
                        0,
                        (from.0.resumable_pages * old(self).cache().page_token_bytes()) as int,
                    ),
                    hit_mark(old(self).cache(), *from.0),
                );
                &&& line.is_claimed(t) && line.fact(t) is Some && line.fact(t)->0.step == Some(
                    StepId(number as nat),
                ) && line.fact(t)->0.token_ids == Some(w)
                &&& old(self).cache().marks_by_page().contains_key(n) && old(
                    self,
                ).cache().marks_by_page()[n].fact == line.fact(t)->0 && hit_right(
                    old(self).cache(),
                    *from.0,
                    text,
                )
                &&& !from.1 ==> (final(u).units() matches Some(x) ==> x.prior_step(q as int)
                    == Some(number as nat))
                &&& forall|e: int|
                    0 <= e < old(self).cache().stores_per_mark()
                        ==> #[trigger] final(s).holds_exactly_closed_pages(
                        e,
                        q as int,
                        way_pages(
                            old(self).cache(),
                            as_mark(from.0.last),
                            from.0.resumable_pages as int,
                            e,
                        ),
                    )
            },
    {
        let (hit, bare) = from;
        proof {
            reveal(pools_right);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(RecurrentStatePool::unchanged_except);
            reveal(RecurrentStatePool::same_offers);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost (c, first, first_u) = (self.cache, *s, *u);
        proof {
            lemma_units_same(first_u.units(), q as int);
            lemma_same_slots_itself(first_u.units());
            reveal(stays_cached);
            reveal(holder_unaffected);
            assert(stays_cached(first, first));
        }
        let holds = match (self.generation, hit.generation) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        };
        let stores = self.full_store_count;
        if !holds {
            return Err(ReuseRefused::Stale);
        }
        proof {
            c.lemma_same(&self.snapshots@[self.generation->0]);
        }
        assert(hit_right(c, *hit, text));
        proof {
            // At least one page was found, so what was found ends with a mark.
            c.lemma_page();
            lemma_mul_inequality(1, hit.resumable_pages as int, c.page_token_bytes() as int);
        }
        let at: Ghost<Option<int>> = Ghost(as_mark(hit.last));
        let ghost n = hit_mark(c, *hit);
        proof {
            lemma_hit_pages_fit_path(c, *hit, text);
            lemma_path_mark_matches_prefix(
                c,
                at@,
                text,
                hit.matched_bytes as int,
                hit.resumable_pages - 1,
            );
        }
        let (t, number) = match self.cache.step(&hit.place, at, hit.resumable_pages) {
            Some((held, number, _state, _page)) => {
                proof {
                    line.lemma_held(held);
                    c.lemma_end(n);
                }
                (held.name_again(), number)
            },
            None => return Err(ReuseRefused::Stale),
        };
        self.ways.clear();
        while self.ways.rows() < stores
            invariant
                self.cache == c && c.inv() && stores == c.stores_per_mark() && self.ways@.len()
                    <= stores,
                *self == (PrefixCacheCoordinator {
                    ways: self.ways,
                    pages: self.pages,
                    ..*old(self)
                }),
                at@ == as_mark(hit.last) && hit_right(c, *hit, text) && hit.resumable_pages
                    <= way_of(c.marks_by_page(), at@).len(),
                forall|e: int|
                    0 <= e < self.ways@.len() ==> #[trigger] self.ways@[e] == way_pages(
                        c,
                        at@,
                        hit.resumable_pages as int,
                        e,
                    ),
            decreases stores - self.ways@.len(),
        {
            proof {}
            let e = self.ways.rows();
            self.pages.clear();
            self.cache.way(&hit.place, at, hit.resumable_pages, e, &mut self.pages);
            assert(self.pages@ =~= way_pages(c, at@, hit.resumable_pages as int, e as int)) by {
                assert forall|i: int| 0 <= i < self.pages@.len() implies self.pages@[i]
                    == #[trigger] way_pages(c, at@, hit.resumable_pages as int, e as int)[i] by {
                    assert(self.pages@[0 + i] == path_page(c, at@, i, e as int));
                }
            }
            self.ways.push_row(self.pages.as_slice());
        }
        proof {
            assert forall|e: int| 0 <= e < self.ways@.len() implies cached_path_ok(
                #[trigger] self.ways@[e],
                maps(c)[e],
            ) by {
                lemma_hit_pages_cached_and_distinct(c, *hit, text, e);
            }
        }
        if !bare && !u.begin_state(q, number) {
            return Err(ReuseRefused::Stale);
        }
        let ghost mid = *s;
        proof {
            c.lemma_same_self();
            self.lemma_same_cache_preserves_invariant(old(self), first, mid, line.name());
            self.lemma_same_cache_keeps_states(old(self), first_u.units(), u.units());
            assert forall|e: int|
                0 <= e < mid.count() implies #[trigger] mid.holds_exactly_closed_pages(
                e,
                q as int,
                Seq::empty(),
            ) by {
                assert(first.holds_exactly_closed_pages(e, q as int, Seq::empty()));
            }
        }
        let ok = s.begin_all(q, &self.ways, Ghost(maps(c)));
        proof {
            lemma_fronts_stay(mid, *s, c.stores_per_mark(), q as int);
            assert(stays_cached(first, mid));
            lemma_cached_twice(first, mid, *s);
            assert forall|e: int|
                c.stores_per_mark() <= e < first.count() implies #[trigger] s.untouched(
                first,
                e,
                q as int,
            ) by {
                assert(s.untouched(mid, e, q as int) && mid.store(e) == first.store(e));
            }
        }
        if !ok {
            return Err(ReuseRefused::TooManyHolders);
        }
        proof {
            let w = text.subrange(0, (hit.resumable_pages * c.page_token_bytes()) as int);
            assert(c.marks_by_page().contains_key(n) && c.marks_by_page()[n].fact == line.fact(
                t,
            )->0);
            assert(line.fact(t)->0.token_ids == Some(w) && line.fact(t)->0.step == Some(
                StepId(number as nat),
            ));
            assert forall|e: int|
                0 <= e < c.stores_per_mark() implies #[trigger] s.holds_exactly_closed_pages(
                e,
                q as int,
                way_pages(c, at@, hit.resumable_pages as int, e),
            ) by {
                assert(self.ways@[e] == way_pages(c, at@, hit.resumable_pages as int, e));
                assert(s.holds_exactly_closed_pages(e, q as int, self.ways@[e]));
            }
        }
        Ok((t, number))
    }

    /// **Inserts a full page whose tokens are all judged into the cache**, in every store, after
    /// the request slot's page before it. `t`: the step at its end, which the cache holds from here
    /// on. If the cache has a page with the same tokens, both stay. `Err`: `t` is returned and the
    /// page stays the request slot's alone, because the page before it is not in the cache any
    /// more, the step is held already, or there is no room for one more mark. In every case the
    /// page does not wait any longer.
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
            old(self).right(*old(s), old(line).name()) && old(s).inv() && old(line).inv() && old(
                line,
            ).width() == 4 && old(self).matches_lineage(*old(line)),
            old(self).states_kept(old(u).units()) && old(u).inv(),
            old(s).marks().len() > 0 && old(s).marks()[0] == (PageToOffer {
                request_slot: page.request_slot,
                page_index: page.page,
            }),
            page.tokens_end_with_page(old(self).cache().page_token_bytes()),
            page.page > 0 ==> slot_page_matches_mark(
                old(self).cache(),
                *old(s),
                page.request_slot as int,
                page.text@,
                page.page - 1,
            ),
            joins_on(old(self).cache(), *old(s), *page, old(line).fact(t)->0.chain),
            old(line).fact(t) matches Some(f) && f.step == Some(StepId(page.number as nat))
                && f.token_ids == Some(page.text@),
        ensures
            final(self).right(*final(s), final(line).name()) && final(s).inv() && final(line).inv()
                && final(self).matches_lineage(*final(line)),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            final(line).same_run(*old(line)) && forall|u: StepHandle| #[trigger]
                old(line).fact(u) is Some && u.place() != t.place() ==> final(line).keeps(
                    *old(line),
                    u,
                ),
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
                Ok(_) => final(line).is_claimed(t) && page_inserted(
                    old(self).cache(),
                    final(self).cache(),
                    *old(s),
                    *final(s),
                    *page,
                    old(line).fact(t)->0,
                ),
                Err(back) => back == t && kept_less(final(self).cache(), old(self).cache())
                    && final(line).fact(t) == old(line).fact(t) && final(line).is_claimed(t) == old(
                    line,
                ).is_claimed(t) && final(self).cache().marks_by_page() == old(
                    self,
                ).cache().marks_by_page(),
            },
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
            reveal(page_inserted);
        }
        let ghost (c, first, run, w) = (self.cache, *s, *line, page.text@);
        let ghost (own, m) = (
            *self,
            PageToOffer { request_slot: page.request_slot, page_index: page.page },
        );
        proof {
            lemma_units_same(u.units(), -1);
            lemma_same_slots_itself(u.units());
            first.lemma_mark(0);
            first.lemma_request_slot(0, page.request_slot as int);
            run.lemma_says(t);
            c.lemma_same_self();
            assert(first.may_wait(m, 0));
        }
        let place = self.find_cached_parent(s, page, Ghost(run.name()));
        let Some(place) = place else {
            s.skip();
            proof {
                lemma_as_many(first, *s);
                self.lemma_same_cache_preserves_invariant(&own, first, *s, run.name());
                self.lemma_same_cache_keeps_states(&own, u.units(), u.units());
            }
            return Err(t);
        };
        let step = match line.claim(t) {
            Ok(step) => step,
            // The step is held already, so it is not one that a request slot has.
            Err(e) => {
                s.skip();
                proof {
                    lemma_as_many(first, *s);
                    self.lemma_same_cache_preserves_invariant(&own, first, *s, run.name());
                    self.lemma_same_cache_keeps_states(&own, u.units(), u.units());
                }
                return Err(e.back);
            },
        };
        proof {
            line.lemma_held(&step);
            reveal(PrefixCacheCoordinator::matches_lineage);
            lemma_new_state(c, run, t);
            reveal(joins_on);
        }
        let ghost held = *line;
        let step = match self.insert_offered_page(s, u, page, (&place, now), step, Ghost(run)) {
            Ok(()) => {
                proof {
                    let n = first.store(0).list(page.request_slot as int)[page.page as int] as int;
                    assert forall|x: StepId| #[trigger]
                        all_handles_claimed(run, x) implies all_handles_claimed(*line, x) by {
                        lemma_free_beside(run, *line, t, x);
                    }
                    line.lemma_claimed_alone(t);
                    Lineage::lemma_says_kept(run, *line, page.number as nat, w);
                    self.lemma_insert_preserves_lineage(&own, run, *line, n);
                    assert(line.is_claimed(t) && page_inserted(
                        old(self).cache(),
                        self.cache(),
                        *old(s),
                        *s,
                        *page,
                        old(line).fact(t)->0,
                    ));
                }
                return Ok(());
            },
            Err(step) => step,
        };
        let t = line.release(step);
        proof {
            // The step is free again, as before the call: it belongs to no mark.
            assert(line.unchanged_except_handle(run, t)) by {
                reveal(Lineage::unchanged_except_handle);
                assert forall|u: StepHandle| u.place() != t.place() implies #[trigger] line.fact(u)
                    == run.fact(u) && line.is_claimed(u) == run.is_claimed(u) by {
                    assert(line.fact(u) == held.fact(u) && held.fact(u) == run.fact(u));
                }
            }
            assert forall|x: StepId| #[trigger]
                all_handles_claimed(run, x) implies all_handles_claimed(*line, x) by {
                lemma_free_beside(run, *line, t, x);
            }
            self.lemma_matches_later_lineage(&own, run, *line);
        }
        Err(t)
    }
}

/// Whether `n` is in the list.
fn is_among(on: &[usize], n: usize) -> (b: bool)
    ensures
        b == on@.contains(n),
{
    let mut i: usize = 0;
    while i < on.len()
        invariant
            i <= on@.len() && forall|k: int| 0 <= k < i ==> #[trigger] on@[k] != n,
        decreases on@.len() - i,
    {
        if on[i] == n {
            assert(on@[i as int] == n);
            return true;
        }
        i += 1;
    }
    false
}

/// The number of the step with these facts is in `on`.
// verus-lint: allow(no-new-open-spec): what who asks for the late steps to go says of the ones that stay
pub open spec fn is_step_in_use(on: Seq<usize>, f: StepFact) -> bool {
    f.step matches Some(s) && s.0 <= usize::MAX && on.contains(s.0 as usize)
}

/// `is_step_in_use` for each of these steps.
pub closed spec fn all_steps_in_use(late: Seq<ClaimedStep>, on: Seq<usize>) -> bool {
    forall|i: int| 0 <= i < late.len() ==> is_step_in_use(on, (#[trigger] late[i]).fact())
}

/// If `u` has the place of one of the held steps, it waits.
proof fn lemma_waits(late: Seq<ClaimedStep>, step: ClaimedStep, u: StepHandle)
    requires
        late.contains(step) && step.named().place() == u.place(),
    ensures
        is_evicted_step(late, u),
{
    reveal(is_evicted_step);
    let k = choose|k: int| 0 <= k < late.len() && late[k] == step;
    assert(late[k].named().place() == u.place());
}

/// Step `u` is one of those that wait to be released.
#[verifier::opaque]
pub open spec fn is_evicted_step(late: Seq<ClaimedStep>, u: StepHandle) -> bool {
    exists|i: int| 0 <= i < late.len() && (#[trigger] late[i]).named().place() == u.place()
}

} // verus!
