//! **The cache's tree if token sequences may be in the host cache too** ([`TieredMarks`]): the tree
//! of marks, with a table beside it that says for each mark where its page is on the GPU and where
//! in the host's memory.
//!
//! Inside, the tree's "page" of a mark is a number from a separate list, so a mark exists as long
//! as its page is anywhere. Outside, this is a [`PrefixMarks`] like the tree itself: it shows the
//! marks whose page is on the GPU, each with that page, and says nothing of the others. So a user
//! of the tree can use this one too, and what is proved for the tree holds for it.
//!
//! **What is on the GPU is always the front of a token sequence.** Pages are evicted from the GPU
//! from the end: only a page with none on the GPU after it. So the page before one on the GPU is on
//! the GPU too, and a restored token sequence grows at its end.
//!
//! **The end of a copy that is reported late names no other mark.** A mark's number is reused after
//! the mark is gone. The number of its step is not: it is the step's index in the run's list, which
//! only grows. So whoever ends a copy gives both numbers, and is refused if they do not belong
//! together.
//!
//! **A mark's page is somewhere.** A mark that is only in the host cache and loses its place there
//! is removed, with all marks after it.
//!
//! An order ([`PageOrder`]) says which page is offloaded, evicted from the GPU, or freed in the
//! host's memory next. That is advice: no promise depends on it, and each answer is checked here
//! before it is used.
use super::super::marks::order::{
    HostWindowOrder, MarkLocation, MarkLocations, PageOrder, StateOffload,
};
use super::super::marks::states::LookBack;
use super::super::marks::{EvictedPage, MarkLookup, CachedPageId, PagePut, PrefixMarks};
#[cfg(verus_keep_ghost)]
use super::super::marks::{
    parent_mark, as_mark, marks_subset, entry_of, has_token_ids, is_evicted, is_way,
    lemma_way_front, lemma_way_to, is_subset_unchanged, rooted, eviction_entry_ok, way_of, way_to,
    cache_after_eviction, CachedPage, PrefixMarkFacts,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::lemma_went;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_inequality, lemma_mul_nonnegative};
use coral_memory_pools::cached::CachedPages;
use coral_runtime_session_tables::lineage::ClaimedStep;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepFact;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

use kinds::PlacesOf;
use room::EvictablePageCount;

mod copies;
mod kinds;
mod moves;
mod reach;
mod room;
pub mod run;
mod tree;
mod window;

verus! {

/// **Mark `of` is shown again, with page `page`**, after the one before it, and all else is
/// unchanged.
// verus-lint: allow(no-new-open-spec): what a page that came back changes, read by who begins after it
#[verifier::opaque]
pub open spec fn mark_restored_at<C: PrefixMarks>(
    was: TieredMarks<C>,
    now: TieredMarks<C>,
    of: MarkId,
    page: CachedPageId,
) -> bool {
    let p = page.0 as int;
    &&& now.inv() && now.run() == was.run() && now.stores_per_mark() == was.stores_per_mark()
        && now.page_token_bytes() == was.page_token_bytes() && now.evicted_count()
        == was.evicted_count()
    &&& !was.marks_by_page().contains_key(p) && now.marks_by_page().contains_key(p)
        && now.marks_by_page() == was.marks_by_page().insert(p, now.marks_by_page()[p])
    &&& now.marks_by_page()[p].pages == seq![p] && now.marks_by_page()[p].fact == was.fact_of(of)
        && now.marks_by_page()[p].before == was.page_before(of) && now.marks_by_page()[p].fact.step
        == Some(StepId(of.step as nat))
    &&& now.cached(0) == was.cached(0).insert(
        p,
        entry_of(parent_mark(now.marks_by_page(), p), now.marks_by_page()[p], 0),
    )
}

/// `t` without the marks that the first `i` entries of `g` name.
spec fn less(t: CachedPages, g: Seq<EvictedPage>, i: int) -> CachedPages
    decreases i,
{
    if i <= 0 {
        t
    } else {
        less(t, g, i - 1).remove(g[i - 1].page as int)
    }
}

/// `less` has the marks that none of these entries names, unchanged.
proof fn lemma_less(t: CachedPages, g: Seq<EvictedPage>, i: int)
    requires
        0 <= i <= g.len(),
    ensures
        forall|n: int| #[trigger]
            less(t, g, i).contains_key(n) <==> t.contains_key(n) && forall|j: int|
                0 <= j < i ==> (#[trigger] g[j]).page != n,
        forall|n: int| #[trigger] less(t, g, i).contains_key(n) ==> less(t, g, i)[n] == t[n],
    decreases i,
{
    if i > 0 {
        lemma_less(t, g, i - 1);
        let (a, b, x) = (less(t, g, i - 1), less(t, g, i), g[i - 1].page as int);
        assert(b == a.remove(x));
        assert forall|n: int| #[trigger]
            b.contains_key(n) <==> t.contains_key(n) && forall|j: int|
                0 <= j < i ==> (#[trigger] g[j]).page != n by {
            assert(b.contains_key(n) == (a.contains_key(n) && n != x));
            if t.contains_key(n) && n != x && forall|j: int|
                0 <= j < i ==> (#[trigger] g[j]).page != n {
                assert(forall|j: int| 0 <= j < i - 1 ==> (#[trigger] g[j]).page != n);
            }
            if b.contains_key(n) {
                assert forall|j: int| 0 <= j < i implies (#[trigger] g[j]).page != n by {}
            }
        }
        assert forall|n: int| #[trigger] b.contains_key(n) implies b[n] == t[n] by {
            assert(a.contains_key(n));
        }
    }
}

/// A way whose tokens grow from mark to mark is the one that ends with its last mark. This is
/// stated of the map alone: [`lemma_way_to`] needs a cache, and this lemma is used to prove that
/// these tables are one.
proof fn lemma_way_is(c: Map<int, PrefixMarkFacts>, ns: Seq<int>)
    requires
        is_way(c, ns) && ns.len() > 0,
        forall|i: int|
            0 < i < ns.len() ==> c[ns[i - 1]].fact.token_ids->0.len()
                < c[#[trigger] ns[i]].fact.token_ids->0.len(),
    ensures
        way_to(c, ns.last()) == ns,
    decreases ns.len(),
{
    reveal(is_way);
    reveal(way_to);
    let k = ns.len() - 1;
    assert(c[ns[k]].before == if k == 0 {
        None
    } else {
        Some(ns[k - 1])
    });
    if k == 0 {
        assert(ns =~= seq![ns[k]]);
    } else {
        let few = ns.take(k);
        lemma_way_front(c, ns, k);
        assert forall|i: int| 0 < i < few.len() implies c[few[i - 1]].fact.token_ids->0.len()
            < c[#[trigger] few[i]].fact.token_ids->0.len() by {
            assert(few[i] == ns[i] && few[i - 1] == ns[i - 1]);
        }
        lemma_way_is(c, few);
        assert(few.last() == ns[k - 1]);
        assert(ns =~= few.push(ns[k]));
    }
}

/// No place and no mark. No list is that long.
const NONE: u32 = u32::MAX;

/// A mark as the tables have it, by its number.
#[derive(Clone, Copy)]
struct MarkTableEntry {
    /// The number of its step. A mark's number may be reused, this one never.
    step: u64,
    /// The state after the step is kept with it. The tree inside is told of no state: it would
    /// require that no other mark has the step's state, and a caller that inserts a page sees only
    /// the marks on the GPU.
    recurrent_state: bool,
    /// A mark has this number.
    used: bool,
    /// Its page on the GPU.
    device_page: u32,
    /// Its page in the host's memory, and the place of its state there.
    host_page: u32,
    host_state: u32,
    /// The mark one page before it.
    before: u32,
    /// How many pages precede it in its token sequence.
    place: usize,
    /// How many of the marks directly after it are on the GPU.
    device_child_count: u32,
    /// It was handed out to be copied to the host's memory.
    sent: bool,
}

/// The entry of a number that no mark has, for the proof.
spec fn spec_unused_mark_entry() -> MarkTableEntry {
    MarkTableEntry {
        step: 0,
        recurrent_state: false,
        used: false,
        device_page: NONE,
        host_page: NONE,
        host_state: NONE,
        before: NONE,
        place: 0,
        device_child_count: 0,
        sent: false,
    }
}

/// The entry of a number that no mark has.
const fn nobody() -> (n: MarkTableEntry)
    ensures
        n == spec_unused_mark_entry(),
{
    MarkTableEntry {
        step: 0,
        recurrent_state: false,
        used: false,
        device_page: NONE,
        host_page: NONE,
        host_state: NONE,
        before: NONE,
        place: 0,
        device_child_count: 0,
        sent: false,
    }
}

/// A mark's places in the host cache.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostCachePlaces {
    /// The place of its page. `u32::MAX`, in the list of places freed in the host's memory: only
    /// the state was freed, or only the windowed page.
    pub page: u32,
    /// The place of the state after its step.
    pub recurrent_state: Option<u32>,
    /// The place of its page of the windowed store, if the model has one, among that store's own
    /// places. A mark may have its page there without its windowed page.
    pub window: Option<u32>,
}

/// The table as the order queries it.
struct Seen<'a, C: PrefixMarks> {
    entries: &'a Vec<MarkTableEntry>,
    /// The tree, for what the table does not know: the tokens after a mark.
    tree: &'a C,
}

impl<C: PrefixMarks> MarkLocations for Seen<'_, C> {
    fn one_way(&self, n: u32) -> (b: bool) {
        self.tree.no_divergence_after(n)
    }

    fn marks(&self) -> (n: usize) {
        self.entries.len()
    }

    fn mark_location(&self, n: u32) -> (x: Option<MarkLocation>) {
        if n as usize >= self.entries.len() {
            return None;
        }
        let x = &self.entries[n as usize];
        if !x.used {
            return None;
        }
        Some(
            MarkLocation {
                on_device: x.device_page != NONE,
                in_host_cache: x.host_page != NONE,
                recurrent_state: x.recurrent_state,
                state_in_host_cache: x.host_state != NONE,
                sent: x.sent,
                step: x.step,
                before: x.before,
                device_child_count: x.device_child_count,
                place: x.place,
            },
        )
    }
}

/// Which page on the GPU the order is asked for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WhichPage {
    /// The next one to offload.
    Out,
    /// The next one to offload while a request still reads it ([`PageOrder::next_begun`]).
    Begun,
    /// The next one to evict from the GPU. `copied`: of those that are in the host's memory too;
    /// otherwise of the others.
    Off { copied: bool },
}

/// **A mark by its two numbers**: the code that starts a copy keeps them, and names the mark by
/// them when the copy is over.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MarkId {
    /// Its number in the tables.
    pub mark: u32,
    /// The number of its step.
    pub step: u64,
}

/// What happened to a mark's place in the host's memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum HostPlaceEvent {
    /// Its offload ended well: it is in the host's memory too ([`TieredMarks::record_offloaded`]).
    Offloaded(HostCachePlaces),
    /// Its offload was not submitted, or failed: it has to be offloaded again
    /// ([`TieredMarks::retry_mark_offload`]).
    OffloadFailed,
    /// A request will continue from it, so it is evicted last ([`TieredMarks::is_wanted`]).
    /// `restores_now`: its restore starts at once; otherwise the request is queued.
    IsWanted { restores_now: bool },
}

/// A mark that is in the host cache and not on the GPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostOnlyMark {
    /// The mark.
    pub mark_id: MarkId,
    /// Its places in the host cache.
    pub places: HostCachePlaces,
}

/// A page to offload.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OffloadCandidate {
    /// Its mark.
    pub mark_id: MarkId,
    /// Its page on the GPU.
    pub device_page: u32,
    /// The state after its step was kept with it, and is offloaded too.
    pub recurrent_state: bool,
    /// That state is offloaded only if a place is free.
    pub if_free: bool,
    /// How many pages precede it in its token sequence.
    pub place: usize,
}

/// **How much of a token sequence a request can reuse**, on the GPU and in the host cache together.
/// It is valid until marks are inserted or removed.
pub struct ReusablePrefix<P> {
    /// How many of its first pages are on the GPU.
    pub device_pages: usize,
    /// The GPU page of the last of those.
    pub last_device_page: Option<u32>,
    /// After how many pages the request can begin: as far as there are marks without a gap, and for
    /// a model that keeps states, as far as the last mark whose state is on the GPU or in the host
    /// cache.
    pub pages: usize,
    /// The marks from `device_pages` to `pages`, in order. They have to be restored.
    pub missing: Vec<HostOnlyMark>,
    /// The place in the host cache of the state at its end, if that has to be restored too.
    pub recurrent_state: Option<u32>,
    /// The windowed pages that it needs. None if the model has no such store.
    pub window: WindowReach,
    /// The mark at its end. `None`: nothing was reached.
    pub last: Option<MarkId>,
    /// The place of that end in the tree.
    pub place: P,
    /// The most bytes of the token sequence that any way has, wherever its pages are. Token
    /// sequences diverge there. It does not say what is on the GPU; `device_pages` does.
    pub longest_match_bytes: usize,
    /// Other tokens continue from there. Advice.
    pub diverges: bool,
}

/// **The windowed pages with which a request begins**: the last ones before the end that it
/// reaches, those on the GPU first.
pub struct WindowReach {
    /// How many pages of the token sequence precede the first of them.
    pub from: usize,
    /// How many of them are on the GPU, from that one on without a gap.
    pub device_page_count: usize,
    /// The marks of the others, up to the end, each with the place of its windowed page in the
    /// host's memory. They have to be restored.
    pub missing: Vec<(MarkId, u32)>,
}

/// The tree of marks with the table of where each page is. The module's documentation says what
/// holds.
pub struct TieredMarks<C: PrefixMarks> {
    tree: C,
    /// There is room in the host's memory. If not, each call goes to the tree unchanged, and the
    /// lists below are empty and unused.
    has_host_cache: bool,
    /// Numbers that no mark has.
    free: Vec<u32>,
    entries: Vec<MarkTableEntry>,
    /// The mark of each page, by page on the GPU and by page in the host's memory.
    mark_of_device_page: Vec<u32>,
    mark_of_host_page: Vec<u32>,
    /// The places in the host's memory of the marks' windowed pages ([`TieredMarks::with_window`]).
    /// By its type, a place belongs to one mark.
    window: PlacesOf,
    /// Which page is offloaded, evicted or freed next.
    order: C::Order,
    /// How many pages can be evicted from the GPU without a loss, not counting whether a request
    /// reads them: they are in both places, and so are all pages on the GPU after them. Advice.
    both: EvictablePageCount,
    /// What the last call evicted from the GPU, and what was evicted from the host's memory and not
    /// taken yet.
    left: Vec<EvictedPage>,
    host_evictions: Vec<HostCachePlaces>,
    /// Scratch list.
    way: Vec<u32>,
}

impl<C: PrefixMarks> TieredMarks<C> {
    /// A table around an empty tree whose marks have one page each. `marks`: the most marks that
    /// there may be, on the GPU and in the host cache. `device_pages`, `host_pages`: the number of
    /// pages on the GPU and in the host's memory. A token sequence keeps an intermediate checkpoint
    /// in each interval of `checkpoint_interval_pages` pages. `None`: one of these numbers is too
    /// large.
    pub fn new(
        tree: C,
        marks: usize,
        device_pages: usize,
        host_pages: usize,
        checkpoint_interval_pages: usize,
    ) -> (r: Option<Self>)
        requires
            tree.inv() && tree.stores_per_mark() == 1 && tree.evicted_count() == 0,
            tree.marks_by_page() == Map::<int, PrefixMarkFacts>::empty(),
        ensures
            r matches Some(m) ==> {
                &&& m.inv() && m.run() == tree.run() && m.stores_per_mark() == 1
                    && m.page_token_bytes() == tree.page_token_bytes() && m.evicted_count() == 0
                &&& m.cached(0) == CachedPages::empty() && m.marks_by_page() == Map::<
                    int,
                    PrefixMarkFacts,
                >::empty()
                &&& (forall|f: StepFact| !#[trigger] tree.kept(f)) ==> forall|f: StepFact|
                    !#[trigger] m.kept(f)
            },
    {
        proof {
            assert(tree.cached(0) =~= CachedPages::empty()) by {
                assert forall|n: int| !#[trigger] tree.cached(0).contains_key(n) by {
                    if tree.cached(0).contains_key(n) {
                        let k = tree.lemma_page_end(0, n);
                    }
                }
            }
        }
        if host_pages == 0 {
            return Some(Self::without_host_cache(tree));
        }
        if marks >= NONE as usize || device_pages >= NONE as usize || host_pages >= NONE as usize {
            return None;
        }
        let mut free: Vec<u32> = Vec::with_capacity(marks);
        let mut at: Vec<MarkTableEntry> = Vec::with_capacity(marks);
        let mut mark_of_device_page: Vec<u32> = Vec::with_capacity(device_pages);
        let mut mark_of_host_page: Vec<u32> = Vec::with_capacity(host_pages);
        while at.len() < marks
            invariant
                at@.len() == free@.len() <= marks < NONE,
                forall|i: int| 0 <= i < free@.len() ==> #[trigger] free@[i] == marks - 1 - i,
                forall|i: int| 0 <= i < at@.len() ==> !(#[trigger] at@[i]).used,
            decreases marks - at@.len(),
        {
            free.push((marks - 1 - at.len()) as u32);
            at.push(nobody());
        }
        while mark_of_device_page.len() < device_pages
            invariant
                mark_of_device_page@.len() <= device_pages && forall|i: int|
                    0 <= i < mark_of_device_page@.len() ==> #[trigger] mark_of_device_page@[i]
                        == NONE,
            decreases device_pages - mark_of_device_page@.len(),
        {
            mark_of_device_page.push(NONE);
        }
        while mark_of_host_page.len() < host_pages
            invariant
                mark_of_host_page@.len() <= host_pages,
            decreases host_pages - mark_of_host_page@.len(),
        {
            mark_of_host_page.push(NONE);
        }
        let m = TieredMarks {
            tree,
            has_host_cache: true,
            free,
            entries: at,
            mark_of_device_page,
            mark_of_host_page,
            window: PlacesOf::new(0, 0),
            order: C::Order::new(marks, checkpoint_interval_pages),
            both: EvictablePageCount::new(marks),
            left: Vec::new(),
            host_evictions: Vec::new(),
            way: Vec::new(),
        };
        proof {
            assert forall|n: int| #[trigger] m.matches_tree(n) by {}
            assert(m.tables());
            assert(m.cached(0) =~= CachedPages::empty());
            assert(m.marks_by_page() =~= Map::<int, PrefixMarkFacts>::empty());
        }
        Some(m)
    }

    /// The tree alone, without a host cache.
    fn without_host_cache(tree: C) -> (m: Self)
        ensures
            !m.has_host_cache && m.tree == tree,
    {
        TieredMarks {
            tree,
            has_host_cache: false,
            free: Vec::new(),
            entries: Vec::new(),
            mark_of_device_page: Vec::new(),
            mark_of_host_page: Vec::new(),
            window: PlacesOf::new(0, 0),
            order: C::Order::new(0, 0),
            both: EvictablePageCount::new(0),
            left: Vec::new(),
            host_evictions: Vec::new(),
            way: Vec::new(),
        }
    }

    /// A mark has the number `n`.
    spec fn used(&self, n: int) -> bool {
        0 <= n < self.entries@.len() && self.entries@[n].used
    }

    /// The page of mark `n` on the GPU.
    spec fn device_page(&self, n: int) -> Option<int> {
        if self.used(n) && self.entries@[n].device_page != NONE {
            Some(self.entries@[n].device_page as int)
        } else {
            None
        }
    }

    /// The mark before `n`.
    spec fn before(&self, n: int) -> Option<int> {
        if self.entries@[n].before != NONE {
            Some(self.entries@[n].before as int)
        } else {
            None
        }
    }

    /// The marks directly after `n` that are on the GPU.
    #[verifier::opaque]
    spec fn device_children(&self, n: int) -> Set<int> {
        vstd::set_lib::set_int_range(0, self.entries@.len() as int).filter(
            |c: int| self.device_page(c) is Some && self.before(c) == Some(n),
        )
    }

    /// The table has mark `n` exactly if the tree does, and agrees with the tree about it.
    spec fn matches_tree(&self, n: int) -> bool {
        &&& self.used(n) <==> self.tree.cached(0).contains_key(n)
        &&& self.used(n) ==> {
            let (x, c) = (self.entries@[n], self.tree.cached(0)[n]);
            &&& c.parent_page == self.before(n) && c.state_step is None && (x.device_page != NONE
                || x.host_page != NONE)
            &&& x.device_page != NONE ==> x.device_page < self.mark_of_device_page@.len()
                && self.mark_of_device_page@[x.device_page as int] == n
            &&& x.device_page != NONE && self.before(n) is Some ==> self.device_page(
                self.before(n)->0,
            ) is Some
            &&& x.host_page != NONE ==> x.host_page < self.mark_of_host_page@.len()
                && self.mark_of_host_page@[x.host_page as int] == n
        }
    }

    /// If page `p` on the GPU has a mark, that mark has page `p`.
    spec fn whose(&self, p: int) -> bool {
        self.mark_of_device_page@[p] != NONE ==> self.device_page(
            self.mark_of_device_page@[p] as int,
        ) == Some(p)
    }

    /// The table has the number of mark `n`'s step and its index in the token sequence, the mark
    /// before it is the same in the table and the tree, and its chain continues that one's.
    spec fn named(&self, n: int) -> bool {
        self.tree.marks_by_page().contains_key(n) ==> {
            let m = self.tree.marks_by_page()[n];
            &&& m.fact.step == Some(StepId(self.entries@[n].step as nat)) && !m.recurrent_state && (
            self.entries@[n].place + 1) * self.tree.page_token_bytes() == m.fact.token_ids->0.len()
                && m.before == self.before(n)
            &&& m.before matches Some(b) ==> self.tree.marks_by_page()[b].fact.chain.is_prefix_of(
                m.fact.chain,
            )
        }
    }

    /// Two marks have different steps, wherever they are. So a state that is restored belongs to no
    /// other mark.
    spec fn steps_apart(&self) -> bool {
        forall|a: int, b: int| #[trigger]
            self.used(a) && #[trigger] self.used(b) && self.entries@[a].step
                == self.entries@[b].step ==> a == b
    }

    /// What the tables say of number `n` if the tree's marks are those of `t`. Nothing here relates
    /// the places of two marks, so it holds while marks are removed one by one in any order.
    spec fn holds(&self, n: int, t: CachedPages) -> bool {
        &&& self.used(n) <==> t.contains_key(n)
        &&& self.used(n) ==> {
            let x = self.entries@[n];
            &&& t[n].parent_page == self.before(n) && t[n].state_step is None && (x.before != NONE
                ==> x.before < self.entries@.len())
            &&& x.device_page != NONE ==> x.device_page < self.mark_of_device_page@.len()
                && self.mark_of_device_page@[x.device_page as int] == n
            &&& x.host_page != NONE ==> x.host_page < self.mark_of_host_page@.len()
                && self.mark_of_host_page@[x.host_page as int] == n
        }
    }

    /// The tables agree with the marks `t`. Not included is what `fronts` says, and what the tables
    /// say of the marks' steps.
    spec fn links(&self, t: CachedPages) -> bool {
        &&& self.entries@.len() < NONE && self.mark_of_device_page@.len() <= NONE
            && self.mark_of_host_page@.len() <= NONE
        &&& forall|n: int| #[trigger] self.holds(n, t)
        &&& forall|p: int| 0 <= p < self.mark_of_device_page@.len() ==> #[trigger] self.whose(p)
        &&& forall|n: int| #[trigger] self.counted(n)
        &&& forall|i: int|
            0 <= i < self.free@.len() ==> #[trigger] self.free@[i] < self.entries@.len()
                && !self.entries@[self.free@[i] as int].used
        &&& self.free@.no_duplicates()
    }

    /// Mark `n` is somewhere, and the mark before one on the GPU is on the GPU. Neither holds by
    /// itself while marks are removed one by one.
    spec fn fronts(&self, n: int) -> bool {
        &&& self.used(n) ==> self.entries@[n].device_page != NONE || self.entries@[n].host_page
            != NONE
        &&& self.device_page(n) is Some && self.before(n) is Some ==> self.device_page(
            self.before(n)->0,
        ) is Some
    }

    /// Mark `n` has the right count of the marks on the GPU directly after it.
    spec fn counted(&self, n: int) -> bool {
        self.used(n) ==> self.entries@[n].device_child_count == self.device_children(n).len()
    }

    /// What holds of the tree and the tables. The lists that are only advice are not included.
    spec fn tables(&self) -> bool {
        &&& self.tree.inv() && self.tree.stores_per_mark() == 1 && self.entries@.len() < NONE
            && self.mark_of_device_page@.len() <= NONE && self.mark_of_host_page@.len() <= NONE
        &&& forall|n: int| #[trigger] self.matches_tree(n)
        &&& forall|p: int| 0 <= p < self.mark_of_device_page@.len() ==> #[trigger] self.whose(p)
        &&& (forall|n: int| #[trigger] self.named(n)) && self.steps_apart()
        &&& forall|n: int| #[trigger] self.counted(n)
        &&& forall|i: int|
            0 <= i < self.free@.len() ==> #[trigger] self.free@[i] < self.entries@.len()
                && !self.entries@[self.free@[i] as int].used
        &&& self.free@.no_duplicates()
    }

    /// The tree's own number of the mark with page `p` on the GPU.
    spec fn inner(&self, p: Option<int>) -> Option<int> {
        match p {
            Some(p) => if self.has_host_cache {
                Some(self.mark_of_device_page@[p] as int)
            } else {
                Some(p)
            },
            None => None,
        }
    }

    /// At most as many marks on the GPU follow a mark as there are numbers.
    proof fn lemma_device_children_bounded(&self, n: int)
        ensures
            self.device_children(n).len() <= self.entries@.len(),
    {
        reveal(TieredMarks::device_children);
        vstd::set_lib::lemma_int_range(0, self.entries@.len() as int);
        vstd::set_lib::set_int_range(0, self.entries@.len() as int).lemma_len_filter(
            |c: int| self.device_page(c) is Some && self.before(c) == Some(n),
        );
    }

    /// What the map of GPU pages will say of a mark that is inserted as `x`.
    spec fn cached_page_of_entry(&self, x: MarkTableEntry) -> CachedPage {
        CachedPage {
            parent_page: if x.before == NONE {
                None
            } else {
                self.device_page(x.before as int)
            },
            state_step: if x.recurrent_state {
                Some(x.step as nat)
            } else {
                None
            },
        }
    }

    /// What the map of GPU pages says of mark `n`.
    spec fn shows(&self, n: int) -> CachedPage {
        CachedPage {
            parent_page: match self.before(n) {
                Some(b) => self.device_page(b),
                None => None,
            },
            state_step: if self.entries@[n].recurrent_state {
                Some(self.entries@[n].step as nat)
            } else {
                None
            },
        }
    }

    /// What the pools are told when page `p` of mark `n` is evicted from the GPU.
    spec fn evicted_from_gpu(&self, n: int, p: int) -> EvictedPage {
        EvictedPage {
            page: p as u32,
            state_step: if self.entries@[n].recurrent_state {
                Some(self.entries@[n].step)
            } else {
                None
            },
        }
    }

    /// Every mark is as in `was`, except that `n` may have another GPU page and that the counts of
    /// following marks on the GPU may differ.
    spec fn same_except_evicted_mark(&self, was: &Self, n: int) -> bool {
        &&& self.entries@.len() == was.entries@.len() && self.mark_of_device_page@.len()
            == was.mark_of_device_page@.len()
        &&& forall|c: int|
            0 <= c < was.entries@.len() ==> {
                let (x, y) = (was.entries@[c], #[trigger] self.entries@[c]);
                y.used == x.used && y.step == x.step && y.recurrent_state == x.recurrent_state
                    && y.before == x.before && y.place == x.place && y.host_page == x.host_page && (
                c != n ==> y.device_page == x.device_page)
            }
    }

    /// The mark that has page `p` on the GPU is in the list.
    spec fn whoever_has(&self, p: u32, marks: Seq<u32>) -> bool {
        forall|c: int| #[trigger] self.device_page(c) == Some(p as int) ==> marks.contains(c as u32)
    }

    /// Mark `c` existed in `was` and is unchanged, with the same places.
    spec fn stayed(&self, was: &Self, c: int) -> bool {
        was.used(c) && self.device_page(c) == was.device_page(c) && self.entries@[c].host_page
            == was.entries@[c].host_page && self.before(c) == was.before(c) && self.entries@[c].step
            == was.entries@[c].step && self.entries@[c].recurrent_state
            == was.entries@[c].recurrent_state && self.entries@[c].place == was.entries@[c].place
    }

    /// `left` has the GPU pages of the first `i` marks of `g`, each once: entry `k` belongs to the
    /// mark `of[k]`.
    spec fn left_of(&self, was: &Self, of: Seq<int>, g: Seq<EvictedPage>, i: int) -> bool {
        &&& of.len() == self.left@.len()
        &&& forall|k: int|
            0 <= k < of.len() ==> was.used(#[trigger] of[k]) && was.device_page(of[k]) is Some
                && self.left@[k] == was.evicted_from_gpu(of[k], was.device_page(of[k])->0)
                && exists|j: int| 0 <= j < i && (#[trigger] g[j]).page == of[k]
        &&& forall|j: int|
            0 <= j < i && was.device_page((#[trigger] g[j]).page as int) is Some ==> of.contains(
                g[j].page as int,
            )
        &&& of.no_duplicates()
    }

    /// The coordinator reads the same in `self` as in `was`.
    spec fn shows_as(&self, was: &Self) -> bool {
        &&& self.inv() && self.stores_per_mark() == was.stores_per_mark() && self.page_token_bytes()
            == was.page_token_bytes() && self.run() == was.run() && self.evicted_count()
            == was.evicted_count()
        &&& self.cached(0) == was.cached(0) && self.marks_by_page() == was.marks_by_page()
            && self.mark_of_device_page@ == was.mark_of_device_page@
    }

    /// What the coordinator reads of mark `n`, which has page `p` on the GPU.
    spec fn shown(&self, n: int, p: int) -> PrefixMarkFacts {
        PrefixMarkFacts {
            fact: self.tree.marks_by_page()[n].fact,
            pages: seq![p],
            recurrent_state: self.entries@[n].recurrent_state,
            before: match self.before(n) {
                Some(b) => self.device_page(b),
                None => None,
            },
        }
    }

    /// The tables are as in `was`.
    spec fn kept_as(&self, was: &Self) -> bool {
        self.entries@ == was.entries@ && self.mark_of_device_page@ == was.mark_of_device_page@
            && self.mark_of_host_page@ == was.mark_of_host_page@ && self.free@ == was.free@
            && self.left@ == was.left@
    }

    /// The host's memory has room for marks. Without it each call is the tree's own.
    pub closed spec fn has_host_cache(&self) -> bool {
        self.has_host_cache
    }

    /// What the run says of the step of mark `of`, wherever its page is.
    pub closed spec fn fact_of(&self, of: MarkId) -> StepFact {
        self.tree.marks_by_page()[of.mark as int].fact
    }

    /// What the run says of the step of the mark before it, if it has one.
    pub closed spec fn fact_before(&self, of: MarkId) -> Option<StepFact> {
        match self.tree.marks_by_page()[of.mark as int].before {
            Some(b) => Some(self.tree.marks_by_page()[b].fact),
            None => None,
        }
    }

    /// The GPU page of the mark before it, if that mark exists and is on the GPU.
    pub closed spec fn page_before(&self, of: MarkId) -> Option<int> {
        match self.before(of.mark as int) {
            Some(b) => self.device_page(b),
            None => None,
        }
    }

    /// Mark `of` exists, by both its numbers, and took in exactly the tokens `w`. An equal mark may
    /// have taken in the same.
    // verus-lint: allow(no-new-open-spec): three facts of one mark, each closed
    pub open spec fn mark_has_token_ids(&self, of: MarkId, w: Seq<u8>) -> bool {
        self.is_mark(of) && self.fact_of(of).token_ids == Some(w) && self.fact_of(of).step == Some(
            StepId(of.step as nat),
        )
    }

    /// Mark `a` is the one before `b`.
    pub closed spec fn is_parent_mark(&self, a: MarkId, b: MarkId) -> bool {
        self.is_mark(a) && self.is_mark(b) && self.before(b.mark as int) == Some(a.mark as int)
    }

    /// Mark `of` can be restored to `page`: it is only in the host cache, the page before it is on
    /// the GPU, and no mark has that page.
    pub closed spec fn can_restore(&self, of: MarkId, page: CachedPageId) -> bool {
        let (n, p) = (of.mark as int, page.0);
        &&& self.has_host_cache && self.used(n) && self.entries@[n].step == of.step
            && self.entries@[n].device_page == NONE && p < self.mark_of_device_page@.len() && p
            != NONE
        &&& self.entries@[n].before != NONE
            ==> self.entries@[self.entries@[n].before as int].device_page != NONE
    }

    /// The mark with both these numbers exists.
    pub closed spec fn is_mark(&self, of: MarkId) -> bool {
        self.has_host_cache && self.used(of.mark as int) && self.entries@[of.mark as int].step
            == of.step
    }

    /// The place of mark `of`'s windowed page in the host's memory.
    pub closed spec fn window_at(&self, of: MarkId) -> Option<int> {
        self.window.place(of)
    }

    /// The mark whose windowed page is at place `p`.
    pub closed spec fn window_whose(&self, p: int) -> Option<MarkId> {
        self.window.whose(p)
    }

    /// **Where the marks are that `r` names**: the last one on the GPU with its page, and after it
    /// those that are in the host cache, each the one before the next and at its index in the token
    /// sequence, up to the one at the end. They are one way: a mark with the same tokens on another
    /// way is not among them.
    // verus-lint: allow(no-new-open-spec): three facts of one look, opaque, which who brings pages back reveals
    #[verifier::opaque]
    pub open spec fn leads(&self, r: &ReusablePrefix<C::Place>, text: Seq<u8>) -> bool {
        &&& r.device_pages > 0 ==> (r.last_device_page matches Some(p) && has_token_ids(
            self.marks_by_page(),
            Some(p as int),
            text.subrange(0, r.device_pages * self.page_token_bytes()),
        ))
        &&& forall|j: int|
            0 <= j < r.missing@.len() ==> self.mark_has_token_ids(
                (#[trigger] r.missing@[j]).mark_id,
                text.subrange(0, (r.device_pages + j + 1) * self.page_token_bytes()),
            )
        &&& forall|j: int|
            0 < j < r.missing@.len() ==> self.is_parent_mark(
                r.missing@[j - 1].mark_id,
                (#[trigger] r.missing@[j]).mark_id,
            )
        &&& r.missing@.len() > 0 ==> r.last == Some(r.missing@.last().mark_id) && self.fact_before(
            r.missing@[0].mark_id,
        ) == (match r.last_device_page {
            Some(p) => Some(self.marks_by_page()[p as int].fact),
            None => None,
        })
        &&& r.pages > 0 ==> (r.last matches Some(of) && self.kept(
            self.fact_of(of),
        ))
        // If nothing is missing, the last page on the GPU belongs to the mark at the end itself,
        // and not to an equal one on another way.
        &&& r.pages > 0 && r.missing@.len() == 0 ==> (r.last_device_page matches Some(p)
            && r.last matches Some(of) && self.marks_by_page()[p as int].fact == self.fact_of(of))
    }

    /// **If nothing is missing, the GPU page and the mark at the end have the same step.** No proof
    /// uses this lemma. It fails if `leads` loses that clause, for example in a merge.
    pub proof fn lemma_leads_one_step(&self, r: &ReusablePrefix<C::Place>, text: Seq<u8>)
        requires
            self.leads(r, text) && r.missing@.len() == 0 && r.pages > 0,
        ensures
            r.last_device_page matches Some(p) && r.last matches Some(of)
                && self.marks_by_page()[p as int].fact == self.fact_of(of),
    {
        reveal(TieredMarks::leads);
    }

    /// `r` was reached in `text`, and is still valid.
    pub closed spec fn reached(&self, r: &ReusablePrefix<C::Place>, text: Seq<u8>) -> bool {
        let last = match r.last {
            Some(of) => Some(of.mark as int),
            None => None,
        };
        &&& self.inv() && r.device_pages <= r.pages && r.pages * self.tree.page_token_bytes()
            <= text.len() && self.tree.at(r.place, last)
        &&& has_token_ids(
            self.tree.marks_by_page(),
            last,
            text.subrange(0, r.pages * self.tree.page_token_bytes()),
        ) && (r.last matches Some(of) ==> self.has_host_cache ==> self.is_mark(of))
    }

    /// Mark `of` took in `w`, and the one before it is the mark with step `last`. Without `last`,
    /// it is the first of its token sequence.
    // verus-lint: allow(no-new-open-spec): one sentence of two marks, which the way back reads for each page
    pub open spec fn next_after_with(&self, of: MarkId, last: Option<u64>, w: Seq<u8>) -> bool {
        self.mark_has_token_ids(of, w) && match last {
            None => w.len() == self.page_token_bytes(),
            Some(n) => w.len() > self.page_token_bytes() && (self.fact_before(of) matches Some(f)
                && f.step == Some(StepId(n as nat)) && self.kept(f)),
        }
    }
}

impl<C: PrefixMarks> PrefixMarks for TieredMarks<C> {
    type Place = C::Place;

    type Order = C::Order;

    type WindowedOrder = C::WindowedOrder;

    type States = C::States;

    fn states_order(&self, units: usize, request_slots: usize, each: usize, bounds: LookBack) -> (o:
        C::States) {
        self.tree.states_order(units, request_slots, each, bounds)
    }

    closed spec fn inv(&self) -> bool {
        if self.has_host_cache {
            self.tables()
        } else {
            self.tree.inv()
        }
    }

    closed spec fn run(&self) -> Loc {
        self.tree.run()
    }

    closed spec fn stores_per_mark(&self) -> int {
        self.tree.stores_per_mark()
    }

    closed spec fn page_token_bytes(&self) -> nat {
        self.tree.page_token_bytes()
    }

    /// The marks that are on the GPU, by their GPU pages.
    closed spec fn marks_by_page(&self) -> Map<int, PrefixMarkFacts> {
        if !self.has_host_cache {
            self.tree.marks_by_page()
        } else {
            Map::new(
                vstd::set_lib::set_int_range(0, self.mark_of_device_page@.len() as int).filter(
                    |p: int| self.mark_of_device_page@[p] != NONE,
                ),
                |p: int| self.shown(self.mark_of_device_page@[p] as int, p),
            )
        }
    }

    /// On the GPU or in the host cache.
    closed spec fn kept(&self, f: StepFact) -> bool {
        self.tree.kept(f)
    }

    closed spec fn cached(&self, e: int) -> CachedPages {
        if !self.has_host_cache {
            self.tree.cached(e)
        } else {
            Map::new(
                vstd::set_lib::set_int_range(0, self.mark_of_device_page@.len() as int).filter(
                    |p: int| self.mark_of_device_page@[p] != NONE,
                ),
                |p: int| self.shows(self.mark_of_device_page@[p] as int),
            )
        }
    }

    closed spec fn evicted_count(&self) -> nat {
        self.tree.evicted_count()
    }

    /// In the tree, a place belongs to the mark's own number.
    closed spec fn at(&self, f: C::Place, n: Option<int>) -> bool {
        self.tree.at(f, self.inner(n)) && (self.has_host_cache ==> (n matches Some(p)
            ==> self.marks_by_page().contains_key(p)))
    }

    /// The coordinator reads the same as in `was`: which marks exist with which pages, which pages
    /// on the GPU are cached, and where each place of the tree is. What the host cache holds of a
    /// mark, and which mark was handed out for a copy, may differ. The coordinator is not told of
    /// that, and each hit that it found before stays valid.
    closed spec fn same(&self, was: &Self) -> bool {
        self.inv() && self.has_host_cache == was.has_host_cache && self.tree.same(&was.tree) && (
        self.has_host_cache ==> self.shows_as(was))
    }

    /// The marks evicted from the GPU since `was` are those of `left`, each once.
    closed spec fn marks_removed_from(&self, was: &Self) -> bool {
        if !self.has_host_cache {
            !was.has_host_cache && self.tree.marks_removed_from(&was.tree)
        } else {
            &&& was.has_host_cache && self.inv() && was.inv() && self.run() == was.run()
                && self.page_token_bytes() == was.page_token_bytes()
            &&& cache_after_eviction(
                was.cached(0),
                self.cached(0),
                self.left@,
            )
            // And no mark was added, on the GPU or in the host cache.
            &&& marks_subset(self.marks_by_page(), was.marks_by_page()) && marks_subset(
                self.tree.marks_by_page(),
                was.tree.marks_by_page(),
            ) && forall|f: StepFact| #[trigger] self.tree.kept(f) ==> was.tree.kept(f)
        }
    }

    proof fn lemma_end(&self, n: int) {
        if !self.has_host_cache {
            self.tree.lemma_end(n);
            return;
        }
        self.lemma_device_page_has_mark(n);
        let k = self.mark_of_device_page@[n] as int;
        self.tree.lemma_end(k);
        self.lemma_mark(k);
        if self.before(k) is Some {
            self.lemma_device_mark_cached(self.before(k)->0);
        }
        let m = self.marks_by_page()[n];
        assert forall|e: int| 0 <= e < self.stores_per_mark() implies 0 <= #[trigger] m.pages[e]
            <= u32::MAX && self.cached(e).contains_key(m.pages[e]) && self.cached(e)[m.pages[e]]
            == entry_of(parent_mark(self.marks_by_page(), n), m, e) by {
            assert(e == 0);
            assert(self.cached(e) == self.cached(0));
        }
    }

    proof fn lemma_page(&self) {
        self.tree.lemma_page();
    }

    proof fn lemma_at(&self, f: C::Place, n: int) {
        if !self.has_host_cache {
            self.tree.lemma_at(f, n);
        }
    }

    proof fn lemma_same_on(&self, mid: &Self, was: &Self) {
        self.tree.lemma_same_on(&mid.tree, &was.tree);
    }

    proof fn lemma_same_self(&self) {
        self.tree.lemma_same_self();
    }

    proof fn lemma_same(&self, was: &Self) {
        self.tree.lemma_same(&was.tree);
        if self.has_host_cache {
            assert forall|e: int| #[trigger] self.cached(e) == was.cached(e) by {
                assert(self.cached(e) == self.cached(0) && was.cached(e) == was.cached(0));
            }
            assert forall|f: C::Place, n: Option<int>| #[trigger] self.at(f, n) == was.at(f, n) by {
                assert(self.tree.at(f, self.inner(n)) == was.tree.at(f, self.inner(n)));
            }
        }
    }

    proof fn lemma_left(&self, was: &Self) {
        reveal(marks_subset);
        if !self.has_host_cache {
            self.tree.lemma_left(&was.tree);
        }
    }

    proof fn lemma_part(&self, was: &Self, e: int) {
        if !self.has_host_cache {
            self.tree.lemma_part(&was.tree, e);
            return;
        }
        lemma_went(was.cached(0), self.cached(0), self.left@);
        assert(self.cached(e) == self.cached(0) && was.cached(e) == was.cached(0));
    }

    proof fn lemma_page_end(&self, e: int, p: int) -> (n: int) {
        if !self.has_host_cache {
            self.tree.lemma_page_end(e, p)
        } else {
            assert(self.cached(e) == self.cached(0));
            self.lemma_device_page_has_mark(p);
            p
        }
    }

    proof fn lemma_one_end(&self, n: int, k: int, e: int) {
        if !self.has_host_cache {
            self.tree.lemma_one_end(n, k, e);
        }
    }

    /// Of the way that the tree chooses, only the front on the GPU counts, since what is only in
    /// the host cache has no GPU page. It also reports how far any way goes, on the GPU or in the
    /// host cache.
    fn look<F: Fn(u32, u64, bool) -> bool>(
        &mut self,
        text: &[u8],
        upto: usize,
        now: u64,
        back: usize,
        can: F,
    ) -> (r: MarkLookup<C::Place>) {
        let ghost was = *self;
        if !self.has_host_cache {
            let r = self.tree.look(text, upto, now, back, can);
            proof {
                self.tree.lemma_same(&was.tree);
            }
            return r;
        }
        // For a way that is partly in the host's memory only its front on the GPU counts, also for
        // a model without states. Otherwise a longer way in the host cache would hide an equal one
        // that is on the GPU.

        let every = back == 0;
        let (device_pages, most, parts) = self.find_marks_on_path(
            text,
            upto,
            now,
            if every {
                1
            } else {
                back
            },
            |x: &MarkTableEntry, _window: bool| -> (b: bool)
                requires
                    can.requires((x.device_page, x.step, x.recurrent_state)),
                { x.device_page != NONE && (every || can(x.device_page, x.step, x.recurrent_state))
                },
        );
        proof {
            self.tree.lemma_page();
            lemma_mul_inequality(
                device_pages as int,
                self.way@.len() as int,
                self.tree.page_token_bytes() as int,
            );
        }
        if device_pages > 0 {
            let n = self.way[device_pages - 1];
            proof {
                assert(self.device_page(n as int) is Some);
                self.lemma_device_mark_cached(n as int);
                assert(has_token_ids(
                    self.tree.marks_by_page(),
                    Some(self.way@[device_pages - 1] as int),
                    text@.subrange(0, device_pages * self.tree.page_token_bytes()),
                ));
            }
            if let Some(place) = self.tree.place(n) {
                return MarkLookup {
                    place,
                    last: Some(self.entries[n as usize].device_page),
                    matched_bytes: device_pages * self.tree.page_bytes(),
                    longest_match_bytes: most,
                    diverges: parts,
                };
            }
        }
        MarkLookup {
            place: self.tree.root(),
            last: None,
            matched_bytes: 0,
            longest_match_bytes: most,
            diverges: parts,
        }
    }

    fn page_bytes(&self) -> (n: usize) {
        self.tree.page_bytes()
    }

    fn pages_in(&self, found: usize) -> (n: usize) {
        self.tree.pages_in(found)
    }

    fn whole_pages(&self, f: &C::Place, at: Ghost<Option<int>>) -> (n: usize) {
        proof {
            self.lemma_ways(*f, at@);
        }
        self.tree.whole_pages(f, Ghost(self.inner(at@)))
    }

    fn root(&self) -> (f: C::Place) {
        self.tree.root()
    }

    fn step(&self, f: &C::Place, at: Ghost<Option<int>>, n: usize) -> (r: Option<
        (&ClaimedStep, u64, bool, u32),
    >) {
        proof {
            self.lemma_ways(*f, at@);
        }
        let (held, number, recurrent_state, mark) = self.tree.step(f, Ghost(self.inner(at@)), n)?;
        if !self.has_host_cache {
            return Some((held, number, recurrent_state, mark));
        }
        proof {
            assert(self.device_page(way_of(self.tree.marks_by_page(), self.inner(at@))[n - 1])
                == Some(way_of(self.marks_by_page(), at@)[n - 1]));
            self.lemma_device_mark_cached(mark as int);
        }
        let x = &self.entries[mark as usize];
        Some((held, number, x.recurrent_state, x.device_page))
    }

    fn farthest<F: Fn(u64) -> bool>(&self, f: &C::Place, at: Ghost<Option<int>>, stays: F) -> (n:
        usize) {
        proof {
            self.lemma_ways(*f, at@);
        }
        let inner: Ghost<Option<int>> = Ghost(self.inner(at@));
        if !self.has_host_cache {
            return self.tree.farthest(f, inner, stays);
        }
        let ghost (device_way, all) = (
            way_of(self.marks_by_page(), at@),
            way_of(self.tree.marks_by_page(), inner@),
        );
        // The marks on the way, from the end: the table knows their states, the tree does not.
        let mut n = self.tree.whole_pages(f, inner);
        let Some(last) = self.tree.mark_at_place(f, inner) else {
            return 0;
        };
        let mut mark = last;
        while n > 0
            invariant
                self.has_host_cache && self.tables() && n <= all.len() && all.len()
                    == device_way.len() && is_way(self.tree.marks_by_page(), all) && device_way
                    == way_of(self.marks_by_page(), at@),
                forall|i: int|
                    0 <= i < all.len() ==> self.device_page(#[trigger] all[i]) == Some(
                        device_way[i],
                    ),
                forall|s: u64| #[trigger] stays.requires((s,)),
                n > 0 ==> mark == all[n - 1],
            decreases n,
        {
            proof {
                reveal(is_way);
                assert(self.device_page(all[n - 1]) == Some(device_way[n - 1]));
                self.lemma_mark(mark as int);
                self.lemma_device_mark_cached(mark as int);
            }
            let x = &self.entries[mark as usize];
            if x.recurrent_state && stays(x.step) {
                return n;
            }
            mark = x.before;
            n -= 1;
        }
        0
    }

    fn way(&self, f: &C::Place, at: Ghost<Option<int>>, n: usize, e: usize, out: &mut Vec<u32>) {
        proof {
            self.lemma_ways(*f, at@);
        }
        let inner: Ghost<Option<int>> = Ghost(self.inner(at@));
        if !self.has_host_cache {
            self.tree.way(f, inner, n, e, out);
            return;
        }
        let ghost (had, device_way, all) = (
            out@,
            way_of(self.marks_by_page(), at@),
            way_of(self.tree.marks_by_page(), inner@),
        );
        let start = out.len();
        self.tree.way(f, inner, n, 0, out);
        let total = out.len();
        proof {
            assert forall|j: int| 0 <= j < n implies #[trigger] out@[start + j] == all[j] by {
                reveal(is_way);
                Self::lemma_tree(self.tree, all[j]);
            }
        }
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n && self.has_host_cache && self.tables() && start == had.len() && total
                    == start + n && out@.len() == start + n && out@.subrange(0, start as int)
                    == had,
                n <= all.len() && all.len() == device_way.len() && device_way == way_of(
                    self.marks_by_page(),
                    at@,
                ),
                forall|j: int|
                    0 <= j < all.len() ==> self.device_page(#[trigger] all[j]) == Some(
                        device_way[j],
                    ),
                forall|j: int| i <= j < n ==> #[trigger] out@[start + j] == all[j],
                forall|j: int|
                    0 <= j < i ==> #[trigger] out@[start + j]
                        == self.marks_by_page()[device_way[j]].pages[0],
            decreases n - i,
        {
            let at = start + i;
            proof {
                assert(out@[start + i] == all[i as int]);
                assert(self.device_page(all[i as int]) == Some(device_way[i as int]));
                self.lemma_device_mark_cached(all[i as int]);
            }
            let ghost was = out@;
            let p = self.entries[out[at] as usize].device_page;
            out.set(at, p);
            proof {
                assert(out@.subrange(0, start as int) =~= was.subrange(0, start as int));
                assert forall|j: int| 0 <= j < i implies #[trigger] out@[start + j]
                    == self.marks_by_page()[device_way[j]].pages[0] by {
                    assert(was[start + j] == out@[start + j]);
                }
                assert forall|j: int| i < j < n implies #[trigger] out@[start + j] == all[j] by {
                    assert(was[start + j] == out@[start + j]);
                }
            }
            i += 1;
        }
    }

    fn place(&self, n: u32) -> (f: Option<C::Place>) {
        if !self.has_host_cache {
            return self.tree.place(n);
        }
        let mark = self.mark_at(n)?;
        proof {
            self.lemma_device_mark_cached(mark as int);
        }
        self.tree.place(mark)
    }

    fn mark_at_place(&self, f: &C::Place, at: Ghost<Option<int>>) -> (n: Option<u32>) {
        let n = self.tree.mark_at_place(f, Ghost(self.inner(at@)))?;
        proof {
            if self.has_host_cache {
                self.lemma_device_page_has_mark(at@->0);
            }
        }
        Some(
            if self.has_host_cache {
                self.entries[n as usize].device_page
            } else {
                n
            },
        )
    }

    fn mark(&self, n: u32) -> (r: Option<(&ClaimedStep, u64, bool)>) {
        if !self.has_host_cache {
            return self.tree.mark(n);
        }
        let mark = self.mark_at(n)?;
        proof {
            self.lemma_device_mark_cached(mark as int);
        }
        let (held, number, _none) = self.tree.mark(mark)?;
        Some((held, number, self.entries[mark as usize].recurrent_state))
    }

    fn only_way_to(&self, from: CachedPageId, to: CachedPageId) -> (b: bool) {
        if !self.has_host_cache {
            return self.tree.only_way_to(from, to);
        }
        match (self.mark_at(from.0), self.mark_at(to.0)) {
            (Some(a), Some(b)) => self.tree.only_way_to(CachedPageId(a), CachedPageId(b)),
            _ => false,
        }
    }

    fn no_divergence_after(&self, n: u32) -> (b: bool) {
        if !self.has_host_cache {
            return self.tree.no_divergence_after(n);
        }
        if (n as usize) < self.mark_of_device_page.len() && self.mark_of_device_page[n as usize]
            != NONE {
            self.tree.no_divergence_after(self.mark_of_device_page[n as usize])
        } else {
            true
        }
    }

    /// Only marks on the GPU count: an equal mark that is only in the host cache serves nobody
    /// here, and is evicted from there in its own order.
    fn next_equal(&self, n: u32) -> (e: Option<u32>) {
        if !self.has_host_cache {
            return self.tree.next_equal(n);
        }
        let first = self.mark_at(n)?;
        let mut at = first;
        let mut most: usize = 64;
        while most > 0
            invariant
                self.has_host_cache && self.inv(),
            decreases most,
        {
            most -= 1;
            at = self.tree.next_equal(at)?;
            if at == first || at as usize >= self.entries.len() {
                return None;
            }
            let device_page = self.entries[at as usize].device_page;
            if device_page != NONE {
                return Some(device_page);
            }
        }
        None
    }

    fn has_offloaded_state(&self, page: CachedPageId) -> (b: bool) {
        if !self.has_host_cache {
            return false;
        }
        match self.mark_at(page.0) {
            Some(n) => (n as usize) < self.entries.len() && self.entries[n as usize].host_state
                != NONE,
            None => false,
        }
    }

    fn copy_may_begin(&mut self, page: CachedPageId) {
        self.grows(page.0);
    }

    fn window_page_in_host_cache(&self, page: CachedPageId) -> (b: bool) {
        if !self.has_host_cache {
            return false;
        }
        match self.mark_at(page.0) {
            Some(n) => (n as usize) < self.entries.len() && self.window.at(
                MarkId { mark: n, step: self.entries[n as usize].step },
            ).is_some(),
            None => false,
        }
    }

    fn put(
        &mut self,
        text: Ghost<Seq<u8>>,
        f: &C::Place,
        ahead: Ghost<Option<int>>,
        step: ClaimedStep,
        page: &PagePut<'_>,
    ) -> (r: Result<(), ClaimedStep>) {
        let ghost (was, inner, w, fact) = (*self, self.inner(ahead@), text@, step.fact());
        proof {
            assert forall|x: StepFact| #[trigger] self.tree.kept(x) implies x.step != fact.step by {
                assert(self.kept(x));
            }
        }
        if !self.has_host_cache {
            proof {
                assert forall|e: int| 0 <= e < page.pages@.len() implies !self.tree.cached(
                    e,
                ).contains_key(#[trigger] page.pages@[e] as int) by {
                    assert(!self.cached(e).contains_key(page.pages@[e] as int));
                }
            }
            let r = self.tree.put(text, f, Ghost(inner), step, page);
            proof {
                assert forall|e: int| #[trigger]
                    self.cached(e) == self.tree.cached(e) && was.cached(e) == was.tree.cached(
                        e,
                    ) by {}
                if r is Err {
                    self.tree.lemma_same(&was.tree);
                }
            }
            return r;
        }
        let device_page = page.pages[0];
        proof {
            self.lemma_same_self();
            self.tree.lemma_same_self();
            self.tree.lemma_page();
            assert(!self.cached(0).contains_key(page.pages@[0] as int));
            if ahead@ is Some {
                self.lemma_device_page_has_mark(ahead@->0);
            }
        }
        // There is no GPU page with this number, so it has no mark.
        if device_page as usize >= self.mark_of_device_page.len() || device_page == NONE {
            return Err(step);
        }
        let before = match self.tree.mark_at_place(f, Ghost(inner)) {
            Some(b) => b,
            None => NONE,
        };
        // There are as many marks as numbers, on the GPU and in the host cache together.
        let Some(n) = self.free.pop() else {
            proof {
                self.lemma_times(&was);
            }
            return Err(step);
        };
        proof {
            assert(was.free@[was.free@.len() - 1] == n);
            was.lemma_used(n as int);
            vstd::set_lib::lemma_int_range(0, self.mark_of_device_page@.len() as int);
            assert(was.mark_of_device_page@[device_page as int] == NONE);
            assert(before != NONE ==> inner == Some(before as int) && was.device_page(before as int)
                == ahead@);
            was.lemma_token_ids(ahead@, before, w);
            lemma_mul_basics(self.tree.page_token_bytes() as int);
            if before != NONE {
                was.lemma_device_mark_cached(before as int);
                assert(was.tree.marks_by_page()[before as int].fact.chain.is_prefix_of(fact.chain));
            }
        }
        let place = if before == NONE {
            0
        } else {
            self.entries[before as usize].place + 1
        };
        let numbers = [n];
        let own = PagePut {
            tail: page.tail,
            number: page.number,
            pages: &numbers,
            recurrent_state: false,
            diverges: page.diverges,
            now: page.now,
        };
        proof {
            assert(own.pages@ =~= seq![n]);
            Self::lemma_tree(was.tree, n as int);
        }
        if let Err(step) = self.tree.put(text, f, Ghost(inner), step, &own) {
            self.free.push(n);
            proof {
                assert(self.free@ =~= was.free@);
                self.lemma_times(&was);
            }
            return Err(step);
        }
        let x = MarkTableEntry {
            step: page.number,
            recurrent_state: page.recurrent_state,
            used: true,
            device_page,
            before,
            place,
            host_page: NONE,
            host_state: NONE,
            device_child_count: 0,
            sent: false,
        };
        proof {
            Self::lemma_tree(self.tree, n as int);
            assert forall|c: int| #[trigger] was.used(c) implies was.entries@[c].step != x.step by {
                was.lemma_used(c);
                was.lemma_mark(c);
                was.tree.lemma_end(c);
                assert(was.kept(was.tree.marks_by_page()[c].fact));
            }
            let k = self.tree.marks_by_page()[n as int];
            assert(k.fact == fact && k.pages == seq![n as int] && !k.recurrent_state && k.before
                == inner);
            assert((x.place + 1) * was.tree.page_token_bytes() == w.len());
            assert(self.tree.marks_by_page() == was.tree.marks_by_page().insert(n as int, k));
        }
        self.set_in(n, x, page.diverges, Ghost(was));
        proof {
            let m = PrefixMarkFacts {
                fact,
                pages: Seq::new(page.pages@.len(), |e: int| page.pages@[e] as int),
                recurrent_state: page.recurrent_state,
                before: ahead@,
            };
            assert(m.pages =~= seq![device_page as int]);
            assert(self.marks_by_page()[device_page as int] == m);
            assert forall|e: int| 0 <= e < page.pages@.len() implies #[trigger] self.cached(e)
                == was.cached(e).insert(
                page.pages@[e] as int,
                entry_of(parent_mark(self.marks_by_page(), device_page as int), m, e),
            ) by {
                assert(e == 0);
                assert(self.cached(e) == self.cached(0) && was.cached(e) == was.cached(0));
            }
        }
        Ok(())
    }

    /// The marks after those of these pages are removed too, on the GPU and in the host cache.
    fn invalidate(&mut self, list: &[u32]) {
        proof {
            reveal(marks_subset);
        }
        if !self.has_host_cache {
            self.tree.invalidate(list);
            return;
        }
        let ghost was = *self;
        self.left.clear();
        let mut marks: Vec<u32> = Vec::new();
        let mut i: usize = 0;
        proof {
            self.lemma_alike(&was);
        }
        while i < list.len()
            invariant
                i <= list@.len() && self.has_host_cache && was.has_host_cache && self.tables()
                    && was.tables() && self.entries == was.entries && self.mark_of_device_page
                    == was.mark_of_device_page && self.mark_of_host_page == was.mark_of_host_page
                    && self.free == was.free,
                self.tree == was.tree && self.left@.len() == 0 && self.tree.evicted_count() == 0,
                forall|j: int| 0 <= j < i ==> was.whoever_has(#[trigger] list@[j], marks@),
            decreases list@.len() - i,
        {
            proof {
                reveal(marks_subset);
            }
            let ghost had = marks@;
            let at = self.mark_at(list[i]);
            if let Some(n) = at {
                marks.push(n);
            }
            proof {
                assert(was.whoever_has(list@[i as int], marks@)) by {
                    assert forall|c: int| #[trigger]
                        was.device_page(c) == Some(list@[i as int] as int) implies marks@.contains(
                        c as u32,
                    ) by {
                        self.lemma_device_mark_cached(c);
                        assert(self.device_page(c) == was.device_page(c));
                        assert(marks@[had.len() as int] == c);
                    }
                }
                assert forall|j: int| 0 <= j < i implies was.whoever_has(
                    #[trigger] list@[j],
                    marks@,
                ) by {
                    assert(was.whoever_has(list@[j], had));
                    assert forall|c: int| #[trigger]
                        was.device_page(c) == Some(list@[j] as int) implies marks@.contains(
                        c as u32,
                    ) by {
                        let k = had.index_of(c as u32);
                        assert(marks@[k] == had[k]);
                    }
                }
            }
            i += 1;
        }
        self.tree.invalidate(marks.as_slice());
        proof {
            self.tree.lemma_left(&was.tree);
        }
        self.drain(Ghost(was));
        proof {
            assert forall|j: int| 0 <= j < list@.len() implies !self.cached(0).contains_key(
                #[trigger] list@[j] as int,
            ) by {
                if self.cached(0).contains_key(list@[j] as int) {
                    self.lemma_device_page_has_mark(list@[j] as int);
                    let c = self.mark_of_device_page@[list@[j] as int] as int;
                    assert(self.stayed(&was, c));
                    assert(self.matches_tree(c));
                    assert(was.whoever_has(list@[j], marks@));
                    let k = marks@.index_of(c as u32);
                    assert(!self.tree.cached(0).contains_key(marks@[k] as int));
                }
            }
        }
    }

    /// A mark that is in the host cache too is removed from there as well: the caller says that it
    /// serves nobody. A mark that another one follows stays, even if that one is only in the host
    /// cache.
    fn remove_leaf_mark(&mut self, n: u32) -> (ok: bool) {
        proof {
            reveal(marks_subset);
        }
        let ghost was = *self;
        if !self.has_host_cache {
            return self.tree.remove_leaf_mark(n);
        }
        let Some(mark) = self.mark_at(n) else {
            return false;
        };
        if !self.tree.remove_leaf_mark(mark) {
            return false;
        }
        proof {
            self.tree.lemma_left(&was.tree);
        }
        self.left.clear();
        self.drain(Ghost(was));
        true
    }

    /// First a page whose token sequence is in the host cache too, from its end, since nothing is
    /// lost with it. Then the end of the token sequence without a copy that grew longest ago. Last
    /// a page with none after it on the GPU but some that are only in the host cache: those are
    /// removed with it, since no request could reach them.
    fn evict<F: Fn(u32) -> bool>(&mut self, free: F) -> (ok: bool) {
        proof {
            reveal(marks_subset);
        }
        if !self.has_host_cache {
            return self.tree.evict(free);
        }
        let ghost was = *self;
        self.left.clear();
        proof {
            self.lemma_alike(&was);
        }
        if self.evict_offloaded_end(&free) {
            proof {
                assert(self.marks_removed_from(&was));
            }
            return true;
        }
        let Some((n, _)) = self.next_of(WhichPage::Off { copied: false }, &free) else {
            proof {
                self.lemma_none_left(&was);
            }
            return false;
        };
        self.evict_with_descendants(n, Ghost(was));
        true
    }

    fn gone(&self, e: usize, gone: &mut Vec<EvictedPage>, was: Ghost<Self>) {
        if !self.has_host_cache {
            self.tree.gone(e, gone, Ghost(was@.tree));
            return;
        }
        gone.clear();
        let mut i: usize = 0;
        while i < self.left.len()
            invariant
                i <= self.left@.len() && gone@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] gone@[j] == self.left@[j],
            decreases self.left@.len() - i,
        {
            let g = &self.left[i];
            gone.push(EvictedPage { page: g.page, state_step: g.state_step });
            i += 1;
        }
        proof {
            assert(gone@ =~= self.left@);
        }
    }

    fn next_evicted_step(&mut self) -> (s: Option<ClaimedStep>) {
        let ghost was = *self;
        let s = self.tree.next_evicted_step();
        proof {
            if self.has_host_cache {
                self.lemma_alike(&was);
            }
        }
        s
    }
}

} // verus!
