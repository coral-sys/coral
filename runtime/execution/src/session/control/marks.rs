//! **The prefix cache as the engine queries it** ([`PrefixMarks`]). For token sequences that ran
//! before, it keeps a mark at the end of each page: the step that took in the page's last token,
//! which the run holds, and the page's number in each store. A policy provides the tree. The
//! engine's own calls query it with the tokens of a request slot's list, and tell the pools and the
//! state units what was added and removed. A policy that keeps the promises here can cost time, and
//! never a wrong token.
pub use coral_memory_pools::cached::EvictedPage;
// The terms in which the promises here are stated. A policy imports them from here.
#[cfg(verus_keep_ghost)]
pub use coral_memory_pools::cached::{
    is_evicted, states_distinct, is_subset_unchanged, rooted, eviction_entry_ok,
    cache_after_eviction, CachedPages, CachedPage,
};
pub use coral_runtime_session_tables::ids::CachedPageId;
use coral_runtime_session_tables::lineage::ClaimedStep;
use coral_runtime_session_tables::lineage::StepFact;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_distributive_add_other_way,
    lemma_mul_nonnegative,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

use states::{LookBack, StateOrder};

pub mod none;
pub mod order;
pub mod states;

verus! {

/// What a mark says, for the proof.
pub ghost struct PrefixMarkFacts {
    /// The step that took in the last token.
    pub fact: StepFact,
    /// The page in each store. The one in the first store names the mark.
    pub pages: Seq<int>,
    /// The state after the step is kept with it.
    pub recurrent_state: bool,
    /// The mark one page earlier, on the way of the same steps. `None`: this is the first page.
    pub before: Option<int>,
}

/// What the map of store `e` has for the mark `m`. `ahead`: the mark one page earlier.
// verus-lint: allow(no-new-open-spec): one entry of a map, which every law of the tree reads
pub open spec fn entry_of(
    ahead: Option<PrefixMarkFacts>,
    m: PrefixMarkFacts,
    e: int,
) -> CachedPage {
    CachedPage {
        parent_page: if ahead is Some {
            Some(ahead->0.pages[e])
        } else {
            None
        },
        state_step: if e == 0 && m.recurrent_state {
            Some((m.fact.step->0).0)
        } else {
            None
        },
    }
}

/// The mark one page before mark `n`.
// verus-lint: allow(no-new-open-spec): the name of one mark
pub open spec fn parent_mark(c: Map<int, PrefixMarkFacts>, n: int) -> Option<PrefixMarkFacts> {
    match c[n].before {
        Some(b) => Some(c[b]),
        None => None,
    }
}

/// **A way**: each mark is the one before the next, and the first has none before it. Several ways
/// may have equal tokens, but only one way ends at a given mark ([`lemma_one_way`]).
#[verifier::opaque]
pub open spec fn is_way(c: Map<int, PrefixMarkFacts>, ns: Seq<int>) -> bool {
    forall|i: int|
        0 <= i < ns.len() ==> c.contains_key(#[trigger] ns[i]) && c[ns[i]].before == (if i == 0 {
            None
        } else {
            Some(ns[i - 1])
        })
}

/// **The way that ends with mark `n`**: the way of the mark before it, and then `n`. Each earlier
/// mark has one page of tokens less, so the recursion ends. [`lemma_way_to`] states what a caller
/// needs of it.
#[verifier::opaque]
pub open spec fn way_to(c: Map<int, PrefixMarkFacts>, n: int) -> Seq<int>
    decreases c[n].fact.token_ids->0.len(),
{
    match c[n].before {
        Some(b) => if c[b].fact.token_ids->0.len() < c[n].fact.token_ids->0.len() {
            way_to(c, b).push(n)
        } else {
            seq![n]
        },
        None => seq![n],
    }
}

/// The way to a place: empty for the place before the first page.
// verus-lint: allow(no-new-open-spec): the way to a place, or none
pub open spec fn way_of(c: Map<int, PrefixMarkFacts>, n: Option<int>) -> Seq<int> {
    match n {
        Some(n) => way_to(c, n),
        None => Seq::empty(),
    }
}

/// Mark `n` took in exactly the tokens `w`. Without a mark, `w` is empty.
// verus-lint: allow(no-new-open-spec): the tokens of one place
pub open spec fn has_token_ids(c: Map<int, PrefixMarkFacts>, n: Option<int>, w: Seq<u8>) -> bool {
    match n {
        Some(n) => c.contains_key(n) && c[n].fact.token_ids == Some(w),
        None => w.len() == 0,
    }
}

/// The marks of `now` are marks of `was`, unchanged.
// verus-lint: allow(no-new-open-spec): what every move that takes marks away says
#[verifier::opaque]
pub open spec fn marks_subset(
    now: Map<int, PrefixMarkFacts>,
    was: Map<int, PrefixMarkFacts>,
) -> bool {
    forall|n: int| #[trigger] now.contains_key(n) ==> was.contains_key(n) && now[n] == was[n]
}

/// A mark's number as an integer, for the proof.
// verus-lint: allow(no-new-open-spec): a number seen as one of all numbers
pub open spec fn as_mark(n: Option<u32>) -> Option<int> {
    match n {
        Some(n) => Some(n as int),
        None => None,
    }
}

/// **What the cache has of a token sequence**: one way with its tokens. Of all such ways it is the
/// one that a request can continue the farthest, and of two such the younger. Which way it is is
/// advice. That its tokens are those of the token sequence is promised.
pub struct MarkLookup<P> {
    /// The place at the end of that way.
    pub place: P,
    /// The mark there. `None`: nothing was found.
    pub last: Option<u32>,
    /// The length of that way in bytes.
    pub matched_bytes: usize,
    /// The most bytes of the token sequence that any way has. Advice: token sequences diverge
    /// there.
    pub longest_match_bytes: usize,
    /// Other tokens continue from there. Advice.
    pub diverges: bool,
}

/// A page to insert into the cache.
pub struct PagePut<'a> {
    /// Its tokens, as bytes.
    pub tail: &'a [u8],
    /// The number of the step that took in its last token.
    pub number: u64,
    /// The page in each store, which the caller's request slot alone holds.
    pub pages: &'a [u32],
    /// That step's state is kept with it.
    pub recurrent_state: bool,
    /// Advice: token sequences diverge at its end. Its request found this many tokens but no state
    /// to continue from, and left a state there for all requests that begin with the same tokens.
    pub diverges: bool,
    /// The time of the insertion.
    pub now: u64,
}

/// **The prefix cache's marks.** A mark is named by its page in the first store, the number with
/// which it was inserted ([`PrefixMarks::put`]). Tokens find a mark ([`PrefixMarks::look`]) but
/// never name one: equal pages of different steps stand side by side, and none replaces another.
pub trait PrefixMarks: Sized {
    /// The end of a mark, or the beginning. It is valid until a page is inserted or removed.
    type Place;

    /// The order in which pages are offloaded, evicted and freed, if the host's memory has copies
    /// too.
    type Order: order::HostWindowOrder;

    /// The order in which windowed pages are evicted from the GPU.
    type WindowedOrder: order::WindowedPageOrder;

    /// The order in which kept states are freed.
    type States: StateOrder;

    /// An order that knows no state yet, for `units` states and `request_slots` request slots. A
    /// token sequence keeps an intermediate checkpoint in each interval of `each` pages; 0: only
    /// its last one. `bounds`: how far a later state is searched for.
    fn states_order(&self, units: usize, request_slots: usize, each: usize, bounds: LookBack) -> (o:
        Self::States);

    /// The invariant of the tree.
    spec fn inv(&self) -> bool;

    /// The run whose steps it holds.
    spec fn run(&self) -> Loc;

    /// In how many stores each mark has a page.
    spec fn stores_per_mark(&self) -> int;

    /// The number of bytes of a page's tokens.
    spec fn page_token_bytes(&self) -> nat;

    /// **The marks**, by their pages in the first store.
    spec fn marks_by_page(&self) -> Map<int, PrefixMarkFacts>;

    /// **A mark with the step `f` is kept, wherever its page is.** The marks that `ends` shows are
    /// among them.
    spec fn kept(&self, f: StepFact) -> bool;

    /// The pages of store `e` that its marks have.
    spec fn cached(&self, e: int) -> CachedPages;

    /// How many marks were removed from the tree and whose steps were not taken yet.
    spec fn evicted_count(&self) -> nat;

    /// `f` is the place where mark `n` ends; `None`: the beginning.
    spec fn at(&self, f: Self::Place, n: Option<int>) -> bool;

    /// **What a mark is**: its step took in its tokens, which are whole pages, and the mark before
    /// it took in all of them but the last page. In each store's map its page comes after the page
    /// of that mark.
    proof fn lemma_end(&self, n: int)
        requires
            self.inv(),
            self.marks_by_page().contains_key(n),
        ensures
            ({
                let m = self.marks_by_page()[n];
                &&& m.pages.len() == self.stores_per_mark() && self.stores_per_mark() > 0
                    && m.pages[0] == n && m.fact.step is Some && m.fact.token_ids is Some
                    && self.kept(m.fact)
                &&& self.page_token_bytes() > 0 && m.fact.token_ids->0.len()
                    >= self.page_token_bytes() && m.fact.token_ids->0.len()
                    % self.page_token_bytes() == 0
                &&& m.before is None <==> m.fact.token_ids->0.len() == self.page_token_bytes()
                &&& m.before matches Some(b) ==> has_token_ids(
                    self.marks_by_page(),
                    Some(b),
                    m.fact.token_ids->0.subrange(
                        0,
                        m.fact.token_ids->0.len() - self.page_token_bytes(),
                    ),
                )
                &&& forall|e: int|
                    0 <= e < self.stores_per_mark() ==> 0 <= #[trigger] m.pages[e] <= u32::MAX
                        && self.cached(e).contains_key(m.pages[e]) && self.cached(e)[m.pages[e]]
                        == entry_of(parent_mark(self.marks_by_page(), n), m, e)
            }),
    ;

    /// A page has tokens.
    proof fn lemma_page(&self)
        requires
            self.inv(),
        ensures
            self.page_token_bytes() > 0,
    ;

    /// A place that names a mark names one that exists.
    proof fn lemma_at(&self, f: Self::Place, n: int)
        requires
            self.inv() && self.at(f, Some(n)),
        ensures
            self.marks_by_page().contains_key(n),
    ;

    /// **What the cache has of `text`**, within its first `upto` bytes, on one way
    /// ([`MarkLookup`]). It counts as used at `now`. `can` is asked with a mark's page, the number
    /// of its step, and whether its state is kept. A request could begin after a mark if `can`
    /// holds for the last `back` marks up to it; for `back` 0, after every mark. This only chooses
    /// among the ways, and is advice.
    fn look<F: Fn(u32, u64, bool) -> bool>(
        &mut self,
        text: &[u8],
        upto: usize,
        now: u64,
        back: usize,
        can: F,
    ) -> (r: MarkLookup<Self::Place>)
        requires
            old(self).inv() && upto <= text@.len(),
            forall|p: u32, s: u64, b: bool| #[trigger] can.requires((p, s, b)),
        ensures
            final(self).same(old(self)),
            r.matched_bytes <= r.longest_match_bytes <= upto && final(self).at(
                r.place,
                as_mark(r.last),
            ),
            has_token_ids(
                final(self).marks_by_page(),
                as_mark(r.last),
                text@.subrange(0, r.matched_bytes as int),
            ),
    ;

    /// `same` is transitive.
    proof fn lemma_same_on(&self, mid: &Self, was: &Self)
        requires
            self.same(mid) && mid.same(was),
        ensures
            self.same(was),
    ;

    /// `same` is reflexive.
    proof fn lemma_same_self(&self)
        requires
            self.inv(),
        ensures
            self.same(self),
    ;

    /// The number of bytes of a page's tokens.
    fn page_bytes(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.page_token_bytes(),
    ;

    /// How many pages `found` bytes are. They are whole pages.
    fn pages_in(&self, found: usize) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == found as nat / self.page_token_bytes() && n * self.page_token_bytes() <= found,
    ;

    /// How many pages precede the place `f`.
    fn whole_pages(&self, f: &Self::Place, at: Ghost<Option<int>>) -> (n: usize)
        requires
            self.inv() && self.at(*f, at@),
        ensures
            n == way_of(self.marks_by_page(), at@).len(),
    ;

    /// The place at the beginning of every token sequence.
    fn root(&self) -> (f: Self::Place)
        requires
            self.inv(),
        ensures
            self.at(f, None),
    ;

    /// Only times differ from `was`.
    spec fn same(&self, was: &Self) -> bool;

    /// What `same` implies.
    proof fn lemma_same(&self, was: &Self)
        requires
            self.same(was),
        ensures
            self.inv() && self.run() == was.run() && self.stores_per_mark() == was.stores_per_mark()
                && self.page_token_bytes() == was.page_token_bytes() && self.evicted_count()
                == was.evicted_count(),
            self.marks_by_page() == was.marks_by_page(),
            // `kept_less`.
            forall|f: StepFact| #[trigger] self.kept(f) ==> was.kept(f),
            forall|e: int|
                0 <= e < self.stores_per_mark() ==> #[trigger] self.cached(e) == was.cached(e),
            forall|f: Self::Place, n: Option<int>| #[trigger] self.at(f, n) == was.at(f, n),
    ;

    /// The step that ends the first `n` pages of the way to `f`, its number, whether its state is
    /// kept, and the mark's page in the first store. `None`: `n` is 0, or the way has fewer pages.
    fn step(&self, f: &Self::Place, at: Ghost<Option<int>>, n: usize) -> (r: Option<
        (&ClaimedStep, u64, bool, u32),
    >)
        requires
            self.inv() && self.at(*f, at@),
        ensures
            r is Some <==> 0 < n <= way_of(self.marks_by_page(), at@).len(),
            r matches Some((s, number, recurrent_state, page)) ==> {
                let m = self.marks_by_page()[page as int];
                &&& way_of(self.marks_by_page(), at@)[n - 1] == page
                    && self.marks_by_page().contains_key(page as int)
                &&& s.name() == self.run() && s.fact() == m.fact && m.recurrent_state
                    == recurrent_state && m.fact.step == Some(StepId(number as nat))
            },
    ;

    /// The farthest end on the way to `f` after which a request can continue: one whose state is
    /// kept, and for whose step `stays` holds. 0: there is none.
    fn farthest<F: Fn(u64) -> bool>(&self, f: &Self::Place, at: Ghost<Option<int>>, stays: F) -> (n:
        usize)
        requires
            self.inv() && self.at(*f, at@),
            forall|s: u64| #[trigger] stays.requires((s,)),
        ensures
            n <= way_of(self.marks_by_page(), at@).len(),
            n > 0 ==> {
                let m = self.marks_by_page()[way_of(self.marks_by_page(), at@)[n - 1]];
                m.recurrent_state && exists|s: u64|
                    m.fact.step == Some(StepId(s as nat)) && #[trigger] stays.ensures((s,), true)
            },
    ;

    /// Appends to `out` the first `n` pages of store `e` on the way to `f`.
    fn way(&self, f: &Self::Place, at: Ghost<Option<int>>, n: usize, e: usize, out: &mut Vec<u32>)
        requires
            self.inv() && self.at(*f, at@) && n <= way_of(self.marks_by_page(), at@).len(),
            e < self.stores_per_mark(),
        ensures
            final(out)@.len() == old(out)@.len() + n && final(out)@.subrange(
                0,
                old(out)@.len() as int,
            ) == old(out)@,
            forall|i: int|
                0 <= i < n ==> #[trigger] final(out)@[old(out)@.len() + i]
                    == self.marks_by_page()[way_of(self.marks_by_page(), at@)[i]].pages[e as int],
    ;

    /// **The place where the mark with page `n` of the first store ends.** Every page that a
    /// request slot has, or that a table names, is found this way and never by its tokens. `None`:
    /// there is no such mark.
    fn place(&self, n: u32) -> (f: Option<Self::Place>)
        requires
            self.inv(),
        ensures
            f matches Some(f) ==> self.at(f, Some(n as int)) && self.marks_by_page().contains_key(
                n as int,
            ),
    ;

    /// The number of the mark that ends at `f`. `None`: it is the beginning.
    fn mark_at_place(&self, f: &Self::Place, at: Ghost<Option<int>>) -> (n: Option<u32>)
        requires
            self.inv() && self.at(*f, at@),
        ensures
            as_mark(n) == at@,
    ;

    /// The step of mark `n`, its number, and whether its state is kept. `None`: there is no such
    /// mark.
    fn mark(&self, n: u32) -> (r: Option<(&ClaimedStep, u64, bool)>)
        requires
            self.inv(),
        ensures
            r matches Some((s, number, recurrent_state)) ==> self.marks_by_page().contains_key(
                n as int,
            ) && {
                let m = self.marks_by_page()[n as int];
                s.name() == self.run() && s.fact() == m.fact && m.recurrent_state == recurrent_state
                    && m.fact.step == Some(StepId(number as nat))
            },
    ;

    /// Whether the tokens after the mark with page `from` continue in only one way until the mark
    /// with page `to`, which comes after it. Equal pages beside that way have the same tokens and
    /// do not count. Advice: it shows which kept state is no longer needed.
    fn only_way_to(&self, from: CachedPageId, to: CachedPageId) -> (b: bool)
        requires
            self.inv(),
    ;

    /// Whether everything directly after mark `n` continues with the same tokens, or nothing
    /// follows it. Then no token sequences diverge there. Advice, computed at each call.
    fn no_divergence_after(&self, n: u32) -> (b: bool);

    /// The next mark with the tokens of mark `n`. Following these leads through all of them and
    /// back to `n`. That is advice, so a caller that follows them needs a bound of its own. `None`:
    /// no other mark has these tokens. It is used to evict a copy that serves nobody at once.
    fn next_equal(&self, n: u32) -> (e: Option<u32>)
        requires
            self.inv(),
    ;

    /// Whether the state after the mark with page `page` is in the host's memory too. Advice: such
    /// a state is freed on the GPU first.
    fn has_offloaded_state(&self, page: CachedPageId) -> (b: bool)
        requires
            self.inv(),
    ;

    /// Whether the windowed page of the mark with page `page` is in the host's memory too. Advice:
    /// such a page is evicted from the GPU first, since nothing is lost with it.
    fn window_page_in_host_cache(&self, _page: CachedPageId) -> (b: bool)
        requires
            self.inv(),
    {
        false
    }

    /// **Tells the tree that an offload may begin at the mark with page `page`, although its token
    /// sequence is still in use.** Advice. Without a host cache it has no effect.
    fn copy_may_begin(&mut self, _page: CachedPageId)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
    {
        proof {
            self.lemma_same_self();
        }
    }

    /// **Inserts one page after mark `ahead`**, which ends at `f`. `text`: the tokens up to the
    /// page's end, as bytes. No mark has one of its pages yet, nor its step. If the cache already
    /// has an equal page, that page stays, and it is no reason to refuse. The step is returned if a
    /// mark needs a number of its own and none is free, as with a host cache
    /// ([`super::prefix_cache::tiered_marks`]). Then nothing changed.
    fn put(
        &mut self,
        text: Ghost<Seq<u8>>,
        f: &Self::Place,
        ahead: Ghost<Option<int>>,
        step: ClaimedStep,
        page: &PagePut<'_>,
    ) -> (r: Result<(), ClaimedStep>)
        requires
            old(self).inv() && old(self).at(*f, ahead@) && text@.len() >= old(
                self,
            ).page_token_bytes(),
            has_token_ids(
                old(self).marks_by_page(),
                ahead@,
                text@.subrange(0, text@.len() - old(self).page_token_bytes()),
            ),
            page.tail@ == text@.subrange(
                text@.len() - old(self).page_token_bytes(),
                text@.len() as int,
            ),
            text@.len() <= usize::MAX,
            step.name() == old(self).run() && step.fact().token_ids == Some(text@)
                && step.fact().step == Some(StepId(page.number as nat)),
            page.pages@.len() == old(self).stores_per_mark(),
            // The steps of the token sequence up to the page before are those of the mark there: a
            // page is inserted for the request that read that page.
            ahead@ matches Some(b) ==> old(self).marks_by_page()[b].fact.chain.is_prefix_of(
                step.fact().chain,
            ),
            forall|e: int|
                0 <= e < page.pages@.len() ==> !old(self).cached(e).contains_key(
                    #[trigger] page.pages@[e] as int,
                ),
            // The step is new: no mark has it, on the GPU or in the host cache. So a state is kept
            // with one mark only.
            forall|f: StepFact| #[trigger] old(self).kept(f) ==> f.step != step.fact().step,
        ensures
            final(self).inv() && final(self).run() == old(self).run()
                && final(self).stores_per_mark() == old(self).stores_per_mark()
                && final(self).page_token_bytes() == old(self).page_token_bytes()
                && final(self).evicted_count() == old(self).evicted_count(),
            match r {
                Ok(_) => {
                    let n = page.pages@[0] as int;
                    let m = PrefixMarkFacts {
                        fact: step.fact(),
                        pages: Seq::new(page.pages@.len(), |e: int| page.pages@[e] as int),
                        recurrent_state: page.recurrent_state,
                        before: ahead@,
                    };
                    &&& !old(self).marks_by_page().contains_key(n) && final(self).marks_by_page()
                        == old(self).marks_by_page().insert(
                        n,
                        m,
                    )
                    // `kept_more`.
                    &&& forall|f: StepFact| #[trigger]
                        final(self).kept(f) ==> f == step.fact() || old(self).kept(f)
                    &&& forall|e: int|
                        0 <= e < page.pages@.len() ==> #[trigger] final(self).cached(e) == old(
                            self,
                        ).cached(e).insert(
                            page.pages@[e] as int,
                            entry_of(parent_mark(final(self).marks_by_page(), n), m, e),
                        )
                },
                Err(s) => s == step && final(self).same(old(self)),
            },
    ;

    /// Removes the marks with a page of `list` in the first store, and every mark after one of
    /// them.
    fn invalidate(&mut self, list: &[u32])
        requires
            old(self).inv() && old(self).evicted_count() == 0,
        ensures
            final(self).marks_removed_from(old(self)),
            forall|i: int|
                0 <= i < list@.len() ==> !final(self).cached(0).contains_key(
                    #[trigger] list@[i] as int,
                ),
    ;

    /// **Removes the mark with page `n` of the first store**, if it exists and no mark follows it.
    /// `false`: otherwise, and nothing changed.
    fn remove_leaf_mark(&mut self, n: u32) -> (ok: bool)
        requires
            old(self).inv() && old(self).evicted_count() == 0,
        ensures
            ok ==> final(self).marks_removed_from(old(self)),
            !ok ==> *final(self) == *old(self),
    ;

    /// Evicts from the end of a token sequence: the mark used longest ago whose page `free` allows,
    /// or the next mark of the token sequence that is already being evicted. `false`: there is
    /// none.
    fn evict<F: Fn(u32) -> bool>(&mut self, free: F) -> (ok: bool)
        requires
            old(self).inv() && old(self).evicted_count() == 0,
            forall|p: u32|
                old(self).cached(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
        ensures
            final(self).marks_removed_from(old(self)),
            !ok ==> final(self).evicted_count() == 0,
    ;

    /// Marks were removed from `was`, and the others are unchanged.
    spec fn marks_removed_from(&self, was: &Self) -> bool;

    /// What `marks_removed_from` says about the marks that stayed.
    proof fn lemma_left(&self, was: &Self)
        requires
            self.marks_removed_from(was),
        ensures
            self.inv() && self.run() == was.run() && self.stores_per_mark() == was.stores_per_mark()
                && self.page_token_bytes() == was.page_token_bytes() && marks_subset(
                self.marks_by_page(),
                was.marks_by_page(),
            ),
            // `kept_less`.
            forall|f: StepFact| #[trigger] self.kept(f) ==> was.kept(f),
    ;

    /// The pages of store `e` that stayed are unchanged.
    proof fn lemma_part(&self, was: &Self, e: int)
        requires
            self.marks_removed_from(was) && 0 <= e < self.stores_per_mark(),
        ensures
            is_subset_unchanged(self.cached(e), was.cached(e)),
    ;

    /// Each page of a map belongs to a mark.
    proof fn lemma_page_end(&self, e: int, p: int) -> (n: int)
        requires
            self.inv() && 0 <= e < self.stores_per_mark() && self.cached(e).contains_key(p),
        ensures
            self.marks_by_page().contains_key(n) && self.marks_by_page()[n].pages[e] == p,
    ;

    /// **A page belongs to one mark.** Two marks may have equal tokens, so this is stated of the
    /// marks and not of their token sequences.
    proof fn lemma_one_end(&self, n: int, k: int, e: int)
        requires
            self.inv() && 0 <= e < self.stores_per_mark(),
            self.marks_by_page().contains_key(n) && self.marks_by_page().contains_key(k)
                && self.marks_by_page()[n].pages[e] == self.marks_by_page()[k].pages[e],
        ensures
            n == k,
    ;

    /// What the pool of store `e` has to be told of the marks that were removed, and for the first
    /// store also the state units.
    fn gone(&self, e: usize, gone: &mut Vec<EvictedPage>, was: Ghost<Self>)
        requires
            self.marks_removed_from(&was@) && e < self.stores_per_mark(),
        ensures
            cache_after_eviction(was@.cached(e as int), self.cached(e as int), final(gone)@),
    ;

    /// The step of a mark that was removed, for the caller to release in the run. `None`: all were
    /// taken.
    fn next_evicted_step(&mut self) -> (s: Option<ClaimedStep>)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).run() == old(self).run()
                && final(self).stores_per_mark() == old(self).stores_per_mark()
                && final(self).page_token_bytes() == old(self).page_token_bytes(),
            final(self).marks_by_page() == old(self).marks_by_page(),
            forall|f: StepFact| #[trigger] final(self).kept(f) ==> old(self).kept(f),
            forall|e: int| #[trigger] final(self).cached(e) == old(self).cached(e),
            s is None ==> old(self).evicted_count() == 0 && final(self).evicted_count() == 0,
            s matches Some(s) ==> old(self).evicted_count() == final(self).evicted_count() + 1
                && s.name() == old(self).run(),
    ;
}

/// The first marks of a way are a way.
pub proof fn lemma_way_front(c: Map<int, PrefixMarkFacts>, ns: Seq<int>, k: int)
    requires
        is_way(c, ns) && 0 <= k <= ns.len(),
    ensures
        is_way(c, ns.take(k)),
{
    reveal(is_way);
    let z = ns.take(k);
    assert forall|i: int| 0 <= i < z.len() implies c.contains_key(#[trigger] z[i]) && c[z[i]].before
        == (if i == 0 {
        None
    } else {
        Some(z[i - 1])
    }) by {
        assert(z[i] == ns[i]);
        if i > 0 {
            assert(z[i - 1] == ns[i - 1]);
        }
    }
}

/// **Two ways with the same end are the same way.**
pub proof fn lemma_one_way(c: Map<int, PrefixMarkFacts>, a: Seq<int>, b: Seq<int>)
    requires
        is_way(c, a) && is_way(c, b) && a.len() > 0 && b.len() > 0 && a.last() == b.last(),
    ensures
        a == b,
    decreases a.len(),
{
    reveal(is_way);
    let (x, y) = (a.len() - 1, b.len() - 1);
    assert(c[a[x]].before == if x == 0 {
        None
    } else {
        Some(a[x - 1])
    });
    assert(c[b[y]].before == if y == 0 {
        None
    } else {
        Some(b[y - 1])
    });
    if x == 0 || y == 0 {
        assert(a =~= b);
    } else {
        let (u, v) = (a.drop_last(), b.drop_last());
        lemma_way_front(c, a, x);
        lemma_way_front(c, b, y);
        assert(u =~= a.take(x) && v =~= b.take(y));
        lemma_one_way(c, u, v);
        assert(a =~= u.push(a.last()) && b =~= v.push(b.last()));
    }
}

/// The first `i + 1` marks of a way `few` and their pages of `v` are those of the way with one more
/// mark and its token sequence `w`.
proof fn lemma_front_of_longer(few: Seq<int>, n: int, v: Seq<u8>, w: Seq<u8>, p: int, i: int)
    requires
        0 <= i < few.len() && 0 < p && v.len() == few.len() * p <= w.len() && v == w.subrange(
            0,
            v.len() as int,
        ),
    ensures
        few.push(n)[i] == few[i] && few.push(n).take(i + 1) == few.take(i + 1) && v.subrange(
            0,
            (i + 1) * p,
        ) == w.subrange(0, (i + 1) * p),
{
    lemma_mul_inequality(i + 1, few.len() as int, p);
    lemma_mul_nonnegative(i + 1, p);
    assert(v.subrange(0, (i + 1) * p) =~= w.subrange(0, (i + 1) * p));
    assert(few.take(i + 1) =~= few.push(n).take(i + 1));
}

/// **Each mark ends a way**, which has as many marks as its tokens have pages. The first `k` marks
/// end the first `k` pages of its tokens.
pub proof fn lemma_way_to<C: PrefixMarks>(c: C, n: int)
    requires
        c.inv() && c.marks_by_page().contains_key(n),
    ensures
        ({
            let (ns, w) = (way_to(c.marks_by_page(), n), c.marks_by_page()[n].fact.token_ids->0);
            &&& is_way(c.marks_by_page(), ns) && ns.len() > 0 && ns.last() == n && ns.len()
                * c.page_token_bytes() == w.len()
            &&& forall|i: int|
                0 <= i < ns.len() ==> has_token_ids(
                    c.marks_by_page(),
                    Some(#[trigger] ns[i]),
                    w.subrange(0, (i + 1) * c.page_token_bytes()),
                ) && way_to(c.marks_by_page(), ns[i]) == ns.take(i + 1)
        }),
    decreases c.marks_by_page()[n].fact.token_ids->0.len(),
{
    reveal(way_to);
    c.lemma_page();
    c.lemma_end(n);
    let (e, m, p) = (c.marks_by_page(), c.marks_by_page()[n], c.page_token_bytes() as int);
    let (ns, w) = (way_to(e, n), m.fact.token_ids->0);
    match m.before {
        None => {
            assert(ns =~= seq![n]);
            assert(is_way(e, ns)) by {
                reveal(is_way);
            }
            lemma_mul_basics(p);
            assert(w.subrange(0, p) =~= w);
            assert(ns.take(1) =~= ns);
        },
        Some(b) => {
            let v = w.subrange(0, w.len() - p);
            c.lemma_end(b);
            lemma_way_to(c, b);
            let few = way_to(e, b);
            let k = few.len() as int;
            assert(ns == few.push(n));
            assert(is_way(e, ns)) by {
                reveal(is_way);
                assert forall|i: int| 0 <= i < ns.len() implies e.contains_key(#[trigger] ns[i])
                    && e[ns[i]].before == (if i == 0 {
                    None
                } else {
                    Some(ns[i - 1])
                }) by {
                    if i < k {
                        assert(ns[i] == few[i]);
                    }
                }
            }
            lemma_mul_is_distributive_add_other_way(p, k, 1);
            assert(ns.len() * p == w.len());
            assert forall|i: int| 0 <= i < ns.len() implies has_token_ids(
                e,
                Some(#[trigger] ns[i]),
                w.subrange(0, (i + 1) * p),
            ) && way_to(e, ns[i]) == ns.take(i + 1) by {
                if i < k {
                    lemma_front_of_longer(few, n, v, w, p, i);
                } else {
                    assert(w.subrange(0, (i + 1) * p) =~= w);
                    assert(ns.take(i + 1) =~= ns);
                }
            }
        },
    }
}

/// The page in store `e` of mark `i` on the way to `n`.
// verus-lint: allow(no-new-open-spec): the name of one page
pub open spec fn path_page<C: PrefixMarks>(c: C, n: Option<int>, i: int, e: int) -> int {
    c.marks_by_page()[way_of(c.marks_by_page(), n)[i]].pages[e]
}

/// Every step that a mark of `now` has, a mark of `was` has too.
// verus-lint: allow(no-new-open-spec): one sentence of two caches, which each move of the marks says
#[verifier::opaque]
pub open spec fn kept_less<C: PrefixMarks>(now: C, was: C) -> bool {
    forall|f: StepFact| #[trigger] now.kept(f) ==> was.kept(f)
}

/// `kept_less`, except for one mark, whose step has the facts `fact`.
// verus-lint: allow(no-new-open-spec): the same with one mark more
#[verifier::opaque]
pub open spec fn kept_more<C: PrefixMarks>(now: C, was: C, fact: StepFact) -> bool {
    forall|f: StepFact| #[trigger] now.kept(f) ==> f == fact || was.kept(f)
}

} // verus!
