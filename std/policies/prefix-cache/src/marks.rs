//! **The marks as the engine's interface to the prefix cache** ([`PrefixMarks`]), and the mark at
//! the end of a page ([`MarkEnd`]). A mark holds the step that a request continues from, which the
//! run keeps as long as the mark exists. It also holds the step's number, the page in each store's
//! pool, and whether the state after the step is kept.
use crate::config::RadixConfig;
#[cfg(verus_keep_ghost)]
use crate::nodes::Entry;
use crate::page_use::{AgedByPrompt, PageUseOrder, PromptEndAge};
use crate::pages::{PageTree, Paged};
#[cfg(verus_keep_ghost)]
use crate::pages::{entry, is_new, new_state, numbers};
use crate::states::StatesByUse;
use crate::numbered::{Mark, Numbered};
use coral_runtime_execution::session::control::marks::states::LookBack;
use coral_runtime_execution::session::control::marks::{
    EvictedPage, MarkLookup, CachedPageId, PagePut, PrefixMarks,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::marks::{
    parent_mark, as_mark, entry_of, has_token_ids, way_to, PrefixMarkFacts, CachedPages,
};
use coral_runtime_execution::session::control::{ClaimedStep, PageReusePolicy};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::StepFact;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use core::marker::PhantomData;
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// How many stores a mark can have pages in. A model with more has no prefix cache, and its startup
/// says so.
pub const MOST_STORES: usize = 4;

/// The mark at the end of a page. `A`: how old the pages behind a window before a prompt's end
/// count ([`PageUseOrder`]).
pub struct MarkEnd<A> {
    /// The step that read the page's last token. The run holds it.
    pub(crate) step: ClaimedStep,
    /// The step's number.
    pub(crate) number: u64,
    /// The page in each store, and 0 for the stores that the model does not have.
    pub(crate) pages: [u32; MOST_STORES],
    /// Whether the state after the step is kept with the page.
    pub(crate) recurrent_state: bool,
    /// No value of `A` is ever made.
    pub(crate) age: PhantomData<A>,
}

impl<A> Mark for MarkEnd<A> {
    /// The run's name.
    type Session = Loc;

    closed spec fn stands_for(&self, run: Loc, tokens: Seq<u8>) -> bool {
        self.belongs(run) && self.step.fact().token_ids == Some(tokens)
    }

    closed spec fn belongs(&self, run: Loc) -> bool {
        self.step.name() == run && self.step.fact().step == Some(StepId(self.number as nat))
    }

    proof fn lemma_belongs(&self, run: Loc, tokens: Seq<u8>) {
    }
}

impl<A> Numbered for MarkEnd<A> {
    closed spec fn numbered(&self) -> usize {
        self.pages@[0] as usize
    }

    fn number(&self) -> usize {
        self.pages[0] as usize
    }
}

impl<A> Paged for MarkEnd<A> {
    closed spec fn page_in(&self, e: int) -> int {
        if 0 <= e < MOST_STORES {
            self.pages@[e] as int
        } else {
            0
        }
    }

    closed spec fn kept(&self) -> Option<nat> {
        if self.recurrent_state {
            Some(self.number as nat)
        } else {
            None
        }
    }

    fn page(&self, e: usize) -> u32 {
        if e < MOST_STORES {
            self.pages[e]
        } else {
            0
        }
    }

    fn recurrent_state(&self) -> Option<u64> {
        if self.recurrent_state {
            Some(self.number)
        } else {
            None
        }
    }

    proof fn lemma_number(&self) {
    }
}

/// What the engine's proof sees of a mark.
pub(crate) closed spec fn seen<A>(x: Entry<MarkEnd<A>>, stores: int) -> PrefixMarkFacts {
    PrefixMarkFacts {
        fact: x.mark.step.fact(),
        pages: Seq::new(stores as nat, |e: int| x.mark.page_in(e)),
        recurrent_state: x.mark.recurrent_state,
        before: x.before,
    }
}

/// The prefix cache's marks.
pub type MarkTree<A = AgedByPrompt> = PageTree<MarkEnd<A>>;

/// An empty set of marks for the run `run`, in which each mark will have a page in each of `stores`
/// stores. `bytes`: the size in bytes of a page's tokens. `None`: a mark cannot have that many
/// stores, there is no store, or a page has no token. The model then runs without a cache.
pub fn mark_tree<A: PromptEndAge>(bytes: usize, stores: usize, run: Ghost<Loc>) -> (t: Option<
    MarkTree<A>,
>)
    ensures
        t matches Some(t) ==> {
            &&& PrefixMarks::inv(&t) && t.run() == run@ && t.stores_per_mark() == stores
                && t.page_token_bytes() == bytes && t.evicted_count() == 0
            &&& t.marks_by_page() == Map::<int, PrefixMarkFacts>::empty()
            &&& forall|e: int| 0 <= e < stores ==> #[trigger] t.cached(e) == CachedPages::empty()
        },
        t is None <==> bytes == 0 || stores == 0 || stores > MOST_STORES,
{
    if bytes == 0 || stores == 0 || stores > MOST_STORES {
        return None;
    }
    let t = PageTree::<MarkEnd<A>>::empty(bytes, stores, run);
    proof {
        assert(t.marks_by_page() =~= Map::<int, PrefixMarkFacts>::empty());
    }
    Some(t)
}

/// Unfolds the definition of a path by one mark. The lemmas on paths hold for any cache, and
/// `PageTree::lemma_path` is one of the calls that they rest on.
proof fn lemma_way_by_one(c: Map<int, PrefixMarkFacts>, n: int)
    ensures
        way_to(c, n) == match c[n].before {
            Some(b) => if c[b].fact.token_ids->0.len() < c[n].fact.token_ids->0.len() {
                way_to(c, b).push(n)
            } else {
                seq![n]
            },
            None => seq![n],
        },
{
    reveal(way_to);
}

/// If `few` is all of `path` after its first element, reversed, then `few` with that first element
/// appended is all of `path`, reversed.
proof fn lemma_turned<A>(few: Seq<int>, path: Seq<&MarkEnd<A>>)
    requires
        0 < path.len() == few.len() + 1,
        forall|i: int|
            0 <= i < few.len() ==> #[trigger] few[i] == path.subrange(
                1,
                path.len() as int,
            )[few.len() - 1 - i].numbered(),
    ensures
        forall|i: int|
            0 <= i < path.len() ==> #[trigger] few.push(path[0].numbered() as int)[i]
                == path[path.len() - 1 - i].numbered(),
{
    let (rest, all) = (path.subrange(1, path.len() as int), few.push(path[0].numbered() as int));
    assert forall|i: int| 0 <= i < path.len() implies #[trigger] all[i] == path[path.len() - 1
        - i].numbered() by {
        if i < few.len() {
            assert(all[i] == few[i]);
            assert(rest[few.len() - 1 - i] == path[few.len() - i]);
        }
    }
}

impl<A: PromptEndAge> PageTree<MarkEnd<A>> {
    /// `path`, which starts at mark `n` and goes back to the beginning, is the reverse of the path
    /// to `n`.
    proof fn lemma_path(&self, n: int, path: Seq<&MarkEnd<A>>)
        requires
            PrefixMarks::inv(self) && self.marks().contains_key(n),
            path.len() > 0 && path[0].numbered() == n,
            forall|i: int|
                0 <= i < path.len() ==> self.marks().contains_key(
                    (#[trigger] path[i]).numbered() as int,
                ) && self.marks()[path[i].numbered() as int].mark == *path[i],
            forall|i: int|
                0 <= i < path.len() ==> self.marks()[(#[trigger] path[i]).numbered() as int].before
                    == if i + 1 < path.len() {
                    Some(path[i + 1].numbered() as int)
                } else {
                    None
                },
        ensures
            way_to(self.marks_by_page(), n).len() == path.len(),
            forall|i: int|
                0 <= i < path.len() ==> #[trigger] way_to(self.marks_by_page(), n)[i]
                    == path[path.len() - 1 - i].numbered(),
        decreases path.len(),
    {
        let k = path.len() - 1;
        self.lemma_mark(n);
        lemma_way_by_one(self.marks_by_page(), n);
        assert(self.marks()[path[0].numbered() as int].before == if 1 < path.len() {
            Some(path[1].numbered() as int)
        } else {
            None
        });
        if k > 0 {
            let (b, rest) = (path[1].numbered() as int, path.subrange(1, path.len() as int));
            self.lemma_mark(b);
            assert forall|i: int| 0 <= i < rest.len() implies self.marks().contains_key(
                (#[trigger] rest[i]).numbered() as int,
            ) && self.marks()[rest[i].numbered() as int].mark == *rest[i] by {
                assert(rest[i] == path[i + 1]);
            }
            assert forall|i: int| 0 <= i < rest.len() implies self.marks()[(
            #[trigger] rest[i]).numbered() as int].before == if i + 1 < rest.len() {
                Some(rest[i + 1].numbered() as int)
            } else {
                None
            } by {
                assert(rest[i] == path[i + 1]);
            }
            self.lemma_path(b, rest);
            let few = way_to(self.marks_by_page(), b);
            assert(way_to(self.marks_by_page(), n) == few.push(n));
            lemma_turned(few, path);
        }
    }

    /// **The tokens before those of a page** that is inserted after `f`: none for the first page of
    /// a token sequence, else the tokens of the mark at `f`.
    proof fn lemma_front(&self, f: Option<u32>, ahead: Option<int>, w: Seq<u8>)
        requires
            PrefixMarks::inv(self) && self.at(f, ahead) && w.len() >= self.page_token_bytes(),
            has_token_ids(
                self.marks_by_page(),
                ahead,
                w.subrange(0, w.len() - self.page_token_bytes()),
            ),
        ensures
            match f {
                None => w.len() == self.page_len(),
                Some(b) => self.marks().contains_key(b as int) && self.marks()[b as int].tokens
                    == w.subrange(0, w.len() - self.page_len()),
            },
    {
        let front = w.subrange(0, w.len() - self.page_token_bytes());
        assert(self.page_token_bytes() == self.page_len());
        assert(front.len() == w.len() - self.page_token_bytes());
        assert(as_mark(f) == ahead);
        match f {
            None => {
                assert(ahead is None);
                assert(front.len() == 0);
            },
            Some(b) => {
                assert(ahead == Some(b as int));
                self.lemma_mark(b as int);
                assert(self.marks_by_page()[b as int] == seen(
                    self.marks()[b as int],
                    self.count(),
                ));
                assert(self.marks()[b as int].mark.step.fact().token_ids == Some(front));
            },
        }
    }

    /// The entry of mark `n` in the map of store `e` is the one that the engine's definitions give.
    proof fn lemma_entry(&self, n: int, e: int)
        requires
            PrefixMarks::inv(self) && self.marks().contains_key(n) && 0 <= e
                < self.stores_per_mark(),
        ensures
            entry(self.marks(), n, e) == entry_of(
                parent_mark(self.marks_by_page(), n),
                self.marks_by_page()[n],
                e,
            ),
    {
        self.lemma_mark(n);
    }
}

impl<A: PromptEndAge> PrefixMarks for PageTree<MarkEnd<A>> {
    /// The mark's page in the first store. `None`: the beginning of every token sequence.
    type Place = Option<u32>;

    type Order = crate::order::LastStateOrder;

    type WindowedOrder = PageUseOrder<A>;

    type States = StatesByUse;

    fn states_order(&self, units: usize, request_slots: usize, each: usize, bounds: LookBack) -> (o:
        StatesByUse) {
        StatesByUse::new(units, request_slots, each, bounds)
    }

    closed spec fn inv(&self) -> bool {
        self.right() && 0 < self.count() <= MOST_STORES
    }

    closed spec fn run(&self) -> Loc {
        self.sid()
    }

    closed spec fn stores_per_mark(&self) -> int {
        self.count()
    }

    closed spec fn page_token_bytes(&self) -> nat {
        self.page_len()
    }

    closed spec fn marks_by_page(&self) -> Map<int, PrefixMarkFacts> {
        Map::new(self.marks().dom(), |n: int| seen(self.marks()[n], self.count()))
    }

    /// Every mark here has its pages, so these are the marks that `ends` shows.
    closed spec fn kept(&self, f: StepFact) -> bool {
        exists|n: int| #[trigger]
            self.marks().contains_key(n) && self.marks()[n].mark.step.fact() == f
    }

    closed spec fn cached(&self, e: int) -> CachedPages {
        self.pages(e)
    }

    closed spec fn evicted_count(&self) -> nat {
        self.gone_marks().len()
    }

    closed spec fn at(&self, f: Option<u32>, n: Option<int>) -> bool {
        as_mark(f) == n && (n matches Some(n) ==> self.marks().contains_key(n))
    }

    closed spec fn same(&self, was: &Self) -> bool {
        self.alike(was) && 0 < self.count() <= MOST_STORES
    }

    closed spec fn marks_removed_from(&self, was: &Self) -> bool {
        self.went_from(was) && 0 < self.count() <= MOST_STORES
    }

    proof fn lemma_end(&self, n: int) {
        self.lemma_mark(n);
        let (c, x) = (self.marks(), self.marks()[n]);
        assert(self.marks_by_page()[n] == seen(x, self.count()));
        if let Some(b) = x.before {
            self.lemma_mark(b);
            assert(self.marks_by_page()[b] == seen(c[b], self.count()));
        }
        assert(self.kept(x.mark.step.fact()));
        assert forall|e: int| 0 <= e < self.stores_per_mark() implies 0
            <= #[trigger] self.marks_by_page()[n].pages[e] <= u32::MAX && self.cached(
            e,
        ).contains_key(self.marks_by_page()[n].pages[e]) && self.cached(
            e,
        )[self.marks_by_page()[n].pages[e]] == entry_of(
            parent_mark(self.marks_by_page(), n),
            self.marks_by_page()[n],
            e,
        ) by {
            self.lemma_entry(n, e);
            assert(self.pages(e).contains_key(x.mark.page_in(e)));
        }
    }

    proof fn lemma_page(&self) {
        self.lemma_len();
    }

    proof fn lemma_at(&self, f: Option<u32>, n: int) {
    }

    fn look<F: Fn(u32, u64, bool) -> bool>(
        &mut self,
        text: &[u8],
        upto: usize,
        now: u64,
        back: usize,
        can: F,
    ) -> (r: MarkLookup<Option<u32>>) {
        let page = self.bytes();
        let w = self.find(
            text,
            upto,
            now,
            back,
            |m: &MarkEnd<A>| -> (b: bool)
                requires
                    can.requires((m.page_in(0) as u32, m.number, m.recurrent_state)),
                { can(m.page(0), m.number, m.recurrent_state) },
        );
        proof {
            vstd::arithmetic::mul::lemma_mul_inequality(
                w.pages as int,
                w.known as int,
                page as int,
            );
            if let Some(n) = w.last {
                self.lemma_mark(n as int);
            } else {
                vstd::arithmetic::mul::lemma_mul_basics(page as int);
                assert(w.pages * page == 0);
            }
        }
        let last = w.last.map(
            |n: usize| -> (k: u32)
                ensures
                    k == n as u32,
                { n as u32 },
        );
        MarkLookup {
            place: last,
            last,
            matched_bytes: w.pages * page,
            longest_match_bytes: w.known * page,
            diverges: w.parts,
        }
    }

    proof fn lemma_same_on(&self, mid: &Self, was: &Self) {
    }

    proof fn lemma_same_self(&self) {
    }

    fn page_bytes(&self) -> (n: usize) {
        self.bytes()
    }

    fn pages_in(&self, found: usize) -> (n: usize) {
        let page = self.bytes();
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(found as int, page as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(
                found as int / page as int,
                page as int,
            );
        }
        found / page
    }

    fn whole_pages(&self, f: &Option<u32>, at: Ghost<Option<int>>) -> (n: usize) {
        match *f {
            Some(n) => {
                let path = self.path(n);
                proof {
                    self.lemma_path(n as int, path@);
                }
                path.len()
            },
            None => 0,
        }
    }

    fn root(&self) -> (f: Option<u32>) {
        None
    }

    proof fn lemma_same(&self, was: &Self) {
        assert(self.marks_by_page() =~= was.marks_by_page());
    }

    fn step(&self, f: &Option<u32>, at: Ghost<Option<int>>, n: usize) -> (r: Option<
        (&ClaimedStep, u64, bool, u32),
    >) {
        let k = (*f)?;
        if n == 0 {
            return None;
        }
        let path = self.path(k);
        proof {
            self.lemma_path(k as int, path@);
        }
        if n > path.len() {
            return None;
        }
        let m = path[path.len() - n];
        proof {
            assert(way_to(self.marks_by_page(), k as int)[n - 1] == m.numbered());
            self.lemma_mark(m.numbered() as int);
        }
        Some((&m.step, m.number, m.recurrent_state, m.page(0)))
    }

    fn farthest<F: Fn(u64) -> bool>(&self, f: &Option<u32>, at: Ghost<Option<int>>, stays: F) -> (n:
        usize) {
        let Some(k) = *f else {
            return 0;
        };
        let path = self.path(k);
        proof {
            self.lemma_path(k as int, path@);
        }
        let mut i: usize = 0;
        while i < path.len()
            invariant
                PrefixMarks::inv(self) && at@ == Some(k as int),
                forall|s: u64| #[trigger] stays.requires((s,)),
                way_to(self.marks_by_page(), k as int).len() == path@.len(),
                forall|j: int|
                    0 <= j < path@.len() ==> #[trigger] way_to(self.marks_by_page(), k as int)[j]
                        == path@[path@.len() - 1 - j].numbered(),
                forall|j: int|
                    0 <= j < path@.len() ==> self.marks().contains_key(
                        (#[trigger] path@[j]).numbered() as int,
                    ) && self.marks()[path@[j].numbered() as int].mark == *path@[j],
            decreases path@.len() - i,
        {
            let m = path[i];
            if m.recurrent_state && stays(m.number) {
                let n = path.len() - i;
                proof {
                    assert(way_to(self.marks_by_page(), k as int)[n - 1]
                        == path@[i as int].numbered());
                    self.lemma_mark(m.numbered() as int);
                }
                return n;
            }
            i += 1;
        }
        0
    }

    fn way(&self, f: &Option<u32>, at: Ghost<Option<int>>, n: usize, e: usize, out: &mut Vec<u32>) {
        let Some(k) = *f else {
            assert(out@.subrange(0, out@.len() as int) =~= out@);
            return;
        };
        let path = self.path(k);
        proof {
            self.lemma_path(k as int, path@);
        }
        let ghost had = out@;
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n <= path@.len() && 0 <= e < self.stores_per_mark(),
                forall|j: int|
                    0 <= j < path@.len() ==> #[trigger] way_to(self.marks_by_page(), k as int)[j]
                        == path@[path@.len() - 1 - j].numbered(),
                forall|j: int|
                    0 <= j < path@.len() ==> self.marks().contains_key(
                        (#[trigger] path@[j]).numbered() as int,
                    ) && self.marks()[path@[j].numbered() as int].mark == *path@[j],
                out@.len() == had.len() + i && out@.subrange(0, had.len() as int) == had,
                forall|j: int|
                    0 <= j < i ==> #[trigger] out@[had.len() + j] == self.marks_by_page()[way_to(
                        self.marks_by_page(),
                        k as int,
                    )[j]].pages[e as int],
            decreases n - i,
        {
            let ghost before = out@;
            let m = path[path.len() - 1 - i];
            assert(way_to(self.marks_by_page(), k as int)[i as int] == m.numbered());
            out.push(m.page(e));
            assert(out@.subrange(0, had.len() as int) =~= before.subrange(0, had.len() as int));
            i += 1;
        }
    }

    fn place(&self, n: u32) -> (f: Option<Option<u32>>) {
        match PageTree::mark(self, n) {
            Some(_) => {
                assert(self.marks_by_page().contains_key(n as int));
                Some(Some(n))
            },
            None => None,
        }
    }

    fn mark_at_place(&self, f: &Option<u32>, at: Ghost<Option<int>>) -> (n: Option<u32>) {
        *f
    }

    fn mark(&self, n: u32) -> (r: Option<(&ClaimedStep, u64, bool)>) {
        let m = PageTree::mark(self, n)?;
        proof {
            self.lemma_mark(n as int);
        }
        Some((&m.step, m.number, m.recurrent_state))
    }

    fn only_way_to(&self, from: CachedPageId, to: CachedPageId) -> (b: bool) {
        PageTree::only_way_to(self, from.0, to.0)
    }

    fn no_divergence_after(&self, n: u32) -> (b: bool) {
        PageTree::no_divergence_after(self, n)
    }

    fn next_equal(&self, n: u32) -> (e: Option<u32>) {
        PageTree::next_equal(self, n)
    }

    fn has_offloaded_state(&self, _page: CachedPageId) -> (b: bool) {
        false
    }

    fn put(
        &mut self,
        text: Ghost<Seq<u8>>,
        f: &Option<u32>,
        ahead: Ghost<Option<int>>,
        step: ClaimedStep,
        page: &PagePut<'_>,
    ) -> (r: Result<(), ClaimedStep>) {
        let (number, pages, recurrent_state) = (page.number, page.pages, page.recurrent_state);
        let ghost was = *self;
        let mut own: [u32; 4] = [0u32;4];
        let mut e: usize = 0;
        while e < pages.len()
            invariant
                e <= pages@.len() <= MOST_STORES,
                forall|x: int| 0 <= x < e ==> own@[x] == #[trigger] pages@[x],
            decreases pages@.len() - e,
        {
            own[e] = pages[e];
            e += 1;
        }
        // No pool has that many pages, and the table could not count one more.
        if own[0] == u32::MAX {
            return Err(step);
        }
        let mark = MarkEnd { step, number, pages: own, recurrent_state, age: PhantomData };
        let ghost (m, given, w) = (mark, pages@, text@);
        proof {
            self.lemma_len();
            was.lemma_front(*f, ahead@, w);
            assert forall|e: int| 0 <= e < was.count() implies 0 <= #[trigger] m.page_in(e)
                < numbers() && is_new(was.marks(), m, e) by {
                assert(m.page_in(e) == given[e]);
                assert(!was.cached(e).contains_key(given[e] as int));
            }
            assert(new_state(was.marks(), m)) by {
                assert forall|k: int| #[trigger]
                    was.marks().contains_key(k)
                        && m.kept() is Some implies was.marks()[k].mark.kept() != m.kept() by {
                    was.lemma_mark(k);
                    assert(was.kept(was.marks()[k].mark.step.fact()));
                }
            }
        }
        self.insert(mark, *f, page.tail, text, page.now);
        proof {
            let n = m.page_in(0);
            assert(self.marks_by_page()[n].pages =~= Seq::new(
                given.len(),
                |e: int| given[e] as int,
            ));
            assert(self.marks_by_page() =~= was.marks_by_page().insert(n, self.marks_by_page()[n]));
            assert forall|e: int| 0 <= e < given.len() implies #[trigger] self.cached(e)
                == was.cached(e).insert(
                given[e] as int,
                entry_of(parent_mark(self.marks_by_page(), n), self.marks_by_page()[n], e),
            ) by {
                self.lemma_entry(n, e);
                assert(self.pages(e) == was.pages(e).insert(
                    m.page_in(e),
                    entry(self.marks(), n, e),
                ));
            }
        }
        Ok(())
    }

    fn invalidate(&mut self, list: &[u32]) {
        proof {
            reveal(coral_runtime_execution::session::control::marks::marks_subset);
        }
        self.take_named(list);
        proof {
            assert forall|i: int| 0 <= i < list@.len() implies !self.cached(0).contains_key(
                #[trigger] list@[i] as int,
            ) by {
                if self.pages(0).contains_key(list@[i] as int) {
                    let k = self.lemma_page_mark(0, list@[i] as int);
                    self.lemma_mark(k);
                }
            }
        }
    }

    fn remove_leaf_mark(&mut self, n: u32) -> (ok: bool) {
        PageTree::remove_leaf_mark(self, n)
    }

    fn evict<F: Fn(u32) -> bool>(&mut self, free: F) -> (ok: bool) {
        self.take_oldest(free)
    }

    proof fn lemma_left(&self, was: &Self) {
        reveal(coral_runtime_execution::session::control::marks::marks_subset);
        self.lemma_stayed(was);
    }

    proof fn lemma_part(&self, was: &Self, e: int) {
        self.lemma_part_of(was, e);
    }

    proof fn lemma_page_end(&self, e: int, p: int) -> (n: int) {
        self.lemma_page_mark(e, p)
    }

    proof fn lemma_one_end(&self, n: int, k: int, e: int) {
        self.lemma_one_place(n, k, e);
    }

    fn gone(&self, e: usize, gone: &mut Vec<EvictedPage>, was: Ghost<Self>) {
        self.list_evicted(e, gone, was);
    }

    fn next_evicted_step(&mut self) -> (s: Option<ClaimedStep>) {
        let ghost was = *self;
        let m = self.take_away();
        assert(self.marks_by_page() =~= was.marks_by_page());
        match m {
            Some(m) => Some(m.step),
            None => None,
        }
    }
}

/// **The prefix cache policy that uses these marks.** Its cache has pages in one store. `A`: how
/// old the pages before a prompt's end count while its answer is written.
pub struct RadixCache<A = AgedByPrompt>(PhantomData<A>);

impl<A: PromptEndAge> PageReusePolicy for RadixCache<A> {
    type Config = RadixConfig;

    type CacheMarks = MarkTree<A>;

    fn fresh(_config: RadixConfig) -> (p: Self) {
        RadixCache(PhantomData)
    }

    fn marks(&self, bytes: usize, run: Ghost<Loc>) -> (t: Option<MarkTree<A>>) {
        mark_tree(bytes, 1, run)
    }
}

} // verus!
