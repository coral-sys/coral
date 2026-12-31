//! **The marks as the page pools see them** ([`PageTree`]). The mark at the end of a page has the
//! number of its page in the pool of each store, and says whether the state after its step is kept
//! with it. No page belongs to two marks, though two marks may have the same tokens. So for each
//! store, what the marks have is a map from page numbers ([`PageTree::pages`]) to the page before
//! on the same path and the state. When marks are removed, each of them is listed with what the
//! pools and the state units are to be told.
use crate::nodes::{Nodes, Way};
#[cfg(verus_keep_ghost)]
use crate::nodes::{went as marks_went, Entry};
use crate::numbered::Numbered;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::marks::{
    is_evicted, states_distinct, is_subset_unchanged, rooted, eviction_entry_ok,
    cache_after_eviction, CachedPage, CachedPages,
};
use coral_runtime_execution::session::control::marks::EvictedPage;
use vstd::prelude::*;

verus! {

/// A mark with a page in each store. Its page in the first store is its number.
pub(crate) trait Paged: Numbered {
    /// The mark's page in store `e`.
    spec fn page_in(&self, e: int) -> int;

    /// The step whose state is kept with the mark.
    spec fn kept(&self) -> Option<nat>;

    /// Returns the mark's page in store `e`.
    fn page(&self, e: usize) -> (p: u32)
        ensures
            p == self.page_in(e as int),
    ;

    /// Returns the step whose state is kept with the mark.
    fn recurrent_state(&self) -> (s: Option<u64>)
        ensures
            state_number(s) == self.kept(),
    ;

    /// The mark's number is its page in the first store.
    proof fn lemma_number(&self)
        ensures
            self.numbered() == self.page_in(0),
    ;
}

/// A step's number as a natural number, for the proof.
pub(crate) open spec fn state_number(s: Option<u64>) -> Option<nat> {
    match s {
        Some(s) => Some(s as nat),
        None => None,
    }
}

/// How many page numbers there can be.
pub(crate) open spec fn numbers() -> int {
    0x1_0000_0000
}

/// A page of store `e` belongs to at most one mark.
#[verifier::opaque]
pub(crate) open spec fn one_page<M: Paged>(c: Map<int, Entry<M>>, e: int) -> bool {
    forall|n: int, k: int| #[trigger]
        c.contains_key(n) && #[trigger] c.contains_key(k) && c[n].mark.page_in(e)
            == c[k].mark.page_in(e) ==> n == k
}

/// The state after a step is kept with at most one mark.
#[verifier::opaque]
pub(crate) open spec fn one_kept<M: Paged>(c: Map<int, Entry<M>>) -> bool {
    forall|n: int, k: int| #[trigger]
        c.contains_key(n) && #[trigger] c.contains_key(k) && c[n].mark.kept() is Some
            && c[n].mark.kept() == c[k].mark.kept() ==> n == k
}

/// Every page number of the marks is one that a pool can have.
#[verifier::opaque]
pub(crate) open spec fn in_pools<M: Paged>(c: Map<int, Entry<M>>, stores: int) -> bool {
    forall|n: int, e: int| #[trigger]
        c.contains_key(n) && 0 <= e < stores ==> 0 <= #[trigger] c[n].mark.page_in(e) < numbers()
}

/// **No page and no state belongs to two marks.**
pub(crate) open spec fn marks_apart<M: Paged>(c: Map<int, Entry<M>>, stores: int) -> bool {
    &&& 0 < stores && one_kept(c) && in_pools(c, stores)
    &&& forall|e: int| 0 <= e < stores ==> #[trigger] one_page(c, e)
}

/// The entry of mark `n` in the map of store `e`.
pub(crate) open spec fn entry<M: Paged>(c: Map<int, Entry<M>>, n: int, e: int) -> CachedPage {
    CachedPage {
        parent_page: match c[n].before {
            Some(b) => Some(c[b].mark.page_in(e)),
            None => None,
        },
        // The states are listed once, with the pages of the first store.
        state_step: if e == 0 {
            c[n].mark.kept()
        } else {
            None
        },
    }
}

/// One of the marks has page `p` of store `e`.
pub(crate) open spec fn has_page<M: Paged>(c: Map<int, Entry<M>>, e: int, p: int) -> bool {
    exists|n: int| #[trigger] c.contains_key(n) && c[n].mark.page_in(e) == p
}

/// The mark that has page `p` of store `e`.
pub(crate) open spec fn mark_of<M: Paged>(c: Map<int, Entry<M>>, e: int, p: int) -> int {
    choose|n: int| #[trigger] c.contains_key(n) && c[n].mark.page_in(e) == p
}

/// The pages of store `e` that the marks have.
#[verifier::opaque]
pub(crate) open spec fn pages_of<M: Paged>(c: Map<int, Entry<M>>, e: int) -> CachedPages {
    Map::new(
        vstd::set_lib::set_int_range(0, numbers()).filter(|p: int| has_page(c, e, p)),
        |p: int| entry(c, mark_of(c, e, p), e),
    )
}

/// The map has the page of each mark.
proof fn lemma_in_pages<M: Paged>(c: Map<int, Entry<M>>, stores: int, e: int, n: int)
    requires
        marks_apart(c, stores) && 0 <= e < stores && c.contains_key(n),
    ensures
        0 <= c[n].mark.page_in(e) < numbers(),
        pages_of(c, e).contains_key(c[n].mark.page_in(e)) && pages_of(c, e)[c[n].mark.page_in(e)]
            == entry(c, n, e),
{
    let p = c[n].mark.page_in(e);
    assert(0 <= p < numbers()) by {
        reveal(in_pools);
    }
    reveal(pages_of);
    assert(has_page(c, e, p));
    let k = mark_of(c, e, p);
    assert(c.contains_key(k) && c[k].mark.page_in(e) == p);
    assert(k == n) by {
        assert(one_page(c, e));
        reveal(one_page);
    }
    assert(vstd::set_lib::set_int_range(0, numbers()).contains(p));
}

/// Each page of the map belongs to a mark.
proof fn lemma_of_pages<M: Paged>(c: Map<int, Entry<M>>, stores: int, e: int, p: int) -> (n: int)
    requires
        marks_apart(c, stores) && 0 <= e < stores && pages_of(c, e).contains_key(p),
    ensures
        c.contains_key(n) && c[n].mark.page_in(e) == p && pages_of(c, e)[p] == entry(c, n, e),
{
    reveal(pages_of);
    assert(vstd::set_lib::set_int_range(0, numbers()).contains(p) && has_page(c, e, p));
    mark_of(c, e, p)
}

/// **Each mark is stored under the number of its page in the first store, and the mark before it is
/// there too.**
#[verifier::opaque]
pub(crate) open spec fn placed<M: Paged>(c: Map<int, Entry<M>>) -> bool {
    forall|n: int| #[trigger]
        c.contains_key(n) ==> c[n].mark.page_in(0) == n && c[n].mark.numbered() == n && (
        c[n].before matches Some(b) ==> c.contains_key(b))
}

/// The marks of a well-formed table are stored in this way.
proof fn lemma_placed<M: Paged>(t: &Nodes<M>)
    requires
        t.inv(),
    ensures
        placed(t.marks()),
{
    reveal(placed);
    let c = t.marks();
    assert forall|n: int| #[trigger] c.contains_key(n) implies c[n].mark.page_in(0) == n
        && c[n].mark.numbered() == n && (c[n].before matches Some(b) ==> c.contains_key(b)) by {
        t.lemma_stood(n);
        c[n].mark.lemma_number();
    }
}

/// In the map of a store, the page before each page is there too, and no two pages have the same
/// state.
proof fn lemma_rooted<M: Paged>(c: Map<int, Entry<M>>, stores: int, e: int)
    requires
        marks_apart(c, stores) && placed(c) && 0 <= e < stores,
    ensures
        rooted(pages_of(c, e)),
        states_distinct(pages_of(c, e)),
{
    reveal(rooted);
    reveal(states_distinct);
    reveal(placed);
    let t = pages_of(c, e);
    assert forall|p: int| #[trigger] t.contains_key(p) implies (t[p].parent_page matches Some(q)
        ==> t.contains_key(q)) by {
        let n = lemma_of_pages(c, stores, e, p);
        if let Some(b) = c[n].before {
            lemma_in_pages(c, stores, e, b);
        }
    }
    assert forall|p: int, q: int| #[trigger]
        t.contains_key(p) && #[trigger] t.contains_key(q) && p != q
            && t[p].state_step is Some implies t[p].state_step != t[q].state_step by {
        let n = lemma_of_pages(c, stores, e, p);
        let k = lemma_of_pages(c, stores, e, q);
        if t[p].state_step == t[q].state_step {
            assert(n == k) by {
                reveal(one_kept);
            }
        }
    }
}

/// If marks are a part of others that share no page and no state, they share none either, and the
/// pages of each store are a part of the others' pages.
proof fn lemma_part<M: Paged>(a: Map<int, Entry<M>>, b: Map<int, Entry<M>>, stores: int)
    requires
        marks_apart(a, stores) && b.submap_of(a) && placed(b),
    ensures
        marks_apart(b, stores),
        forall|e: int|
            0 <= e < stores ==> is_subset_unchanged(#[trigger] pages_of(b, e), pages_of(a, e)),
{
    assert forall|n: int| #[trigger] b.contains_key(n) implies a.contains_key(n) && a[n]
        == b[n] by {
        assert(a.dom().contains(n));
    }
    assert(one_kept(b)) by {
        reveal(one_kept);
    }
    assert(in_pools(b, stores)) by {
        reveal(in_pools);
    }
    assert forall|e: int| 0 <= e < stores implies #[trigger] one_page(b, e) by {
        assert(one_page(a, e));
        reveal(one_page);
    }
    assert forall|e: int| 0 <= e < stores implies is_subset_unchanged(
        #[trigger] pages_of(b, e),
        pages_of(a, e),
    ) by {
        reveal(is_subset_unchanged);
        reveal(placed);
        assert forall|p: int| #[trigger] pages_of(b, e).contains_key(p) implies pages_of(
            a,
            e,
        ).contains_key(p) && pages_of(b, e)[p] == pages_of(a, e)[p] by {
            let n = lemma_of_pages(b, stores, e, p);
            lemma_in_pages(a, stores, e, n);
            if let Some(x) = b[n].before {
                assert(b.contains_key(x));
            }
            assert(entry(b, n, e) == entry(a, n, e));
        }
    }
}

/// The page of `m` in store `e` belongs to none of the marks.
pub(crate) open spec fn is_new<M: Paged>(c: Map<int, Entry<M>>, m: M, e: int) -> bool {
    !pages_of(c, e).contains_key(m.page_in(e))
}

/// The state of `m` belongs to none of the marks.
pub(crate) open spec fn new_state<M: Paged>(c: Map<int, Entry<M>>, m: M) -> bool {
    m.kept() is Some ==> forall|n: int| #[trigger]
        c.contains_key(n) ==> c[n].mark.kept() != m.kept()
}

/// **After one more mark, with pages and a state of its own, still no two marks share any**, and
/// the map of each store has that mark's page added.
proof fn lemma_more<M: Paged>(c: Map<int, Entry<M>>, x: Entry<M>, stores: int)
    requires
        marks_apart(c, stores) && placed(c) && new_state(c, x.mark),
        x.before matches Some(b) ==> c.contains_key(b),
        x.mark.numbered() == x.mark.page_in(0),
        forall|e: int|
            0 <= e < stores ==> 0 <= #[trigger] x.mark.page_in(e) < numbers() && is_new(
                c,
                x.mark,
                e,
            ),
    ensures
        ({
            let (n, d) = (x.mark.numbered() as int, c.insert(x.mark.numbered() as int, x));
            &&& !c.contains_key(n) && marks_apart(d, stores)
            &&& forall|e: int|
                0 <= e < stores ==> #[trigger] pages_of(d, e) == pages_of(c, e).insert(
                    x.mark.page_in(e),
                    entry(d, n, e),
                )
        }),
{
    let (n, d) = (x.mark.numbered() as int, c.insert(x.mark.numbered() as int, x));
    assert forall|k: int, e: int| #[trigger]
        c.contains_key(k) && 0 <= e < stores implies #[trigger] c[k].mark.page_in(e)
        != x.mark.page_in(e) by {
        lemma_in_pages(c, stores, e, k);
        assert(is_new(c, x.mark, e));
    }
    assert(!c.contains_key(n)) by {
        if c.contains_key(n) {
            reveal(placed);
            assert(c[n].mark.page_in(0) == n);
        }
    }
    assert(d[n] == x);
    assert forall|k: int| #[trigger] d.contains_key(k) implies k == n || (c.contains_key(k) && d[k]
        == c[k]) by {}
    assert(one_kept(d)) by {
        reveal(one_kept);
    }
    assert(in_pools(d, stores)) by {
        reveal(in_pools);
        assert(0 <= x.mark.page_in(0));
    }
    assert forall|e: int| 0 <= e < stores implies #[trigger] one_page(d, e) by {
        assert(one_page(c, e));
        reveal(one_page);
        assert forall|i: int, k: int| #[trigger]
            d.contains_key(i) && #[trigger] d.contains_key(k) && d[i].mark.page_in(e)
                == d[k].mark.page_in(e) implies i == k by {
            if c.contains_key(i) {
                assert(c[i].mark.page_in(e) != x.mark.page_in(e));
            }
            if c.contains_key(k) {
                assert(c[k].mark.page_in(e) != x.mark.page_in(e));
            }
        }
    }
    assert forall|e: int| 0 <= e < stores implies #[trigger] pages_of(d, e) == pages_of(
        c,
        e,
    ).insert(x.mark.page_in(e), entry(d, n, e)) by {
        lemma_more_pages(c, x, stores, e);
    }
}

/// The map of one store, with the page of the new mark added.
proof fn lemma_more_pages<M: Paged>(c: Map<int, Entry<M>>, x: Entry<M>, stores: int, e: int)
    requires
        marks_apart(c, stores) && placed(c) && 0 <= e < stores,
        marks_apart(c.insert(x.mark.numbered() as int, x), stores) && !c.contains_key(
            x.mark.numbered() as int,
        ),
    ensures
        pages_of(c.insert(x.mark.numbered() as int, x), e) == pages_of(c, e).insert(
            x.mark.page_in(e),
            entry(c.insert(x.mark.numbered() as int, x), x.mark.numbered() as int, e),
        ),
{
    let (n, d) = (x.mark.numbered() as int, c.insert(x.mark.numbered() as int, x));
    let (a, b) = (pages_of(c, e), pages_of(d, e));
    let t = a.insert(x.mark.page_in(e), entry(d, n, e));
    assert(d.contains_key(n) && d[n] == x);
    assert forall|k: int| #[trigger] c.contains_key(k) implies d.contains_key(k) && d[k] == c[k]
        && entry(d, k, e) == entry(c, k, e) by {
        reveal(placed);
        if let Some(y) = c[k].before {
            assert(c.contains_key(y) && y != n);
        }
    }
    assert forall|p: int| #[trigger] b.contains_key(p) implies t.contains_key(p) && t[p]
        == b[p] by {
        let k = lemma_of_pages(d, stores, e, p);
        if k != n {
            assert(c.contains_key(k));
            lemma_in_pages(c, stores, e, k);
            assert(p != x.mark.page_in(e)) by {
                assert(one_page(d, e));
                reveal(one_page);
            }
        }
    }
    assert forall|p: int| #[trigger] t.contains_key(p) implies b.contains_key(p) by {
        if p == x.mark.page_in(e) {
            lemma_in_pages(d, stores, e, n);
        } else {
            let k = lemma_of_pages(c, stores, e, p);
            lemma_in_pages(d, stores, e, k);
        }
    }
    assert(b =~= t);
}

/// `g` is what mark `m` reports of its page in store `e`.
pub(crate) open spec fn tells<M: Paged>(g: EvictedPage, m: M, e: int) -> bool {
    g.page == m.page_in(e) && state_number(g.state_step) == if e == 0 {
        m.kept()
    } else {
        None
    }
}

/// **If marks were removed, the pages of store `e` were removed in the same way.**
proof fn lemma_went<M: Paged>(
    a: Map<int, Entry<M>>,
    b: Map<int, Entry<M>>,
    away: Seq<M>,
    stores: int,
    e: int,
    gone: Seq<EvictedPage>,
)
    requires
        marks_apart(a, stores) && placed(b) && marks_went(a, b, away) && 0 <= e < stores,
        gone.len() == away.len() && forall|i: int|
            0 <= i < gone.len() ==> tells(#[trigger] gone[i], away[i], e),
    ensures
        cache_after_eviction(pages_of(a, e), pages_of(b, e), gone),
{
    reveal(marks_went);
    lemma_part(a, b, stores);
    lemma_rooted(b, stores, e);
    let (x, y) = (pages_of(a, e), pages_of(b, e));
    assert(is_subset_unchanged(y, x));
    assert forall|i: int| 0 <= i < gone.len() implies eviction_entry_ok(x, #[trigger] gone[i])
        && !y.contains_key(gone[i].page as int) by {
        let k = away[i].numbered() as int;
        assert(tells(gone[i], away[i], e) && a.contains_key(k) && a[k].mark == away[i]
            && !b.contains_key(k));
        lemma_in_pages(a, stores, e, k);
        reveal(eviction_entry_ok);
        if y.contains_key(gone[i].page as int) {
            let n = lemma_of_pages(b, stores, e, gone[i].page as int);
            assert(a.dom().contains(n));
            assert(a.contains_key(n) && a[n] == b[n]);
            assert(n == k) by {
                assert(one_page(a, e));
                reveal(one_page);
            }
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < gone.len() implies (#[trigger] gone[i]).page != (
    #[trigger] gone[j]).page by {
        let (k, n) = (away[i].numbered() as int, away[j].numbered() as int);
        assert(tells(gone[i], away[i], e) && tells(gone[j], away[j], e));
        assert(a.contains_key(k) && a[k].mark == away[i] && a.contains_key(n) && a[n].mark
            == away[j]);
        if gone[i].page == gone[j].page {
            assert(k == n) by {
                assert(one_page(a, e));
                reveal(one_page);
            }
        }
    }
    assert forall|p: int| #[trigger] x.contains_key(p) && !y.contains_key(p) implies is_evicted(
        gone,
        p,
    ) by {
        reveal(is_evicted);
        let n = lemma_of_pages(a, stores, e, p);
        if b.contains_key(n) {
            assert(a[n] == b[n]);
            lemma_in_pages(b, stores, e, n);
        }
        let i = choose|i: int| 0 <= i < away.len() && (#[trigger] away[i]).numbered() == n;
        assert(a[n].mark == away[i] && tells(gone[i], away[i], e));
    }
    reveal(cache_after_eviction);
}

/// Two removals, one after the other, are one removal of both parts.
proof fn lemma_went_on<M: Numbered>(
    a: Map<int, Entry<M>>,
    b: Map<int, Entry<M>>,
    c: Map<int, Entry<M>>,
    x: Seq<M>,
    y: Seq<M>,
)
    requires
        marks_went(a, b, x) && marks_went(b, c, y),
    ensures
        marks_went(a, c, x + y),
{
    reveal(marks_went);
    let z = x + y;
    assert forall|n: int| #[trigger] c.contains_key(n) implies a.contains_key(n) && a[n]
        == c[n] by {
        assert(b.dom().contains(n));
        assert(b.contains_key(n) && b[n] == c[n]);
        assert(a.dom().contains(n));
    }
    assert(c.submap_of(a));
    assert forall|i: int| 0 <= i < z.len() implies !c.contains_key(
        (#[trigger] z[i]).numbered() as int,
    ) && a.contains_key(z[i].numbered() as int) && a[z[i].numbered() as int].mark == z[i] by {
        let k = z[i].numbered() as int;
        if i < x.len() {
            assert(z[i] == x[i]);
            assert(!b.contains_key(k) && (c.contains_key(k) ==> b.contains_key(k)));
        } else {
            assert(z[i] == y[i - x.len()]);
            assert(b.contains_key(k) && b[k].mark == z[i] && a.contains_key(k) && a[k] == b[k]);
        }
    }
    assert forall|n: int| #[trigger] a.contains_key(n) && !c.contains_key(n) implies exists|i: int|
        0 <= i < z.len() && (#[trigger] z[i]).numbered() == n by {
        if b.contains_key(n) {
            let i = choose|i: int| 0 <= i < y.len() && (#[trigger] y[i]).numbered() == n;
            assert(z[x.len() + i] == y[i]);
        } else {
            let i = choose|i: int| 0 <= i < x.len() && (#[trigger] x[i]).numbered() == n;
            assert(z[i] == x[i]);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < z.len() implies (#[trigger] z[i]).numbered() != (
    #[trigger] z[j]).numbered() by {
        if j < x.len() {
            assert(z[i] == x[i] && z[j] == x[j]);
        } else if i >= x.len() {
            assert(z[i] == y[i - x.len()] && z[j] == y[j - x.len()]);
        } else {
            assert(z[i] == x[i] && z[j] == y[j - x.len()]);
        }
    }
}

/// The marks, and those that were removed and are still to be reported.
#[allow(private_bounds, reason = "the marks are this crate's own; others name the tree of `MarkEnd` alone")]
pub struct PageTree<M: Paged> {
    nodes: Nodes<M>,
    /// How many stores each mark has a page in.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs read it"))]
    stores: Ghost<int>,
    /// The marks that were removed and that nobody has taken yet.
    away: Vec<M>,
    /// The mark before the end that [`PageTree::take_oldest`] removed last, and when that end was
    /// last used. If nothing comes after the mark and it was not used later than that, only an end
    /// that could not go at that time can have been used longer ago: a page is inserted before
    /// those after it, and whoever uses a page uses all pages before it. Advice.
    next: Option<(usize, u64)>,
}

#[allow(private_bounds, reason = "as the tree itself")]
impl<M: Paged> PageTree<M> {
    /// The marks are well formed, and no page belongs to two of them.
    pub(crate) closed spec fn right(&self) -> bool {
        &&& self.nodes.inv() && self.nodes.page() > 0 && marks_apart(
            self.nodes.marks(),
            self.stores@,
        )
        &&& forall|i: int|
            0 <= i < self.away@.len() ==> (#[trigger] self.away@[i]).belongs(self.nodes.sid())
    }

    /// **The marks, by their pages in the first store.**
    pub(crate) closed spec fn marks(&self) -> Map<int, Entry<M>> {
        self.nodes.marks()
    }

    /// The session whose steps the marks hold.
    pub(crate) closed spec fn sid(&self) -> M::Session {
        self.nodes.sid()
    }

    /// The bytes of one page's tokens.
    pub(crate) closed spec fn page_len(&self) -> nat {
        self.nodes.page()
    }

    /// How many stores each mark has a page in.
    pub(crate) closed spec fn count(&self) -> int {
        self.stores@
    }

    /// The pages of store `e` that the marks have.
    pub(crate) open spec fn pages(&self, e: int) -> CachedPages {
        pages_of(self.marks(), e)
    }

    /// The marks that were removed and that nobody has taken yet.
    pub(crate) closed spec fn gone_marks(&self) -> Seq<M> {
        self.away@
    }

    /// At most times of last use and advice differ from `was`.
    pub(crate) open spec fn alike(&self, was: &Self) -> bool {
        self.right() && self.marks() == was.marks() && self.sid() == was.sid() && self.page_len()
            == was.page_len() && self.count() == was.count() && self.gone_marks()
            == was.gone_marks()
    }

    /// `self` is `was` without the marks that are listed as removed, and with no other difference.
    pub(crate) open spec fn went_from(&self, was: &Self) -> bool {
        &&& self.right() && was.right() && self.sid() == was.sid() && self.page_len()
            == was.page_len() && self.count() == was.count()
        &&& marks_went(was.marks(), self.marks(), self.gone_marks())
    }

    /// An empty tree. `page`: the bytes of a page's tokens.
    pub(crate) fn empty(page: usize, stores: usize, sid: Ghost<M::Session>) -> (t: Self)
        requires
            page > 0 && stores > 0,
        ensures
            t.right() && t.count() == stores && t.gone_marks().len() == 0 && t.page_len() == page
                && t.sid() == sid@ && t.marks() == Map::<int, Entry<M>>::empty(),
            forall|e: int| 0 <= e < stores ==> #[trigger] t.pages(e) == CachedPages::empty(),
    {
        let t = PageTree {
            nodes: Nodes::new(page, sid),
            stores: Ghost(stores as int),
            away: Vec::new(),
            next: None,
        };
        proof {
            let c = t.nodes.marks();
            reveal(one_kept);
            reveal(in_pools);
            assert forall|e: int| 0 <= e < stores implies #[trigger] one_page(c, e) by {
                reveal(one_page);
            }
            assert forall|e: int| 0 <= e < stores implies #[trigger] t.pages(e)
                == CachedPages::empty() by {
                assert forall|p: int| !#[trigger] t.pages(e).contains_key(p) by {
                    if t.pages(e).contains_key(p) {
                        let _ = lemma_of_pages(c, stores as int, e, p);
                    }
                }
                assert(t.pages(e) =~= CachedPages::empty());
            }
        }
        t
    }

    /// The mark whose page in the first store is `n`.
    pub(crate) fn mark(&self, n: u32) -> (m: Option<&M>)
        ensures
            m is Some <==> self.marks().contains_key(n as int),
            m matches Some(m) ==> *m == self.marks()[n as int].mark,
    {
        self.nodes.mark(n as usize)
    }

    /// **Removes the mark `n`, if none comes after it.** `false`: there is no such mark, or one
    /// comes after it, and nothing changed.
    pub(crate) fn remove_leaf_mark(&mut self, n: u32) -> (ok: bool)
        requires
            old(self).right() && old(self).gone_marks().len() == 0,
        ensures
            ok ==> final(self).went_from(old(self)),
            !ok ==> *final(self) == *old(self),
    {
        // The number of a removed mark may be given to another page.
        let next = match self.next {
            Some((k, used)) => if k == n as usize {
                None
            } else {
                Some((k, used))
            },
            None => None,
        };
        let ghost was = self.nodes;
        let Some(m) = self.nodes.take_end(n as usize) else {
            return false;
        };
        let ghost gone = m;
        self.away.push(m);
        self.next = next;
        proof {
            reveal(marks_went);
            was.lemma_stood(n as int);
            gone.lemma_belongs(was.sid(), was.marks()[n as int].tokens);
            let (a, b) = (was.marks(), self.nodes.marks());
            assert(self.away@ =~= seq![gone]);
            assert(b.submap_of(a));
            assert(marks_went(a, b, self.away@)) by {
                assert(self.away@[0] == gone);
                assert forall|k: int| #[trigger]
                    a.contains_key(k) && !b.contains_key(k) implies exists|i: int|
                    0 <= i < self.away@.len() && (#[trigger] self.away@[i]).numbered() == k by {
                    assert(k == n && self.away@[0].numbered() == n);
                }
            }
            lemma_placed(&self.nodes);
            lemma_part(a, b, self.stores@);
        }
        true
    }

    /// **Removes one mark**: of the marks with none after them that may go, the one that was used
    /// longest ago. `free` says of a page of the first store whether it may go. `false`: there is
    /// none, and nothing was removed.
    ///
    /// So a text is removed from its end, one page for each call. The mark before the last removed
    /// end is tried first, so all marks are searched once for each text and not once for each page.
    /// An end that a request released since the last page went waits until the text that is being
    /// removed is gone.
    #[allow(clippy::manual_filter, reason = "both cases are said to Verus, with no specification of `Option::filter` between")]
    pub(crate) fn take_oldest<F: Fn(u32) -> bool>(&mut self, free: F) -> (ok: bool)
        requires
            old(self).right() && old(self).gone_marks().len() == 0,
            forall|p: u32|
                old(self).pages(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
        ensures
            final(self).went_from(old(self)),
            !ok ==> final(self).gone_marks().len() == 0,
    {
        let going = match self.next_end() {
            Some(n) => if free(n) {
                Some(n)
            } else {
                None
            },
            None => None,
        };
        let going = match going {
            Some(n) => Some(n),
            None => self.oldest(free),
        };
        let (ok, next) = match going {
            Some(n) => {
                let next = match (self.nodes.before(n as usize), self.nodes.end_used(n as usize)) {
                    (Some(b), Some(used)) => Some((b, used)),
                    _ => None,
                };
                (self.remove_leaf_mark(n), next)
            },
            None => (false, None),
        };
        self.next = if ok {
            next
        } else {
            None
        };
        if !ok {
            proof {
                reveal(marks_went);
            }
        }
        ok
    }

    /// The mark before the end that was removed last, if none comes after it now and it was not
    /// used later than that end.
    fn next_end(&self) -> (r: Option<u32>)
        requires
            self.right(),
        ensures
            r matches Some(p) ==> self.pages(0).contains_key(p as int),
    {
        let (n, then) = self.next?;
        let used = self.nodes.end_used(n)?;
        let m = self.nodes.mark(n)?;
        // A page of a text that grew was used no later than its end. If somebody else has read it
        // since, it was used later, and waits.
        if used > then {
            return None;
        }
        proof {
            self.lemma_mark(n as int);
        }
        Some(m.page(0))
    }

    /// Of the marks with none after them whose page may go, the one that was used longest ago, and
    /// of two such marks the one with the lower number. Advice: whichever is chosen,
    /// [`PageTree::remove_leaf_mark`] says what is removed.
    fn oldest<F: Fn(u32) -> bool>(&self, free: F) -> (n: Option<u32>)
        requires
            self.right(),
            forall|p: u32| self.pages(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
    {
        let mut best: Option<(u64, u32)> = None;
        let most = self.nodes.numbers();
        let mut i: usize = 0;
        while i < most
            invariant
                self.right(),
                forall|p: u32|
                    self.pages(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
            decreases most - i,
        {
            if let (Some(used), Some(m)) = (self.nodes.end_used(i), self.nodes.mark(i)) {
                proof {
                    self.lemma_mark(i as int);
                }
                let sooner = match best {
                    Some((b, _)) => used < b,
                    None => true,
                };
                if sooner && free(m.page(0)) {
                    best = Some((used, m.page(0)));
                }
            }
            i += 1;
        }
        let (_, n) = best?;
        Some(n)
    }

    /// **Removes the marks of `list`, and every mark after one of them.** The list may name pages
    /// that no mark has.
    pub(crate) fn take_named(&mut self, list: &[u32])
        requires
            old(self).right() && old(self).gone_marks().len() == 0,
        ensures
            final(self).went_from(old(self)),
            forall|i: int|
                0 <= i < list@.len() ==> !final(self).marks().contains_key(
                    #[trigger] list@[i] as int,
                ),
    {
        // The mark that would go next may be removed here, and its number given to another page.
        self.next = None;
        proof {
            reveal(marks_went);
        }
        let mut i: usize = 0;
        while i < list.len()
            invariant
                i <= list@.len(),
                self.went_from(old(self)),
                forall|j: int|
                    0 <= j < i ==> !self.marks().contains_key(#[trigger] list@[j] as int),
            decreases list@.len() - i,
        {
            let ghost (was, had) = (self.nodes, self.away@);
            self.nodes.take_subtree(list[i] as usize, &mut self.away);
            proof {
                reveal(marks_went);
                let (a, b, c) = (old(self).marks(), was.marks(), self.nodes.marks());
                let new = self.away@.subrange(had.len() as int, self.away@.len() as int);
                assert(self.away@ =~= had + new);
                lemma_went_on(a, b, c, had, new);
                lemma_placed(&self.nodes);
                lemma_part(a, c, self.stores@);
                assert forall|j: int| 0 <= j < self.away@.len() implies (
                #[trigger] self.away@[j]).belongs(self.nodes.sid()) by {
                    if j < had.len() {
                        assert(self.away@[j] == had[j]);
                    } else {
                        assert(self.away@[j] == new[j - had.len()]);
                        let k = new[j - had.len()].numbered() as int;
                        was.lemma_stood(k);
                        new[j - had.len()].lemma_belongs(was.sid(), b[k].tokens);
                    }
                }
                assert forall|j: int| 0 <= j <= i implies !c.contains_key(
                    #[trigger] list@[j] as int,
                ) by {
                    if j < i {
                        assert(!b.contains_key(list@[j] as int));
                    }
                }
            }
            i += 1;
        }
    }

    /// **Finds a path with the tokens of `text`**, within its first `upto` bytes ([`Nodes::look`]),
    /// and records `now` as the time at which its marks were last used. `back` 0: a request can
    /// continue after any mark, and the answers of `can` are not used.
    pub(crate) fn find<F: Fn(&M) -> bool>(
        &mut self,
        text: &[u8],
        upto: usize,
        now: u64,
        back: usize,
        can: F,
    ) -> (r: Way)
        requires
            old(self).right() && upto <= text@.len(),
            forall|m: &M| #[trigger] can.requires((m,)),
        ensures
            final(self).alike(old(self)),
            r.pages <= r.known && r.known * old(self).page_len() <= upto,
            match r.last {
                None => r.pages == 0,
                Some(n) => old(self).marks().contains_key(n as int) && 0 < r.pages && old(
                    self,
                ).marks()[n as int].tokens == text@.subrange(0, r.pages * old(self).page_len()),
            },
    {
        let r = self.nodes.look(text, upto, back, can);
        if let Some(n) = r.last {
            self.nodes.touch(n, now);
        }
        r
    }

    /// **Inserts the mark `mark` after mark `up`**, or at the beginning of a text. `text`: all
    /// tokens up to the mark; `tokens`: those of its page. In the pool of each store, the page
    /// belongs to a request slot alone, so no mark has any of these pages. A mark with the same
    /// tokens may be there already.
    pub(crate) fn insert(
        &mut self,
        mark: M,
        up: Option<u32>,
        tokens: &[u8],
        text: Ghost<Seq<u8>>,
        now: u64,
    )
        requires
            old(self).right() && mark.stands_for(old(self).sid(), text@),
            old(self).page_len() <= text@.len() && tokens@ == text@.subrange(
                text@.len() - old(self).page_len(),
                text@.len() as int,
            ),
            match up {
                None => text@.len() == old(self).page_len(),
                Some(b) => old(self).marks().contains_key(b as int) && old(
                    self,
                ).marks()[b as int].tokens == text@.subrange(0, text@.len() - old(self).page_len()),
            },
            forall|e: int|
                0 <= e < old(self).count() ==> 0 <= #[trigger] mark.page_in(e) < numbers()
                    && is_new(old(self).marks(), mark, e),
            new_state(old(self).marks(), mark) && mark.page_in(0) < u32::MAX,
        ensures
            ({
                let (n, x) = (
                    mark.page_in(0),
                    Entry {
                        mark,
                        tokens: text@,
                        before: match up {
                            Some(b) => Some(b as int),
                            None => None,
                        },
                    },
                );
                &&& final(self).right() && final(self).sid() == old(self).sid()
                    && final(self).page_len() == old(self).page_len() && final(self).count() == old(
                    self,
                ).count() && final(self).gone_marks() == old(self).gone_marks()
                &&& !old(self).marks().contains_key(n) && final(self).marks() == old(
                    self,
                ).marks().insert(n, x)
                &&& forall|e: int|
                    0 <= e < old(self).count() ==> #[trigger] final(self).pages(e) == old(
                        self,
                    ).pages(e).insert(mark.page_in(e), entry(final(self).marks(), n, e))
            }),
    {
        let ghost x = Entry {
            mark,
            tokens: text@,
            before: match up {
                Some(b) => Some(b as int),
                None => None,
            },
        };
        proof {
            mark.lemma_number();
            lemma_placed(&self.nodes);
            lemma_more(self.nodes.marks(), x, self.stores@);
        }
        let up = up.map(
            |b: u32| -> (n: usize)
                ensures
                    n == b,
                { b as usize },
        );
        self.nodes.put(mark, up, tokens, text, now);
        assert(self.nodes.marks() == old(self).nodes.marks().insert(x.mark.numbered() as int, x));
    }

    /// Lists what the pool of store `e`, and for the first store the state units too, is to be
    /// told: one entry for each mark that was removed since `was`.
    pub(crate) fn list_evicted(
        &self,
        e: usize,
        gone: &mut Vec<EvictedPage>,
        Ghost(was): Ghost<Self>,
    )
        requires
            self.went_from(&was) && e < self.count(),
        ensures
            cache_after_eviction(was.pages(e as int), self.pages(e as int), final(gone)@),
    {
        gone.clear();
        let mut i: usize = 0;
        while i < self.away.len()
            invariant
                i == gone@.len() && i <= self.away@.len(),
                forall|j: int| 0 <= j < i ==> tells(#[trigger] gone@[j], self.away@[j], e as int),
            decreases self.away@.len() - i,
        {
            let m = &self.away[i];
            let recurrent_state = if e == 0 {
                m.recurrent_state()
            } else {
                None
            };
            gone.push(EvictedPage { page: m.page(e), state_step: recurrent_state });
            i += 1;
        }
        proof {
            lemma_placed(&self.nodes);
            lemma_went(was.marks(), self.marks(), self.away@, self.stores@, e as int, gone@);
        }
    }

    /// Takes one mark that was removed, so that the caller can release its step.
    pub(crate) fn take_away(&mut self) -> (m: Option<M>)
        requires
            old(self).right(),
        ensures
            final(self).right() && final(self).marks() == old(self).marks() && final(self).sid()
                == old(self).sid() && final(self).page_len() == old(self).page_len()
                && final(self).count() == old(self).count(),
            m is None ==> old(self).gone_marks().len() == 0 && final(self).gone_marks() == old(
                self,
            ).gone_marks(),
            m matches Some(m) ==> old(self).gone_marks() == final(self).gone_marks().push(m)
                && m.belongs(old(self).sid()),
    {
        let ghost had = self.away@;
        let m = self.away.pop();
        let ghost got = m;
        proof {
            if let Some(x) = got {
                assert(had =~= self.away@.push(x));
                assert(had[had.len() - 1] == x);
                assert forall|i: int| 0 <= i < self.away@.len() implies (
                #[trigger] self.away@[i]).belongs(self.nodes.sid()) by {
                    assert(had[i] == self.away@[i]);
                }
            }
        }
        m
    }

    /// **The marks on the path to mark `n`**, starting with `n` itself. The one at `i` comes right
    /// before the one at `i - 1`, and the last one is the first of the text.
    pub(crate) fn path(&self, n: u32) -> (r: Vec<&M>)
        requires
            self.right() && self.marks().contains_key(n as int),
        ensures
            r@.len() > 0 && r@.len() * self.page_len() == self.marks()[n as int].tokens.len()
                && r@[0].numbered() == n,
            forall|i: int|
                0 <= i < r@.len() ==> self.marks().contains_key(
                    (#[trigger] r@[i]).numbered() as int,
                ) && self.marks()[r@[i].numbered() as int].mark == *r@[i],
            forall|i: int|
                0 <= i < r@.len() ==> self.marks()[(#[trigger] r@[i]).numbered() as int].before
                    == if i + 1 < r@.len() {
                    Some(r@[i + 1].numbered() as int)
                } else {
                    None
                },
    {
        let mut r: Vec<&M> = Vec::new();
        let mut k = n as usize;
        let ghost (c, page) = (self.marks(), self.page_len() as int);
        proof {
            vstd::arithmetic::mul::lemma_mul_inequality(r@.len() as int, 0, page);
            vstd::arithmetic::mul::lemma_mul_inequality(0, r@.len() as int, page);
        }
        loop
            invariant_except_break
                c.contains_key(k as int) && r@.len() * page + c[k as int].tokens.len()
                    == c[n as int].tokens.len(),
                if r@.len() == 0 {
                    k == n
                } else {
                    r@[0].numbered() == n
                },
                forall|i: int|
                    0 <= i < r@.len() ==> c[(#[trigger] r@[i]).numbered() as int].before == Some(
                        if i + 1 < r@.len() {
                            r@[i + 1].numbered() as int
                        } else {
                            k as int
                        },
                    ),
            invariant
                self.right() && c == self.marks() && page == self.page_len() && c.contains_key(
                    n as int,
                ),
                forall|i: int|
                    0 <= i < r@.len() ==> c.contains_key((#[trigger] r@[i]).numbered() as int)
                        && c[r@[i].numbered() as int].mark == *r@[i],
            ensures
                r@.len() > 0 && r@.len() * page == c[n as int].tokens.len() && r@[0].numbered()
                    == n,
                forall|i: int|
                    0 <= i < r@.len() ==> c[(#[trigger] r@[i]).numbered() as int].before == if i + 1
                        < r@.len() {
                        Some(r@[i + 1].numbered() as int)
                    } else {
                        None
                    },
            decreases c[k as int].tokens.len(),
        {
            proof {
                self.lemma_mark(k as int);
                vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                    page,
                    r@.len() as int,
                    1,
                );
            }
            let Some(m) = self.nodes.mark(k) else {
                assert(false);
                return r;
            };
            let ghost had = r@;
            r.push(m);
            proof {
                assert(forall|i: int| 0 <= i < had.len() ==> #[trigger] r@[i] == had[i]);
                assert(r@[had.len() as int] == m && m.numbered() == k);
            }
            let Some(b) = self.nodes.before(k) else {
                break;
            };
            k = b;
        }
        r
    }

    /// **Whether only one sequence of tokens leads from mark `from` to mark `to`**, which comes
    /// after it: at each mark before `to`, back to `from` itself, all marks right after it have the
    /// same tokens. Advice.
    pub(crate) fn only_way_to(&self, from: u32, to: u32) -> (b: bool) {
        let mut at = to as usize;
        let mut left = self.nodes.numbers();
        while left > 0
            decreases left,
        {
            if at == from as usize {
                return self.nodes.mark(at).is_some();
            }
            let Some(b) = self.nodes.before(at) else {
                return false;
            };
            if !self.nodes.no_divergence_after(b) {
                return false;
            }
            at = b;
            left -= 1;
        }
        false
    }

    /// Whether all marks right after mark `n` have the same tokens. Advice.
    pub(crate) fn no_divergence_after(&self, n: u32) -> (b: bool) {
        self.nodes.no_divergence_after(n as usize)
    }

    /// The next mark with the same tokens as mark `n`. Advice.
    pub(crate) fn next_equal(&self, n: u32) -> (e: Option<u32>) {
        let e = self.nodes.next_equal(n as usize)?;
        let m = self.nodes.mark(e)?;
        Some(m.page(0))
    }

    /// The bytes of a page's tokens.
    pub(crate) fn bytes(&self) -> (n: usize)
        requires
            self.right(),
        ensures
            n == self.page_len() && n > 0,
    {
        self.nodes.page_bytes()
    }

    /// **What holds of a mark**, and its pages in the maps.
    pub(crate) proof fn lemma_mark(&self, n: int)
        requires
            self.right() && self.marks().contains_key(n),
        ensures
            ({
                let x = self.marks()[n];
                &&& x.mark.stands_for(self.sid(), x.tokens) && x.mark.numbered() == n
                    && x.mark.page_in(0) == n
                &&& 0 < self.page_len() <= x.tokens.len() && x.tokens.len() % self.page_len() == 0
                &&& match x.before {
                    None => x.tokens.len() == self.page_len(),
                    Some(b) => self.marks().contains_key(b) && self.marks()[b].tokens
                        == x.tokens.subrange(0, x.tokens.len() - self.page_len()),
                }
                &&& forall|e: int|
                    #![trigger self.pages(e)]
                    #![trigger x.mark.page_in(e)]
                    0 <= e < self.count() ==> self.pages(e).contains_key(x.mark.page_in(e))
                        && self.pages(e)[x.mark.page_in(e)] == entry(self.marks(), n, e) && 0
                        <= x.mark.page_in(e) < numbers()
            }),
    {
        self.nodes.lemma_stood(n);
        let c = self.marks();
        c[n].mark.lemma_number();
        assert forall|e: int|
            #![trigger self.pages(e)]
            #![trigger c[n].mark.page_in(e)]
            0 <= e < self.count() implies self.pages(e).contains_key(c[n].mark.page_in(e))
            && self.pages(e)[c[n].mark.page_in(e)] == entry(c, n, e) && 0 <= c[n].mark.page_in(e)
            < numbers() by {
            lemma_in_pages(c, self.stores@, e, n);
        }
    }

    /// A page has at least one byte.
    pub(crate) proof fn lemma_len(&self)
        requires
            self.right(),
        ensures
            self.page_len() > 0,
    {
    }

    /// The mark to which a page of the map belongs.
    pub(crate) proof fn lemma_page_mark(&self, e: int, p: int) -> (n: int)
        requires
            self.right() && 0 <= e < self.count() && self.pages(e).contains_key(p),
        ensures
            self.marks().contains_key(n) && self.marks()[n].mark.page_in(e) == p,
    {
        lemma_of_pages(self.marks(), self.stores@, e, p)
    }

    /// A page belongs to one mark.
    pub(crate) proof fn lemma_one_place(&self, n: int, k: int, e: int)
        requires
            self.right() && 0 <= e < self.count(),
            self.marks().contains_key(n) && self.marks().contains_key(k)
                && self.marks()[n].mark.page_in(e) == self.marks()[k].mark.page_in(e),
        ensures
            n == k,
    {
        assert(one_page(self.marks(), e));
        reveal(one_page);
    }

    /// The marks that stayed are unchanged.
    pub(crate) proof fn lemma_stayed(&self, was: &Self)
        requires
            self.went_from(was),
        ensures
            forall|n: int| #[trigger]
                self.marks().contains_key(n) ==> was.marks().contains_key(n) && self.marks()[n]
                    == was.marks()[n],
    {
        reveal(marks_went);
        let (a, b) = (was.marks(), self.marks());
        assert(b.submap_of(a));
        assert forall|n: int| #[trigger] b.contains_key(n) implies a.contains_key(n) && b[n]
            == a[n] by {
            assert(b.dom().contains(n));
            assert(a.dom().contains(n));
        }
    }

    /// The pages of store `e` that stayed are unchanged.
    pub(crate) proof fn lemma_part_of(&self, was: &Self, e: int)
        requires
            self.went_from(was) && 0 <= e < self.count(),
        ensures
            is_subset_unchanged(self.pages(e), was.pages(e)),
    {
        reveal(marks_went);
        lemma_placed(&self.nodes);
        lemma_part(was.marks(), self.marks(), self.stores@);
    }
}

} // verus!
#[cfg(test)]
#[path = "pages_tests.rs"]
mod tests;
