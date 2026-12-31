//! **What the prefix cache has, as the pool and the units see it** (`cached_right`). The cache's
//! tree knows which page follows which. The pool knows only that the cache holds a page, and the
//! units only that a state is the cache's. Here the three are tied together: the cache holds the
//! pages of its tree and no others, and a state is the cache's only for one of them.
//!
//! Whoever takes a page out of the tree also has to tell the page pool and the state units, or the
//! three no longer agree. [`invalidate`] does so for the pages of a request that had a fault:
//! **these pages leave the cache, and with them every page that follows one of them and the state
//! after each** (`out_of_reach`).
#[cfg(verus_keep_ghost)]
use crate::held::{lemma_let_go, names, moves_on, rises, pass_positions_stay, holder_unaffected};
#[cfg(verus_keep_ghost)]
use crate::pool::cache_holder;
use crate::pool::PagePool;
use crate::units::RecurrentStatePool;
use vstd::prelude::*;

verus! {

/// A page of the prefix cache.
pub ghost struct CachedPage {
    /// The page before it. `None`: it is the first one of its token sequence.
    pub parent_page: Option<int>,
    /// The step whose state is kept with it.
    pub state_step: Option<nat>,
}

/// The pages of the prefix cache, by their numbers in the pool.
pub type CachedPages = Map<int, CachedPage>;

/// The page before each one is there too.
#[verifier::opaque]
pub open spec fn rooted(c: CachedPages) -> bool {
    forall|p: int| #[trigger]
        c.contains_key(p) ==> (c[p].parent_page matches Some(q) ==> c.contains_key(q))
}

/// Page `p` lies `n` pages after page `q`.
// verus-lint: allow(no-new-open-spec): the proof goes down it page by page
pub open spec fn is_descendant_at(c: CachedPages, p: int, q: int, n: nat) -> bool
    decreases n,
{
    if n == 0 {
        p == q
    } else {
        c.contains_key(p) && (c[p].parent_page matches Some(b) && is_descendant_at(
            c,
            b,
            q,
            (n - 1) as nat,
        ))
    }
}

/// `b` has only pages of `a`, each as it was there.
#[verifier::opaque]
pub open spec fn is_subset_unchanged(b: CachedPages, a: CachedPages) -> bool {
    forall|p: int| #[trigger] b.contains_key(p) ==> a.contains_key(p) && b[p] == a[p]
}

/// No two pages have the same state.
#[verifier::opaque]
pub open spec fn states_distinct(c: CachedPages) -> bool {
    forall|p: int, q: int| #[trigger]
        c.contains_key(p) && #[trigger] c.contains_key(q) && p != q && c[p].state_step is Some
            ==> c[p].state_step != c[q].state_step
}

/// **Pages came and went, and none changed**: a page that `a` and `b` both have is the same in
/// both, and a new page brings no state that a page of `a` had.
#[verifier::opaque]
pub open spec fn pages_never_change(a: CachedPages, b: CachedPages) -> bool {
    &&& forall|p: int| #[trigger] b.contains_key(p) && a.contains_key(p) ==> b[p] == a[p]
    &&& forall|p: int, q: int| #[trigger]
        b.contains_key(p) && !a.contains_key(p) && #[trigger] a.contains_key(q)
            && a[q].state_step is Some ==> b[p].state_step != a[q].state_step
}

/// **When a page leaves, every page after it leaves too**, if each page has the one before it and
/// none changed.
pub proof fn lemma_no_descendant_left(a: CachedPages, b: CachedPages, p: int, q: int, n: nat)
    requires
        rooted(a) && rooted(b) && pages_never_change(a, b),
        a.contains_key(p) && !b.contains_key(q),
        is_descendant_at(a, p, q, n),
    ensures
        !b.contains_key(p),
    decreases n,
{
    reveal(pages_never_change);
    reveal(rooted);
    if n > 0 && b.contains_key(p) {
        let before = a[p].parent_page->0;
        assert(b[p] == a[p]);
        lemma_no_descendant_left(a, b, before, q, (n - 1) as nat);
    }
}

/// A page that left the tree, and the state that was kept with it.
pub struct EvictedPage {
    /// Its number in the pool.
    pub page: u32,
    /// The step whose state it was.
    pub state_step: Option<u64>,
}

/// The entry `g` says what `a` has of its page.
// verus-lint: allow(no-new-open-spec): one entry read beside one page
pub open spec fn eviction_entry_ok(a: CachedPages, g: EvictedPage) -> bool {
    a.contains_key(g.page as int) && a[g.page as int].state_step == (match g.state_step {
        Some(s) => Some(s as nat),
        None => None,
    })
}

/// Page `p` is in the list.
#[verifier::opaque]
pub open spec fn is_evicted(gone: Seq<EvictedPage>, p: int) -> bool {
    exists|i: int| 0 <= i < gone.len() && (#[trigger] gone[i]).page == p
}

/// **The tree went from `a` to `b`, and `gone` are the pages that left**, each once.
#[verifier::opaque]
pub open spec fn cache_after_eviction(
    a: CachedPages,
    b: CachedPages,
    gone: Seq<EvictedPage>,
) -> bool {
    &&& rooted(b) && is_subset_unchanged(b, a)
    &&& forall|i: int|
        0 <= i < gone.len() ==> eviction_entry_ok(a, #[trigger] gone[i]) && !b.contains_key(
            gone[i].page as int,
        )
    &&& forall|i: int, j: int|
        0 <= i < j < gone.len() ==> (#[trigger] gone[i]).page != (#[trigger] gone[j]).page
    &&& forall|p: int| #[trigger] a.contains_key(p) && !b.contains_key(p) ==> is_evicted(gone, p)
}

/// What a caller needs of `cache_after_eviction`: the new tree is right, and has only pages of the
/// old one.
pub proof fn lemma_went(a: CachedPages, b: CachedPages, gone: Seq<EvictedPage>)
    requires
        cache_after_eviction(a, b, gone),
    ensures
        rooted(b) && is_subset_unchanged(b, a),
        forall|p: int| #[trigger] b.contains_key(p) ==> a.contains_key(p) && b[p] == a[p],
{
    reveal(cache_after_eviction);
    reveal(is_subset_unchanged);
}

/// A page of `c` has the state after step `n`.
#[verifier::opaque]
pub open spec fn state_is_there(c: CachedPages, n: nat) -> bool {
    exists|p: int| #[trigger] c.contains_key(p) && c[p].state_step == Some(n)
}

/// **The pool's half of the tie**: the cache holds the pages of its tree and no others.
#[verifier::opaque]
pub open spec fn pool_right(pool: PagePool, c: CachedPages) -> bool {
    &&& rooted(c)
    &&& forall|p: int| #[trigger] c.contains_key(p) ==> 0 <= p < pool.pages()
    &&& forall|p: int|
        0 <= p < pool.pages() ==> #[trigger] pool.owner(p).holders().contains(cache_holder())
            == c.contains_key(p)
}

/// **The units' half**: a state is the cache's only for a page of the tree, and for one page only.
/// A state that a request left and that no page leads to is that request's, and goes with it.
#[verifier::opaque]
pub open spec fn states_right(units: RecurrentStatePool, c: CachedPages) -> bool {
    &&& states_distinct(c)
    &&& forall|n: nat| #[trigger] units.claimed(n) ==> state_is_there(c, n)
}

/// **The tie.**
// verus-lint: allow(no-new-open-spec): two sentences of one tie
pub open spec fn cached_right(pool: PagePool, units: RecurrentStatePool, c: CachedPages) -> bool {
    pool_right(pool, c) && states_right(units, c)
}

/// **Nobody can begin after page `p` as it was in `c`**: the cache does not hold it, and has no
/// state for it.
// verus-lint: allow(no-new-open-spec): what a withdrawal promises for one page
pub open spec fn out_of_reach(
    pool: PagePool,
    units: RecurrentStatePool,
    c: CachedPages,
    p: int,
) -> bool {
    &&& !pool.owner(p).holders().contains(cache_holder())
    &&& c[p].state_step matches Some(s) ==> !units.offers(s)
}

/// **A page comes into the cache**, and `e` is what the tree has of it: the page before it is
/// there, and its state is no other page's. The pool holds it for the cache ([`PagePool::keep`]),
/// and the units have its recurrent state as the cache's
/// ([`RecurrentStatePool::claim_state_for_cache`]).
pub proof fn lemma_page_comes(
    pool: PagePool,
    units: RecurrentStatePool,
    c: CachedPages,
    now: PagePool,
    then: RecurrentStatePool,
    p: int,
    e: CachedPage,
)
    requires
        cached_right(pool, units, c),
        0 <= p < pool.pages() && !pool.owner(p).holders().contains(cache_holder()),
        now.unchanged_except(pool, p) && now.owner(p).holders().contains(cache_holder()),
        e.parent_page matches Some(q) ==> 0 <= q < pool.pages() && pool.owner(q).holders().contains(
            cache_holder(),
        ),
        e.state_step is Some ==> forall|q: int| #[trigger]
            c.contains_key(q) ==> c[q].state_step != e.state_step,
        forall|n: nat| #[trigger] then.claimed(n) ==> units.claimed(n) || e.state_step == Some(n),
    ensures
        !c.contains_key(p),
        cached_right(now, then, c.insert(p, e)),
        pages_never_change(c, c.insert(p, e)),
{
    reveal(PagePool::unchanged_except);
    reveal(pages_never_change);
    reveal(state_is_there);
    reveal(names);
    reveal(states_distinct);
    reveal(moves_on);
    reveal(pass_positions_stay);
    reveal(rooted);
    reveal(pool_right);
    reveal(states_right);
    let d = c.insert(p, e);
    assert forall|q: int| 0 <= q < now.pages() implies #[trigger] now.owner(q).holders().contains(
        cache_holder(),
    ) == d.contains_key(q) by {
        if q != p {
            assert(now.owner(q) == pool.owner(q));
        }
    }
    assert forall|n: nat| #[trigger] then.claimed(n) implies state_is_there(d, n) by {
        if e.state_step == Some(n) {
            assert(d.contains_key(p));
        } else {
            let q = choose|q: int| #[trigger] c.contains_key(q) && c[q].state_step == Some(n);
            assert(d.contains_key(q));
        }
    }
}

/// The prefix cache's tree, as far as the pages go.
pub trait PrefixPages: Sized {
    /// It is right.
    spec fn inv(&self) -> bool;

    /// Its pages.
    spec fn cached(&self) -> CachedPages;

    /// Takes the pages of `list` out of the tree, and every page after one of them. `gone`: all
    /// that left. A page of `list` that the tree does not have is skipped.
    fn invalidate(&mut self, list: &[u32], gone: &mut Vec<EvictedPage>)
        requires
            old(self).inv(),
            old(gone)@.len() == 0,
        ensures
            final(self).inv(),
            cache_after_eviction(old(self).cached(), final(self).cached(), final(gone)@),
            forall|i: int|
                0 <= i < list@.len() ==> !final(self).cached().contains_key(
                    #[trigger] list@[i] as int,
                ),
    ;
}

/// Where page `p` stands among those that left.
proof fn lemma_gone_at(gone: Seq<EvictedPage>, p: int) -> (j: int)
    requires
        is_evicted(gone, p),
    ensures
        0 <= j < gone.len() && gone[j].page == p,
{
    reveal(is_evicted);
    choose|j: int| 0 <= j < gone.len() && (#[trigger] gone[j]).page == p
}

/// The page that leads to the state after step `n`.
proof fn lemma_led(c: CachedPages, n: nat) -> (p: int)
    requires
        state_is_there(c, n),
    ensures
        c.contains_key(p) && c[p].state_step == Some(n),
{
    reveal(state_is_there);
    choose|p: int| #[trigger] c.contains_key(p) && c[p].state_step == Some(n)
}

/// **Tells the pool of every page that left the tree**, so that its half of the tie holds for the
/// new tree. No request's page moved.
pub fn release_evicted_pages(
    pool: &mut PagePool,
    gone: &[EvictedPage],
    Ghost(a): Ghost<CachedPages>,
    Ghost(b): Ghost<CachedPages>,
)
    requires
        old(pool).inv() && pool_right(*old(pool), a),
        cache_after_eviction(a, b, gone@),
    ensures
        final(pool).inv() && pool_right(*final(pool), b),
        forall|holder: int|
            holder >= 0 ==> #[trigger] holder_unaffected(*old(pool), *final(pool), holder),
        final(pool).last_launched_invocation() == old(pool).last_launched_invocation()
            && final(pool).last_finished_invocation() == old(pool).last_finished_invocation()
            && rises(*old(pool), *final(pool)),
{
    proof {
        reveal(PagePool::unchanged_except);
        reveal(is_evicted);
        reveal(names);
        reveal(is_subset_unchanged);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(rooted);
        reveal(holder_unaffected);
        reveal(cache_after_eviction);
    }
    let ghost (was, list) = (*pool, gone@);
    let mut i: usize = 0;
    proof {
        reveal(pool_right);
        assert(list.take(0) =~= Seq::empty());
    }
    while i < gone.len()
        invariant
            i <= gone@.len() && gone@ == list,
            pool.inv() && pool.pages() == was.pages(),
            cache_after_eviction(a, b, list),
            forall|p: int| #[trigger] a.contains_key(p) ==> 0 <= p < was.pages(),
            forall|p: int|
                0 <= p < pool.pages() ==> #[trigger] pool.owner(p).holders().contains(
                    cache_holder(),
                ) == (a.contains_key(p) && !is_evicted(list.take(i as int), p)),
            forall|holder: int| holder >= 0 ==> #[trigger] holder_unaffected(was, *pool, holder),
            pool.last_launched_invocation() == was.last_launched_invocation()
                && pool.last_finished_invocation() == was.last_finished_invocation() && rises(
                was,
                *pool,
            ),
        decreases gone@.len() - i,
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(is_evicted);
            reveal(names);
            reveal(is_subset_unchanged);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(rooted);
            reveal(holder_unaffected);
            reveal(cache_after_eviction);
        }
        let page = gone[i].page;
        let ghost now = *pool;
        proof {
            assert(eviction_entry_ok(a, list[i as int]));
            assert(!is_evicted(list.take(i as int), page as int)) by {
                assert forall|j: int| 0 <= j < i implies (#[trigger] list.take(i as int)[j]).page
                    != page by {
                    assert(list[j].page != list[i as int].page);
                }
            }
        }
        let there = pool.uncache(page);
        proof {
            // The tree promises this of its list. For a tree that nobody verified the pool checks
            // it itself.
            assert(there);
            lemma_let_go(now, *pool, page as int, cache_holder());
            lemma_one_evicted(now, *pool, a, list, i as int);
            assert forall|holder: int| holder >= 0 implies #[trigger] holder_unaffected(
                was,
                *pool,
                holder,
            ) by {
                assert(holder_unaffected(was, now, holder) && holder_unaffected(
                    now,
                    *pool,
                    holder,
                ));
            }
        }
        i += 1;
    }
    proof {
        assert(list.take(list.len() as int) =~= list);
        assert forall|p: int| 0 <= p < pool.pages() implies #[trigger] pool.owner(
            p,
        ).holders().contains(cache_holder()) == b.contains_key(p) by {
            if b.contains_key(p) && is_evicted(list, p) {
                let j = lemma_gone_at(list, p);
                assert(!b.contains_key(list[j].page as int));
            }
        }
    }
}

/// **Tells the units of every page that left the tree**: the state after it goes, and their half of
/// the tie holds for the new tree. No request slot's words moved.
pub fn release_evicted_states(
    units: &mut RecurrentStatePool,
    gone: &[EvictedPage],
    Ghost(a): Ghost<CachedPages>,
    Ghost(b): Ghost<CachedPages>,
)
    requires
        old(units).inv() && states_right(*old(units), a),
        cache_after_eviction(a, b, gone@),
    ensures
        final(units).inv() && states_right(*final(units), b),
        forall|p: int| #[trigger]
            a.contains_key(p) && !b.contains_key(p) ==> (a[p].state_step matches Some(s)
                ==> !final(units).offers(s)),
        final(units).unchanged_except(*old(units), -1) && final(units).no_state_new(
            *old(units),
            -1,
        ),
        final(units).launched() == old(units).launched() && final(units).ended() == old(
            units,
        ).ended(),
{
    proof {
        reveal(PagePool::unchanged_except);
        reveal(is_evicted);
        reveal(state_is_there);
        reveal(names);
        reveal(states_distinct);
        reveal(is_subset_unchanged);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(rooted);
        reveal(cache_after_eviction);
    }
    let ghost had = *units;
    let mut i: usize = 0;
    proof {
        reveal(states_right);
        units.lemma_itself(-1);
    }
    while i < gone.len()
        invariant
            i <= gone@.len(),
            units.inv() && units.unchanged_except(had, -1) && units.no_state_new(had, -1),
            forall|j: int|
                0 <= j < i ==> ((#[trigger] gone@[j]).state_step matches Some(s) ==> !units.offers(
                    s as nat,
                )),
            forall|n: nat| #[trigger] units.claimed(n) ==> state_is_there(a, n),
            units.launched() == had.launched() && units.ended() == had.ended(),
        decreases gone@.len() - i,
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(is_evicted);
            reveal(state_is_there);
            reveal(names);
            reveal(states_distinct);
            reveal(is_subset_unchanged);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(rooted);
            reveal(cache_after_eviction);
        }
        let ghost held = *units;
        if let Some(s) = gone[i].state_step {
            units.withdraw_state(s);
        }
        proof {
            lemma_but_on(had, held, *units);
        }
        i += 1;
    }
    proof {
        assert forall|n: nat| #[trigger] units.claimed(n) implies state_is_there(b, n) by {
            units.lemma_whose(n);
            let p = lemma_led(a, n);
            if !b.contains_key(p) {
                let j = lemma_gone_at(gone@, p);
                assert(eviction_entry_ok(a, gone@[j]));
            }
        }
        assert forall|p: int| #[trigger] a.contains_key(p) && !b.contains_key(p) implies (
        a[p].state_step matches Some(s) ==> !units.offers(s)) by {
            let j = lemma_gone_at(gone@, p);
            assert(eviction_entry_ok(a, gone@[j]));
        }
        assert(states_distinct(b)) by {
            assert forall|p: int, q: int| #[trigger]
                b.contains_key(p) && #[trigger] b.contains_key(q) && p != q
                    && b[p].state_step is Some implies b[p].state_step != b[q].state_step by {
                assert(a.contains_key(p) && a.contains_key(q));
            }
        }
    }
}

/// No request slot moved in either of two moves, so none did in both.
proof fn lemma_but_on(a: RecurrentStatePool, b: RecurrentStatePool, c: RecurrentStatePool)
    requires
        b.unchanged_except(a, -1) && b.no_state_new(a, -1),
        c == b || c.unchanged_except(b, -1) && c.no_state_new(b, -1),
    ensures
        c.unchanged_except(a, -1) && c.no_state_new(a, -1),
{
    if c != b {
        c.lemma_but_twice(b, a, -1);
        reveal(RecurrentStatePool::unchanged_except);
        c.lemma_no_state_twice(b, a);
    }
}

/// One more entry of the list is evicted: the cache holds its page no more, and every other page as
/// before.
proof fn lemma_one_evicted(
    now: PagePool,
    then: PagePool,
    a: CachedPages,
    list: Seq<EvictedPage>,
    i: int,
)
    requires
        0 <= i < list.len(),
        now.pages() == then.pages(),
        then.unchanged_except(now, list[i].page as int),
        !then.owner(list[i].page as int).holders().contains(cache_holder()),
        forall|p: int|
            0 <= p < now.pages() ==> #[trigger] now.owner(p).holders().contains(cache_holder()) == (
            a.contains_key(p) && !is_evicted(list.take(i), p)),
    ensures
        forall|p: int|
            0 <= p < then.pages() ==> #[trigger] then.owner(p).holders().contains(cache_holder())
                == (a.contains_key(p) && !is_evicted(list.take(i + 1), p)),
{
    reveal(PagePool::unchanged_except);
    reveal(is_evicted);
    reveal(names);
    reveal(moves_on);
    reveal(pass_positions_stay);
    let (l, m) = (list.take(i), list.take(i + 1));
    assert forall|p: int| 0 <= p < then.pages() implies #[trigger] then.owner(p).holders().contains(
        cache_holder(),
    ) == (a.contains_key(p) && !is_evicted(m, p)) by {
        if p == list[i].page {
            assert(m[i].page == p);
        } else {
            assert(then.owner(p) == now.owner(p));
            if is_evicted(l, p) {
                let j = choose|j: int| 0 <= j < l.len() && (#[trigger] l[j]).page == p;
                assert(m[j].page == p);
            }
            if is_evicted(m, p) {
                let j = choose|j: int| 0 <= j < m.len() && (#[trigger] m[j]).page == p;
                assert(l[j].page == p);
            }
        }
    }
}

/// **After a fault of a request nobody can find the pages in its list any more**, nor any page
/// after one of them, nor the state after such a page. `list`: every page that the request holds,
/// including those that it only read. Requests that read one of them go on, and the request keeps
/// what it held. `gone` is a work list: empty before and after.
pub fn invalidate<C: PrefixPages>(
    c: &mut C,
    pool: &mut PagePool,
    units: &mut RecurrentStatePool,
    list: &[u32],
    gone: &mut Vec<EvictedPage>,
)
    requires
        old(c).inv() && old(pool).inv() && old(units).inv(),
        cached_right(*old(pool), *old(units), old(c).cached()),
        old(gone)@.len() == 0,
    ensures
        final(c).inv() && final(pool).inv() && final(units).inv(),
        cached_right(*final(pool), *final(units), final(c).cached()),
        pages_never_change(old(c).cached(), final(c).cached()),
        forall|i: int|
            0 <= i < list@.len() ==> !final(c).cached().contains_key(#[trigger] list@[i] as int),
        final(gone)@.len() == 0,
        forall|i: int, p: int, n: nat|
            0 <= i < list@.len() && #[trigger] is_descendant_at(
                old(c).cached(),
                p,
                #[trigger] list@[i] as int,
                n,
            ) && old(c).cached().contains_key(p) ==> out_of_reach(
                *final(pool),
                *final(units),
                old(c).cached(),
                p,
            ),
        forall|holder: int|
            holder >= 0 ==> #[trigger] holder_unaffected(*old(pool), *final(pool), holder),
        final(units).unchanged_except(*old(units), -1),
        final(pool).last_launched_invocation() == old(pool).last_launched_invocation()
            && final(pool).last_finished_invocation() == old(pool).last_finished_invocation(),
        final(units).launched() == old(units).launched() && final(units).ended() == old(
            units,
        ).ended(),
{
    proof {
        reveal(PagePool::unchanged_except);
        reveal(pages_never_change);
        reveal(is_evicted);
        reveal(state_is_there);
        reveal(names);
        reveal(states_distinct);
        reveal(is_subset_unchanged);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(rooted);
        reveal(holder_unaffected);
        reveal(cache_after_eviction);
    }
    let ghost a = c.cached();
    c.invalidate(list, gone);
    let ghost b = c.cached();
    proof {
        reveal(pool_right);
        reveal(states_right);
        assert forall|i: int, p: int, n: nat|
            0 <= i < list@.len() && #[trigger] is_descendant_at(a, p, #[trigger] list@[i] as int, n)
                && a.contains_key(p) implies !b.contains_key(p) by {
            lemma_no_descendant_left(a, b, p, list@[i] as int, n);
        }
    }
    release_evicted_pages(pool, gone.as_slice(), Ghost(a), Ghost(b));
    release_evicted_states(units, gone.as_slice(), Ghost(a), Ghost(b));
    gone.clear();
    proof {
        reveal(pool_right);
    }
}

} // verus!
