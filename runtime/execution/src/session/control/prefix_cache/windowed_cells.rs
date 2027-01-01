//! **What the windowed pages of the prefix cache contain** (`windowed_pages_kept`): a mark's page
//! in a windowed store holds the last steps of that mark's chain, as many as a page has. So a
//! request that resumes after a mark finds there what its own steps would have written
//! (`lemma_windowed_begin`): each page of its list belongs to a mark on its way, and the marks on
//! one way share one chain.
//!
//! The same changes keep this as for the first store's pages (`cells.rs`): a change of a request
//! slot does not touch the cache's pages, a mark that is removed takes no other's page with it, and
//! a page that is added was full of a request slot's steps.
#[cfg(verus_keep_ghost)]
use super::super::marks::{marks_subset, lemma_way_to, path_page, way_to};
#[cfg(verus_keep_ghost)]
use super::super::marks::PrefixMarks;
#[cfg(verus_keep_ghost)]
use super::cells::{cells_kept, lemma_cells_begin, pages_to};
#[cfg(verus_keep_ghost)]
use super::windowed_pages::window_page_count;
#[cfg(verus_keep_ghost)]
use super::windowed_pages::WindowedPages;
#[cfg(verus_keep_ghost)]
use super::windowed_pools::windowed_pools;
#[cfg(verus_keep_ghost)]
use super::windowed::fewer;
#[cfg(verus_keep_ghost)]
use super::way_pages;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::shared::{all_cached, cached_cells_stay};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::pool_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::{
    cell_of, has_cells, lemma_chain_goes_on, lemma_first_pages, lemma_no_cells, lemma_page_joins,
    lemma_pages_leave, window_cells, PagedChain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{input_edge, lemma_chains_agree, StepSchema};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_distributive_add_other_way};
use vstd::prelude::*;

verus! {

/// Page `p` of store `e` holds the last steps of `chain`, as many as a page has.
#[verifier::opaque]
pub open spec fn page_holds_chain_end(
    held: CellContents,
    e: int,
    size: int,
    p: u32,
    chain: Seq<StepId>,
) -> bool {
    0 < size <= chain.len() && has_cells(
        held,
        e,
        size,
        seq![p],
        chain.skip(chain.len() - size),
        size,
    )
}

/// The page of mark `n` in windowed store `i` holds the last steps of its chain, if the mark has
/// one.
#[verifier::opaque]
pub open spec fn windowed_page_holds<C: PrefixMarks>(
    t: WindowedPages,
    c: C,
    x: RequestSlotPages,
    n: int,
    i: int,
) -> bool {
    let e = c.stores_per_mark() + i;
    t.mark_pages(n) is Some && 0 < x.sizes()[e] ==> page_holds_chain_end(
        x.log().held,
        e,
        x.sizes()[e] as int,
        t.mark_pages(n)->0[i],
        c.marks_by_page()[n].fact.chain,
    )
}

/// **Each mark's page in each windowed store holds the last steps of its chain.**
#[verifier::opaque]
pub open spec fn windowed_pages_kept<C: PrefixMarks>(
    t: WindowedPages,
    c: C,
    x: RequestSlotPages,
) -> bool {
    forall|n: int, i: int|
        c.marks_by_page().contains_key(n) && 0 <= i < t.stores() ==> #[trigger] windowed_page_holds(
            t,
            c,
            x,
            n,
            i,
        )
}

/// `windowed_pages_kept` holds trivially if no mark has a windowed page.
pub proof fn lemma_windowed_none<C: PrefixMarks>(t: WindowedPages, c: C, x: RequestSlotPages)
    requires
        forall|n: int| #[trigger] t.mark_pages(n) is None,
    ensures
        windowed_pages_kept(t, c, x),
{
    reveal(windowed_pages_kept);
    reveal(windowed_page_holds);
}

/// The windowed page of a mark is the cache's.
proof fn lemma_windowed_cached<C: PrefixMarks>(
    t: WindowedPages,
    c: C,
    x: RequestSlotPages,
    n: int,
    i: int,
)
    requires
        t.inv() && 0 <= i < t.stores() && t.mark_pages(n) is Some && windowed_pools(
            t,
            x.stores(),
            c.stores_per_mark(),
        ),
    ensures
        all_cached(x.stores().store(c.stores_per_mark() + i).pool(), seq![t.mark_pages(n)->0[i]]),
{
    t.lemma_inv();
    reveal(windowed_pools);
    reveal(pool_right);
    reveal(all_cached);
    let p = t.mark_pages(n)->0[i];
    assert(t.has(n, i, p as int));
    assert(t.cached(i).contains_key(p as int));
    assert(pool_right(x.stores().store(c.stores_per_mark() + i).pool(), t.cached(i)));
}

/// **A change of the request slots keeps `windowed_pages_kept`.**
pub proof fn lemma_windowed_stay<C: PrefixMarks>(
    t: WindowedPages,
    c: C,
    was: RequestSlotPages,
    now: RequestSlotPages,
)
    requires
        t.inv() && c.inv() && windowed_pools(t, was.stores(), c.stores_per_mark())
            && windowed_pages_kept(t, c, was) && now.keeps_cache(was) && 0 < c.stores_per_mark(),
    ensures
        windowed_pages_kept(t, c, now),
{
    reveal(windowed_pages_kept);
    reveal(RequestSlotPages::keeps_cache);
    reveal(cached_cells_stay);
    assert(was.stores().count() == c.stores_per_mark() + t.stores()) by {
        reveal(windowed_pools);
    }
    assert forall|n: int, i: int|
        c.marks_by_page().contains_key(n) && 0 <= i
            < t.stores() implies #[trigger] windowed_page_holds(t, c, now, n, i) by {
        reveal(windowed_page_holds);
        reveal(page_holds_chain_end);
        assert(windowed_page_holds(t, c, was, n, i));
        let (e, chain) = (c.stores_per_mark() + i, c.marks_by_page()[n].fact.chain);
        if t.mark_pages(n) is Some && 0 < now.sizes()[e] {
            let size = now.sizes()[e] as int;
            lemma_windowed_cached(t, c, was, n, i);
            assert(has_cells(
                now.log().held,
                e,
                size,
                seq![t.mark_pages(n)->0[i]],
                chain.skip(chain.len() - size),
                size,
            ));
        }
    }
}

/// **The remaining marks that kept their windowed pages still have the right steps in them.**
pub proof fn lemma_windowed_fewer<C: PrefixMarks>(
    t: WindowedPages,
    less: WindowedPages,
    c: C,
    d: C,
    x: RequestSlotPages,
)
    requires
        windowed_pages_kept(t, c, x) && fewer(less, t) && d.stores_per_mark()
            == c.stores_per_mark(),
        marks_subset(d.marks_by_page(), c.marks_by_page()),
    ensures
        windowed_pages_kept(less, d, x),
{
    reveal(marks_subset);
    reveal(windowed_pages_kept);
    reveal(fewer);
    assert forall|n: int, i: int|
        d.marks_by_page().contains_key(n) && 0 <= i
            < less.stores() implies #[trigger] windowed_page_holds(less, d, x, n, i) by {
        assert(c.marks_by_page().contains_key(n) && d.marks_by_page()[n] == c.marks_by_page()[n]);
        assert(windowed_page_holds(t, c, x, n, i));
        reveal(windowed_page_holds);
    }
}

/// `windowed_pages_kept` does not depend on the request slots' lists and numbers.
pub proof fn lemma_windowed_log<C: PrefixMarks>(
    t: WindowedPages,
    c: C,
    x: RequestSlotPages,
    y: RequestSlotPages,
)
    requires
        windowed_pages_kept(t, c, x) && y.log() == x.log() && y.sizes() == x.sizes(),
    ensures
        windowed_pages_kept(t, c, y),
{
    reveal(windowed_pages_kept);
    assert forall|n: int, i: int|
        c.marks_by_page().contains_key(n) && 0 <= i
            < t.stores() implies #[trigger] windowed_page_holds(t, c, y, n, i) by {
        assert(windowed_page_holds(t, c, x, n, i));
        reveal(windowed_page_holds);
    }
}

/// Page `k` of a request slot's tokens, if the slot's list in store `e` has it, holds the last
/// steps of the slot's first `k + 1` pages of steps.
pub(super) proof fn lemma_request_slot_page(x: RequestSlotPages, e: int, q: int, k: int)
    requires
        x.inv() && 0 <= e < x.stores().count() && 0 <= q < x.stores().request_slot_holders().len()
            && x.stores().request_slot_holders()[q] is Some && 0 < x.sizes()[e],
        x.first(e, q) <= k < x.first(e, q) + x.stores().store(e).list(q).len() && (k + 1)
            * x.sizes()[e] <= x.filled(e, q) <= x.chain(q).len(),
    ensures
        page_holds_chain_end(
            x.log().held,
            e,
            x.sizes()[e] as int,
            x.stores().store(e).list(q)[k - x.first(e, q)],
            x.chain(q).take((k + 1) * x.sizes()[e]),
        ),
{
    let (held, size, first, list, chain) = (
        x.log().held,
        x.sizes()[e] as int,
        x.first(e, q),
        x.stores().store(e).list(q),
        x.chain(q),
    );
    // As far as the store has the request slot's steps.
    let (at, len) = (k - first, x.filled(e, q));
    lemma_mul_is_distributive_add_other_way(size, k, 1);
    lemma_mul_inequality(0, k, size);
    x.lemma_request_slot_cells(e, q);
    lemma_pages_leave(held, PagedChain { g: e, size, list, chain, done: len }, first, at as nat);
    let (few, rest) = (list.skip(at), chain.skip(k * size));
    lemma_first_pages(held, e, size, few, rest, len - k * size, 1);
    assert(few.take(1) =~= seq![list[at]]);
    let front = chain.take((k + 1) * size);
    assert(rest.take(1 * size) =~= front.skip(front.len() - size));
    reveal(page_holds_chain_end);
}

/// **A page that was inserted with a mark**: the tree has the new mark `n`, whose chain is the
/// first `k + 1` pages of steps of request slot `q`, and the table has its windowed pages, which
/// are the slot's.
pub proof fn lemma_windowed_more<C: PrefixMarks>(
    t: WindowedPages,
    more: WindowedPages,
    c: C,
    d: C,
    x: RequestSlotPages,
    n: int,
    q: int,
    k: int,
)
    requires
        windowed_pages_kept(t, c, x) && d.inv() && 0 < d.stores_per_mark() == c.stores_per_mark()
            && x.stores().count() == c.stores_per_mark() + more.stores(),
        !c.marks_by_page().contains_key(n) && d.marks_by_page().contains_key(n) && d.marks_by_page()
            == c.marks_by_page().insert(n, d.marks_by_page()[n]),
        more.but(&t, n) && more.mark_pages(n) is Some,
        x.inv() && 0 <= q < x.stores().request_slot_holders().len()
            && x.stores().request_slot_holders()[q] is Some && 0 <= k,
        forall|i: int|
            0 <= i < more.stores() && 0 < #[trigger] x.sizes()[c.stores_per_mark() + i] ==> {
                let (e, size) = (c.stores_per_mark() + i, x.sizes()[c.stores_per_mark() + i]);
                &&& x.first(e, q) <= k < x.first(e, q) + x.stores().store(e).list(q).len() && (k
                    + 1) * size <= x.filled(e, q) <= x.chain(q).len()
                &&& d.marks_by_page()[n].fact.chain == x.chain(q).take((k + 1) * size)
                    && more.mark_pages(n)->0[i] == x.stores().store(e).list(q)[k - x.first(e, q)]
            },
    ensures
        windowed_pages_kept(more, d, x),
{
    reveal(windowed_pages_kept);
    reveal(WindowedPages::but);
    assert forall|v: int, i: int|
        d.marks_by_page().contains_key(v) && 0 <= i
            < more.stores() implies #[trigger] windowed_page_holds(more, d, x, v, i) by {
        reveal(windowed_page_holds);
        let e = c.stores_per_mark() + i;
        if v == n {
            if 0 < x.sizes()[e] {
                lemma_request_slot_page(x, e, q, k);
            }
        } else {
            assert(c.marks_by_page().contains_key(v) && d.marks_by_page()[v]
                == c.marks_by_page()[v]);
            assert(windowed_page_holds(t, c, x, v, i));
            assert(more.mark_pages(v) == t.mark_pages(v));
        }
    }
}

/// Two chains whose steps the same pages hold have the same step in each cell.
proof fn lemma_same_step(
    held: CellContents,
    size: int,
    list: Seq<u32>,
    a: Seq<StepId>,
    b: Seq<StepId>,
    at: int,
)
    requires
        has_cells(held, 0, size, list, a, at + 1) && has_cells(held, 0, size, list, b, at + 1) && 0
            <= at,
    ensures
        a[at] == b[at],
{
    reveal(has_cells);
    assert(held(cell_of(0, list, at, size)) == Some(a[at].0 as u64));
    assert(held(cell_of(0, list, at, size)) == Some(b[at].0 as u64));
}

/// **The marks on one way share one chain**: the chain of the mark at place `m` on the way to mark
/// `n` is a prefix of the chain of `n`. Both have the same page of the first store there, so the
/// same step in its last cell, and a step has one chain.
pub(super) proof fn lemma_one_chain<C: PrefixMarks>(
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    n: int,
    m: int,
)
    requires
        c.inv() && cells_kept(c, x, d, g) && 0 < c.stores_per_mark() && 0 < x.sizes()[0],
        c.marks_by_page().contains_key(n) && 1 <= m <= pages_to(c, n),
    ensures
        ({
            let (b, chain) = (way_to(c.marks_by_page(), n)[m - 1], c.marks_by_page()[n].fact.chain);
            &&& c.marks_by_page().contains_key(b) && c.marks_by_page()[b].fact.chain == chain.take(
                m * x.sizes()[0],
            )
            &&& m * x.sizes()[0] <= chain.len() == pages_to(c, n) * x.sizes()[0]
        }),
{
    let (size, held, k) = (x.sizes()[0] as int, x.log().held, pages_to(c, n));
    lemma_way_to(c, n);
    let ns = way_to(c.marks_by_page(), n);
    let b = ns[m - 1];
    assert(c.marks_by_page().contains_key(b) && way_to(c.marks_by_page(), b) == ns.take(m));
    lemma_mul_inequality(m, k, size);
    lemma_mul_inequality(1, m, size);
    lemma_cells_begin(c, x, d, g, n, 0);
    lemma_cells_begin(c, x, d, g, b, 0);
    let (long, short) = (c.marks_by_page()[n].fact.chain, c.marks_by_page()[b].fact.chain);
    let (all, few) = (way_pages(c, Some(n), k, 0), way_pages(c, Some(b), m, 0));
    assert(all.take(m) =~= few) by {
        assert forall|i: int| 0 <= i < m implies path_page(c, Some(n), i, 0) == path_page(
            c,
            Some(b),
            i,
            0,
        ) by {
            assert(ns.take(m)[i] == ns[i]);
        }
    }
    lemma_first_pages(held, 0, size, all, long, long.len() as int, m);
    let at = m * size - 1;
    lemma_same_step(held, size, few, short, long.take(m * size), at);
    assert(short[at] == long[at]);
    lemma_chains_agree(d, d, input_edge(g)->0, short, long, at);
    assert(short.take(at + 1) =~= short);
}

/// A windowed page, identified by the way that it is on.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
ghost struct OnWay {
    /// The mark at the end of the way.
    end: int,
    /// The index of the page on the way, from 0.
    at: int,
    /// The index of its store among the windowed ones.
    store: int,
}

/// The windowed page at such a place holds the steps of that place in the chain of the way's end:
/// they are the last ones of its own mark, and the marks on one way share one chain.
proof fn lemma_window_page_holds_steps<C: PrefixMarks>(
    t: WindowedPages,
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    p: OnWay,
)
    requires
        c.inv() && cells_kept(c, x, d, g) && windowed_pages_kept(t, c, x) && 0 < c.stores_per_mark()
            && 0 <= p.store < t.stores(),
        0 < x.sizes()[0] && x.sizes()[c.stores_per_mark() + p.store] == x.sizes()[0],
        c.marks_by_page().contains_key(p.end) && 0 <= p.at < pages_to(c, p.end) && t.mark_pages(
            way_pages(c, Some(p.end), pages_to(c, p.end), 0)[p.at] as int,
        ) is Some,
    ensures
        ({
            let page = t.mark_pages(
                way_pages(c, Some(p.end), pages_to(c, p.end), 0)[p.at] as int,
            )->0[p.store];
            window_cells(
                x.log().held,
                c.stores_per_mark() + p.store,
                x.sizes()[0] as int,
                p.at as nat,
                seq![page],
                c.marks_by_page()[p.end].fact.chain,
                (p.at + 1) * x.sizes()[0],
            )
        }),
{
    let (n, at, i) = (p.end, p.at, p.store);
    let (held, e, size, chain) = (
        x.log().held,
        c.stores_per_mark() + i,
        x.sizes()[0] as int,
        c.marks_by_page()[n].fact.chain,
    );
    let way = way_pages(c, Some(n), pages_to(c, n), 0);
    let b = way_to(c.marks_by_page(), n)[at];
    lemma_one_chain(c, x, d, g, n, at + 1);
    assert(way[at] as int == b) by {
        c.lemma_end(b);
        assert(path_page(c, Some(n), at, 0) == c.marks_by_page()[b].pages[0]);
    }
    let u = t.mark_pages(b)->0[i];
    assert(windowed_page_holds(t, c, x, b, i)) by {
        reveal(windowed_pages_kept);
    }
    let front = chain.take((at + 1) * size);
    assert(has_cells(held, e, size, seq![u], front.skip(front.len() - size), size)) by {
        reveal(windowed_page_holds);
        reveal(page_holds_chain_end);
    }
    lemma_mul_is_distributive_add_other_way(size, at, 1);
    lemma_mul_inequality(0, at, size);
    assert(front.len() - size == at * size);
    lemma_chain_goes_on(held, e, size, seq![u], front.skip(at * size), chain.skip(at * size), size);
}

/// The first `j` pages of such a list are the first `j - 1` and one more.
proof fn lemma_list_grows(t: WindowedPages, way: Seq<u32>, k: int, back: int, i: int, j: int)
    requires
        0 < j <= window_page_count(k, back),
    ensures
        ({
            let list = t.list_of(way, k, back, i);
            list.take(j - 1).len() == j - 1 && list.take(j) == list.take(j - 1).push(
                t.mark_pages(way[k - window_page_count(k, back) + j - 1] as int)->0[i],
            )
        }),
{
    let list = t.list_of(way, k, back, i);
    assert(list.take(j) =~= list.take(j - 1).push(list[j - 1]));
}

/// The first `j` pages of such a list hold the steps after the pages that the window has passed.
proof fn lemma_windowed_front<C: PrefixMarks>(
    t: WindowedPages,
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    n: int,
    back: int,
    i: int,
    j: int,
)
    requires
        c.inv() && cells_kept(c, x, d, g) && windowed_pages_kept(t, c, x) && 0 < c.stores_per_mark()
            && 0 <= i < t.stores(),
        0 < x.sizes()[0] && x.sizes()[c.stores_per_mark() + i] == x.sizes()[0],
        c.marks_by_page().contains_key(n) && 0 <= back,
        t.goes_on(way_pages(c, Some(n), pages_to(c, n), 0), pages_to(c, n), back) && 0 <= j
            <= window_page_count(pages_to(c, n), back),
    ensures
        ({
            let k = pages_to(c, n);
            let first = k - window_page_count(k, back);
            window_cells(
                x.log().held,
                c.stores_per_mark() + i,
                x.sizes()[0] as int,
                first as nat,
                t.list_of(way_pages(c, Some(n), k, 0), k, back, i).take(j),
                c.marks_by_page()[n].fact.chain,
                (first + j) * x.sizes()[0],
            )
        }),
    decreases j,
{
    let k = pages_to(c, n);
    let (held, e, size, first) = (
        x.log().held,
        c.stores_per_mark() + i,
        x.sizes()[0] as int,
        k - window_page_count(k, back),
    );
    let (way, chain) = (way_pages(c, Some(n), k, 0), c.marks_by_page()[n].fact.chain);
    let list = t.list_of(way, k, back, i);
    lemma_way_to(c, n);
    lemma_one_chain(c, x, d, g, n, k);
    lemma_mul_inequality(0, first, size);
    lemma_mul_inequality(first + j, k, size);
    if j == 0 {
        lemma_no_cells(held, e, size, chain.skip(first * size));
        assert(list.take(0) =~= Seq::empty());
    } else {
        lemma_windowed_front(t, c, x, d, g, n, back, i, j - 1);
        let at = first + j - 1;
        reveal(WindowedPages::goes_on);
        assert(t.mark_pages(way[at] as int) is Some);
        lemma_window_page_holds_steps(t, c, x, d, g, OnWay { end: n, at, store: i });
        let u = t.mark_pages(way[at] as int)->0[i];
        assert(window_cells(
            held,
            e,
            size,
            (first + (j - 1)) as nat,
            seq![u],
            chain,
            (at + 1) * size,
        ));
        lemma_list_grows(t, way, k, back, i, j);
        lemma_page_joins(held, e, size, first as nat, list.take(j - 1), chain, u);
    }
}

/// **What a request that resumes after mark `n` gets in the windowed stores**: the windowed pages
/// of the last marks on its way hold the steps of the chain that it resumes from, except those that
/// the window has passed.
pub proof fn lemma_windowed_begin<C: PrefixMarks>(
    t: WindowedPages,
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    n: int,
    back: int,
    i: int,
)
    requires
        c.inv() && cells_kept(c, x, d, g) && windowed_pages_kept(t, c, x) && 0 < c.stores_per_mark()
            && 0 <= i < t.stores(),
        0 < x.sizes()[0] && x.sizes()[c.stores_per_mark() + i] == x.sizes()[0],
        c.marks_by_page().contains_key(n) && 0 <= back,
        t.goes_on(way_pages(c, Some(n), pages_to(c, n), 0), pages_to(c, n), back),
    ensures
        ({
            let (chain, k) = (c.marks_by_page()[n].fact.chain, pages_to(c, n));
            let (first, list) = (
                k - window_page_count(k, back),
                t.list_of(way_pages(c, Some(n), k, 0), k, back, i),
            );
            &&& list.len() == window_page_count(k, back) && k * x.sizes()[0] == chain.len()
            &&& window_cells(
                x.log().held,
                c.stores_per_mark() + i,
                x.sizes()[0] as int,
                first as nat,
                list,
                chain,
                chain.len() as int,
            )
        }),
{
    let k = pages_to(c, n);
    let list = t.list_of(way_pages(c, Some(n), k, 0), k, back, i);
    lemma_way_to(c, n);
    lemma_one_chain(c, x, d, g, n, k);
    lemma_windowed_front(t, c, x, d, g, n, back, i, window_page_count(k, back));
    assert(list.take(window_page_count(k, back)) =~= list);
}

} // verus!
