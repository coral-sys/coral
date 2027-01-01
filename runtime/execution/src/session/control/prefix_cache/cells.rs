//! **What the pages of the prefix cache contain** (`cells_kept`): the pages on the way to a mark
//! hold exactly the steps of the mark's chain, in order. So a request that resumes after a mark
//! reads what its own steps would have written.
//!
//! Three kinds of change keep this. A change of a request slot does not touch the cache's pages
//! (`lemma_cells_stay`). A mark that is removed takes no page of the others with it
//! (`lemma_cells_fewer`). A page that is added was full of a request slot's own steps, and the page
//! before it is the tree's: both belong to one chain, since they share a step (`lemma_cells_more`).
#[cfg(verus_keep_ghost)]
use super::super::apart_rows::chain_true;
#[cfg(verus_keep_ghost)]
use super::super::marks::{
    marks_subset, has_token_ids, is_way, kept_less, kept_more, lemma_one_way, lemma_way_to, way_of,
    path_page, way_to,
};
use super::super::marks::{PrefixMarkFacts, PrefixMarks};
#[cfg(verus_keep_ghost)]
use super::{has_pages, maps, way_pages};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::shared::all_cached;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    cached::pool_right,
    request_slots::{ways::pools_right, PageToOffer},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::{
    cell_of, has_cells, lemma_first_pages, lemma_none_left, lemma_page_joins, lemma_pages_leave,
    window_cells, PagedChain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    input_edge, lemma_chain_prefix, lemma_chain_take, lemma_chain_unique, lemma_chains_agree,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{Lineage, StepFact, StepSchema};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{
        lemma_mul_equality_converse, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way,
    },
};
use vstd::prelude::*;

verus! {

/// How many pages are on the way to mark `n`, its own included.
// verus-lint: allow(no-new-open-spec): a length
pub open spec fn pages_to<C: PrefixMarks>(c: C, n: int) -> int {
    way_to(c.marks_by_page(), n).len() as int
}

/// **Store `e` has the steps of mark `n`** in the pages on the way to it. A page has one token per
/// step, of four bytes each.
#[verifier::opaque]
pub open spec fn way_holds<C: PrefixMarks>(c: C, x: RequestSlotPages, n: int, e: int) -> bool {
    let (k, chain) = (pages_to(c, n), c.marks_by_page()[n].fact.chain);
    &&& x.sizes()[e] * 4 == c.page_token_bytes() && chain.len() == k * x.sizes()[e]
    &&& has_cells(
        x.log().held,
        e,
        x.sizes()[e] as int,
        way_pages(c, Some(n), k, e),
        chain,
        chain.len() as int,
    )
}

/// Mark `n` is right: its chain is a request's in the run, up to its step, and each store that
/// keeps something from step to step holds it.
#[verifier::opaque]
pub open spec fn mark_holds<C: PrefixMarks>(
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    n: int,
) -> bool {
    let m = c.marks_by_page()[n];
    &&& chain_true(d, g, m.fact.chain) && m.fact.step == Some(m.fact.chain.last())
        && m.fact.chain.len() * 4 == m.fact.token_ids->0.len()
    &&& forall|e: int|
        0 <= e < c.stores_per_mark() && 0 < #[trigger] x.sizes()[e] ==> way_holds(c, x, n, e)
}

/// **The pages on the way to every mark hold the steps of its chain.** Two marks with equal tokens
/// have separate chains and separate ways.
#[verifier::opaque]
pub open spec fn cells_kept<C: PrefixMarks>(
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
) -> bool {
    forall|n: int| #[trigger] c.marks_by_page().contains_key(n) ==> mark_holds(c, x, d, g, n)
}

/// **The run confirms the chain of every mark, wherever its page is**: it is a request's, up to the
/// mark's step, a token has four bytes, and the step took in exactly the mark's tokens.
#[verifier::opaque]
pub open spec fn chains_true<C: PrefixMarks>(c: C, line: Lineage) -> bool {
    forall|f: StepFact| #[trigger] c.kept(f) ==> chain_matches_lineage(line, f)
}

/// The same for the facts of one mark.
// verus-lint: allow(no-new-open-spec): four tokens of one step
pub open spec fn chain_matches_lineage(line: Lineage, f: StepFact) -> bool {
    chain_true(line.step_graph(), line.schema(), f.chain) && f.step == Some(f.chain.last())
        && f.token_ids is Some && f.chain.len() * 4 == f.token_ids->0.len() && line.says(
        f.chain.last().0,
        f.token_ids->0,
    )
}

/// `chains_true` holds for a tree with the same marks or fewer.
pub proof fn lemma_chains_less<C: PrefixMarks>(c: C, less: C, line: Lineage)
    requires
        chains_true(c, line) && kept_less(less, c),
    ensures
        chains_true(less, line),
{
    reveal(marks_subset);
    reveal(kept_less);
    reveal(chains_true);
}

/// `chains_true` still holds after the run has grown.
pub proof fn lemma_chains_later<C: PrefixMarks>(c: C, was: Lineage, now: Lineage)
    requires
        chains_true(c, was) && now.is_later_lineage_of(was),
    ensures
        chains_true(c, now),
{
    reveal(chains_true);
    reveal(Lineage::is_later_lineage_of);
    assert forall|f: StepFact| #[trigger] c.kept(f) implies chain_matches_lineage(now, f) by {
        assert(chain_matches_lineage(was, f));
        lemma_chain_prefix(
            was.step_graph(),
            now.step_graph(),
            f.chain.last(),
            input_edge(was.schema())->0,
            f.chain,
        );
        Lineage::lemma_says_later(was, now, f.chain.last().0, f.token_ids->0);
    }
}

/// `chains_true` holds with one more mark, if it holds for that mark.
pub proof fn lemma_chains_more<C: PrefixMarks>(c: C, more: C, line: Lineage, fact: StepFact)
    requires
        chains_true(c, line) && kept_more(more, c, fact) && chain_matches_lineage(line, fact),
    ensures
        chains_true(more, line),
{
    reveal(kept_more);
    reveal(chains_true);
}

/// `chains_true` for a mark with the facts `f`.
pub proof fn lemma_chain_there<C: PrefixMarks>(c: C, line: Lineage, f: StepFact)
    requires
        chains_true(c, line) && c.kept(f),
    ensures
        chain_matches_lineage(line, f),
{
    reveal(chains_true);
}

/// **The way to a mark does not depend on other marks**: the way to mark `n` is the same in both
/// trees if each mark of the smaller one is in the larger, unchanged.
pub proof fn lemma_way_stays(
    few: Map<int, PrefixMarkFacts>,
    many: Map<int, PrefixMarkFacts>,
    n: int,
)
    requires
        marks_subset(few, many) && few.contains_key(n) && is_way(few, way_to(few, n)),
    ensures
        way_to(many, n) == way_to(few, n),
    decreases few[n].fact.token_ids->0.len(),
{
    reveal(marks_subset);
    reveal_with_fuel(way_to, 2);
    let ns = way_to(few, n);
    assert(many[n] == few[n]);
    if let Some(b) = few[n].before {
        if few[b].fact.token_ids->0.len() < few[n].fact.token_ids->0.len() {
            let short = way_to(few, b);
            assert(ns == short.push(n) && short.len() > 0 && short.last() == b);
            assert(few.contains_key(b) && is_way(few, short)) by {
                reveal(is_way);
                assert(few.contains_key(ns[short.len() - 1]));
                assert forall|i: int| 0 <= i < short.len() implies few.contains_key(
                    #[trigger] short[i],
                ) && few[short[i]].before == (if i == 0 {
                    None
                } else {
                    Some(short[i - 1])
                }) by {
                    assert(ns[i] == short[i] && few.contains_key(ns[i]));
                    if i > 0 {
                        assert(ns[i - 1] == short[i - 1]);
                    }
                }
            }
            lemma_way_stays(few, many, b);
            assert(many[b] == few[b]);
        } else {
            // A way of one mark begins at that mark, and this one does not.
            assert(ns =~= seq![n]);
            reveal(is_way);
            assert(few[ns[0]].before is None);
        }
    }
}

/// A way can be extended by a mark that is directly after its last one, and an empty way by a mark
/// with none before it.
proof fn lemma_way_goes_on(
    c: Map<int, PrefixMarkFacts>,
    now: Map<int, PrefixMarkFacts>,
    short: Seq<int>,
    n: int,
)
    requires
        is_way(c, short) && marks_subset(c, now) && now.contains_key(n) && now[n].before == (
        if short.len() == 0 {
            None
        } else {
            Some(short.last())
        }),
    ensures
        is_way(now, short.push(n)),
{
    reveal(marks_subset);
    reveal(is_way);
    let long = short.push(n);
    assert forall|i: int| 0 <= i < long.len() implies now.contains_key(#[trigger] long[i])
        && now[long[i]].before == (if i == 0 {
        None
    } else {
        Some(long[i - 1])
    }) by {
        if i < short.len() {
            assert(long[i] == short[i] && c.contains_key(short[i]));
            if i > 0 {
                assert(long[i - 1] == short[i - 1]);
            }
        } else if i > 0 {
            assert(long[i - 1] == short.last());
        }
    }
}

/// `cells_kept` holds for an empty tree.
pub proof fn lemma_cells_none<C: PrefixMarks>(
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
)
    requires
        c.marks_by_page() == Map::<int, PrefixMarkFacts>::empty(),
    ensures
        cells_kept(c, x, d, g),
{
    reveal(cells_kept);
}

/// The tokens of a mark are whole pages, one for each mark on its way, and each of these marks ends
/// a prefix of them.
proof fn lemma_whole<C: PrefixMarks>(c: C, n: int)
    requires
        c.inv() && c.marks_by_page().contains_key(n),
    ensures
        c.page_token_bytes() > 0 && pages_to(c, n) >= 1 && pages_to(c, n) * c.page_token_bytes()
            == c.marks_by_page()[n].fact.token_ids->0.len(),
        forall|i: int|
            0 <= i < pages_to(c, n) ==> has_token_ids(
                c.marks_by_page(),
                Some(#[trigger] way_to(c.marks_by_page(), n)[i]),
                c.marks_by_page()[n].fact.token_ids->0.subrange(0, (i + 1) * c.page_token_bytes()),
            ),
{
    c.lemma_page();
    c.lemma_end(n);
    lemma_way_to(c, n);
}

/// The pages on the way to a mark are the cache's.
proof fn lemma_way_cached<C: PrefixMarks>(c: C, x: RequestSlotPages, n: int, e: int)
    requires
        c.inv() && c.marks_by_page().contains_key(n) && 0 <= e < c.stores_per_mark()
            && c.stores_per_mark() <= x.stores().count(),
        pools_right(x.stores(), maps(c)),
    ensures
        all_cached(x.stores().store(e).pool(), way_pages(c, Some(n), pages_to(c, n), e)),
{
    reveal(all_cached);
    reveal(pools_right);
    reveal(pool_right);
    lemma_whole(c, n);
    let (k, pool) = (pages_to(c, n), x.stores().store(e).pool());
    let way = way_pages(c, Some(n), k, e);
    assert(maps(c)[e] == c.cached(e) && pool_right(pool, maps(c)[e]));
    assert forall|i: int| 0 <= i < way.len() implies way[i] < pool.pages() && pool.owner(
        #[trigger] way[i] as int,
    ).holders().contains(coral_memory_pools::pool::cache_holder()) by {
        let b = way_to(c.marks_by_page(), n)[i];
        assert(c.marks_by_page().contains_key(b));
        c.lemma_end(b);
        assert(path_page(c, Some(n), i, e) == c.marks_by_page()[b].pages[e]);
        assert(c.cached(e).contains_key(way[i] as int));
    }
}

/// **A change of the request slots keeps `cells_kept`**, while the run grows: what the cache
/// depends on is unchanged ([`RequestSlotPages::keeps_cache`]).
pub proof fn lemma_cells_stay<C: PrefixMarks>(
    c: C,
    was: RequestSlotPages,
    now: RequestSlotPages,
    d: StepGraph,
    later: StepGraph,
    g: StepSchema,
)
    requires
        c.inv() && c.stores_per_mark() <= was.stores().count() && pools_right(
            was.stores(),
            maps(c),
        ),
        cells_kept(c, was, d, g) && now.keeps_cache(was),
        d.steps.is_prefix_of(later.steps),
    ensures
        cells_kept(c, now, later, g),
{
    reveal(cells_kept);
    reveal(RequestSlotPages::keeps_cache);
    reveal(coral_runtime_request_state::request_cells::shared::cached_cells_stay);
    assert forall|n: int| #[trigger] c.marks_by_page().contains_key(n) implies mark_holds(
        c,
        now,
        later,
        g,
        n,
    ) by {
        reveal(mark_holds);
        let (chain, k) = (c.marks_by_page()[n].fact.chain, pages_to(c, n));
        assert(mark_holds(c, was, d, g, n));
        lemma_chain_prefix(d, later, chain.last(), input_edge(g)->0, chain);
        assert forall|e: int|
            0 <= e < c.stores_per_mark() && 0 < #[trigger] now.sizes()[e] implies way_holds(
            c,
            now,
            n,
            e,
        ) by {
            reveal(way_holds);
            assert(way_holds(c, was, n, e));
            lemma_way_cached(c, was, n, e);
            assert(has_cells(
                now.log().held,
                e,
                now.sizes()[e] as int,
                way_pages(c, Some(n), k, e),
                chain,
                chain.len() as int,
            ));
        }
    }
}

/// **The remaining marks keep their cells**: for a tree with fewer marks, or the same ones with
/// other times.
pub proof fn lemma_cells_fewer<C: PrefixMarks>(
    c: C,
    less: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
)
    requires
        cells_kept(c, x, d, g) && less.inv() && less.stores_per_mark() == c.stores_per_mark()
            && less.page_token_bytes() == c.page_token_bytes(),
        marks_subset(less.marks_by_page(), c.marks_by_page()),
    ensures
        cells_kept(less, x, d, g),
{
    reveal(marks_subset);
    reveal(cells_kept);
    assert forall|n: int| #[trigger] less.marks_by_page().contains_key(n) implies mark_holds(
        less,
        x,
        d,
        g,
        n,
    ) by {
        reveal(mark_holds);
        assert(c.marks_by_page().contains_key(n) && less.marks_by_page()[n]
            == c.marks_by_page()[n]);
        assert(mark_holds(c, x, d, g, n));
        lemma_way_to(less, n);
        lemma_way_stays(less.marks_by_page(), c.marks_by_page(), n);
        let k = pages_to(c, n);
        assert forall|e: int|
            0 <= e < less.stores_per_mark() && 0 < #[trigger] x.sizes()[e] implies way_holds(
            less,
            x,
            n,
            e,
        ) by {
            reveal(way_holds);
            assert(way_holds(c, x, n, e));
            assert(way_pages(less, Some(n), k, e) =~= way_pages(c, Some(n), k, e)) by {
                assert forall|i: int| 0 <= i < k implies path_page(less, Some(n), i, e)
                    == path_page(c, Some(n), i, e) by {
                    assert(less.marks_by_page().contains_key(way_to(less.marks_by_page(), n)[i]));
                }
            }
        }
    }
}

/// `cells_kept` does not depend on the request slots' lists and numbers.
pub proof fn lemma_cells_log<C: PrefixMarks>(
    c: C,
    x: RequestSlotPages,
    y: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
)
    requires
        cells_kept(c, x, d, g) && y.log() == x.log() && y.sizes() == x.sizes(),
    ensures
        cells_kept(c, y, d, g),
{
    reveal(cells_kept);
    reveal(mark_holds);
    reveal(way_holds);
    assert forall|n: int| #[trigger] c.marks_by_page().contains_key(n) implies mark_holds(
        c,
        y,
        d,
        g,
        n,
    ) by {
        assert(mark_holds(c, x, d, g, n));
        assert forall|e: int|
            0 <= e < c.stores_per_mark() && 0 < #[trigger] y.sizes()[e] implies way_holds(
            c,
            y,
            n,
            e,
        ) by {
            assert(way_holds(c, x, n, e));
        }
    }
}

/// The chain of mark `n` is that of its step.
pub proof fn lemma_mark_step<C: PrefixMarks>(
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    n: int,
)
    requires
        cells_kept(c, x, d, g) && c.marks_by_page().contains_key(n),
    ensures
        ({
            let f = c.marks_by_page()[n].fact;
            chain_true(d, g, f.chain) && f.step == Some(f.chain.last()) && f.chain.len() * 4
                == f.token_ids->0.len()
        }),
{
    reveal(cells_kept);
    reveal(mark_holds);
    assert(mark_holds(c, x, d, g, n));
}

/// **What a request that resumes after mark `n` gets**: the pages on the way hold the steps of the
/// chain that the mark ends.
pub proof fn lemma_cells_begin<C: PrefixMarks>(
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    n: int,
    e: int,
)
    requires
        c.inv() && cells_kept(c, x, d, g) && 0 <= e < c.stores_per_mark() && 0 < x.sizes()[e]
            && c.marks_by_page().contains_key(n),
    ensures
        ({
            let (k, chain) = (pages_to(c, n), c.marks_by_page()[n].fact.chain);
            &&& chain_true(d, g, chain) && 1 <= k && k * x.sizes()[e] == chain.len()
            &&& has_cells(
                x.log().held,
                e,
                x.sizes()[e] as int,
                way_pages(c, Some(n), k, e),
                chain,
                chain.len() as int,
            )
        }),
{
    reveal(cells_kept);
    reveal(mark_holds);
    reveal(way_holds);
    lemma_whole(c, n);
    assert(mark_holds(c, x, d, g, n) && way_holds(c, x, n, e));
}

/// **A request slot's page that belongs to a mark is at the same place in both**: page `i` of
/// request slot `q` is the last one on the way to that mark, so the mark's chain is the slot's
/// first `i + 1` pages of steps. Both have the step in the page's last cell, and a step has one
/// chain. The first store alone shows this.
pub proof fn lemma_mark_place<C: PrefixMarks>(
    c: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    n: int,
    q: int,
    i: int,
)
    requires
        c.inv() && 0 < c.stores_per_mark() <= x.stores().count() && cells_kept(c, x, d, g)
            && c.marks_by_page().contains_key(n),
        x.inv() && 0 <= q < x.stores().request_slot_holders().len()
            && x.stores().request_slot_holders()[q] is Some && chain_true(d, g, x.chain(q)),
        x.sizes()[0] > 0 && x.sizes()[0] * 4 == c.page_token_bytes() && x.first(0, q) == 0,
        0 <= i < x.stores().store(0).list(q).len() && (i + 1) * x.sizes()[0] <= x.chain(q).len()
            && n == x.stores().store(0).list(q)[i],
    ensures
        c.marks_by_page()[n].fact.chain == x.chain(q).take((i + 1) * x.sizes()[0])
            && c.marks_by_page()[n].fact.token_ids->0.len() == (i + 1) * c.page_token_bytes()
            && pages_to(c, n) == i + 1,
{
    let (size, held, list, chain, m) = (
        x.sizes()[0] as int,
        x.log().held,
        x.stores().store(0).list(q),
        x.chain(q),
        c.marks_by_page()[n],
    );
    let (k, own) = (pages_to(c, n), m.fact.chain);
    let way = way_pages(c, Some(n), k, 0);
    c.lemma_end(n);
    lemma_whole(c, n);
    lemma_way_to(c, n);
    reveal(cells_kept);
    assert(mark_holds(c, x, d, g, n));
    reveal(mark_holds);
    assert(way_holds(c, x, n, 0));
    reveal(way_holds);
    let (a, b) = (k * size - 1, (i + 1) * size - 1);
    assert(a == (k - 1) * size + (size - 1) && b == i * size + (size - 1) && 0 <= a && 0 <= b
        < list.len() * size) by {
        lemma_mul_is_distributive_add_other_way(size, k - 1, 1);
        lemma_mul_is_distributive_add_other_way(size, i, 1);
        lemma_mul_inequality(1, k, size);
        lemma_mul_inequality(1, i + 1, size);
        lemma_mul_inequality(i + 1, list.len() as int, size);
    }
    lemma_fundamental_div_mod_converse(a, size, k - 1, size - 1);
    lemma_fundamental_div_mod_converse(b, size, i, size - 1);
    assert(way[k - 1] == list[i]) by {
        assert(path_page(c, Some(n), k - 1, 0) == m.pages[0]);
    }
    x.lemma_request_slot_cells(0, q);
    lemma_none_left(held, 0, size, list, chain, chain.len() as int);
    assert(own[a] == chain[b]) by {
        reveal(has_cells);
        assert(cell_of(0, way, a, size) == cell_of(0, list, b, size));
        assert(held(cell_of(0, way, a, size)) == Some(own[a].0 as u64));
        assert(held(cell_of(0, list, b, size)) == Some(chain[b].0 as u64));
    }
    let e = input_edge(g)->0;
    lemma_chain_take(d, chain.last(), e, chain, b);
    lemma_chain_unique(d, chain[b], e, own, chain.take(b + 1));
    assert((i + 1) * size * 4 == (i + 1) * c.page_token_bytes()) by {
        vstd::arithmetic::mul::lemma_mul_is_associative(i + 1, size, 4);
    }
    lemma_mul_is_commutative(k, c.page_token_bytes() as int);
    lemma_mul_is_commutative(i + 1, c.page_token_bytes() as int);
    lemma_mul_equality_converse(c.page_token_bytes() as int, k, i + 1);
}

/// **An added page**: what the tree gained, and where it came from.
pub ghost struct InsertedPage<C> {
    /// The tree before.
    pub was: C,
    /// The mark at its end, whose name is its page in the first store.
    pub mark: PrefixMarkFacts,
    /// The request slot whose page it is.
    pub request_slot: int,
    /// The index of the page in that slot.
    pub page: int,
}

impl<C: PrefixMarks> InsertedPage<C> {
    /// `now` is the tree with the page added. The page is the request slot's, full of its steps,
    /// and the page before it belongs to the mark before.
    #[verifier::opaque]
    pub open spec fn right(self, now: C, x: RequestSlotPages, d: StepGraph, g: StepSchema) -> bool {
        let (c, m, q, k) = (self.was, self.mark, self.request_slot, self.page);
        let (n, w) = (m.pages[0], m.fact.token_ids->0);
        &&& c.inv() && now.inv() && now.page_token_bytes() == c.page_token_bytes()
            && now.stores_per_mark() == c.stores_per_mark() <= x.stores().count()
        &&& !c.marks_by_page().contains_key(n) && now.marks_by_page() == c.marks_by_page().insert(
            n,
            m,
        ) && m.fact.token_ids is Some && m.before == (if k > 0 {
            Some(x.stores().store(0).list(q)[k - 1] as int)
        } else {
            None
        })
        &&& 0 <= k && (k + 1) * c.page_token_bytes() == w.len() && (k > 0 ==> has_pages(
            c,
            x.stores(),
            q,
            w,
            k - 1,
        ))
        &&& x.inv() && 0 <= q < x.stores().request_slot_holders().len()
            && x.stores().request_slot_holders()[q] is Some
        &&& chain_true(d, g, m.fact.chain) && m.fact.step == Some(m.fact.chain.last())
            && m.fact.chain.len() * 4 == w.len() && chain_true(d, g, x.chain(q))
        &&& forall|e: int|
            0 <= e < c.stores_per_mark() && 0 < #[trigger] x.sizes()[e] ==> self.in_store(x, e)
    }

    /// In store `e` no page of the request slot before it was dropped, and the mark's chain is the
    /// slot's up to the end of the page.
    // verus-lint: allow(no-new-open-spec): one store of one page
    pub open spec fn in_store(self, x: RequestSlotPages, e: int) -> bool {
        let (list, size, k) = (
            x.stores().store(e).list(self.request_slot),
            x.sizes()[e],
            self.page,
        );
        &&& size * 4 == self.was.page_token_bytes() && x.first(e, self.request_slot) == 0 && k
            < list.len() && self.mark.pages[e] == list[k]
        &&& (k + 1) * size <= x.filled(e, self.request_slot) <= x.chain(self.request_slot).len()
            && self.mark.fact.chain == x.chain(self.request_slot).take((k + 1) * size)
    }
}

/// **A page before its request slot's open one is full in store `e`** of the steps that the slot
/// has there. During a restore a store may have fewer steps than the slot.
pub proof fn lemma_page_full(x: RequestSlotPages, m: PageToOffer, e: int)
    requires
        x.inv() && 0 <= e < x.stores().count() && m.request_slot
            < x.stores().request_slot_holders().len()
            && x.stores().request_slot_holders()[m.request_slot as int] is Some && 0 < x.sizes()[e]
            && x.chain(m.request_slot as int).len() > 0,
        x.stores().page_index_in_list(m, e)
            < x.stores().request_slot_holders()[m.request_slot as int]->0.first_open_pages[e],
    ensures
        (m.page_index + 1) * x.sizes()[e] <= x.filled(e, m.request_slot as int) <= x.chain(
            m.request_slot as int,
        ).len(),
{
    let q = m.request_slot as int;
    x.stores().lemma_first(e, q);
    x.lemma_first(e, q);
    x.lemma_open_full(e, q);
    lemma_mul_inequality(
        m.page_index + 1,
        x.first(e, q) + x.stores().request_slot_holders()[q]->0.first_open_pages[e],
        x.sizes()[e] as int,
    );
}

/// The page itself holds the last steps of the mark's chain.
proof fn lemma_came_page<C: PrefixMarks>(
    a: InsertedPage<C>,
    now: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    e: int,
)
    requires
        a.right(now, x, d, g) && 0 <= e < a.was.stores_per_mark() && 0 < x.sizes()[e],
    ensures
        window_cells(
            x.log().held,
            e,
            x.sizes()[e] as int,
            a.page as nat,
            seq![x.stores().store(e).list(a.request_slot)[a.page]],
            a.mark.fact.chain,
            (a.page + 1) * x.sizes()[e],
        ),
{
    reveal(InsertedPage::right);
    let (list, size, k, held, chain) = (
        x.stores().store(e).list(a.request_slot),
        x.sizes()[e] as int,
        a.page,
        x.log().held,
        x.chain(a.request_slot),
    );
    // As far as the store has the request slot's steps.
    let done = x.filled(e, a.request_slot);
    assert(a.in_store(x, e));
    lemma_mul_inequality(1, k + 1, size);
    x.lemma_request_slot_cells(e, a.request_slot);
    lemma_none_left(held, e, size, list, chain, done);
    lemma_first_pages(held, e, size, list, chain, done, k + 1);
    let (few, front) = (list.take(k + 1), chain.take((k + 1) * size));
    lemma_none_left(held, e, size, few, front, (k + 1) * size);
    lemma_mul_inequality(k, k + 1, size);
    lemma_pages_leave(
        held,
        PagedChain { g: e, size, list: few, chain: front, done: (k + 1) * size },
        0,
        k as nat,
    );
    assert(few.skip(k) =~= seq![list[k]]);
}

/// The mark before it has the request slot's previous page, in every store, and the way to it has
/// as many pages.
proof fn lemma_came_before<C: PrefixMarks>(
    a: InsertedPage<C>,
    now: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
)
    requires
        a.right(now, x, d, g) && a.page > 0,
    ensures
        ({
            let (c, b) = (a.was, x.stores().store(0).list(a.request_slot)[a.page - 1] as int);
            &&& a.mark.before == Some(b) && c.marks_by_page().contains_key(b) && pages_to(c, b)
                == a.page
            &&& forall|e: int|
                0 <= e < c.stores_per_mark() ==> c.marks_by_page()[b].pages[e] == (
                #[trigger] x.stores().store(e)).list(a.request_slot)[a.page - 1]
        }),
{
    reveal(InsertedPage::right);
    reveal(has_pages);
    let (c, k, q, w) = (a.was, a.page, a.request_slot, a.mark.fact.token_ids->0);
    let b = x.stores().store(0).list(q)[k - 1] as int;
    assert(has_pages(c, x.stores(), q, w, k - 1));
    assert(has_token_ids(
        c.marks_by_page(),
        Some(b),
        w.subrange(0, (k - 1 + 1) * c.page_token_bytes()),
    ));
    lemma_mul_inequality(k, k + 1, c.page_token_bytes() as int);
    lemma_mul_inequality(0, k, c.page_token_bytes() as int);
    lemma_whole(c, b);
    lemma_mul_is_commutative(pages_to(c, b), c.page_token_bytes() as int);
    lemma_mul_is_commutative(k, c.page_token_bytes() as int);
    lemma_mul_equality_converse(c.page_token_bytes() as int, pages_to(c, b), k);
}

/// **The chain of the mark before it is a prefix of the request slot's own chain**: the slot has
/// that mark's page, so both chains have the step in its last cell at the same place, and a step
/// has one chain.
proof fn lemma_came_front<C: PrefixMarks>(
    a: InsertedPage<C>,
    now: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    e: int,
)
    requires
        a.right(now, x, d, g) && 0 <= e < a.was.stores_per_mark() && 0 < x.sizes()[e] && a.page > 0,
        cells_kept(a.was, x, d, g),
    ensures
        ({
            let (c, b) = (a.was, a.mark.before->0);
            &&& a.mark.before is Some && c.marks_by_page().contains_key(b) && pages_to(c, b)
                == a.page && way_holds(c, x, b, e)
            &&& c.marks_by_page()[b].fact.chain == a.mark.fact.chain.take(a.page * x.sizes()[e])
        }),
{
    reveal(InsertedPage::right);
    let (c, k, size, q, held) = (a.was, a.page, x.sizes()[e] as int, a.request_slot, x.log().held);
    lemma_came_before(a, now, x, d, g);
    let b = a.mark.before->0;
    assert(a.in_store(x, e));
    lemma_way_to(c, b);
    reveal(cells_kept);
    assert(mark_holds(c, x, d, g, b));
    reveal(mark_holds);
    assert(way_holds(c, x, b, e));
    let (ahead, chain, list, way) = (
        c.marks_by_page()[b].fact.chain,
        x.chain(q),
        x.stores().store(e).list(q),
        way_pages(c, Some(b), k, e),
    );
    let at = k * size - 1;
    assert(at == (k - 1) * size + (size - 1) && 0 <= at < (k + 1) * size && at < list.len() * size)
        by {
        lemma_mul_is_distributive_add_other_way(size, k - 1, 1);
        lemma_mul_inequality(1, k, size);
        lemma_mul_inequality(k, k + 1, size);
        lemma_mul_inequality(k, list.len() as int, size);
    }
    lemma_fundamental_div_mod_converse(at, size, k - 1, size - 1);
    assert(way[k - 1] == list[k - 1]) by {
        assert(path_page(c, Some(b), k - 1, e) == c.marks_by_page()[b].pages[e]);
    }
    x.lemma_request_slot_cells(e, q);
    lemma_none_left(held, e, size, list, chain, chain.len() as int);
    assert(ahead[at] == chain[at]) by {
        reveal(way_holds);
        reveal(has_cells);
        assert(cell_of(e, way, at, size) == cell_of(e, list, at, size));
        assert(held(cell_of(e, way, at, size)) == Some(ahead[at].0 as u64));
        assert(held(cell_of(e, list, at, size)) == Some(chain[at].0 as u64));
    }
    assert(ahead.len() == k * size) by {
        reveal(way_holds);
    }
    lemma_chains_agree(d, d, input_edge(g)->0, ahead, chain, at);
    assert(ahead.take(at + 1) =~= ahead);
    assert(chain.take(at + 1) =~= a.mark.fact.chain.take(k * size)) by {
        lemma_mul_inequality(k, k + 1, size);
    }
}

/// The way to the new mark is the way to the mark before it, extended by the page.
proof fn lemma_came_way<C: PrefixMarks>(
    a: InsertedPage<C>,
    now: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
)
    requires
        a.right(now, x, d, g),
    ensures
        way_to(now.marks_by_page(), a.mark.pages[0]) == way_of(
            a.was.marks_by_page(),
            a.mark.before,
        ).push(a.mark.pages[0]) && pages_to(now, a.mark.pages[0]) == a.page + 1,
{
    reveal(marks_subset);
    reveal(InsertedPage::right);
    let (c, k, n) = (a.was, a.page, a.mark.pages[0]);
    let short = way_of(c.marks_by_page(), a.mark.before);
    if k > 0 {
        lemma_came_before(a, now, x, d, g);
        lemma_way_to(c, a.mark.before->0);
    } else {
        assert(is_way(c.marks_by_page(), short)) by {
            reveal(is_way);
        }
    }
    assert(short.len() == k);
    lemma_way_goes_on(c.marks_by_page(), now.marks_by_page(), short, n);
    lemma_way_to(now, n);
    lemma_one_way(now.marks_by_page(), way_to(now.marks_by_page(), n), short.push(n));
}

/// So are its pages in store `e`: those on the way to the mark before it, and its own.
proof fn lemma_came_pages<C: PrefixMarks>(
    a: InsertedPage<C>,
    now: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    e: int,
)
    requires
        a.right(now, x, d, g) && 0 <= e < a.was.stores_per_mark() && 0 < x.sizes()[e],
    ensures
        way_pages(now, Some(a.mark.pages[0]), a.page + 1, e) == way_pages(
            a.was,
            a.mark.before,
            a.page,
            e,
        ).push(x.stores().store(e).list(a.request_slot)[a.page]),
{
    reveal(InsertedPage::right);
    let (c, k, n) = (a.was, a.page, a.mark.pages[0]);
    let (long, short, u) = (
        way_pages(now, Some(n), k + 1, e),
        way_pages(c, a.mark.before, k, e),
        x.stores().store(e).list(a.request_slot)[k],
    );
    assert(a.in_store(x, e));
    lemma_came_way(a, now, x, d, g);
    let way = way_of(c.marks_by_page(), a.mark.before);
    if k > 0 {
        lemma_came_before(a, now, x, d, g);
        lemma_whole(c, a.mark.before->0);
    }
    assert forall|i: int| 0 <= i < k + 1 implies long[i] == #[trigger] short.push(u)[i] by {
        if i < k {
            assert(way_to(now.marks_by_page(), n)[i] == way[i]);
            assert(c.marks_by_page().contains_key(way_to(c.marks_by_page(), a.mark.before->0)[i]));
            assert(path_page(now, Some(n), i, e) == path_page(c, a.mark.before, i, e));
        } else {
            assert(way_to(now.marks_by_page(), n)[i] == n);
            assert(path_page(now, Some(n), i, e) == a.mark.pages[e]);
        }
    }
    assert(long =~= short.push(u));
}

/// The ways to the other marks are unchanged: none of them contains the new one, whose number
/// belonged to no mark.
proof fn lemma_came_others<C: PrefixMarks>(
    a: InsertedPage<C>,
    now: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
    n: int,
    e: int,
)
    requires
        a.right(now, x, d, g) && 0 <= e < a.was.stores_per_mark() && n != a.mark.pages[0]
            && now.marks_by_page().contains_key(n) && way_holds(a.was, x, n, e),
    ensures
        way_to(now.marks_by_page(), n) == way_to(a.was.marks_by_page(), n) && way_holds(
            now,
            x,
            n,
            e,
        ),
{
    reveal(marks_subset);
    reveal(InsertedPage::right);
    let c = a.was;
    assert(marks_subset(c.marks_by_page(), now.marks_by_page()));
    assert(c.marks_by_page().contains_key(n) && now.marks_by_page()[n] == c.marks_by_page()[n]);
    lemma_whole(c, n);
    lemma_way_to(c, n);
    lemma_way_stays(c.marks_by_page(), now.marks_by_page(), n);
    let k = pages_to(c, n);
    assert(way_pages(now, Some(n), k, e) =~= way_pages(c, Some(n), k, e)) by {
        assert forall|i: int| 0 <= i < k implies path_page(now, Some(n), i, e) == path_page(
            c,
            Some(n),
            i,
            e,
        ) by {
            assert(c.marks_by_page().contains_key(way_to(c.marks_by_page(), n)[i]));
        }
    }
    reveal(way_holds);
}

/// **`cells_kept` holds for the tree with one page more.**
pub proof fn lemma_cells_more<C: PrefixMarks>(
    a: InsertedPage<C>,
    now: C,
    x: RequestSlotPages,
    d: StepGraph,
    g: StepSchema,
)
    requires
        a.right(now, x, d, g) && cells_kept(a.was, x, d, g),
    ensures
        cells_kept(now, x, d, g),
{
    reveal(InsertedPage::right);
    let (c, k, own) = (a.was, a.page, a.mark.pages[0]);
    lemma_came_way(a, now, x, d, g);
    assert forall|e: int|
        0 <= e < now.stores_per_mark() && 0 < #[trigger] x.sizes()[e] implies way_holds(
        now,
        x,
        own,
        e,
    ) by {
        let (size, held, chain, u) = (
            x.sizes()[e] as int,
            x.log().held,
            a.mark.fact.chain,
            x.stores().store(e).list(a.request_slot)[k],
        );
        assert(a.in_store(x, e));
        lemma_came_page(a, now, x, d, g, e);
        lemma_came_pages(a, now, x, d, g, e);
        let way = way_pages(c, a.mark.before, k, e);
        lemma_mul_inequality(k, k + 1, size);
        lemma_mul_inequality(0, k, size);
        assert(window_cells(held, e, size, 0, way, chain, k * size)) by {
            if k > 0 {
                lemma_came_front(a, now, x, d, g, e);
                reveal(way_holds);
                lemma_none_left(held, e, size, way, chain.take(k * size), k * size);
                coral_runtime_session_tables::cell_log::lemma_chain_goes_on(
                    held,
                    e,
                    size,
                    way,
                    chain.take(k * size),
                    chain,
                    k * size,
                );
                lemma_none_left(held, e, size, way, chain, k * size);
            } else {
                assert(way =~= Seq::empty());
                coral_runtime_session_tables::cell_log::lemma_no_cells(held, e, size, chain);
                lemma_none_left(held, e, size, way, chain, 0);
            }
        }
        lemma_page_joins(held, e, size, 0, way, chain, u);
        lemma_none_left(held, e, size, way.push(u), chain, (k + 1) * size);
        reveal(way_holds);
    }
    reveal(cells_kept);
    assert forall|n: int| #[trigger] now.marks_by_page().contains_key(n) implies mark_holds(
        now,
        x,
        d,
        g,
        n,
    ) by {
        reveal(mark_holds);
        if n != own {
            assert(c.marks_by_page().contains_key(n) && now.marks_by_page()[n]
                == c.marks_by_page()[n]);
            assert(mark_holds(c, x, d, g, n));
            assert forall|e: int|
                0 <= e < now.stores_per_mark() && 0 < #[trigger] x.sizes()[e] implies way_holds(
                now,
                x,
                n,
                e,
            ) by {
                lemma_came_others(a, now, x, d, g, n, e);
            }
        }
    }
}

} // verus!
