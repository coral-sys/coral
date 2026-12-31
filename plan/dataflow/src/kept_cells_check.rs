//! **The check that every plan keeps the paged values cell by cell** (`check_kept_cells`):
//! `kept_cells_kind::kept_cells`, decided.
//!
//! It asks what the other checks of paged values leave open (`kept_stated`, `kept_named`). A page
//! fact has the three guards and no more, over a box as long as a row of the block table, if every
//! page stays; an exit fact has the two page guards too; the element is read off its own
//! coordinate; the rows of a page lie apart; two values of one page lie apart
//! (`kept_cells_places`); and a plan says once what it leaves of a value.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::restored_unit::{by_number, number_in};
use crate::restored_unit_check::{device_unit_param_x, check_number_in};
#[cfg(verus_keep_ghost)]
use crate::restored_unit_whole::{
    counted_by, each_once, lemma_parts_alike, lemma_said_once, one_page_each, one_store, part_is,
    said_so, says_alike, table_of,
};
use crate::restored_unit_whole::{find_counting_param, say, find_unit_table, Said, CAUSE_PAGE_PART};
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_kind::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_page::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_places::{lemma_agree_turned, lemma_agrees_itself, place_of, places_agree};
use crate::kept_cells_places::{cached_positions_end, check_same_place, check_places_agree};
use crate::page_copies::{by_param_x, check_moved_value, find_device_page_params, CopyAt};
#[cfg(verus_keep_ghost)]
use crate::page_copies::{by_param, moved_value, device_page_form, says_page};
use crate::kept_covers::{check_bounds_plain, length_data, paged_x, row_guard};
#[cfg(verus_keep_ghost)]
use crate::kept_covers::{bounds_plain, length_guard, lemma_paged_word, paged};
#[cfg(verus_keep_ghost)]
use crate::kept_named::{found_at, named_by_cached_position, page_guard_at};
use crate::kept_named::{named_x, page_guard_data, page_place_x, PageKey};
use crate::entry_page::ReleasedPageCounts;
use crate::kept_reads::{old_guard_data, reads_from_x};
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{leaves, marked, same_allocs, same_buffers, same_cells};
use crate::kept_stated::{
    check_fact_cells_unwritten, check_same_buffers_among, list_same_allocs, same_cells_x,
    written_allocs,
};
use crate::kept_cache_writes::{cache_of, PagedCacheLayoutData};
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{
    all_plans_write_at_slots, cache_writes_at_slots, lemma_one_cache, stores_cached_positions,
    PagedCacheLayout,
};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::affine_eq;
use coral_plan_units::bindings::node_eq;
use coral_collections::nested_lists::NestedLists;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::GraphNodeId;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: an entry fact about a paged value has a guard beside its three, a box of another length
/// than its block table, or an element that another coordinate moves (`values` = the entry fact's
/// index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CELLS_READ: &'static str =
    "an entry fact about a paged value does not read whole cells, each older position of a request and no other";

/// Refused: an exit fact about the value does not leave the cells that the entry fact reads, says
/// less or more than every position of its requests, or is the plan's second about that value. Of a
/// plan that copies a page back: it is not that value, one whole page of it, by the numbers of the
/// record (`values` = the entry fact's index, the other plan, its exit fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CELLS_LEFT: &'static str =
    "an exit fact about a paged value does not leave whole cells, each position of a request and no other, or is the second about that value";

/// Refused: a plan has another buffer under the pool's number, writes there and says nothing of the
/// value (`values` = the entry fact's index, the other plan). Without values: the plan of the site
/// names a contract, or writes a buffer, that is not there, so nobody can tell where it writes.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CELLS_PLAN: &'static str =
    "a plan writes a paged value's buffer and does not say which cells it leaves";

/// Refused: two entry facts name one buffer, and their values do not lie apart, or are one node's
/// in two places (`values` = the entry fact's index, the other plan, its entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CELLS_PLACE: &'static str =
    "two paged values lie over one another in a page, or one value lies at two places";

// ---------------------------------------------------------------- One fact
fn is_number(l: &LinearData, c: i64) -> (r: bool)
    ensures
        r ==> l.den() == number(c as int),
{
    let r = l.constant == c && l.terms.is_empty() && l.stride_terms.is_empty();
    proof {
        if r {
            assert(l.den().terms =~= seq![] && l.den().stride_terms =~= seq![]);
        }
    }
    r
}

/// The terms are of the element's coordinate alone.
fn check_page_element_terms(l: &LinearData) -> (r: bool)
    ensures
        r ==> element_terms(l.den(), page_elements()),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|i: int|
                0 <= i < t ==> ((#[trigger] l.den().terms[i]).1 matches Var::Dim(x) && x.0 == 1),
        decreases l.terms@.len() - t,
    {
        match l.terms[t].1 {
            VarData::Dim(1) => {},
            _ => return false,
        }
        assert(l.den().terms[t as int] == (
            l.terms@[t as int].0 as int,
            l.terms@[t as int].1.den(),
        ));
        t += 1;
    }
    proof {
        reveal(element_terms);
    }
    true
}

fn check_element_alone(a: &AssertData) -> (r: bool)
    ensures
        r ==> element_alone(a.den()),
{
    match a {
        AssertData::Stores { view, target } => {
            let r = check_page_element_terms(&target.element.linear) && check_page_element_terms(
                &view.lane,
            );
            proof {
                reveal(AssertData::den);
                reveal(ViewData::den);
                reveal(element_alone);
            }
            r
        },
        _ => false,
    }
}

fn check_cells_apart(c: &PagedCacheLayoutData) -> (r: bool)
    ensures
        r ==> cells_apart(c.den()),
{
    proof {
        reveal(cells_apart);
    }
    cached_positions_end(c).is_some()
}

/// Each guard is the count or a page guard, and the count is one of them.
fn check_count_and_page_guards(
    gs: &Vec<AffineData>,
    count: &AffineData,
    k: PageKey,
    f: &Option<ReleasedPageCounts>,
) -> (r: bool)
    requires
        k.rows > 0,
    ensures
        r ==> affines_den(gs@).contains(count.den()),
        r ==> forall|i: int|
            0 <= i < gs@.len() ==> #[trigger] affines_den(gs@)[i] == count.den() || affines_den(
                gs@,
            )[i] == page_guard_at(k, *f, 1) || affines_den(gs@)[i] == page_guard_at(k, *f, -1),
{
    let (up, down) = (page_guard_data(k, f, false), page_guard_data(k, f, true));
    let mut found = false;
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            up.den() == page_guard_at(k, *f, 1) && down.den() == page_guard_at(k, *f, -1),
            found ==> affines_den(gs@).contains(count.den()),
            forall|j: int|
                0 <= j < i ==> #[trigger] affines_den(gs@)[j] == count.den() || affines_den(gs@)[j]
                    == page_guard_at(k, *f, 1) || affines_den(gs@)[j] == page_guard_at(k, *f, -1),
        decreases gs@.len() - i,
    {
        let a = &gs[i];
        assert(affines_den(gs@)[i as int] == a.den());
        if affine_eq(a, count) {
            found = true;
        } else if !affine_eq(a, &up) && !affine_eq(a, &down) {
            return false;
        }
        i += 1;
    }
    found
}

/// The guard by which the fact counts its rows, of `n` positions each, at the exit (`last`) or at
/// the entry.
fn count_of(a: &AssertData, k: PageKey, f: &Option<ReleasedPageCounts>, n: u32, last: bool) -> (r:
    Option<AffineData>)
    requires
        found_at(a.den(), k, *f),
    ensures
        r matches Some(g) ==> exists|c: PositionsOf|
            (c is All) == last && positions_covered(c) == n && g.den() == #[trigger] count_guard(c)
                && (a.den()->Stores_view.guards.contains(g.den()) ==> counts_cached_positions(
                a.den(),
                c,
            )),
{
    if !last {
        let h = reads_from_x(a, f)?;
        if h.len.places != n {
            return None;
        }
        let g = old_guard_data(h)?;
        proof {
            lemma_entry_counts(a.den(), k, *f, h);
            assert(g.den() == count_guard(PositionsOf::Old(h)));
        }
        return Some(g);
    }
    let v = match a {
        AssertData::Stores { view, .. } => view,
        _ => return None,
    };
    let g = row_guard(v)?;
    if g.row != 2 || g.pos != 0 || g.places != n || !check_bounds_plain(&v.bounds, g) {
        return None;
    }
    let r = length_data(g);
    proof {
        reveal(AssertData::den);
        reveal(ViewData::den);
        reveal(counts_cached_positions);
        assert(r.den() == count_guard(PositionsOf::All(g)));
    }
    Some(r)
}

/// A fact with the three guards and the box of its kind of store is a page fact.
proof fn lemma_fact_of(
    d: MemAssert,
    last: bool,
    c: PagedCacheLayout,
    kf: (PageKey, Option<ReleasedPageCounts>),
    places: int,
    count: Affine,
    most: int,
)
    requires
        stores_cached_positions(d, c) && found_at(d, kf.0, kf.1) && named_by_cached_position(
            d,
            places,
        ),
        exists|n: PositionsOf|
            (n is All) == last && positions_covered(n) == places && count == #[trigger] count_guard(
                n,
            ) && (d->Stores_view.guards.contains(count) ==> counts_cached_positions(d, n)),
        d matches MemAssert::Stores { view, .. } && view.guards.contains(count) && view.bounds.len()
            == 5 && view.bounds[0] == number(most) && view.bounds[3] == number(kf.0.width as int)
            && forall|i: int|
            0 <= i < view.guards.len() ==> #[trigger] view.guards[i] == count || view.guards[i]
                == page_guard_at(kf.0, kf.1, 1) || view.guards[i] == page_guard_at(kf.0, kf.1, -1),
        kf.1 is None ==> most == kf.0.rows * kf.0.width,
        0 < c.layout.elements_per_row && 0 < kf.0.width,
    ensures
        exists|f: PageFact| #[trigger] is_page_fact(f, d, last) && f.c == c,
{
    let n = choose|n: PositionsOf|
        (n is All) == last && positions_covered(n) == places && count == #[trigger] count_guard(n)
            && (d->Stores_view.guards.contains(count) ==> counts_cached_positions(d, n));
    let f = PageFact { a: d, c, k: kf.0, first: kf.1, n, most };
    assert(page_exact(f)) by {
        reveal(page_exact);
    }
    reveal(fact_found);
    assert(is_page_fact(f, d, last));
}

/// The cache of a page fact in the form of the proof; `None`: it is not known to have it.
fn find_page_fact_cache(a: &AssertData, last: bool) -> (r: Option<PagedCacheLayoutData>)
    ensures
        r matches Some(c) ==> c.wf() && exists|f: PageFact| #[trigger]
            is_page_fact(f, a.den(), last) && f.c == c.den(),
{
    let v = match a {
        AssertData::Stores { view, .. } => view,
        _ => return None,
    };
    let c = cache_of(a)?;
    let (k, f) = page_place_x(a)?;
    let n = named_x(a)?;
    let count = count_of(a, k, &f, n, last)?;
    if v.bounds.len() != 5 {
        return None;
    }
    // A row of the block table, if every page stays; else the box is as long as the longest
    // request, whatever that is.

    let most = if f.is_some() {
        v.bounds[0].constant
    } else {
        k.rows.checked_mul(k.width)?
    };
    if k.width <= 0 || c.layout.elements_per_row <= 0 || !is_number(&v.bounds[0], most)
        || !is_number(&v.bounds[3], k.width) || !check_count_and_page_guards(
        &v.guards,
        &count,
        k,
        &f,
    ) {
        return None;
    }
    proof {
        let d = a.den();
        assert(d->Stores_view.guards == affines_den(v.guards@) && d->Stores_view.bounds
            == linears_den(v.bounds@)) by {
            reveal(AssertData::den);
            reveal(ViewData::den);
        }
        lemma_fact_of(d, last, c.den(), (k, f), n as int, count.den(), most as int);
    }
    Some(c)
}

// ---------------------------------------------------------------- One plan
/// `about`: the exit fact is about the value of `a`, in the buffer of its first cell.
pub(crate) fn check_exit_fact_about(a: &AssertData, e: &AssertData, pool: u64) -> (r: bool)
    requires
        a is Stores,
    ensures
        r == (e.den() matches MemAssert::Stores { view, target } && target.node
            == a.den()->Stores_target.node && 0 < view.cells.len() && view.cells[0].buffer.0
            == pool),
{
    proof {
        reveal(AssertData::den);
        reveal(ViewData::den);
    }
    match (a, e) {
        (
            AssertData::Stores { target: t, .. },
            AssertData::Stores { view, target },
        ) => !view.cells.is_empty() && view.cells[0].buffer.0 == pool && node_eq(
            &target.node,
            &t.node,
        ),
        _ => false,
    }
}

/// `leaves_page`, decided.
fn check_leaves_page(a: &AssertData, e: &AssertData, c: &PagedCacheLayoutData) -> (r: bool)
    ensures
        r ==> leaves_page(a.den(), e.den(), c.den()),
{
    if !same_cells_x(a, e) {
        return false;
    }
    let r = match find_page_fact_cache(e, true) {
        Some(g) => g.same(c),
        None => false,
    };
    proof {
        reveal(leaves_page);
    }
    r
}

/// What the exit facts of plan `plan` have about the buffer `pool`: looked up once, for all reads
/// of that buffer.
struct PoolFacts {
    /// The plan.
    plan: usize,
    /// The buffer.
    pool: u64,
    /// The first exit fact that says by the record's numbers which page of the buffer it is about.
    number: Option<usize>,
    /// The plan says one such page of the buffer (`device_unit_param_x`).
    copies: bool,
    /// The exit facts whose first cell lies in the buffer, in order.
    left: Vec<usize>,
}

/// The first cell of `e` lies in buffer `b`.
spec fn first_in(e: AssertData, b: u64) -> bool {
    e matches AssertData::Stores { view, .. } && view.cells@.len() > 0 && view.cells@[0].buffer.0
        == b
}

/// `f` is what it says of itself.
#[verifier::opaque]
spec fn pool_facts_ok(d: DeploymentData, f: PoolFacts) -> bool {
    let xs = d.plans@[f.plan as int].exit@;
    &&& f.plan < d.plans@.len() && xs.len() <= usize::MAX
    &&& f.number is None ==> !by_number(d, f.plan as int, f.pool as nat)
    &&& forall|k: int| 0 <= k < f.left@.len() ==> #[trigger] f.left@[k] < xs.len()
    &&& forall|y: int|
        0 <= y < xs.len() && first_in(#[trigger] xs[y], f.pool) ==> f.left@.contains(y as usize)
}

/// Each exit fact that is about `a` in the buffer is on the list.
proof fn lemma_about_listed(d: DeploymentData, f: PoolFacts, a: AssertData, c: PagedCacheLayout)
    requires
        pool_facts_ok(d, f) && a is Stores && c.layout.pool.0 == f.pool,
    ensures
        forall|y: int| #[trigger]
            about(d, f.plan as int, y, a, c) ==> exists|k: int|
                0 <= k < f.left@.len() && #[trigger] f.left@[k] as int == y,
{
    reveal(pool_facts_ok);
    let xs = d.plans@[f.plan as int].exit@;
    assert forall|y: int| #[trigger] about(d, f.plan as int, y, a, c) implies exists|k: int|
        0 <= k < f.left@.len() && #[trigger] f.left@[k] as int == y by {
        reveal(AssertData::den);
        reveal(ViewData::den);
        assert(first_in(xs[y], f.pool)) by {
            let v = xs[y]->Stores_view;
            assert(cells_den(v.cells@).len() == v.cells@.len() && cells_den(v.cells@)[0]
                == v.cells@[0].den());
        }
        let k = choose|k: int| 0 <= k < f.left@.len() && f.left@[k] == y as usize;
        assert(f.left@[k] as int == y);
    }
}

/// A list with one place more has those it had.
proof fn lemma_one_more_left(before: Seq<usize>, y: usize)
    ensures
        before.push(y).contains(y),
        forall|j: usize| #[trigger] before.contains(j) ==> before.push(y).contains(j),
{
    let after = before.push(y);
    assert(after[before.len() as int] == y);
    assert forall|j: usize| #[trigger] before.contains(j) implies after.contains(j) by {
        let k = choose|k: int| 0 <= k < before.len() && before[k] == j;
        assert(after[k] == j);
    }
}

/// `lists` has, for each buffer, the first `n` of the facts `xs` whose first cell lies in it, and
/// no number that is not a fact's.
#[verifier::opaque]
spec fn by_buffer(xs: Seq<AssertData>, n: int, lists: NestedLists<usize>) -> bool {
    &&& forall|b: int, k: int|
        0 <= b < lists@.len() && 0 <= k < lists@[b].len() ==> (#[trigger] lists@[b][k]) < xs.len()
    &&& forall|y: int, b: int|
        0 <= y < n && 0 <= b < lists@.len() && #[trigger] first_in(xs[y], b as u64)
            ==> #[trigger] lists@[b].contains(y as usize)
}

/// The next fact is on the list of its buffer.
proof fn lemma_one_more_fact(
    xs: Seq<AssertData>,
    n: int,
    was: NestedLists<usize>,
    lists: NestedLists<usize>,
    at: Option<int>,
)
    requires
        0 <= n < xs.len() <= usize::MAX && was@.len() <= u64::MAX && by_buffer(xs, n, was),
        match at {
            Some(b) => 0 <= b < was@.len() && first_in(xs[n], b as u64) && lists@ == was@.update(
                b,
                was@[b].push(n as usize),
            ),
            None => lists@ == was@ && forall|b: int|
                0 <= b < was@.len() ==> !#[trigger] first_in(xs[n], b as u64),
        },
    ensures
        by_buffer(xs, n + 1, lists),
{
    reveal(by_buffer);
    assert forall|y: int, b: int|
        0 <= y < n + 1 && 0 <= b < lists@.len() && #[trigger] first_in(
            xs[y],
            b as u64,
        ) implies #[trigger] lists@[b].contains(y as usize) by {
        if y == n {
            let c = at->Some_0;
            assert(first_in(xs[n], c as u64) && c as u64 == b as u64);
            assert(c == b);
            lemma_one_more_left(was@[b], n as usize);
        } else {
            assert(first_in(xs[y], b as u64) && was@[b].contains(y as usize));
            if at == Some(b) {
                lemma_one_more_left(was@[b], n as usize);
            } else {
                assert(lists@[b] == was@[b]);
            }
        }
    }
}

/// The exit facts of plan `p`, listed by the buffer in which their first cell lies.
fn exits_by_buffer(d: &DeploymentData, p: usize, steps: &mut u64) -> (lists: NestedLists<usize>)
    requires
        p < d.plans@.len(),
    ensures
        lists@.len() == d.plans@[p as int].frame.buffers@.len(),
        by_buffer(d.plans@[p as int].exit@, d.plans@[p as int].exit@.len() as int, lists),
{
    let xs = &d.plans[p].exit;
    let n = d.plans[p].frame.buffers.len();
    count(steps, xs.len() as u64);
    let mut lists: NestedLists<usize> = NestedLists::with_lists(n);
    assert(by_buffer(xs@, 0, lists)) by {
        reveal(by_buffer);
    }
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            p < d.plans@.len() && *xs == d.plans@[p as int].exit && y <= xs@.len(),
            n == d.plans@[p as int].frame.buffers@.len() && lists@.len() == n,
            by_buffer(xs@, y as int, lists),
        decreases xs@.len() - y,
    {
        let ghost was = lists;
        let ghost mut at: Option<int> = None;
        if let AssertData::Stores { view, .. } = &xs[y] {
            if !view.cells.is_empty() && view.cells[0].buffer.0 < n as u64 {
                let b = view.cells[0].buffer.0 as usize;
                let pushed = lists.push(b, y);
                assert(pushed is Ok);
                proof {
                    at = Some(b as int);
                }
            }
        }
        proof {
            assert(xs@.len() == xs.len());
            lemma_one_more_fact(xs@, y as int, was, lists, at);
        }
        y += 1;
    }
    lists
}

/// None of the facts about the buffer says a page by the record's numbers, and so none of all.
proof fn lemma_none_by_number(xs: Seq<AssertData>, left: Seq<usize>, pool: u64)
    requires
        forall|i: int|
            0 <= i < left.len() ==> !number_in(xs[#[trigger] left[i] as int], pool as nat),
        forall|y: int|
            0 <= y < xs.len() && first_in(#[trigger] xs[y], pool) ==> left.contains(y as usize),
        xs.len() <= usize::MAX,
    ensures
        forall|y: int| 0 <= y < xs.len() ==> !number_in(#[trigger] xs[y], pool as nat),
{
    assert forall|y: int| 0 <= y < xs.len() implies !number_in(#[trigger] xs[y], pool as nat) by {
        if first_in(xs[y], pool) {
            let i = choose|i: int| 0 <= i < left.len() && left[i] == y as usize;
            assert(xs[left[i] as int] == xs[y]);
        }
    }
}

/// The facts of plan `p` about buffer `pool`, of which `left` are the exit facts whose first cell
/// lies there.
fn pool_facts(d: &DeploymentData, p: usize, pool: u64, left: Vec<usize>, steps: &mut u64) -> (f:
    PoolFacts)
    requires
        p < d.plans@.len(),
        forall|k: int|
            0 <= k < left@.len() ==> #[trigger] left@[k] < d.plans@[p as int].exit@.len(),
        forall|y: int|
            0 <= y < d.plans@[p as int].exit@.len() && first_in(
                #[trigger] d.plans@[p as int].exit@[y],
                pool,
            ) ==> left@.contains(y as usize),
    ensures
        f.plan == p && f.pool == pool && pool_facts_ok(*d, f),
{
    let xs = &d.plans[p].exit;
    count(steps, left.len() as u64);
    let mut number: Option<usize> = None;
    let mut k: usize = 0;
    while k < left.len() && number.is_none()
        invariant
            p < d.plans@.len() && *xs == d.plans@[p as int].exit && k <= left@.len(),
            forall|i: int| 0 <= i < left@.len() ==> #[trigger] left@[i] < xs@.len(),
            number is None ==> forall|i: int|
                0 <= i < k ==> !number_in(xs@[#[trigger] left@[i] as int], pool as nat),
        decreases left@.len() - k,
    {
        if check_number_in(&xs[left[k]], pool) {
            number = Some(left[k]);
        }
        k += 1;
    }
    let copies = number.is_some()
        && matches!(device_unit_param_x(d, p, pool, steps), Some(Some(_)));
    proof {
        assert(xs@.len() == xs.len());
        if number is None {
            lemma_none_by_number(xs@, left@, pool);
        }
    }
    let f = PoolFacts { plan: p, pool, number, copies, left };
    proof {
        reveal(pool_facts_ok);
        reveal(by_number);
    }
    f
}

/// All of them are of plan `p`, one for each buffer, in the buffers' order.
spec fn facts_of_plan(d: DeploymentData, p: int, fs: Seq<PoolFacts>) -> bool {
    forall|i: int|
        0 <= i < fs.len() ==> pool_facts_ok(d, #[trigger] fs[i]) && fs[i].plan == p && fs[i].pool
            == i
}

/// What the exit facts of plan `p` have about each of its buffers: the facts are walked once, not
/// once a buffer.
fn all_pool_facts(d: &DeploymentData, p: usize, steps: &mut u64) -> (fs: Vec<PoolFacts>)
    requires
        p < d.plans@.len(),
    ensures
        facts_of_plan(*d, p as int, fs@),
{
    let mut lists = exits_by_buffer(d, p, steps);
    let ghost all = lists;
    let n = lists.lists();
    let mut fs: Vec<PoolFacts> = Vec::new();
    let mut b: usize = 0;
    while b < n
        invariant
            p < d.plans@.len() && b <= n && n == all@.len() && lists@.len() == n && fs@.len() == b,
            by_buffer(d.plans@[p as int].exit@, d.plans@[p as int].exit@.len() as int, all),
            forall|c: int| b <= c < n ==> #[trigger] lists@[c] == all@[c],
            facts_of_plan(*d, p as int, fs@),
        decreases n - b,
    {
        // There is a list for each buffer.
        let Some(left) = lists.swap_list(b, Vec::new()) else {
            return fs;
        };
        proof {
            assert(left@ == all@[b as int]);
            reveal(by_buffer);
        }
        fs.push(pool_facts(d, p, b as u64, left, steps));
        b += 1;
    }
    fs
}

/// `plan_keeps`, decided, for a plan whose written allocations `w` marks. `Err`: the exit fact that
/// is refused, or `None` for the plan itself.
fn check_plan_keeps(
    d: &DeploymentData,
    (q, x, same): (usize, usize, &Vec<bool>),
    c: &PagedCacheLayoutData,
    f: &PoolFacts,
    w: &Vec<bool>,
    steps: &mut u64,
) -> (r: Result<(), Option<usize>>)
    requires
        q < d.plans@.len() && pool_facts_ok(*d, *f) && f.pool == c.layout.pool.0,
        x < d.plans@[q as int].entry@.len(),
        same_allocs(*d, q as int, f.plan as int, same@),
        marked(*d, f.plan as int, w@, d.plans@[f.plan as int].units@.len() as int),
    ensures
        r is Ok ==> plan_keeps(
            *d,
            q as int,
            d.plans@[q as int].entry@[x as int],
            c.den(),
            f.plan as int,
        ),
{
    proof {
        assert(pool_facts_ok(*d, *f));
        reveal(pool_facts_ok);
    }
    let (p, left) = (f.plan, &f.left);
    let a = &d.plans[q].entry[x];
    let xs = &d.plans[p].exit;
    if !matches!(a, AssertData::Stores { .. }) || !check_same_buffers_among(
        d,
        (q, p, same),
        a,
        steps,
    ) {
        return Err(None);
    }
    count(steps, left.len() as u64);
    let mut found = false;
    let ghost mut at: int = 0;
    let mut k: usize = 0;
    while k < left.len()
        invariant
            p < d.plans@.len() && c.layout.pool.0 == f.pool,
            a is Stores,
            *xs == d.plans@[p as int].exit,
            k <= left@.len(),
            forall|j: int| 0 <= j < left@.len() ==> #[trigger] left@[j] < xs@.len(),
            found ==> about(*d, p as int, at, *a, c.den()),
            forall|j: int|
                0 <= j < k && about(*d, p as int, #[trigger] left@[j] as int, *a, c.den()) ==> found
                    && left@[j] == at && leaves_page(a.den(), xs@[left@[j] as int].den(), c.den()),
        decreases left@.len() - k,
    {
        let y = left[k];
        let e = &xs[y];
        if f.number == Some(y) {
            return Err(Some(y));
        }
        if check_exit_fact_about(a, e, c.layout.pool.0) {
            if found || !check_leaves_page(a, e, c) {
                return Err(Some(y));
            }
            proof {
                at = y as int;
                assert(about(*d, p as int, at, *a, c.den()));
            }
            found = true;
        }
        k += 1;
    }
    if f.number.is_some() {
        return Err(f.number);
    }
    if !found && !check_fact_cells_unwritten(d, p, a, w, steps) {
        return Err(None);
    }
    proof {
        lemma_about_listed(*d, *f, *a, c.den());
        reveal(plan_keeps);
    }
    Ok(())
}

/// `plan_restores`, decided, for a plan that says by its record's numbers what it leaves in the
/// cache's buffer. `Err`: the exit fact that is refused, or `None` for the plan itself.
fn find_restored_copy(
    d: &DeploymentData,
    (q, x, same): (usize, usize, &Vec<bool>),
    c: &PagedCacheLayoutData,
    f: &PoolFacts,
    steps: &mut u64,
) -> (r: Result<CopyAt, Option<usize>>)
    requires
        c.wf() && q < d.plans@.len() && pool_facts_ok(*d, *f) && f.pool == c.layout.pool.0,
        x < d.plans@[q as int].entry@.len(),
        same_allocs(*d, q as int, f.plan as int, same@),
    ensures
        r matches Ok(k) ==> plan_restores(
            *d,
            q as int,
            d.plans@[q as int].entry@[x as int],
            c.den(),
            f.plan as int,
        ) && says_page(*d, f.plan as int, d.plans@[q as int].entry@[x as int], c.den(), k),
{
    proof {
        assert(pool_facts_ok(*d, *f));
        reveal(pool_facts_ok);
    }
    let (p, left) = (f.plan, &f.left);
    let a = &d.plans[q].entry[x];
    let xs = &d.plans[p].exit;
    if !matches!(a, AssertData::Stores { .. }) || !check_same_buffers_among(
        d,
        (q, p, same),
        a,
        steps,
    ) {
        return Err(None);
    }
    count(steps, left.len() as u64);
    let mut n: Option<CopyAt> = None;
    let mut j: usize = 0;
    while j < left.len()
        invariant
            p < d.plans@.len() && a is Stores && c.wf() && c.layout.pool.0 == f.pool,
            *xs == d.plans@[p as int].exit && j <= left@.len(),
            forall|i: int| 0 <= i < left@.len() ==> #[trigger] left@[i] < xs@.len(),
            n is Some ==> exists|i: int| #[trigger] about(*d, p as int, i, *a, c.den()),
            forall|i: int|
                0 <= i < j && about(*d, p as int, #[trigger] left@[i] as int, *a, c.den())
                    ==> n is Some && by_param(xs@[left@[i] as int]) && device_page_form(
                    xs@[left@[i] as int].den(),
                    c.den(),
                    n->Some_0,
                ) && moved_value(xs@[left@[i] as int].den(), a.den()),
        decreases left@.len() - j,
    {
        let y = left[j];
        let e = &xs[y];
        if check_exit_fact_about(a, e, c.layout.pool.0) {
            let k = match find_device_page_params(e, c) {
                Some(k) if by_param_x(e) && check_moved_value(e, a) => k,
                _ => return Err(Some(y)),
            };
            if let Some(m) = &n {
                if m.device_unit != k.device_unit || m.row != k.row || m.first != k.first {
                    return Err(Some(y));
                };
            }
            assert(about(*d, p as int, y as int, *a, c.den()));
            n = Some(k);
        }
        j += 1;
    }
    match n {
        Some(k) => {
            proof {
                lemma_about_listed(*d, *f, *a, c.den());
                assert(says_page(*d, p as int, *a, c.den(), k)) by {
                    reveal(says_page);
                }
                reveal(plan_restores);
            }
            Ok(k)
        },
        None => Err(None),
    }
}

/// Plan `p` keeps the value that is read, or restores a page of it, whose numbers it gives: by how
/// it speaks of the buffer.
fn find_plan_part(
    d: &DeploymentData,
    (r, same): (&PagedRead, &Vec<bool>),
    f: &PoolFacts,
    w: &Vec<bool>,
    steps: &mut u64,
) -> (ok: Result<Option<CopyAt>, Option<usize>>)
    requires
        pool_facts_ok(*d, *f) && f.pool == r.cache.layout.pool.0 && r.plan < d.plans@.len()
            && r.fact < d.plans@[r.plan as int].entry@.len() && r.cache.wf(),
        same_allocs(*d, r.plan as int, f.plan as int, same@),
        marked(*d, f.plan as int, w@, d.plans@[f.plan as int].units@.len() as int),
    ensures
        ok matches Ok(n) ==> {
            let a = d.plans@[r.plan as int].entry@[r.fact as int];
            &&& plan_keeps(*d, r.plan as int, a, r.cache.den(), f.plan as int) || plan_restores(
                *d,
                r.plan as int,
                a,
                r.cache.den(),
                f.plan as int,
            )
            &&& part_is(*d, f.plan as int, a, r.cache.den(), n)
        },
{
    proof {
        reveal(part_is);
        reveal(plan_keeps);
    }
    if f.copies {
        let k = find_restored_copy(d, (r.plan, r.fact, same), &r.cache, f, steps)?;
        return Ok(Some(k));
    }
    check_plan_keeps(d, (r.plan, r.fact, same), &r.cache, f, w, steps)?;
    Ok(None)
}

// ---------------------------------------------------------------- Every fact
fn refuse_cells(cause: &'static str, q: usize, values: Vec<i64>) -> (r: Refusal) {
    let site = Site {
        plan: Some(q as u64),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Refusal::Failed { rule: Rule::ReachingDefs, cause, site, values }
}

/// An entry fact about a paged value, and the cache that it reads.
struct PagedRead {
    /// Its plan.
    plan: usize,
    /// Its place among the plan's entry facts.
    fact: usize,
    /// The cache.
    cache: PagedCacheLayoutData,
    /// The buffer of the block table that finds it: its store.
    table: u64,
    /// The parameter that counts the units of its buffer: its store too.
    count: Option<u64>,
}

/// `r` names an entry fact, which reads whole cells of its cache.
#[verifier::opaque]
spec fn read_ok(d: DeploymentData, r: PagedRead) -> bool {
    r.plan < d.plans@.len() && r.fact < d.plans@[r.plan as int].entry@.len() && r.cache.wf()
        && r.table == table_of(d.plans@[r.plan as int].entry@[r.fact as int]) && r.count
        == counted_by(d, r.plan as int, d.plans@[r.plan as int].entry@[r.fact as int])
        && reads_page(d.plans@[r.plan as int].entry@[r.fact as int].den(), r.cache.den())
}

/// Entry fact `x` of plan `q` is on the list.
#[verifier::opaque]
spec fn on_list(l: Seq<PagedRead>, q: int, x: int) -> bool {
    exists|i: int| 0 <= i < l.len() && (#[trigger] l[i]).plan == q && l[i].fact == x
}

/// Plan `p` keeps what `r` reads.
#[verifier::opaque]
spec fn keeps_read(d: DeploymentData, r: PagedRead, p: int) -> bool {
    plan_keeps(d, r.plan as int, d.plans@[r.plan as int].entry@[r.fact as int], r.cache.den(), p)
        || plan_restores(
        d,
        r.plan as int,
        d.plans@[r.plan as int].entry@[r.fact as int],
        r.cache.den(),
        p,
    )
}

/// The cache that entry fact `x` of plan `q` reads whole cells of; `None`: it is not about a paged
/// value.
fn paged_read(d: &DeploymentData, q: usize, x: usize, steps: &mut u64) -> (r: Result<
    Option<PagedCacheLayoutData>,
    Refusal,
>)
    requires
        q < d.plans@.len() && x < d.plans@[q as int].entry@.len(),
    ensures
        r matches Ok(None) ==> !paged(d.plans@[q as int].entry@[x as int]),
        r matches Ok(Some(c)) ==> paged(d.plans@[q as int].entry@[x as int]) && c.wf()
            && reads_page(d.plans@[q as int].entry@[x as int].den(), c.den()),
{
    let a = &d.plans[q].entry[x];
    count(steps, 1);
    if !paged_x(a) {
        return Ok(None);
    }
    let c = match find_page_fact_cache(a, false) {
        Some(c) if check_element_alone(a) && check_cells_apart(&c) => c,
        _ => return Err(refuse_cells(CAUSE_CELLS_READ, q, vec![x as i64])),
    };
    proof {
        reveal(reads_page);
    }
    Ok(Some(c))
}

/// One read more on the list.
proof fn lemma_listed_more(l: Seq<PagedRead>, r: PagedRead)
    ensures
        on_list(l.push(r), r.plan as int, r.fact as int),
        forall|q: int, x: int| on_list(l, q, x) ==> #[trigger] on_list(l.push(r), q, x),
{
    reveal(on_list);
    let m = l.push(r);
    assert(m[l.len() as int] == r);
    assert forall|q: int, x: int| on_list(l, q, x) implies #[trigger] on_list(m, q, x) by {
        let i = choose|i: int| 0 <= i < l.len() && (#[trigger] l[i]).plan == q && l[i].fact == x;
        assert(m[i] == l[i]);
    }
}

/// Every entry fact about a paged value, with its cache, or the refusal of the first that does not
/// read whole cells.
fn paged_reads(d: &DeploymentData, steps: &mut u64) -> (r: Result<Vec<PagedRead>, Refusal>)
    ensures
        r matches Ok(l) ==> forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
        r matches Ok(l) ==> forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && paged(
                #[trigger] d.plans@[q].entry@[x],
            ) ==> on_list(l@, q, x),
{
    let mut l: Vec<PagedRead> = Vec::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
            forall|p: int, x: int|
                0 <= p < q && 0 <= x < d.plans@[p].entry@.len() && paged(
                    #[trigger] d.plans@[p].entry@[x],
                ) ==> on_list(l@, p, x),
        decreases d.plans@.len() - q,
    {
        let mut x: usize = 0;
        while x < d.plans[q].entry.len()
            invariant
                q < d.plans@.len(),
                x <= d.plans@[q as int].entry@.len(),
                forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
                forall|p: int, y: int|
                    0 <= p < q && 0 <= y < d.plans@[p].entry@.len() && paged(
                        #[trigger] d.plans@[p].entry@[y],
                    ) ==> on_list(l@, p, y),
                forall|y: int|
                    0 <= y < x && paged(#[trigger] d.plans@[q as int].entry@[y]) ==> on_list(
                        l@,
                        q as int,
                        y,
                    ),
            decreases d.plans@[q as int].entry@.len() - x,
        {
            if let Some(cache) = paged_read(d, q, x, steps)? {
                let table = match find_unit_table(&d.plans[q].entry[x]) {
                    Some(t) => t,
                    None => return Err(refuse_cells(CAUSE_CELLS_READ, q, vec![x as i64])),
                };
                assert(d.plans@[q as int].entry@[x as int] matches AssertData::Stores { view, .. }
                    && view.cells@.len() > 0) by {
                    reveal(reads_page);
                    lemma_paged_word(d.plans@[q as int].entry@[x as int]);
                }
                let r = PagedRead {
                    plan: q,
                    fact: x,
                    cache,
                    table,
                    count: find_counting_param(d, q, &d.plans[q].entry[x]),
                };
                proof {
                    lemma_listed_more(l@, r);
                    assert(read_ok(*d, r)) by {
                        reveal(read_ok);
                    }
                }
                l.push(r);
            }
            x += 1;
        }
        q += 1;
    }
    Ok(l)
}

/// Whose value `r` reads, and where.
#[verifier::opaque]
spec fn read_place(d: DeploymentData, r: PagedRead) -> (GraphNodeId, PagedCacheLayout) {
    place_of(d.plans@[r.plan as int].entry@[r.fact as int].den(), r.cache.den())
}

/// Each of the first `n` reads has its value among `ps`.
#[verifier::opaque]
spec fn places_listed(
    d: DeploymentData,
    l: Seq<PagedRead>,
    n: int,
    ps: Seq<(GraphNodeId, PagedCacheLayout)>,
) -> bool {
    forall|i: int| 0 <= i < n ==> ps.contains(#[trigger] read_place(d, l[i]))
}

/// The values of `ps` agree, each two.
#[verifier::opaque]
spec fn all_agree(ps: Seq<(GraphNodeId, PagedCacheLayout)>) -> bool {
    forall|k: int, j: int|
        0 <= k < ps.len() && 0 <= j < ps.len() ==> places_agree(#[trigger] ps[k], #[trigger] ps[j])
}

/// The values that the reads at the places `firsts` of `l` read.
spec fn places_at(d: DeploymentData, l: Seq<PagedRead>, firsts: Seq<usize>) -> Seq<
    (GraphNodeId, PagedCacheLayout),
> {
    firsts.map_values(|k: usize| read_place(d, l[k as int]))
}

/// The values that the list reads agree, each two.
#[verifier::opaque]
spec fn reads_agree(d: DeploymentData, l: Seq<PagedRead>) -> bool {
    exists|ps: Seq<(GraphNodeId, PagedCacheLayout)>| #[trigger]
        all_agree(ps) && places_listed(d, l, l.len() as int, ps)
}

/// The value of read `i` against those listed so far (`firsts`, places in `l`): whether one of them
/// is the same, or the first that it does not agree with.
fn place_among(
    d: &DeploymentData,
    l: &Vec<PagedRead>,
    i: usize,
    firsts: &Vec<usize>,
    steps: &mut u64,
) -> (r: Result<bool, usize>)
    requires
        i < l@.len(),
        forall|j: int| 0 <= j < l@.len() ==> read_ok(*d, #[trigger] l@[j]),
        forall|k: int| 0 <= k < firsts@.len() ==> #[trigger] firsts@[k] < l@.len(),
    ensures
        r matches Ok(true) ==> places_at(*d, l@, firsts@).contains(read_place(*d, l@[i as int])),
        r matches Ok(false) ==> forall|k: int|
            0 <= k < firsts@.len() ==> places_agree(
                #[trigger] places_at(*d, l@, firsts@)[k],
                read_place(*d, l@[i as int]),
            ),
        r matches Err(k) ==> k < l@.len(),
{
    count(steps, firsts.len() as u64);
    let s = &l[i];
    assert(read_ok(*d, l@[i as int]));
    proof {
        reveal(read_ok);
        reveal(read_place);
    }
    let b = &d.plans[s.plan].entry[s.fact];
    let mut k: usize = 0;
    while k < firsts.len()
        invariant
            k <= firsts@.len(),
            i < l@.len() && *s == l@[i as int],
            s.plan < d.plans@.len() && s.fact < d.plans@[s.plan as int].entry@.len() && *b
                == d.plans@[s.plan as int].entry@[s.fact as int],
            forall|j: int| 0 <= j < l@.len() ==> read_ok(*d, #[trigger] l@[j]),
            forall|j: int| 0 <= j < firsts@.len() ==> #[trigger] firsts@[j] < l@.len(),
            forall|j: int|
                0 <= j < k ==> places_agree(
                    #[trigger] places_at(*d, l@, firsts@)[j],
                    read_place(*d, l@[i as int]),
                ),
        decreases firsts@.len() - k,
    {
        let at = firsts[k];
        let t = &l[at];
        let ghost ps = places_at(*d, l@, firsts@);
        assert(read_ok(*d, l@[at as int]) && ps[k as int] == read_place(*d, l@[at as int]));
        proof {
            reveal(read_ok);
            reveal(read_place);
        }
        let a = &d.plans[t.plan].entry[t.fact];
        if check_same_place(a, &t.cache, b, &s.cache) {
            assert(ps[k as int] == read_place(*d, l@[i as int]));
            return Ok(true);
        }
        if !check_places_agree(a, &t.cache, b, &s.cache) {
            return Err(at);
        }
        k += 1;
    }
    Ok(false)
}

/// One value more, which agrees with those listed.
proof fn lemma_agree_more(
    ps: Seq<(GraphNodeId, PagedCacheLayout)>,
    u: (GraphNodeId, PagedCacheLayout),
)
    requires
        all_agree(ps),
        forall|k: int| 0 <= k < ps.len() ==> places_agree(#[trigger] ps[k], u),
    ensures
        all_agree(ps.push(u)),
{
    reveal(all_agree);
    let qs = ps.push(u);
    assert forall|k: int, j: int| 0 <= k < qs.len() && 0 <= j < qs.len() implies places_agree(
        #[trigger] qs[k],
        #[trigger] qs[j],
    ) by {
        lemma_agrees_itself(u);
        if k < ps.len() && j < ps.len() {
            assert(qs[k] == ps[k] && qs[j] == ps[j]);
        } else if k < ps.len() {
            assert(places_agree(ps[k], u));
        } else if j < ps.len() {
            assert(places_agree(ps[j], u));
            lemma_agree_turned(ps[j], u);
        }
    }
}

/// The next read has its value on the list too.
proof fn lemma_place_more(
    d: DeploymentData,
    l: Seq<PagedRead>,
    n: int,
    ps: Seq<(GraphNodeId, PagedCacheLayout)>,
    qs: Seq<(GraphNodeId, PagedCacheLayout)>,
)
    requires
        places_listed(d, l, n, ps),
        ps.is_prefix_of(qs),
        qs.contains(read_place(d, l[n])),
    ensures
        places_listed(d, l, n + 1, qs),
{
    reveal(places_listed);
    assert forall|i: int| 0 <= i < n + 1 implies qs.contains(#[trigger] read_place(d, l[i])) by {
        if i < n {
            let u = read_place(d, l[i]);
            assert(ps.contains(u));
            let k = choose|k: int| 0 <= k < ps.len() && ps[k] == u;
            assert(qs[k] == u);
        }
    }
}

/// **The values that the list reads agree, each two**, or the refusal naming the first two that do
/// not. Each value is listed once, so the work is that of the reads times the values.
fn check_places(d: &DeploymentData, l: &Vec<PagedRead>, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
    ensures
        r is Ok ==> reads_agree(*d, l@),
{
    let mut firsts: Vec<usize> = Vec::new();
    assert(places_listed(*d, l@, 0, places_at(*d, l@, firsts@)) && all_agree(
        places_at(*d, l@, firsts@),
    )) by {
        reveal(places_listed);
        reveal(all_agree);
    }
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            forall|j: int| 0 <= j < l@.len() ==> read_ok(*d, #[trigger] l@[j]),
            forall|k: int| 0 <= k < firsts@.len() ==> #[trigger] firsts@[k] < l@.len(),
            places_listed(*d, l@, i as int, places_at(*d, l@, firsts@)) && all_agree(
                places_at(*d, l@, firsts@),
            ),
        decreases l@.len() - i,
    {
        let ghost before = places_at(*d, l@, firsts@);
        let ghost u = read_place(*d, l@[i as int]);
        match place_among(d, l, i, &firsts, steps) {
            Ok(true) => {},
            Ok(false) => {
                firsts.push(i);
                proof {
                    assert(places_at(*d, l@, firsts@) =~= before.push(u));
                    lemma_agree_more(before, u);
                    assert(before.push(u)[before.len() as int] == u);
                }
            },
            Err(k) => return Err(
                refuse_cells(
                    CAUSE_CELLS_PLACE,
                    l[i].plan,
                    vec![l[i].fact as i64, l[k].plan as i64, l[k].fact as i64],
                ),
            ),
        }
        proof {
            lemma_place_more(*d, l@, i as int, before, places_at(*d, l@, firsts@));
        }
        i += 1;
    }
    proof {
        reveal(reads_agree);
        assert(all_agree(places_at(*d, l@, firsts@)));
    }
    Ok(())
}

/// What plan `p` says of read `r` by its record's numbers stands on the list `said`, under each
/// name of the read's store.
#[verifier::opaque]
spec fn read_said(d: DeploymentData, r: PagedRead, p: int, said: Seq<Said>) -> bool {
    exists|n: Option<CopyAt>| #[trigger]
        part_is(d, p, d.plans@[r.plan as int].entry@[r.fact as int], r.cache.den(), n) && stands_so(
            said,
            r,
            n,
        )
}

/// Under each name.
#[verifier::opaque]
spec fn stands_so(said: Seq<Said>, r: PagedRead, n: Option<CopyAt>) -> bool {
    said_so(said, r.plan, (true, r.table), n) && (r.count matches Some(c) ==> said_so(
        said,
        r.plan,
        (false, c),
        n,
    ))
}

/// The two reads are of one store of one plan.
spec fn same_store(r: PagedRead, s: PagedRead) -> bool {
    r.plan == s.plan && (r.table == s.table || r.count is Some && r.count == s.count)
}

/// The list says one thing of them.
proof fn lemma_store_once(
    said: Seq<Said>,
    r: PagedRead,
    s: PagedRead,
    m: Option<CopyAt>,
    n: Option<CopyAt>,
)
    requires
        each_once(said) && same_store(r, s) && stands_so(said, r, m) && stands_so(said, s, n),
    ensures
        m == n,
{
    reveal(stands_so);
    if r.table == s.table {
        lemma_said_once(said, r.plan, (true, r.table), m, n);
    } else {
        lemma_said_once(said, r.plan, (false, r.count->Some_0), m, n);
    }
}

/// Puts on the list what the plan says of the read. `false`: it says another thing of another value
/// of the store.
fn say_read(said: &mut Vec<Said>, r: &PagedRead, n: Option<CopyAt>) -> (ok: bool)
    requires
        each_once(old(said)@),
    ensures
        each_once(final(said)@),
        ok ==> stands_so(final(said)@, *r, n) && forall|s: PagedRead, m: Option<CopyAt>|
            stands_so(old(said)@, s, m) ==> #[trigger] stands_so(final(said)@, s, m),
{
    proof {
        reveal(stands_so);
    }
    if !say(said, r.plan, (true, r.table), n) {
        return false;
    }
    match r.count {
        Some(c) => say(said, r.plan, (false, c), n),
        None => true,
    }
}

/// One read more on the list.
proof fn lemma_reads_said(
    d: DeploymentData,
    l: Seq<PagedRead>,
    i: int,
    p: int,
    before: Seq<Said>,
    said: Seq<Said>,
    n: Option<CopyAt>,
)
    requires
        0 <= i < l.len() && forall|j: int| 0 <= j < i ==> read_said(d, #[trigger] l[j], p, before),
        part_is(d, p, d.plans@[l[i].plan as int].entry@[l[i].fact as int], l[i].cache.den(), n)
            && stands_so(said, l[i], n),
        forall|s: PagedRead, m: Option<CopyAt>|
            stands_so(before, s, m) ==> #[trigger] stands_so(said, s, m),
    ensures
        forall|j: int| 0 <= j < i + 1 ==> read_said(d, #[trigger] l[j], p, said),
{
    reveal(read_said);
    assert forall|j: int| 0 <= j < i + 1 implies read_said(d, #[trigger] l[j], p, said) by {
        if j < i {
            let s = l[j];
            assert(read_said(d, s, p, before));
            let m = choose|m: Option<CopyAt>| #[trigger]
                part_is(d, p, d.plans@[s.plan as int].entry@[s.fact as int], s.cache.den(), m)
                    && stands_so(before, s, m);
            assert(stands_so(said, s, m));
        }
    }
}

/// Plan `p` says one page of all values of a store, or none.
#[verifier::opaque]
spec fn stores_whole(d: DeploymentData, l: Seq<PagedRead>, p: int) -> bool {
    forall|i: int, j: int|
        0 <= i < l.len() && 0 <= j < l.len() && same_store(#[trigger] l[i], #[trigger] l[j])
            ==> #[trigger] says_alike(
            d,
            p,
            d.plans@[l[i].plan as int].entry@[l[i].fact as int],
            d.plans@[l[j].plan as int].entry@[l[j].fact as int],
        )
}

/// `stores_whole`, by the list of what the plan says.
proof fn lemma_stores_whole(d: DeploymentData, l: Seq<PagedRead>, p: int, said: Seq<Said>)
    requires
        each_once(said),
        forall|i: int|
            0 <= i < l.len() ==> read_ok(d, #[trigger] l[i]) && read_said(d, l[i], p, said),
    ensures
        stores_whole(d, l, p),
{
    reveal(stores_whole);
    assert forall|i: int, j: int|
        0 <= i < l.len() && 0 <= j < l.len() && same_store(
            #[trigger] l[i],
            #[trigger] l[j],
        ) implies #[trigger] says_alike(
        d,
        p,
        d.plans@[l[i].plan as int].entry@[l[i].fact as int],
        d.plans@[l[j].plan as int].entry@[l[j].fact as int],
    ) by {
        let (r, s) = (l[i], l[j]);
        let (a, b) = (
            d.plans@[r.plan as int].entry@[r.fact as int],
            d.plans@[s.plan as int].entry@[s.fact as int],
        );
        assert(read_ok(d, r) && read_ok(d, s) && read_said(d, r, p, said) && read_said(
            d,
            s,
            p,
            said,
        ));
        reveal(read_said);
        let m = choose|n: Option<CopyAt>| #[trigger]
            part_is(d, p, a, r.cache.den(), n) && stands_so(said, r, n);
        let n = choose|n: Option<CopyAt>| #[trigger]
            part_is(d, p, b, s.cache.den(), n) && stands_so(said, s, n);
        lemma_store_once(said, r, s, m, n);
        assert(stores_cached_positions(a.den(), r.cache.den()) && stores_cached_positions(
            b.den(),
            s.cache.den(),
        )) by {
            reveal(read_ok);
            reveal(reads_page);
        }
        lemma_parts_alike(d, p, (a, r.cache.den()), (b, s.cache.den()), m);
    }
}

/// Every value stands on the list of reads, so the plans say one page of a store.
proof fn lemma_all_whole(d: DeploymentData, l: Seq<PagedRead>)
    requires
        forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] stores_whole(d, l, p),
        forall|i: int| 0 <= i < l.len() ==> read_ok(d, #[trigger] l[i]),
        forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && paged(
                #[trigger] d.plans@[q].entry@[x],
            ) ==> on_list(l, q, x),
    ensures
        one_page_each(d),
{
    assert forall|q: int, x: int, y: int, p: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && 0 <= y
            < d.plans@[q].entry@.len() && 0 <= p < d.plans@.len() && paged(d.plans@[q].entry@[x])
            && paged(d.plans@[q].entry@[y]) && one_store(
            d,
            q,
            d.plans@[q].entry@[x],
            d.plans@[q].entry@[y],
        ) implies #[trigger] says_alike(d, p, d.plans@[q].entry@[x], d.plans@[q].entry@[y]) by {
        assert(on_list(l, q, x) && on_list(l, q, y));
        reveal(on_list);
        let i = choose|i: int| 0 <= i < l.len() && (#[trigger] l[i]).plan == q && l[i].fact == x;
        let j = choose|j: int| 0 <= j < l.len() && (#[trigger] l[j]).plan == q && l[j].fact == y;
        assert(read_ok(d, l[i]) && read_ok(d, l[j]));
        assert(stores_whole(d, l, p));
        reveal(read_ok);
        reveal(stores_whole);
    }
    reveal(one_page_each);
}

/// Plan `p` keeps what each read of the list reads, and says one page of each store or none.
spec fn keeps_all(d: DeploymentData, l: Seq<PagedRead>, p: int) -> bool {
    stores_whole(d, l, p) && forall|i: int| 0 <= i < l.len() ==> keeps_read(d, #[trigger] l[i], p)
}

/// Plan `p` keeps what each read of the list reads, and says one page of each store or none; or the
/// refusal naming the first that it does not.
fn plan_keeps_all(d: &DeploymentData, l: &Vec<PagedRead>, p: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        p < d.plans@.len(),
        forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
    ensures
        r is Ok ==> keeps_all(*d, l@, p as int),
{
    let w = match written_allocs(d, p, steps) {
        Some(w) => w,
        None => return Err(refuse_cells(CAUSE_CELLS_PLAN, p, vec![])),
    };
    let mut said: Vec<Said> = Vec::new();
    let pools = all_pool_facts(d, p, steps);
    let mut same: Vec<bool> = Vec::new();
    proof {
        reveal(each_once);
    }
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            p < d.plans@.len(),
            facts_of_plan(*d, p as int, pools@),
            i > 0 ==> same_allocs(*d, l@[i - 1].plan as int, p as int, same@),
            each_once(said@) && forall|j: int|
                0 <= j < i ==> read_said(*d, #[trigger] l@[j], p as int, said@),
            marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
            forall|j: int| 0 <= j < l@.len() ==> read_ok(*d, #[trigger] l@[j]),
            forall|j: int| 0 <= j < i ==> keeps_read(*d, #[trigger] l@[j], p as int),
        decreases l@.len() - i,
    {
        let r = &l[i];
        assert(read_ok(*d, l@[i as int]));
        assert(r.plan < d.plans@.len() && r.fact < d.plans@[r.plan as int].entry@.len()
            && r.cache.wf()) by {
            reveal(read_ok);
        }
        // The reads of one plan stand together.
        if i == 0 || l[i - 1].plan != r.plan {
            same = list_same_allocs(d, r.plan, p, steps);
        }
        let pool = r.cache.layout.pool.0;
        if pool >= pools.len() as u64 {
            return Err(refuse_cells(CAUSE_CELLS_PLAN, r.plan, vec![r.fact as i64, p as i64]));
        }
        match find_plan_part(d, (r, &same), &pools[pool as usize], &w, steps) {
            Ok(n) => {
                let ghost before = said@;
                count(steps, said.len() as u64);
                if !say_read(&mut said, r, n) {
                    return Err(
                        refuse_cells(CAUSE_PAGE_PART, r.plan, vec![r.fact as i64, p as i64]),
                    );
                }
                proof {
                    lemma_reads_said(*d, l@, i as int, p as int, before, said@, n);
                }
            },
            Err(Some(y)) => return Err(
                refuse_cells(CAUSE_CELLS_LEFT, r.plan, vec![r.fact as i64, p as i64, y as i64]),
            ),
            Err(None) => return Err(
                refuse_cells(CAUSE_CELLS_PLAN, r.plan, vec![r.fact as i64, p as i64]),
            ),
        }
        assert(keeps_read(*d, l@[i as int], p as int)) by {
            reveal(keeps_read);
        }
        i += 1;
    }
    proof {
        lemma_stores_whole(*d, l@, p as int, said@);
    }
    Ok(())
}

/// What all plans keep is kept.
proof fn lemma_read_kept(d: DeploymentData, r: PagedRead)
    requires
        cache_writes_at_slots(d) && read_ok(d, r),
        forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] keeps_read(d, r, p),
        paged(d.plans@[r.plan as int].entry@[r.fact as int]),
    ensures
        page_kept(d, r.plan as int, d.plans@[r.plan as int].entry@[r.fact as int], r.cache.den()),
{
    reveal(read_ok);
    let (a, c) = (d.plans@[r.plan as int].entry@[r.fact as int], r.cache.den());
    assert(stores_cached_positions(a.den(), c)) by {
        reveal(reads_page);
    }
    reveal(cache_writes_at_slots);
    let e = choose|e: PagedCacheLayout|
        stores_cached_positions(a.den(), e) && #[trigger] all_plans_write_at_slots(d, e);
    lemma_one_cache(a.den(), e, c);
    assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] plan_keeps(
        d,
        r.plan as int,
        a,
        c,
        p,
    ) || plan_restores(d, r.plan as int, a, c, p) by {
        assert(keeps_read(d, r, p));
        reveal(keeps_read);
    }
    reveal(page_kept);
}

/// A fact about a paged value has its place on the list of values.
proof fn lemma_place_on(
    d: DeploymentData,
    l: Seq<PagedRead>,
    ps: Seq<(GraphNodeId, PagedCacheLayout)>,
    q: int,
    x: int,
    c: PagedCacheLayout,
)
    requires
        forall|i: int| 0 <= i < l.len() ==> read_ok(d, #[trigger] l[i]),
        places_listed(d, l, l.len() as int, ps) && on_list(l, q, x),
        stores_cached_positions(d.plans@[q].entry@[x].den(), c),
    ensures
        ps.contains(place_of(d.plans@[q].entry@[x].den(), c)),
{
    reveal(on_list);
    let i = choose|i: int| 0 <= i < l.len() && (#[trigger] l[i]).plan == q && l[i].fact == x;
    let a = d.plans@[q].entry@[x].den();
    assert(read_ok(d, l[i]));
    assert(stores_cached_positions(a, l[i].cache.den())) by {
        reveal(read_ok);
        reveal(reads_page);
    }
    lemma_one_cache(a, c, l[i].cache.den());
    reveal(places_listed);
    assert(ps.contains(read_place(d, l[i])));
    reveal(read_place);
}

/// The values that all plans' entry facts read lie apart.
proof fn lemma_all_placed(d: DeploymentData, l: Seq<PagedRead>)
    requires
        forall|i: int| 0 <= i < l.len() ==> read_ok(d, #[trigger] l[i]),
        forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && paged(
                #[trigger] d.plans@[q].entry@[x],
            ) ==> on_list(l, q, x),
        reads_agree(d, l),
    ensures
        values_placed(d),
{
    reveal(reads_agree);
    let ps = choose|ps: Seq<(GraphNodeId, PagedCacheLayout)>| #[trigger]
        all_agree(ps) && places_listed(d, l, l.len() as int, ps);
    assert forall|q: int, x: int, c: PagedCacheLayout, p: int, y: int, e: PagedCacheLayout|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && 0 <= p < d.plans@.len() && 0
            <= y < d.plans@[p].entry@.len() && paged(d.plans@[q].entry@[x]) && paged(
            d.plans@[p].entry@[y],
        ) && #[trigger] stores_cached_positions(d.plans@[q].entry@[x].den(), c)
            && #[trigger] stores_cached_positions(
            d.plans@[p].entry@[y].den(),
            e,
        ) implies places_agree(
        place_of(d.plans@[q].entry@[x].den(), c),
        place_of(d.plans@[p].entry@[y].den(), e),
    ) by {
        lemma_place_on(d, l, ps, q, x, c);
        lemma_place_on(d, l, ps, p, y, e);
        let (u, v) = (
            place_of(d.plans@[q].entry@[x].den(), c),
            place_of(d.plans@[p].entry@[y].den(), e),
        );
        let k = choose|k: int| 0 <= k < ps.len() && ps[k] == u;
        let j = choose|j: int| 0 <= j < ps.len() && ps[j] == v;
        reveal(all_agree);
        assert(places_agree(ps[k], ps[j]));
    }
    reveal(values_placed);
}

/// Every fact about a paged value is on the list, and all plans keep what the list reads.
proof fn lemma_all_kept(d: DeploymentData, l: Seq<PagedRead>)
    requires
        cache_writes_at_slots(d) && values_placed(d) && one_page_each(d),
        forall|i: int| 0 <= i < l.len() ==> read_ok(d, #[trigger] l[i]),
        forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] keeps_all(d, l, p),
        forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && paged(
                #[trigger] d.plans@[q].entry@[x],
            ) ==> on_list(l, q, x),
    ensures
        kept_cells(d),
{
    assert forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && paged(
            #[trigger] d.plans@[q].entry@[x],
        ) implies exists|c: PagedCacheLayout| #[trigger]
        page_kept(d, q, d.plans@[q].entry@[x], c) by {
        assert(on_list(l, q, x));
        reveal(on_list);
        let i = choose|i: int| 0 <= i < l.len() && (#[trigger] l[i]).plan == q && l[i].fact == x;
        assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] keeps_read(d, l[i], p) by {
            assert(keeps_all(d, l, p));
        }
        lemma_read_kept(d, l[i]);
    }
    reveal(kept_cells);
}

/// `plan_keeps_all`, asked of each plan: `l` are the reads of all plans.
struct PlanKeeps<'a> {
    d: &'a DeploymentData,
    l: Vec<PagedRead>,
}

impl PerPartCheck for PlanKeeps<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        forall|i: int| 0 <= i < self.l@.len() ==> read_ok(*self.d, #[trigger] self.l@[i])
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        keeps_all(*self.d, self.l@, p)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        plan_keeps_all(self.d, &self.l, p, steps)
    }
}

/// Every plan's yes, with the list of the reads, is `kept_cells`.
proof fn lemma_all_keep(all: PlanKeeps<'_>, yeses: Seq<()>)
    requires
        all_answered(all, yeses) && all.askable(),
        cache_writes_at_slots(*all.d) && reads_agree(*all.d, all.l@),
        forall|q: int, x: int|
            0 <= q < all.d.plans@.len() && 0 <= x < all.d.plans@[q].entry@.len() && paged(
                #[trigger] all.d.plans@[q].entry@[x],
            ) ==> on_list(all.l@, q, x),
    ensures
        kept_cells(*all.d),
{
    let (d, l) = (*all.d, all.l@);
    assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] keeps_all(d, l, p) by {
        reveal(all_answered);
        assert(all.answered(p, yeses[p]));
    }
    assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] stores_whole(d, l, p) by {
        assert(keeps_all(d, l, p));
    }
    lemma_all_placed(d, l);
    lemma_all_whole(d, l);
    lemma_all_kept(d, l);
}

/// **Every paged value that an entry fact reads is kept, cell by cell, by every plan, and lies
/// apart from the others** (`kept_cells`), or the refusal naming the plan, the fact and the plan
/// that does not keep it, or the other fact. `hands` ask the plans whether they keep it.
pub fn check_kept_cells<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        cache_writes_at_slots(*d),
    ensures
        r is Ok ==> kept_cells(*d),
{
    let l = paged_reads(d, steps)?;
    check_places(d, &l, steps)?;
    let question = PlanKeeps { d, l };
    let ghost asked = question;
    let _yeses = hands.every(question, d.plans.len(), steps)?;
    proof {
        lemma_all_keep(asked, _yeses@);
    }
    Ok(())
}

} // verus!
