//! **A record that restores a page restores it for every value of its store that one plan reads**
//! (`one_page_each`): any two that some plan finds together are compared, and no others. The values
//! that one block table finds stand and fall together: a request goes on from a page with all its
//! layers. So where a plan says a page of one of them by its record's numbers, it says the same
//! page of each other, by the same three numbers; and a plan that says none of one says none of
//! any.
//!
//! Two values are of one store (`one_store`) where one block table finds them, or where one
//! parameter counts the units of their buffers. A deployment on two GPUs has a table on each for
//! one store, and the plan's data does not say that the two are one; but the pages of a store are
//! as many on each, and a parameter of its own says how many. A deployment whose buffers have a
//! fixed length is held to the table alone.
//!
//! Whether each value is restored rightly is `kept_cells_check`'s.
use crate::page_copies::CopyAt;
#[cfg(verus_keep_ghost)]
use crate::restored_unit::by_number;
#[cfg(verus_keep_ghost)]
use crate::page_copies::{lemma_says_number, lemma_says_one, says_page};
#[cfg(verus_keep_ghost)]
use crate::kept_covers::paged;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{lemma_one_cache, stores_cached_positions, PagedCacheLayout};
use coral_plan_ir::data::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

/// Refused: a plan restores a page of one value of a store, and of another not, or another page
/// (`values` = the entry fact's index, the other plan).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PAGE_PART: &'static str =
    "a plan restores a page for one value of a store and not the same page for each other value that the block table finds";

/// The buffer of the block table that finds the value.
// verus-lint: allow(no-new-open-spec): one field
pub open spec fn table_of(a: AssertData) -> u64 {
    a->Stores_view.cells@[0].offset.words@[0].1.buffer.0
}

/// `table_of`, computed. `None`: no word finds the fact's cell.
pub(crate) fn find_unit_table(a: &AssertData) -> (r: Option<u64>)
    ensures
        r matches Some(t) ==> t == table_of(*a),
{
    match a {
        AssertData::Stores { view, .. } if !view.cells.is_empty()
            && !view.cells[0].offset.words.is_empty() => Some(
            view.cells[0].offset.words[0].1.buffer.0,
        ),
        _ => None,
    }
}

/// The parameter that counts the units of the buffer that the value lies in: the allocation of the
/// buffer is one tile, whose size has this parameter as its only variable. `None`: the allocation
/// is not so, for example because its size is a number of the plan.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn counted_by(d: DeploymentData, q: int, a: AssertData) -> Option<u64> {
    let (f, b) = (d.plans@[q].frame, a->Stores_view.cells@[0].buffer.0 as int);
    if b < f.buffers@.len() && f.buffers@[b].alloc < f.allocs@.len() {
        one_count(f.allocs@[f.buffers@[b].alloc as int].tiles@)
    } else {
        None
    }
}

/// The parameter that counts the one tile of an allocation.
// verus-lint: allow(no-new-open-spec): one term
pub open spec fn one_count(ts: Seq<LinearData>) -> Option<u64> {
    if ts.len() == 1 && ts[0].terms@.len() == 1 && ts[0].terms@[0].1 is Param {
        Some(ts[0].terms@[0].1->Param_0.0)
    } else {
        None
    }
}

/// `counted_by`, computed.
pub(crate) fn find_counting_param(d: &DeploymentData, q: usize, a: &AssertData) -> (r: Option<u64>)
    requires
        q < d.plans@.len() && a is Stores && a->Stores_view.cells@.len() > 0,
    ensures
        r == counted_by(*d, q as int, *a),
{
    let b = match a {
        AssertData::Stores { view, .. } => view.cells[0].buffer.0,
        _ => return None,
    };
    let f = &d.plans[q].frame;
    if b >= f.buffers.len() as u64 || f.buffers[b as usize].alloc >= f.allocs.len() as u64 {
        return None;
    }
    let ts = &f.allocs[f.buffers[b as usize].alloc as usize].tiles;
    if ts.len() != 1 || ts[0].terms.len() != 1 {
        return None;
    }
    match ts[0].terms[0].1 {
        VarData::Param(p) => Some(p.0),
        _ => None,
    }
}

/// **Two values that plan `q` finds are of one store**: by one block table, or in buffers whose
/// units one parameter counts.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn one_store(d: DeploymentData, q: int, a: AssertData, b: AssertData) -> bool {
    table_of(a) == table_of(b) || counted_by(d, q, a) is Some && counted_by(d, q, a) == counted_by(
        d,
        q,
        b,
    )
}

/// What plan `p` says by its record's numbers of the value that `a` reads from cache `c`: the page
/// of `n`, or none in the whole buffer.
#[verifier::opaque]
pub open spec fn part_is(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    n: Option<CopyAt>,
) -> bool {
    match n {
        Some(k) => says_page(d, p, a, c, k),
        None => !by_number(d, p, c.layout.pool.0),
    }
}

/// Plan `p` says of the two values one page, or of neither any.
#[verifier::opaque]
pub open spec fn says_alike(d: DeploymentData, p: int, a: AssertData, b: AssertData) -> bool {
    forall|c: PagedCacheLayout, e: PagedCacheLayout| #[trigger]
        stores_cached_positions(a.den(), c) && #[trigger] stores_cached_positions(b.den(), e)
            ==> by_number(d, p, c.layout.pool.0) == by_number(d, p, e.layout.pool.0) && forall|
            k: CopyAt,
        | #[trigger]
            says_page(d, p, a, c, k) ==> says_page(d, p, b, e, k)
}

/// **Every plan does so of each two values of one store that one plan reads.**
#[verifier::opaque]
pub open spec fn one_page_each(d: DeploymentData) -> bool {
    forall|q: int, x: int, y: int, p: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && 0 <= y
            < d.plans@[q].entry@.len() && 0 <= p < d.plans@.len() && paged(d.plans@[q].entry@[x])
            && paged(d.plans@[q].entry@[y]) && one_store(
            d,
            q,
            d.plans@[q].entry@[x],
            d.plans@[q].entry@[y],
        ) ==> #[trigger] says_alike(d, p, d.plans@[q].entry@[x], d.plans@[q].entry@[y])
}

/// Two values of which the plan says the same.
pub(crate) proof fn lemma_parts_alike(
    d: DeploymentData,
    p: int,
    ac: (AssertData, PagedCacheLayout),
    be: (AssertData, PagedCacheLayout),
    n: Option<CopyAt>,
)
    requires
        part_is(d, p, ac.0, ac.1, n) && part_is(d, p, be.0, be.1, n),
        stores_cached_positions(ac.0.den(), ac.1) && stores_cached_positions(be.0.den(), be.1),
    ensures
        says_alike(d, p, ac.0, be.0),
{
    let ((a, c0), (b, e0)) = (ac, be);
    reveal(part_is);
    if let Some(k) = n {
        lemma_says_number(d, p, a, c0, k);
        lemma_says_number(d, p, b, e0, k);
    }
    assert forall|c: PagedCacheLayout, e: PagedCacheLayout| #[trigger]
        stores_cached_positions(a.den(), c) && #[trigger] stores_cached_positions(
            b.den(),
            e,
        ) implies by_number(d, p, c.layout.pool.0) == by_number(d, p, e.layout.pool.0) && forall|
        k: CopyAt,
    | #[trigger]
        says_page(d, p, a, c, k) ==> says_page(d, p, b, e, k) by {
        lemma_one_cache(a.den(), c, c0);
        lemma_one_cache(b.den(), e, e0);
        assert forall|k: CopyAt| #[trigger] says_page(d, p, a, c, k) implies says_page(
            d,
            p,
            b,
            e,
            k,
        ) by {
            lemma_says_number(d, p, a, c, k);
            lemma_says_one(d, p, a, c, k, n->Some_0);
        }
    }
    reveal(says_alike);
}

// ---------------------------------------------------------------- The check
/// A store by one of its two names: its block table's buffer (`true`), or the parameter that counts
/// its units.
pub(crate) type StoreKey = (bool, u64);

/// What a plan says of the values that plan `plan` finds in store `key`.
pub(crate) struct Said {
    /// The plan that serves.
    pub(crate) plan: usize,
    /// The store.
    pub(crate) key: StoreKey,
    /// The page's numbers; `None`: no page.
    pub(crate) page: Option<CopyAt>,
}

/// No two of the list are about one store of one plan.
#[verifier::opaque]
pub(crate) open spec fn each_once(l: Seq<Said>) -> bool {
    forall|i: int, j: int|
        0 <= i < l.len() && 0 <= j < l.len() && (#[trigger] l[i]).plan == (#[trigger] l[j]).plan
            && l[i].key == l[j].key ==> i == j
}

/// The list has the store, with these numbers.
#[verifier::opaque]
pub(crate) open spec fn said_so(
    l: Seq<Said>,
    plan: usize,
    key: StoreKey,
    page: Option<CopyAt>,
) -> bool {
    exists|i: int|
        0 <= i < l.len() && (#[trigger] l[i]).plan == plan && l[i].key == key && l[i].page == page
}

/// The list says one thing of a store.
pub(crate) proof fn lemma_said_once(
    l: Seq<Said>,
    plan: usize,
    key: StoreKey,
    m: Option<CopyAt>,
    n: Option<CopyAt>,
)
    requires
        each_once(l) && said_so(l, plan, key, m) && said_so(l, plan, key, n),
    ensures
        m == n,
{
    reveal(each_once);
    reveal(said_so);
}

/// It says so of a store also with one entry more.
proof fn lemma_said_stays(
    l: Seq<Said>,
    more: Said,
    plan: usize,
    key: StoreKey,
    page: Option<CopyAt>,
)
    requires
        said_so(l, plan, key, page),
    ensures
        said_so(l.push(more), plan, key, page),
{
    reveal(said_so);
    let i = choose|i: int|
        0 <= i < l.len() && (#[trigger] l[i]).plan == plan && l[i].key == key && l[i].page == page;
    assert(l.push(more)[i] == l[i]);
}

/// The same numbers.
fn same_page(m: &Option<CopyAt>, n: &Option<CopyAt>) -> (r: bool)
    ensures
        r == (*m == *n),
{
    match (m, n) {
        (Some(m), Some(n)) => m.device_unit == n.device_unit && m.row == n.row && m.first
            == n.first,
        (None, None) => true,
        _ => false,
    }
}

/// Puts on the list what the plan says of one value, or finds it there. `false`: it says another
/// thing of another value of the store.
pub(crate) fn say(l: &mut Vec<Said>, plan: usize, key: StoreKey, page: Option<CopyAt>) -> (r: bool)
    requires
        each_once(old(l)@),
    ensures
        each_once(final(l)@),
        r ==> said_so(final(l)@, plan, key, page),
        forall|q: usize, t: StoreKey, n: Option<CopyAt>|
            said_so(old(l)@, q, t, n) ==> #[trigger] said_so(final(l)@, q, t, n),
{
    let ghost before = l@;
    let mut i: usize = 0;
    while i < l.len()
        invariant
            l@ == before && before == old(l)@ && each_once(before) && i <= l@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] l@[j]).plan != plan || l@[j].key != key,
        decreases l@.len() - i,
    {
        if l[i].plan == plan && l[i].key.0 == key.0 && l[i].key.1 == key.1 {
            let r = same_page(&l[i].page, &page);
            proof {
                reveal(said_so);
            }
            return r;
        }
        i += 1;
    }
    l.push(Said { plan, key, page });
    proof {
        reveal(each_once);
        assert(l@ == before.push(l@.last()));
        assert forall|q: usize, t: StoreKey, n: Option<CopyAt>|
            said_so(before, q, t, n) implies #[trigger] said_so(l@, q, t, n) by {
            lemma_said_stays(before, l@.last(), q, t, n);
        }
        assert(said_so(l@, plan, key, page)) by {
            reveal(said_so);
            assert(l@[before.len() as int].page == page);
        }
    }
    true
}

} // verus!
