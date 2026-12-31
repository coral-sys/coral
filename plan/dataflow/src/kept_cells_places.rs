//! **The paged values of one buffer lie apart** (`places_agree`). A page may keep several values,
//! as the latent and the key of a layer, whose rows differ in width: cell `v` of each is row
//! `v % pr` of page `v / pr`, at the value's own place in the page. So a record that stores one of
//! them stores no byte of another (`lemma_values_apart`).
//!
//! A node has one place in a buffer, whichever plan reads it, and two nodes lie apart. The nodes
//! have to be compared, not the places alone: two values at one place, with rows of one width,
//! would look like one.
//!
//! Two layouts are taken: one value after the other in the page, or the two side by side in each
//! row (`paged_value_layout::layouts_apart`).
//!
//! It compares facts that name one buffer. A second buffer over the same bytes is
//! `kept_cache_writes`' to refuse, event by event.
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::cells_apart;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_value_layout::{
    lemma_values_apart_in_pages, layouts_apart, value_end, value_fits_page,
};
use coral_plan_units::paged_value_layout::{layouts_apart_x, PagedValueLayoutData};
use crate::kept_cache_writes::PagedCacheLayoutData;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{cache_kept, cached_position_bytes, PagedCacheLayout};
use coral_plan_ir::data::*;
use coral_plan_units::bindings::node_eq;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::GraphNodeId;
use vstd::prelude::*;

verus! {

/// **Two values keep their rows in one kind of page, apart from one another**: pages of one size,
/// in which they share no byte. Each has its own width of elements.
#[verifier::opaque]
pub open spec fn values_apart(c: PagedCacheLayout, e: PagedCacheLayout) -> bool {
    c.layout.page_bytes == e.layout.page_bytes && layouts_apart(cache_kept(c), cache_kept(e))
}

/// Node `u.0` keeps its value in the rows `u.1`, and `v` likewise: in one buffer, one node has one
/// place, and two nodes lie apart.
#[verifier::opaque]
pub open spec fn places_agree(
    u: (GraphNodeId, PagedCacheLayout),
    v: (GraphNodeId, PagedCacheLayout),
) -> bool {
    u.1.layout.pool == v.1.layout.pool ==> if u.0 == v.0 {
        u.1 == v.1
    } else {
        values_apart(u.1, v.1)
    }
}

/// Whose value a fact is about, and in which rows.
// verus-lint: allow(no-new-open-spec): a pair
pub open spec fn place_of(a: MemAssert, c: PagedCacheLayout) -> (GraphNodeId, PagedCacheLayout) {
    (a->Stores_target.node, c)
}

/// **No byte is in a cell of each of two values that lie apart**, whichever cells they are: who
/// stores the one leaves the other alone.
pub proof fn lemma_values_apart(
    args: Args,
    c: PagedCacheLayout,
    e: PagedCacheLayout,
    v: int,
    w: int,
)
    requires
        c.layout.pool == e.layout.pool && values_apart(c, e),
        cells_apart(c) && 0 < c.layout.elements_per_row,
        cells_apart(e) && 0 < e.layout.elements_per_row,
    ensures
        cached_position_bytes(args, c, v).disjoint(cached_position_bytes(args, e, w)),
{
    reveal(values_apart);
    reveal(cells_apart);
    vstd::arithmetic::div_mod::lemma_mod_bound(v, c.rows_per_page);
    vstd::arithmetic::div_mod::lemma_mod_bound(w, e.rows_per_page);
    lemma_values_apart_in_pages(
        c.layout.page_bytes,
        cache_kept(c),
        cache_kept(e),
        (v / c.rows_per_page, v % c.rows_per_page),
        (w / e.rows_per_page, w % e.rows_per_page),
    );
}

/// The cache's rows in a page, as numbers.
pub(crate) fn page_layout_of_x(c: &PagedCacheLayoutData) -> (r: PagedValueLayoutData)
    ensures
        r.den() == cache_kept(c.den()),
{
    PagedValueLayoutData {
        w: c.layout.cell_width_bytes as i128,
        base: c.layout.first_row_offset as i128,
        rb: c.layout.row_bytes,
        ne: c.layout.elements_per_row,
        pr: c.rows_per_page,
    }
}

/// `value_fits_page` for the cache's rows, decided: where the last of them ends in a page, if they
/// fit it.
pub fn cached_positions_end(c: &PagedCacheLayoutData) -> (r: Option<i128>)
    ensures
        r matches Some(e) ==> value_fits_page(c.den().layout.page_bytes, cache_kept(c.den())) && e
            == value_end(cache_kept(c.den())),
{
    page_layout_of_x(c).find_rows_end(c.layout.page_bytes)
}

/// `values_apart`, decided.
fn check_values_apart(c: &PagedCacheLayoutData, e: &PagedCacheLayoutData) -> (r: bool)
    ensures
        r ==> values_apart(c.den(), e.den()),
{
    if c.layout.page_bytes != e.layout.page_bytes {
        return false;
    }
    proof {
        reveal(values_apart);
    }
    layouts_apart_x(c.layout.page_bytes, &page_layout_of_x(c), &page_layout_of_x(e))
}

/// The two facts are about one node's value in one place.
pub(crate) fn check_same_place(
    a: &AssertData,
    c: &PagedCacheLayoutData,
    b: &AssertData,
    e: &PagedCacheLayoutData,
) -> (r: bool)
    ensures
        r ==> place_of(a.den(), c.den()) == place_of(b.den(), e.den()),
{
    match (a, b) {
        (AssertData::Stores { target: t, .. }, AssertData::Stores { target: s, .. }) => {
            proof {
                reveal(AssertData::den);
            }
            node_eq(&t.node, &s.node) && c.same(e)
        },
        _ => false,
    }
}

/// `places_agree`, decided for two facts and their caches.
pub(crate) fn check_places_agree(
    a: &AssertData,
    c: &PagedCacheLayoutData,
    b: &AssertData,
    e: &PagedCacheLayoutData,
) -> (r: bool)
    ensures
        r ==> places_agree(place_of(a.den(), c.den()), place_of(b.den(), e.den())),
{
    proof {
        reveal(places_agree);
        reveal(AssertData::den);
    }
    if c.layout.pool.0 != e.layout.pool.0 {
        return true;
    }
    match (a, b) {
        (AssertData::Stores { target: t, .. }, AssertData::Stores { target: s, .. }) => if node_eq(
            &t.node,
            &s.node,
        ) {
            c.same(e)
        } else {
            check_values_apart(c, e)
        },
        _ => false,
    }
}

/// A value agrees with itself.
pub(crate) proof fn lemma_agrees_itself(u: (GraphNodeId, PagedCacheLayout))
    ensures
        places_agree(u, u),
{
    reveal(places_agree);
}

/// Which of two values comes first does not matter.
pub(crate) proof fn lemma_agree_turned(
    u: (GraphNodeId, PagedCacheLayout),
    v: (GraphNodeId, PagedCacheLayout),
)
    requires
        places_agree(u, v),
    ensures
        places_agree(v, u),
{
    reveal(places_agree);
    reveal(values_apart);
}

} // verus!
