//! **Every event of every plan stores into a kept cache only in the rows its own slot table names**
//! (`cache_writes_at_slots`).
//!
//! A cache row that an entry fact reads was written by an earlier record, and records of other
//! requests ran since. This check gives the plan's half of "none of them wrote it": for each entry
//! fact whose cell loads a page word, and for every event of every plan, a byte that the event may
//! store and that lies in row `v` of the fact's cache is stored at a token whose slot word is `v`;
//! or, in a cache that keeps one row for several places (`PagedCacheLayout::places`), the last
//! place of row `v`, since the slots count places. The slot word is the one that the event's own
//! `Apart` fact speaks of, so the record check, which compares that table with the batch, says
//! which rows a record writes.
//!
//! Decided for one event: it writes no tile of the cache's buffer (`event_quiet`); or each of its
//! write views has the cache write's form, and either has the fact's place in the page (keys or
//! values, one layer), so that its rows are the slots, or rows, maybe of another width, that lie
//! elsewhere in the page (`write_matches_layout`), or stores in buffers that share no byte with the
//! cache's (`elsewhere`): one launch may keep a row and give a result. Any other event is refused
//! by name, and so is an entry fact whose cell lies where a page's word says and that has not the
//! paged form: nobody would speak for its rows. A fact that another word finds is no row of a
//! cache, and its own kind of kept state judges it.
//!
//! A plan that copies pages back has no slots. A parameter of its record says which page of the
//! buffer it leaves, and its exit facts say it so (`restored_unit::by_number`): its events are held
//! against that page (`restored_unit_check`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::question_mark,
    clippy::manual_range_contains,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use coral_plan_ir::bounds::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::plans_listed;
use coral_plan_analysis::int_pass::*;
#[cfg(verus_keep_ghost)]
use crate::kept_covers::paged;
use crate::kept_covers::paged_x;
#[cfg(verus_keep_ghost)]
use crate::cache_writers::{at_plan, each_right, event_off_cache};
use crate::cache_writers::{check_writers, AsksWriters, Writer, WriterFault};
#[cfg(verus_keep_ghost)]
use crate::restored_unit::{by_number, stores_by_number};
use crate::restored_unit_check::{any_number_x, device_unit_param_x, check_plan_stores_in_device_unit};
use crate::kv_terms::*;
use coral_plan_analysis::lists::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{
    bytes_apart::bufs_apart, inside::view_fits_pre, reach_sound::lemma_quiet_misses_buffer,
};
use coral_plan_analysis::order::*;
use coral_plan_ir::place::*;
use coral_plan_analysis::reach_sound::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::{affine_eq, kind_eq, linear_eq};
use coral_plan_analysis::tiles::*;
use coral_plan_analysis::touch::*;
use coral_plan_units::paged_value_layout::{layouts_apart_x, check_write_place, PagedValueLayoutData};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_value_layout::{
    lemma_page_elements_apart, lemma_cached_positions_apart, layouts_apart, write_place_ok,
    PagedValueLayout,
};
use crate::values_kv::*;
use crate::values_kv_x::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_cell_in_rows, lemma_page_shift};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{lemma_mul_is_commutative, lemma_mul_nonnegative},
};
use std::sync::Arc;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: an entry fact's cell lies where a page's word says and has not the paged cache's form
/// (`values` = the plan, the fact).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CACHE_FORM: &'static str =
    "an entry fact's cell lies where a page's word says and has not the form of a paged cache";

/// Refused: an event writes into a kept cache and is not its write, row by row (the site names the
/// cache's buffer; `values` = the event, and -1 or nothing where the plan is refused for no single
/// event).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CACHE_WRITE: &'static str =
    "an event writes into a kept cache in another form than row by row at its slots";

/// Refused: a plan lacks the buffer of a kept cache, or its tiles cannot be listed (the site names
/// the buffer that is missing; `values` = the event, where the refusal is of one).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CACHE_TILES: &'static str =
    "a plan lacks a kept cache's buffer, or its tiles cannot be listed";

// ---------------------------------------------------------------- The layout of a cache
/// The buffer and layout of one kept cache. A *cached position* is what the cache keeps for one
/// position of a text, or once for `places` positions in a row.
pub ghost struct PagedCacheLayout {
    /// The buffer, the cells' width, the bytes of a page and of a cached position, the elements of
    /// a cached position.
    pub layout: KvPoolLayout,
    /// Where cached position 0 of a page starts.
    pub base: int,
    /// Cached positions a page.
    pub rows_per_page: int,
    /// The places of a text that a cached position stands for: 1 where every place has one; a value
    /// kept once in `k` places has a cached position for the last place of each `k`.
    pub places: int,
}

/// The bytes of cached position `v`: number `v % rows_per_page` of page `v / rows_per_page`.
// verus-lint: allow(no-new-open-spec): the bytes the engine speaks of
pub open spec fn cached_position_bytes(args: Args, c: PagedCacheLayout, v: int) -> ISet<Addr> {
    byte_range(
        addr_plus(
            args.base[c.layout.pool],
            c.base + c.layout.page_bytes * (v / c.rows_per_page) + c.layout.row_bytes * (v
                % c.rows_per_page),
        ),
        (c.layout.elements_per_row * c.layout.cell_type.width) as nat,
    )
}

/// `w` bytes from byte `y` of a place lie in the `p` bytes from the place, where `y + w` is no more
/// than `p`.
pub(crate) proof fn lemma_range_in(base: Addr, o: int, y: int, w: nat, p: int)
    requires
        0 <= y && y + w <= p,
    ensures
        byte_range(addr_plus(base, o + y), w).subset_of(byte_range(addr_plus(base, o), p as nat)),
        o == 0 ==> byte_range(addr_plus(base, y), w).subset_of(byte_range(base, p as nat)),
{
}

/// Fact `a` stores one value a row in cache `c`: its cell at row `r` (coordinate 4) of the page
/// that its one word names, element `e` (coordinate 1). Its name says how many places a row has:
/// row `j` is named by the place `closing_place(places, j)`, so by an index with the number
/// `places - 1`.
pub closed spec fn stores_cached_positions(a: MemAssert, c: PagedCacheLayout) -> bool {
    a matches MemAssert::Stores { view: v, target: t } && {
        &&& c.places == t.index.linear.constant + 1
        &&& v.rank == 5 && v.bounds.len() == 5 && v.bounds[1] == linear_sum(
            c.layout.elements_per_row,
            seq![],
        ) && v.bounds[4] == linear_sum(c.rows_per_page, seq![])
        &&& v.cells.len() == 1 && v.cells[0].buffer == c.layout.pool && v.cells[0].dtype
            == c.layout.cell_type
        &&& v.cells[0].offset.linear == linear_sum(
            c.base,
            seq![(c.layout.row_bytes, dim(4)), (c.layout.cell_type.width as int, dim(1))],
        )
        &&& v.cells[0].offset.words.len() == 1 && v.cells[0].offset.words[0].0
            == c.layout.page_bytes
        &&& c.rows_per_page > 0 && c.layout.cell_type.width > 0
    }
}

/// The pool of a paged fact is the buffer of its one cell, and a page's bytes are what its one word
/// is multiplied by.
pub proof fn lemma_paged_unit(a: AssertData, c: PagedCacheLayout)
    requires
        stores_cached_positions(a.den(), c),
    ensures
        a matches AssertData::Stores { view, .. } && view.cells@.len() == 1 && c.layout.pool
            == BufferId(view.cells@[0].buffer.0 as nat) && view.cells@[0].offset.words@.len() == 1
            && view.cells@[0].offset.words@[0].0 == c.layout.page_bytes && 0 < c.rows_per_page,
{
    reveal(AssertData::den);
    reveal(ViewData::den);
    let v = a->Stores_view;
    assert(a.den()->Stores_view.cells[0] == v.cells@[0].den());
    assert(v.cells@[0].den().offset.words[0] == (
        v.cells@[0].offset.words@[0].0 as int,
        v.cells@[0].offset.words@[0].1.den(),
    ));
}

/// The fact's name says how many places a row of its cache has.
pub(crate) proof fn lemma_paged_places(a: MemAssert, c: PagedCacheLayout)
    requires
        stores_cached_positions(a, c),
    ensures
        a matches MemAssert::Stores { target, .. } && c.places == target.index.linear.constant + 1,
{
}

// ---------------------------------------------------------------- The statement
/// **An `Apart` fact that names the rows a write goes to**: its first family is guarded by its own
/// value, `slot >= 0`. A cache write has this form; another `Apart` fact, such as "no request reads
/// a row that another one writes", has not, and says nothing of a cache.
// verus-lint: allow(no-new-open-spec): the form by which the engine tells the two apart
pub open spec fn names_slots(a: MemAssert) -> bool {
    a matches MemAssert::Apart { left, .. } && left.guards == seq![left.value]
}

/// Token `at.1` of the `Apart` fact at place `at.0` of `e`'s integer precondition names row `v`: a
/// point of its left family's box, so a token in use, where the family's guards hold and its value,
/// the slot word, is `v`.
// verus-lint: allow(no-new-open-spec): what the engine compares with its slot table
pub open spec fn names_at(e: AtomicEvent, m: Mem, args: Args, at: (int, int), v: int) -> bool {
    &&& 0 <= at.0 < e.int_pre.len() && names_slots(e.int_pre[at.0])
    &&& e.int_pre[at.0] matches MemAssert::Apart { left, .. } && in_box(
        args,
        seq![at.1],
        left.rank,
        left.bounds,
    ) && guards_hold(m, args, seq![at.1], left.guards) && eval_affine(
        m,
        args,
        seq![at.1],
        left.value,
    ) == Some(v)
}

/// **Fact `a` is write view `w`'s own**: it names the rows of a write, and the one word of its
/// value, the slot word, is a word of the view's guards: of the same buffer, index and kind.
// verus-lint: allow(no-new-open-spec): what ties a write to the slot table that the engine compares
#[verifier::opaque]
pub open spec fn own_fact(w: View, a: MemAssert) -> bool {
    &&& names_slots(a)
    &&& a matches MemAssert::Apart { left, .. } && left.value.words.len() == 1 && exists|
        g: int,
        x: int,
    |
        0 <= g < w.guards.len() && 0 <= x < w.guards[g].words.len() && (
        #[trigger] w.guards[g].words[x]).1 == left.value.words[0].1
}

/// Write `at.2` of event `e` stores byte `y`, and token `at.1` of its own fact, the one at place
/// `at.0`, names row `v`.
// verus-lint: allow(no-new-open-spec): what the engine compares with its slot table, for one write
pub open spec fn stores_at_own_slot(
    e: AtomicEvent,
    mem: (Mem, Args),
    at: (int, int, int),
    v: int,
    y: Addr,
) -> bool {
    &&& names_at(e, mem.0, mem.1, (at.0, at.1), v)
    &&& 0 <= at.2 < e.writes.len() && view_write_bytes(mem.0, mem.1, e.writes[at.2]).contains(y)
    &&& own_fact(e.writes[at.2], e.int_pre[at.0])
}

/// Event `e` of plan `q` stores a byte into row `v >= 0` of cache `c` only by a write whose own
/// fact names the place that the row is of, `closing_place(c.places, v)`: `v` itself where every
/// place has a row. (For a row that lies in the buffer.) So with several stores in one event the
/// slots of another store say nothing of the byte.
#[verifier::opaque]
pub open spec fn event_writes_at_slots(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    c: PagedCacheLayout,
) -> bool {
    forall|args: Args, m: Mem, v: int, y: Addr|
        args_ok(d, q, args) && ints_hold(e.int_pre, m, args) && 0 <= v && cached_position_bytes(
            args,
            c,
            v,
        ).subset_of(buffer_bytes(args, d.plans[q as int].frame, c.layout.pool))
            && #[trigger] cached_position_bytes(args, c, v).contains(y)
            && #[trigger] views_write_bytes(m, args, e.writes).contains(y) ==> exists|
            at: (int, int, int),
        | #[trigger]
            stores_at_own_slot(e, (m, args), at, closing_place(c.places, v), y)
}

/// Every event of unit `u` of plan `p` stores into cache `c` row by row.
#[verifier::opaque]
pub open spec fn unit_writes_at_slots(
    dx: DeploymentData,
    p: int,
    u: int,
    c: PagedCacheLayout,
) -> bool {
    forall|j: int|
        0 <= j < contract_of(dx.den(), p as nat, u).events.len() ==> event_writes_at_slots(
            dx.den(),
            p as nat,
            #[trigger] contract_of(dx.den(), p as nat, u).events[j],
            c,
        )
}

/// Every event of plan `p` stores into cache `c` row by row.
#[verifier::opaque]
pub open spec fn plan_writes_at_slots(dx: DeploymentData, p: int, c: PagedCacheLayout) -> bool {
    forall|u: int|
        0 <= u < dx.plans@[p].units@.len() ==> #[trigger] unit_writes_at_slots(dx, p, u, c)
}

/// **Plan `p` stores into the cache only where it says**: at the rows that its slots name, or,
/// where its record's numbers say which page it leaves (`by_number`), in that page.
#[verifier::opaque]
pub open spec fn plan_by_cells(dx: DeploymentData, p: int, c: PagedCacheLayout) -> bool {
    if by_number(dx, p, c.layout.pool.0) {
        stores_by_number(dx, p, c)
    } else {
        plan_writes_at_slots(dx, p, c)
    }
}

/// Every plan stores into cache `c` only where it says (`plan_by_cells`).
#[verifier::opaque]
pub open spec fn all_plans_write_at_slots(dx: DeploymentData, c: PagedCacheLayout) -> bool {
    forall|p: int| 0 <= p < dx.plans@.len() ==> #[trigger] plan_by_cells(dx, p, c)
}

/// **Every entry fact about a value in a page stores the rows of a cache, and every event of every
/// plan stores into that cache only at the rows its own slots name, or in the page that its
/// record's numbers say.**
#[verifier::opaque]
pub open spec fn cache_writes_at_slots(dx: DeploymentData) -> bool {
    forall|q: int, x: int|
        0 <= q < dx.plans@.len() && 0 <= x < dx.plans@[q].entry@.len() && paged(
            #[trigger] dx.plans@[q].entry@[x],
        ) ==> exists|c: PagedCacheLayout|
            stores_cached_positions(dx.plans@[q].entry@[x].den(), c)
                && #[trigger] all_plans_write_at_slots(dx, c)
}

/// The parts of a paged fact's one cell.
pub proof fn lemma_paged_cell(a: MemAssert, c: PagedCacheLayout)
    requires
        stores_cached_positions(a, c),
    ensures
        a matches MemAssert::Stores { view, .. } && view.rank == 5 && view.bounds.len() == 5
            && view.bounds[4].constant == c.rows_per_page && view.cells.len() == 1
            && view.cells[0].buffer == c.layout.pool && view.cells[0].offset.words.len() == 1,
{
}

/// How many elements a row of a paged fact has: those of its cache.
pub proof fn lemma_paged_elements(a: MemAssert, c: PagedCacheLayout)
    requires
        stores_cached_positions(a, c),
    ensures
        a matches MemAssert::Stores { view, .. } && view.bounds.len() == 5 && view.bounds[1] == (
        Linear { constant: c.layout.elements_per_row, terms: seq![], stride_terms: seq![] }),
{
}

/// **A point of a paged fact lies in one row**: the row of its page word and its row coordinate.
pub proof fn lemma_point_in_cached_position(
    m: Mem,
    args: Args,
    a: MemAssert,
    c: PagedCacheLayout,
    pt: Point,
    q: int,
)
    requires
        stores_cached_positions(a, c),
        in_box(args, pt, a->Stores_view.rank, a->Stores_view.bounds),
        word_value(m, args, pt, a->Stores_view.cells[0].offset.words[0].1) == Some(q),
    ensures
        cell_bytes(m, args, pt, a->Stores_view.cells[0]).subset_of(
            cached_position_bytes(args, c, c.rows_per_page * q + pt[4]),
        ),
{
    lemma_box5(args, pt, a->Stores_view.bounds);
    lemma_lin0(args, pt, c.layout.elements_per_row);
    lemma_lin0(args, pt, c.rows_per_page);
    lemma_element_in_cached_position(m, args, a, c, pt, q);
}

/// The same wherever the element is one of the row's and the row one of the page's.
pub proof fn lemma_element_in_cached_position(
    m: Mem,
    args: Args,
    a: MemAssert,
    c: PagedCacheLayout,
    pt: Point,
    q: int,
)
    requires
        stores_cached_positions(a, c),
        pt.len() == 5 && 0 <= pt[1] < c.layout.elements_per_row && 0 <= pt[4] < c.rows_per_page,
        word_value(m, args, pt, a->Stores_view.cells[0].offset.words[0].1) == Some(q),
    ensures
        cell_bytes(m, args, pt, a->Stores_view.cells[0]).subset_of(
            cached_position_bytes(args, c, c.rows_per_page * q + pt[4]),
        ),
{
    let v = a->Stores_view;
    let (w, cell) = (c.layout.cell_type.width as int, v.cells[0]);
    lemma_lin2(args, pt, c.base, (c.layout.row_bytes, 4), (w, 1));
    let kw = cell.offset.words[0];
    lemma_aff_w1(m, args, pt, cell.offset.linear, kw);
    assert(cell.offset.words =~= seq![kw]);
    assert(cell.offset == Affine { linear: cell.offset.linear, words: seq![kw] });
    lemma_fundamental_div_mod_converse(c.rows_per_page * q + pt[4], c.rows_per_page, q, pt[4]);
    lemma_mul_is_commutative(c.rows_per_page, q);
    lemma_cell_in_rows(w, c.layout.elements_per_row, c.layout.elements_per_row * w, 1, pt[1], 0);
}

/// The bounds that a cache's rows say.
pub(crate) proof fn lemma_paged_box(a: MemAssert, c: PagedCacheLayout)
    requires
        stores_cached_positions(a, c),
    ensures
        a matches MemAssert::Stores { view, .. } && view.rank == 5 && view.bounds.len() == 5
            && view.bounds[1] == linear_sum(c.layout.elements_per_row, seq![]) && view.bounds[4]
            == linear_sum(c.rows_per_page, seq![]) && 0 < c.rows_per_page && 0
            < view.cells[0].dtype.width,
{
}

/// The one cell of a paged fact has an address where its page word has a value.
pub(crate) proof fn lemma_paged_addr(
    m: Mem,
    args: Args,
    a: MemAssert,
    c: PagedCacheLayout,
    pt: Point,
    q: int,
)
    requires
        stores_cached_positions(a, c),
        args.base.contains_key(c.layout.pool),
        in_box(args, pt, a->Stores_view.rank, a->Stores_view.bounds),
        word_value(m, args, pt, a->Stores_view.cells[0].offset.words[0].1) == Some(q),
    ensures
        cell_addr(m, args, pt, a->Stores_view.cells[0]) is Some,
        a->Stores_view.cells.len() == 1 && 0 < a->Stores_view.cells[0].dtype.width,
{
    let cell = a->Stores_view.cells[0];
    let kw = cell.offset.words[0];
    lemma_lin2(args, pt, c.base, (c.layout.row_bytes, 4), (c.layout.cell_type.width as int, 1));
    lemma_aff_w1(m, args, pt, cell.offset.linear, kw);
    assert(cell.offset.words =~= seq![kw]);
    assert(cell.offset == Affine { linear: cell.offset.linear, words: seq![kw] });
}

/// A fact has the rows of one cache only.
pub proof fn lemma_one_cache(a: MemAssert, c: PagedCacheLayout, e: PagedCacheLayout)
    requires
        stores_cached_positions(a, c) && stores_cached_positions(a, e),
    ensures
        c == e,
{
    let v = a->Stores_view;
    let l = v.cells[0].offset.linear;
    assert(l.terms[0] == (c.layout.row_bytes, dim(4)) && l.terms[0] == (
        e.layout.row_bytes,
        dim(4),
    ));
    assert(v.bounds[1].constant == c.layout.elements_per_row && v.bounds[1].constant
        == e.layout.elements_per_row);
    assert(v.bounds[4].constant == c.rows_per_page && v.bounds[4].constant == e.rows_per_page);
    assert(l.constant == c.base && l.constant == e.base);
}

/// Where the one cell of a paged fact lies in its buffer: its page, its row and its element.
pub(crate) proof fn lemma_paged_offset(
    m: Mem,
    args: Args,
    a: MemAssert,
    c: PagedCacheLayout,
    pt: Point,
)
    requires
        stores_cached_positions(a, c),
        pt.len() == 5,
    ensures
        a->Stores_view.cells.len() == 1 && a->Stores_view.cells[0].dtype == c.layout.cell_type
            && a->Stores_view.cells[0].buffer == c.layout.pool,
        eval_affine(m, args, pt, a->Stores_view.cells[0].offset) == match word_value(
            m,
            args,
            pt,
            a->Stores_view.cells[0].offset.words[0].1,
        ) {
            Some(q) => Some(
                c.base + c.layout.row_bytes * pt[4] + c.layout.cell_type.width * pt[1]
                    + c.layout.page_bytes * q,
            ),
            None => None,
        },
{
    let cell = a->Stores_view.cells[0];
    let kw = cell.offset.words[0];
    lemma_lin2(args, pt, c.base, (c.layout.row_bytes, 4), (c.layout.cell_type.width as int, 1));
    lemma_aff_w1(m, args, pt, cell.offset.linear, kw);
    assert(cell.offset.words =~= seq![kw]);
    assert(cell.offset == Affine { linear: cell.offset.linear, words: seq![kw] });
}

// ---------------------------------------------------------------- One write view
/// The cache's rows in a page.
// verus-lint: allow(no-new-open-spec): five numbers of the cache
pub open spec fn cache_kept(c: PagedCacheLayout) -> PagedValueLayout {
    PagedValueLayout {
        w: c.layout.cell_type.width as int,
        base: c.base,
        rb: c.layout.row_bytes,
        ne: c.layout.elements_per_row,
        pr: c.rows_per_page,
    }
}

/// The rows that write `x` stores in a page.
spec fn cache_written(c: PagedCacheLayout, x: KvWrite) -> PagedValueLayout {
    PagedValueLayout {
        w: x.cell_type.width as int,
        base: x.write_base + x.buffer_shift + x.page_shift * c.layout.page_bytes,
        rb: x.row_bytes,
        ne: x.elements_per_row,
        pr: x.rows_per_page,
    }
}

/// The numbers: the write lies in the cache's own rows, whole and of as many places, or apart from
/// the cache in every page.
spec fn write_matches_layout(c: PagedCacheLayout, x: KvWrite) -> bool {
    &&& write_place_ok(c.layout.page_bytes, cache_kept(c), cache_written(c, x), x.page_shift == 0)
    &&& layouts_apart(cache_kept(c), cache_written(c, x)) || x.positions_per_stored_row == c.places
}

/// The cell of write `x` into the pages of the cache.
spec fn written_cell(c: PagedCacheLayout, x: KvWrite) -> Cell {
    kv_write_cell(
        write_rows(c.layout, x),
        x.written_pool,
        x.write_base,
        page_dim(x.positions_per_stored_row),
    )
}

/// Write view `w` writes whole rows at the slots of table `k.slot`, in a buffer `x.buffer_shift`
/// bytes past the cache's. How many rows a page has for it, and how many places a row, are the
/// cache's numbers where they are the cache's rows, and may be others where they lie apart.
#[verifier::opaque]
spec fn view_writes_at_slots(w: View, c: PagedCacheLayout, k: KvTables, x: KvWrite) -> bool {
    &&& write_matches_layout(c, x)
    &&& wr_box(w, page_dim(x.positions_per_stored_row), x.rows_per_page, x.elements_per_row)
        && wr_rows(w.guards, k, x.positions_per_stored_row, x.rows_per_page)
    &&& w.write_units == seq![written_cell(c, x)]
    &&& params_only(w.bounds[0])
}

/// The left family of the event's `Apart` fact, for a view with first bound `b0`.
spec fn slot_family(a: MemAssert, b0: Linear, k: KvTables) -> bool {
    a matches MemAssert::Apart { left, .. } && left.rank == 1 && left.bounds == seq![b0]
        && left.guards == seq![wr_live(k)] && left.value == wr_live(k)
}

/// Two rows of a page's windows: written page `wq.0`, row `wq.1`, element `wq.2`, and byte `t` of
/// row `rq.1` of page `rq.0` meet only if they are one row, of as many places.
proof fn lemma_cached_positions_meet(
    c: PagedCacheLayout,
    x: KvWrite,
    wq: (int, int, int),
    rq: (int, int),
    o: (int, int),
)
    requires
        write_matches_layout(c, x),
        0 <= wq.1 < x.rows_per_page && 0 <= rq.1 < c.rows_per_page,
        0 <= wq.2 < x.elements_per_row,
        0 <= o.0 < x.cell_type.width as int,
        0 <= o.1 < c.layout.elements_per_row * c.layout.cell_type.width,
        x.write_base + x.buffer_shift + c.layout.page_bytes * wq.0 + x.row_bytes * wq.1
            + x.cell_type.width as int * wq.2 + o.0 == c.base + c.layout.page_bytes * rq.0
            + c.layout.row_bytes * rq.1 + o.1,
    ensures
        wq.0 == rq.0 && wq.1 == rq.1 && x.rows_per_page == c.rows_per_page
            && x.positions_per_stored_row == c.places,
{
    let (g, w) = (c.layout, c.layout.cell_type.width as int);
    let e2 = o.1 / w;
    lemma_fundamental_div_mod(o.1, w);
    lemma_mod_bound(o.1, w);
    lemma_div_pos_is_pos(o.1, w);
    lemma_mul_is_commutative(g.elements_per_row, w);
    lemma_multiply_divide_lt(o.1, w, g.elements_per_row);
    let (z, v, u) = (c.layout.page_bytes, cache_kept(c), cache_written(c, x));
    lemma_page_shift(
        g.page_bytes,
        wq.0,
        x.page_shift,
        x.write_base + x.buffer_shift + x.row_bytes * wq.1 + x.cell_type.width as int * wq.2,
    );
    if layouts_apart(v, u) {
        lemma_page_elements_apart(z, v, u, (rq.0, rq.1, e2), (wq.0 - x.page_shift, wq.1, wq.2));
    } else if !(wq.0 == rq.0 && wq.1 == rq.1) {
        lemma_cached_positions_apart(z, v, wq, (rq.0, rq.1, e2));
    }
}

/// A point of the view: its slot word names the last place of the row that the point's page and row
/// coordinates give, and its cell lies there.
proof fn lemma_view_point(
    m: Mem,
    args: Args,
    w: View,
    ck: (PagedCacheLayout, KvTables, KvWrite),
    wp: Point,
) -> (slot: int)
    requires
        view_writes_at_slots(w, ck.0, ck.1, ck.2),
        point_ok(m, args, w, wp),
    ensures
        ({
            let ((c, k, x), d) = (ck, page_dim(ck.2.positions_per_stored_row) as int);
            &&& wp.len() == d + 2 && 0 <= wp[2] < x.elements_per_row && 0 <= wp[d] && 0 <= wp[d + 1]
                < x.rows_per_page
            &&& word_value(m, args, wp, slot_at(k, 0)) == Some(slot) && 0 <= slot && slot
                == closing_place(x.positions_per_stored_row, x.rows_per_page * wp[d] + wp[d + 1])
            &&& written_cell(c, x).buffer == x.written_pool && written_cell(c, x).dtype
                == x.cell_type
            &&& eval_affine(m, args, wp, written_cell(c, x).offset) == Some(
                x.write_base + c.layout.page_bytes * wp[d] + x.row_bytes * wp[d + 1]
                    + x.cell_type.width as int * wp[2],
            )
        }),
{
    reveal(view_writes_at_slots);
    let (c, k, x) = ck;
    lemma_kv_write_point(
        m,
        args,
        w,
        (write_rows(c.layout, x), x.written_pool, x.write_base),
        wp,
        (page_dim(x.positions_per_stored_row), x.rows_per_page),
    );
    lemma_wr_row(m, args, w.guards, k, x.positions_per_stored_row, x.rows_per_page, wp)
}

/// A byte of the point's cell that lies in row `vy.0` puts the point in that row, and the write's
/// rows have the cache's places.
proof fn lemma_cell_byte_in_cached_position(
    m: Mem,
    args: Args,
    c: PagedCacheLayout,
    x: KvWrite,
    wp: Point,
    vy: (int, Addr),
)
    requires
        write_matches_layout(c, x),
        wp.len() == page_dim(x.positions_per_stored_row) + 2 && 0 <= wp[2] < x.elements_per_row && 0
            <= wp[page_dim(x.positions_per_stored_row) as int + 1] < x.rows_per_page,
        written_cell(c, x).buffer == x.written_pool && written_cell(c, x).dtype == x.cell_type,
        eval_affine(m, args, wp, written_cell(c, x).offset) == Some(
            x.write_base + c.layout.page_bytes * wp[page_dim(x.positions_per_stored_row) as int]
                + x.row_bytes * wp[page_dim(x.positions_per_stored_row) as int + 1]
                + x.cell_type.width as int * wp[2],
        ),
        args.base.contains_key(x.written_pool) && args.base[x.written_pool] == addr_plus(
            args.base[c.layout.pool],
            x.buffer_shift,
        ),
        0 <= vy.0,
        cell_bytes(m, args, wp, written_cell(c, x)).contains(vy.1),
        cached_position_bytes(args, c, vy.0).contains(vy.1),
    ensures
        x.rows_per_page * wp[page_dim(x.positions_per_stored_row) as int] + wp[page_dim(
            x.positions_per_stored_row,
        ) as int + 1] == vy.0 && x.positions_per_stored_row == c.places,
{
    let ((v, y), d) = (vy, page_dim(x.positions_per_stored_row) as int);
    lemma_fundamental_div_mod(v, c.rows_per_page);
    lemma_mod_bound(v, c.rows_per_page);
    let ow = x.write_base + c.layout.page_bytes * wp[d] + x.row_bytes * wp[d + 1]
        + x.cell_type.width as int * wp[2];
    let at = c.base + c.layout.page_bytes * (v / c.rows_per_page) + c.layout.row_bytes * (v
        % c.rows_per_page);
    let z = y.offset - args.base[c.layout.pool].offset;
    lemma_mul_nonnegative(c.layout.elements_per_row, c.layout.cell_type.width as int);
    assert(0 <= z - (x.buffer_shift + ow) < x.cell_type.width);
    assert(0 <= z - at < c.layout.elements_per_row * c.layout.cell_type.width);
    lemma_cached_positions_meet(
        c,
        x,
        (wp[d], wp[d + 1], wp[2]),
        (v / c.rows_per_page, v % c.rows_per_page),
        (z - (x.buffer_shift + ow), z - at),
    );
}

/// **A byte of row `v` that the view stores is stored at a token whose slot is the last place of
/// `v`.**
proof fn lemma_view_writes_at_slot(
    at: (Deployment, nat, Args, FrameData),
    m: Mem,
    w: ViewData,
    ck: (PagedCacheLayout, KvTables, KvWrite),
    pool: BufferIx,
    vy: (int, Addr),
) -> (t: int)
    requires
        args_ok(at.0, at.1, at.2),
        at.0.plans[at.1 as int].frame == at.3.den(),
        view_writes_at_slots(w.den(), ck.0, ck.1, ck.2),
        w.write_units@.len() == 1,
        ck.0.layout.pool == BufferId(pool.0 as nat),
        shift_ok(at.3, w.write_units@[0].buffer, pool, ck.2.buffer_shift),
        0 <= vy.0,
        cached_position_bytes(at.2, ck.0, vy.0).contains(vy.1),
        view_write_bytes(m, at.2, w.den()).contains(vy.1),
    ensures
        in_box(at.2, seq![t], 1, seq![w.den().bounds[0]]),
        eval_affine(m, at.2, seq![t], wr_live(ck.1)) == Some(closing_place(ck.0.places, vy.0)) && 0
            <= closing_place(ck.0.places, vy.0),
{
    let ((c, k, x), wd) = (ck, w.den());
    let cell = written_cell(c, x);
    assert(write_matches_layout(c, x) && wd.write_units == seq![cell] && params_only(wd.bounds[0])
        && wr_box(wd, page_dim(x.positions_per_stored_row), x.rows_per_page, x.elements_per_row))
        by {
        reveal(view_writes_at_slots);
    }
    let wp = lemma_one_cell_point(m, at.2, wd, cell, vy.1);
    let slot = lemma_view_point(m, at.2, wd, ck, wp);
    lemma_view_parts(w);
    assert(wd.write_units[0] == w.write_units@[0].den());
    assert(x.written_pool == BufferId(w.write_units@[0].buffer.0 as nat));
    lemma_shift(at, w.write_units@[0].buffer, pool, x.buffer_shift);
    lemma_cell_byte_in_cached_position(m, at.2, c, x, wp, vy);
    lemma_wr_box(
        at.2,
        wd,
        page_dim(x.positions_per_stored_row),
        x.rows_per_page,
        x.elements_per_row,
        wp,
    );
    lemma_token_point(m, at.2, wd, k, wp);
    wp[0]
}

/// The token of a point of the view is a point of the slot family, with the same slot word.
proof fn lemma_token_point(m: Mem, args: Args, wd: View, k: KvTables, wp: Point)
    requires
        wp.len() >= 1 && wd.bounds.len() >= 1,
        eval_linear(args, wp, wd.bounds[0]) matches Some(b) && 0 <= wp[0] < b,
        params_only(wd.bounds[0]),
    ensures
        in_box(args, seq![wp[0]], 1, seq![wd.bounds[0]]),
        eval_affine(m, args, seq![wp[0]], wr_live(k)) == word_value(m, args, wp, slot_at(k, 0)),
{
    let lp = seq![wp[0]];
    lemma_params_only(args, lp, wp, wd.bounds[0]);
    lemma_lin1(args, lp, k.slot.1, (1, 0));
    lemma_lin1(args, wp, k.slot.1, (1, 0));
    lemma_word_eq(m, args, (lp, slot_at(k, 0)), (wp, slot_at(k, 0)));
    lemma_eval_write_guard_live(m, args, k, lp);
}

/// Write view `w` of an event with the start facts `own` stores nothing in the buffer `pool`: a
/// result that the event writes beside its rows. None of its buffers shares a tile with `pool`.
/// Another buffer number would not be enough, since the regions of a store are buffers of one
/// allocation.
#[verifier::opaque]
spec fn elsewhere(f: FrameData, w: ViewData, own: Seq<AssertData>, pool: BufferIx) -> bool {
    view_fits_pre(f, w, own) && forall|k: int|
        0 <= k < w.write_units@.len() ==> bufs_apart(f, (#[trigger] w.write_units@[k]).buffer, pool)
}

/// Every write view of `e` writes the cache row by row, at the slots of its `Apart` fact at place
/// `ai`, or stores nothing in the cache's buffer.
#[verifier::opaque]
spec fn event_views_write_at_slots(
    f: FrameData,
    e: EventData,
    c: PagedCacheLayout,
    pool: BufferIx,
    ks: (int, KvTables, Seq<KvWrite>),
) -> bool {
    let (ai, k, xs) = ks;
    &&& 0 <= ai < e.int_pre@.len() && xs.len() == e.writes@.len()
    &&& forall|j: int|
        0 <= j < e.writes@.len() ==> elsewhere(f, #[trigger] e.writes@[j], e.int_pre@, pool) || {
            let w = e.writes@[j];
            &&& view_writes_at_slots(w.den(), c, k, xs[j]) && w.write_units@.len() == 1
            &&& shift_ok(f, w.write_units@[0].buffer, pool, xs[j].buffer_shift)
            &&& slot_family(e.int_pre@[ai].den(), w.den().bounds[0], k)
        }
}

/// The fact by whose slot family a view was found to write is the view's own.
proof fn lemma_own_fact(w: View, a: MemAssert, c: PagedCacheLayout, k: KvTables, x: KvWrite)
    requires
        view_writes_at_slots(w, c, k, x),
        slot_family(a, w.bounds[0], k),
    ensures
        own_fact(w, a),
{
    reveal(view_writes_at_slots);
    reveal(wr_rows);
    reveal(wr_live);
    reveal(own_fact);
    let g = wr_guards(k, x.positions_per_stored_row, x.rows_per_page)[0];
    assert(g.words =~= seq![(1int, slot_at(k, 0))]);
    assert(w.guards[0].words[0].1 == slot_at(k, 0));
}

/// Such an event stores into the cache row by row.
proof fn lemma_event_writes_at_slots(
    dx: DeploymentData,
    q: int,
    e: EventData,
    cp: (PagedCacheLayout, BufferIx),
    ks: (int, KvTables, Seq<KvWrite>),
)
    requires
        0 <= q < dx.plans@.len(),
        dx.den().plans[q].frame == dx.plans@[q].frame.den(),
        cp.0.layout.pool == BufferId(cp.1.0 as nat),
        event_views_write_at_slots(dx.plans@[q].frame, e, cp.0, cp.1, ks),
    ensures
        event_writes_at_slots(dx.den(), q as nat, e.den(), cp.0),
{
    reveal(event_writes_at_slots);
    let (d, f, ed) = (dx.den(), dx.plans@[q].frame, e.den());
    let (c, pool) = cp;
    let (ai, k, xs) = ks;
    coral_plan_ir::facts::lemma_event_den(e);
    assert forall|args: Args, m: Mem, v: int, y: Addr|
        args_ok(d, q as nat, args) && ints_hold(ed.int_pre, m, args) && 0 <= v
            && cached_position_bytes(args, c, v).subset_of(
            buffer_bytes(args, d.plans[q].frame, c.layout.pool),
        ) && #[trigger] cached_position_bytes(args, c, v).contains(y)
            && #[trigger] views_write_bytes(m, args, ed.writes).contains(y) implies exists|
        at: (int, int, int),
    | #[trigger]
        stores_at_own_slot(ed, (m, args), at, closing_place(c.places, v), y) by {
        let j = choose|j: int|
            0 <= j < ed.writes.len() && #[trigger] view_write_bytes(m, args, ed.writes[j]).contains(
                y,
            );
        let w = e.writes@[j];
        assert(ed.writes[j] == w.den());
        reveal(event_views_write_at_slots);
        if elsewhere(f, w, e.int_pre@, pool) {
            reveal(elsewhere);
            let u = lemma_write_buffer((d, q as nat, args), m, f, w, e.int_pre@, y);
            lemma_bufs_miss(d, q as nat, args, f, w.write_units@[u].buffer, pool, y);
            assert(false);
        }
        assert(view_writes_at_slots(w.den(), c, k, xs[j]));
        let t = lemma_view_writes_at_slot(
            (d, q as nat, args, f),
            m,
            w,
            (c, k, xs[j]),
            pool,
            (v, y),
        );
        assert(ed.int_pre[ai] == e.int_pre@[ai].den());
        assert(guards_hold(m, args, seq![t], seq![wr_live(k)]));
        assert(names_at(ed, m, args, (ai, t), closing_place(c.places, v)));
        lemma_own_fact(w.den(), ed.int_pre[ai], c, k, xs[j]);
        assert(stores_at_own_slot(ed, (m, args), (ai, t, j), closing_place(c.places, v), y));
    }
}

// ---------------------------------------------------------------- The check
/// A cache's rows as plan numbers.
pub struct PagedCacheLayoutData {
    /// The buffer and the layout, with the place of row 0.
    pub layout: KvPoolLayoutData,
    /// Rows a page.
    pub rows_per_page: i64,
    /// Places a row.
    pub places: i64,
}

impl PagedCacheLayoutData {
    /// The rows that the numbers are.
    // verus-lint: allow(no-new-open-spec): the numbers of one cache, field by field
    pub open spec fn den(self) -> PagedCacheLayout {
        PagedCacheLayout {
            layout: self.layout.den(),
            base: self.layout.first_row_offset as int,
            rows_per_page: self.rows_per_page as int,
            places: self.places as int,
        }
    }

    /// A cell's width is a signed number too, and a page has rows, few enough to count with.
    // verus-lint: allow(no-new-open-spec): two bounds
    pub open spec fn wf(self) -> bool {
        self.layout.cell_width_bytes <= i64::MAX && 0 < self.rows_per_page <= 0x8000_0000
    }

    /// The same numbers once more.
    pub(crate) fn again(&self) -> (r: PagedCacheLayoutData)
        ensures
            r.den() == self.den() && (self.wf() ==> r.wf()),
    {
        let g = &self.layout;
        PagedCacheLayoutData {
            layout: KvPoolLayoutData {
                pool: g.pool,
                cell_width_bytes: g.cell_width_bytes,
                page_bytes: g.page_bytes,
                row_bytes: g.row_bytes,
                elements_per_row: g.elements_per_row,
                first_row_offset: g.first_row_offset,
            },
            rows_per_page: self.rows_per_page,
            places: self.places,
        }
    }

    /// Whether they are one cache.
    pub fn same(&self, o: &PagedCacheLayoutData) -> (r: bool)
        ensures
            r == (self.den() == o.den()),
    {
        let (a, b) = (&self.layout, &o.layout);
        a.pool.0 == b.pool.0 && a.cell_width_bytes == b.cell_width_bytes && a.page_bytes
            == b.page_bytes && a.row_bytes == b.row_bytes && a.elements_per_row
            == b.elements_per_row && a.first_row_offset == b.first_row_offset && self.rows_per_page
            == o.rows_per_page && self.places == o.places
    }
}

/// The cache whose rows the fact stores, if it has the paged form.
pub(crate) fn cache_of(a: &AssertData) -> (r: Option<PagedCacheLayoutData>)
    ensures
        r matches Some(c) ==> c.wf() && stores_cached_positions(a.den(), c.den()),
{
    let (v, t) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => return None,
    };
    let places = match t.index.linear.constant.checked_add(1) {
        Some(places) => places,
        None => return None,
    };
    if v.rank != 5 || v.cells.len() != 1 || v.bounds.len() != 5 {
        return None;
    }
    let cell = &v.cells[0];
    let pr = v.bounds[4].constant;
    if cell.offset.linear.terms.len() != 2 || cell.offset.words.len() != 1 || cell.width == 0
        || cell.width > i64::MAX as u64 || pr <= 0 || pr > 0x8000_0000 {
        return None;
    }
    let g = KvPoolLayoutData {
        pool: cell.buffer,
        cell_width_bytes: cell.width,
        page_bytes: cell.offset.words[0].0,
        row_bytes: cell.offset.linear.terms[0].0,
        elements_per_row: v.bounds[1].constant,
        first_row_offset: cell.offset.linear.constant,
    };
    let want = linear_data(
        g.first_row_offset,
        vec![(g.row_bytes, VarData::Dim(4)), (g.cell_width_bytes as i64, VarData::Dim(1))],
    );
    if !linear_eq(&v.bounds[1], &constant_data(g.elements_per_row)) || !linear_eq(
        &v.bounds[4],
        &constant_data(pr),
    ) || !linear_eq(&cell.offset.linear, &want) {
        return None;
    }
    let c = PagedCacheLayoutData { layout: g, rows_per_page: pr, places };
    proof {
        reveal(AssertData::den);
        lemma_view_parts(*v);
        assert(want.den().terms =~= seq![
            (g.row_bytes as int, dim(4)),
            (g.cell_width_bytes as int, dim(1)),
        ]);
        assert(want.den().stride_terms =~= seq![]);
        assert(v.den().cells[0] == cell.den());
    }
    Some(c)
}

/// `write_matches_layout`, computed.
fn write_matches_layout_x(c: &PagedCacheLayoutData, x: &KvWriteData) -> (r: bool)
    requires
        c.wf(),
    ensures
        r ==> write_matches_layout(c.den(), x.den()),
{
    if x.page_shift != 0 && x.page_shift != 1 {
        return false;
    }
    let g = &c.layout;
    let kept = PagedValueLayoutData {
        w: g.cell_width_bytes as i128,
        base: g.first_row_offset as i128,
        rb: g.row_bytes,
        ne: g.elements_per_row,
        pr: c.rows_per_page,
    };
    let written = PagedValueLayoutData {
        w: x.cell_width_bytes as i128,
        base: x.write_base as i128 + x.buffer_shift as i128 + compute_page_shift(
            x.page_shift,
            g.page_bytes,
        ),
        rb: x.row_bytes,
        ne: x.elements_per_row,
        pr: x.rows_per_page,
    };
    check_write_place(g.page_bytes, &kept, &written, x.page_shift == 0) && (
    x.positions_per_stored_row == c.places || layouts_apart_x(g.page_bytes, &kept, &written))
}

/// `slot_family`, computed.
fn family_x(a: &AssertData, b0: &LinearData, k: &KvTablesData) -> (r: bool)
    ensures
        r ==> slot_family(a.den(), b0.den(), k.den()),
{
    let left = match a {
        AssertData::Apart { left, .. } => left,
        _ => return false,
    };
    let live = disjoint_write_guard_live_data(k);
    if left.rank != 1 || left.bounds.len() != 1 || left.guards.len() != 1 || !affine_eq(
        &left.guards[0],
        &live,
    ) || !linear_eq(&left.bounds[0], b0) || !affine_eq(&left.value, &live) {
        return false;
    }
    proof {
        reveal(AssertData::den);
        assert(linears_den(left.bounds@) =~= seq![b0.den()]);
        assert(affines_den(left.guards@) =~= seq![wr_live(k.den())]);
    }
    true
}

/// Write view `w`'s part: its write, if it writes the cache row by row at the slots of table `k`,
/// which fact `a` names.
fn view_x(
    f: &FrameData,
    w: &ViewData,
    c: &PagedCacheLayoutData,
    k: &KvTablesData,
    a: &AssertData,
) -> (r: Option<KvWriteData>)
    requires
        c.wf(),
        0 < k.positions_per_page <= 0x8000_0000,
    ensures
        r matches Some(x) ==> view_writes_at_slots(w.den(), c.den(), k.den(), x.den())
            && w.write_units@.len() == 1 && shift_ok(
            *f,
            w.write_units@[0].buffer,
            c.layout.pool,
            x.den().buffer_shift,
        ) && slot_family(a.den(), w.den().bounds[0], k.den()),
{
    let x = match find_kv_write(f, w, c.layout.pool) {
        Some(x) => x,
        None => return None,
    };
    if !write_matches_layout_x(c, &x) || !check_kv_write_form(
        w,
        &w.write_units,
        &written_layout_data(&c.layout, &x),
        (x.written_pool, x.write_base),
        (compute_page_dim(x.positions_per_stored_row), x.rows_per_page),
    ) || !check_wr_rows(&w.guards, k, x.positions_per_stored_row, x.rows_per_page)
        || !check_params_only(&w.bounds[0]) {
        return None;
    }
    if !family_x(a, &w.bounds[0], k) {
        return None;
    }
    proof {
        reveal(view_writes_at_slots);
        lemma_view_parts(*w);
        assert(w.den().bounds[0] == w.bounds@[0].den());
    }
    Some(x)
}

/// `elsewhere`, computed for a view that is known to stay in its buffers: who lists an event's
/// tiles has asked that once (`event_fits`), and it is the same for every cache.
fn elsewhere_x(
    f: &FrameData,
    w: &ViewData,
    own: Ghost<Seq<AssertData>>,
    pool: BufferIx,
    steps: &mut u64,
) -> (r: bool)
    requires
        view_fits_pre(*f, *w, own@),
    ensures
        r ==> elsewhere(*f, *w, own@, pool),
{
    let mut k: usize = 0;
    while k < w.write_units.len()
        invariant
            k <= w.write_units@.len(),
            forall|i: int|
                0 <= i < k ==> bufs_apart(*f, (#[trigger] w.write_units@[i]).buffer, pool),
        decreases w.write_units@.len() - k,
    {
        count(steps, 1);
        if !check_bufs_apart(f, w.write_units[k].buffer, pool) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(elsewhere);
    }
    true
}

/// **Write `k` of event `e` of plan `q` stores no byte of the buffer of cache `c`**, under admitted
/// arguments, where the event's integer facts hold: `event_off_cache` for one write.
// verus-lint: allow(no-new-open-spec): which writes of an event the engine asks for their store
#[verifier::opaque]
pub open spec fn write_off_cache(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    k: int,
    c: PagedCacheLayout,
) -> bool {
    forall|args: Args, m: Mem, y: Addr|
        args_ok(d, q, args) && ints_hold(e.int_pre, m, args) && #[trigger] buffer_bytes(
            args,
            d.plans[q as int].frame,
            c.layout.pool,
        ).contains(y) ==> !(#[trigger] view_write_bytes(m, args, e.writes[k]).contains(y))
}

/// `write_off_cache`, decided by tiles: no buffer that the write names shares one with the cache's.
/// Another buffer number would not be enough, since the regions of a store are buffers of one
/// allocation.
pub fn check_write_off(
    d: &DeploymentData,
    q: usize,
    e: &EventData,
    k: usize,
    c: &PagedCacheLayoutData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && k < e.writes@.len(),
        d.den().plans[q as int].frame == d.plans@[q as int].frame.den(),
        event_fits(d.plans@[q as int].frame, *e),
    ensures
        r ==> write_off_cache(d.den(), q as nat, e.den(), k as int, c.den()),
{
    let f = &d.plans[q].frame;
    proof {
        reveal(event_fits);
    }
    if !elsewhere_x(f, &e.writes[k], Ghost(e.int_pre@), c.layout.pool, steps) {
        return false;
    }
    proof {
        let (dn, ed, w, pool) = (d.den(), e.den(), e.writes@[k as int], c.layout.pool);
        coral_plan_ir::facts::lemma_event_den(*e);
        assert(ed.writes[k as int] == w.den());
        reveal(write_off_cache);
        reveal(elsewhere);
        assert forall|args: Args, m: Mem, y: Addr|
            args_ok(dn, q as nat, args) && ints_hold(ed.int_pre, m, args)
                && #[trigger] buffer_bytes(
                args,
                dn.plans[q as int].frame,
                c.den().layout.pool,
            ).contains(y) implies !(#[trigger] view_write_bytes(
            m,
            args,
            ed.writes[k as int],
        ).contains(y)) by {
            if view_write_bytes(m, args, ed.writes[k as int]).contains(y) {
                let u = lemma_write_buffer((dn, q as nat, args), m, *f, w, e.int_pre@, y);
                lemma_bufs_miss(dn, q as nat, args, *f, w.write_units@[u].buffer, pool, y);
            }
        }
    }
    true
}

/// Whether fact `a` may be write view `w`'s own: `false` says that it is not. Two words with the
/// same buffer, constant of the index and kind count as one.
pub fn may_be_own(w: &ViewData, a: &AssertData) -> (r: bool)
    ensures
        !r ==> !own_fact(w.den(), a.den()),
{
    proof {
        reveal(AssertData::den);
        reveal(own_fact);
        lemma_view_parts(*w);
    }
    let value = match a {
        AssertData::Apart { left, .. } => &left.value,
        _ => return false,
    };
    if value.words.len() != 1 {
        return false;
    }
    let slot = &value.words[0].1;
    let mut g: usize = 0;
    while g < w.guards.len()
        invariant
            g <= w.guards@.len(),
            forall|g2: int, x2: int|
                0 <= g2 < g && 0 <= x2 < w.guards@[g2].words@.len() ==> (
                #[trigger] w.guards@[g2].words@[x2]).1.den() != slot.den(),
        decreases w.guards@.len() - g,
    {
        let words = &w.guards[g].words;
        let mut x: usize = 0;
        while x < words.len()
            invariant
                g < w.guards@.len() && *words == w.guards@[g as int].words,
                x <= words@.len(),
                forall|x2: int| 0 <= x2 < x ==> (#[trigger] words@[x2]).1.den() != slot.den(),
            decreases words@.len() - x,
        {
            let one = &words[x].1;
            if one.buffer.0 == slot.buffer.0 && one.index.constant == slot.index.constant
                && kind_eq(&one.kind, &slot.kind) {
                return true;
            }
            x += 1;
        }
        g += 1;
    }
    proof {
        let wd = w.den();
        assert forall|g2: int, x2: int|
            0 <= g2 < wd.guards.len() && 0 <= x2 < wd.guards[g2].words.len() implies (
        #[trigger] wd.guards[g2].words[x2]).1 != slot.den() by {
            assert(wd.guards[g2] == w.guards@[g2].den());
            assert(wd.guards[g2].words[x2].1 == w.guards@[g2].words@[x2].1.den());
        }
        assert(value.den().words[0].1 == slot.den());
    }
    false
}

/// Whether event `e` writes the cache row by row, by its `Apart` fact at place `ai`.
fn event_x(
    f: &FrameData,
    e: &EventData,
    c: &PagedCacheLayoutData,
    ai: usize,
    steps: &mut u64,
) -> (r: Option<Ghost<(int, KvTables, Seq<KvWrite>)>>)
    requires
        c.wf(),
        ai < e.int_pre@.len(),
        event_fits(*f, *e),
    ensures
        r matches Some(ks) ==> event_views_write_at_slots(*f, *e, c.den(), c.layout.pool, ks@),
{
    let k = match find_kv_tables(&e.int_pre[ai]) {
        Some(k) => k,
        None => return None,
    };
    let ghost mut xs: Seq<KvWrite> = seq![];
    let mut j: usize = 0;
    while j < e.writes.len()
        invariant
            j <= e.writes@.len(),
            xs.len() == j,
            c.wf(),
            0 < k.positions_per_page <= 0x8000_0000,
            ai < e.int_pre@.len(),
            event_fits(*f, *e),
            forall|i: int|
                0 <= i < j ==> elsewhere(*f, #[trigger] e.writes@[i], e.int_pre@, c.layout.pool)
                    || {
                    let w = e.writes@[i];
                    &&& view_writes_at_slots(w.den(), c.den(), k.den(), xs[i])
                        && w.write_units@.len() == 1
                    &&& shift_ok(*f, w.write_units@[0].buffer, c.layout.pool, xs[i].buffer_shift)
                    &&& slot_family(e.int_pre@[ai as int].den(), w.den().bounds[0], k.den())
                },
        decreases e.writes@.len() - j,
    {
        match view_x(f, &e.writes[j], c, &k, &e.int_pre[ai]) {
            Some(x) => {
                proof {
                    xs = xs.push(x.den());
                }
            },
            None => {
                proof {
                    reveal(event_fits);
                }
                if !elsewhere_x(f, &e.writes[j], Ghost(e.int_pre@), c.layout.pool, steps) {
                    return None;
                }
                proof {
                    xs = xs.push(arbitrary());
                }
            },
        }
        j += 1;
    }
    proof {
        reveal(event_views_write_at_slots);
    }
    Some(Ghost((ai as int, k.den(), xs)))
}

/// Whether some `Apart` fact of the event shows that it writes the cache row by row.
fn event_views_write_at_slots_x(
    d: &DeploymentData,
    q: usize,
    e: &EventData,
    c: &PagedCacheLayoutData,
    steps: &mut u64,
) -> (r: bool)
    requires
        c.wf(),
        q < d.plans@.len(),
        d.den().plans[q as int].frame == d.plans@[q as int].frame.den(),
        event_fits(d.plans@[q as int].frame, *e),
    ensures
        r ==> event_writes_at_slots(d.den(), q as nat, e.den(), c.den()),
{
    let mut ai: usize = 0;
    while ai < e.int_pre.len()
        invariant
            c.wf(),
            q < d.plans@.len(),
            d.den().plans[q as int].frame == d.plans@[q as int].frame.den(),
            event_fits(d.plans@[q as int].frame, *e),
            ai <= e.int_pre@.len(),
        decreases e.int_pre@.len() - ai,
    {
        if let Some(ks) = event_x(&d.plans[q].frame, e, c, ai, steps) {
            proof {
                lemma_event_writes_at_slots(*d, q as int, *e, (c.den(), c.layout.pool), ks@);
            }
            return true;
        }
        ai += 1;
    }
    false
}

pub(crate) fn cache_refusal(
    cause: &'static str,
    at: (usize, Option<usize>),
    b: u64,
    values: Vec<i64>,
) -> (r: Refusal) {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(at.0 as u64),
            unit: at.1.map(|u| UnitIx(u as u64)),
            contract: None,
            buffer: Some(BufferIx(b)),
            port: None,
            node: None,
        },
        values,
    }
}

/// Every event of plan `q` stores into every listed cache row by row.
#[verifier::opaque]
spec fn plan_ok_for(dx: DeploymentData, q: int, cs: Seq<PagedCacheLayoutData>) -> bool {
    forall|i: int| 0 <= i < cs.len() ==> plan_writes_at_slots(dx, q, (#[trigger] cs[i]).den())
}

/// Plan `q` stores into every cache only where it says.
#[verifier::opaque]
spec fn plan_stores_in_cells(dx: DeploymentData, q: int, cs: Seq<PagedCacheLayoutData>) -> bool {
    forall|i: int| 0 <= i < cs.len() ==> plan_by_cells(dx, q, (#[trigger] cs[i]).den())
}

/// The caches are well formed, and plan `q` has the buffer of each.
#[verifier::opaque]
pub(crate) open spec fn caches_in(f: FrameData, cs: Seq<PagedCacheLayoutData>) -> bool {
    forall|i: int|
        0 <= i < cs.len() ==> (#[trigger] cs[i]).wf() && buffer_wf(f, cs[i].layout.pool.0 as int)
}

/// `ts` lists the tiles of every cache's buffer.
#[verifier::opaque]
pub(crate) open spec fn runs_listed(
    f: FrameData,
    ts: Seq<usize>,
    cs: Seq<PagedCacheLayoutData>,
) -> bool {
    forall|i: int| 0 <= i < cs.len() ==> run_listed(f, ts, (#[trigger] cs[i]).layout.pool.0 as int)
}

/// A longer list still lists a run.
proof fn lemma_run_grows(f: FrameData, a: Seq<usize>, b: Seq<usize>, x: int)
    requires
        run_listed(f, a, x),
        a.is_prefix_of(b),
    ensures
        run_listed(f, b, x),
{
    reveal(run_listed);
    reveal(has);
    assert forall|k: int|
        f.buffers@[x].first <= k < f.buffers@[x].first + f.buffers@[x].count implies has(
        b,
        #[trigger] tile_no(f, x, k),
    ) by {
        assert(has(a, tile_no(f, x, k)));
        let i = choose|i: int| 0 <= i < a.len() && #[trigger] a[i] == tile_no(f, x, k);
        assert(b[i] == a[i]);
    }
}

/// The tiles of all the caches' buffers in one plan: listed, and marked in a table of the plan's
/// tiles.
pub(crate) struct CacheTiles {
    pub(crate) ts: Vec<usize>,
    pub(crate) marks: Vec<bool>,
}

impl CacheTiles {
    pub(crate) open spec fn wf(self, nt: usize) -> bool {
        &&& self.marks@.len() == nt
        &&& forall|i: int|
            0 <= i < self.ts@.len() ==> #[trigger] self.ts@[i] < nt
                && self.marks@[self.ts@[i] as int]
    }

    pub(crate) fn new(ts: Vec<usize>, nt: usize) -> (r: CacheTiles)
        requires
            forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < nt,
        ensures
            r.wf(nt) && r.ts@ == ts@,
    {
        let mut marks: Vec<bool> = Vec::new();
        let mut k: usize = 0;
        while k < nt
            invariant
                k <= nt,
                marks@.len() == k,
            decreases nt - k,
        {
            marks.push(false);
            k += 1;
        }
        let mut i: usize = 0;
        while i < ts.len()
            invariant
                i <= ts@.len(),
                marks@.len() == nt,
                forall|x: int| 0 <= x < ts@.len() ==> #[trigger] ts@[x] < nt,
                forall|x: int| 0 <= x < i ==> marks@[(#[trigger] ts@[x]) as int],
            decreases ts@.len() - i,
        {
            marks.set(ts[i], true);
            i += 1;
        }
        CacheTiles { ts, marks }
    }

    /// Whether none of `xs` is a tile of a cache.
    pub(crate) fn misses(&self, xs: &Vec<usize>, nt: usize, steps: &mut u64) -> (r: bool)
        requires
            self.wf(nt),
            tiles_below(xs@, nt as int),
        ensures
            r ==> apart(xs@, self.ts@),
    {
        let mut i: usize = 0;
        while i < xs.len()
            invariant
                self.wf(nt),
                tiles_below(xs@, nt as int),
                i <= xs@.len(),
                forall|x: int| 0 <= x < i ==> !self.marks@[(#[trigger] xs@[x]) as int],
            decreases xs@.len() - i,
        {
            count(steps, 1);
            proof {
                reveal(tiles_below);
            }
            if self.marks[xs[i]] {
                return false;
            }
            i += 1;
        }
        proof {
            reveal(apart);
        }
        true
    }
}

/// The tiles of every cache's buffer in plan `q`, if it has them all.
pub(crate) fn cache_tiles(
    f: &FrameData,
    t: &Tiles,
    cs: &Vec<PagedCacheLayoutData>,
    steps: &mut u64,
) -> (r: Result<Vec<usize>, u64>)
    requires
        tiles_ok(*f, *t),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
    ensures
        r matches Ok(ts) ==> caches_in(*f, cs@) && runs_listed(*f, ts@, cs@) && forall|i: int|
            0 <= i < ts@.len() ==> #[trigger] ts@[i] < t.nt,
{
    proof {
        reveal(tiles_ok);
    }
    let mut ts: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            tiles_ok(*f, *t),
            i <= cs@.len(),
            forall|x: int| 0 <= x < cs@.len() ==> (#[trigger] cs@[x]).wf(),
            forall|x: int|
                0 <= x < i ==> buffer_wf(*f, (#[trigger] cs@[x]).layout.pool.0 as int)
                    && run_listed(*f, ts@, cs@[x].layout.pool.0 as int),
            forall|x: int| 0 <= x < ts@.len() ==> #[trigger] ts@[x] < t.nt,
        decreases cs@.len() - i,
    {
        let b = cs[i].layout.pool.0;
        if b >= f.buffers.len() as u64 || !buffer_ok(f, b as usize) {
            return Err(b);
        }
        proof {
            reveal(tiles_ok);
        }
        let ghost before = ts@;
        list_run(f, &t.bases, t.nt, b as usize, &mut ts, steps);
        proof {
            assert forall|x: int| 0 <= x < i + 1 implies buffer_wf(
                *f,
                (#[trigger] cs@[x]).layout.pool.0 as int,
            ) && run_listed(*f, ts@, cs@[x].layout.pool.0 as int) by {
                if x < i {
                    lemma_run_grows(*f, before, ts@, cs@[x].layout.pool.0 as int);
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(caches_in);
        reveal(runs_listed);
    }
    Ok(ts)
}

/// Each event goes by the slots of its own integer facts.
struct BySlots;

impl AsksWriters for BySlots {
    closed spec fn right(
        &self,
        d: Deployment,
        p: int,
        o: (int, int),
        c: PagedCacheLayoutData,
        i: int,
    ) -> bool {
        event_writes_at_slots(d, p as nat, contract_of(d, p as nat, o.0).events[o.1], c.den())
    }

    closed spec fn has(&self, c: PagedCacheLayoutData, i: int) -> bool {
        c.wf()
    }

    proof fn lemma_off(
        &self,
        d: Deployment,
        p: int,
        o: (int, int),
        c: PagedCacheLayoutData,
        i: int,
    ) {
        let q = p as nat;
        let e = contract_of(d, q, o.0).events[o.1];
        assert(event_off_cache(d, q, e, c.den()));
        reveal(event_off_cache);
        assert forall|args: Args, m: Mem, v: int, y: Addr|
            args_ok(d, q, args) && ints_hold(e.int_pre, m, args) && 0 <= v && cached_position_bytes(
                args,
                c.den(),
                v,
            ).subset_of(buffer_bytes(args, d.plans[q as int].frame, c.den().layout.pool))
                && #[trigger] cached_position_bytes(args, c.den(), v).contains(y)
                && #[trigger] views_write_bytes(m, args, e.writes).contains(y) implies exists|
            at: (int, int, int),
        | #[trigger]
            stores_at_own_slot(e, (m, args), at, closing_place(c.den().places, v), y) by {
            assert(buffer_bytes(args, d.plans[q as int].frame, c.den().layout.pool).contains(y));
            assert(false);
        }
        reveal(event_writes_at_slots);
    }

    fn check(&self, d: &DeploymentData, w: &Writer<'_>, t: &Tiles, steps: &mut u64) -> (r: bool) {
        proof {
            reveal(Writer::is_there);
            reveal(at_plan);
        }
        count(steps, 1);
        event_views_write_at_slots_x(d, w.plan, w.event, w.cells, steps)
    }
}

/// Every event of plan `q` against every cache.
fn check_plan(
    d: &DeploymentData,
    q: usize,
    cs: &Vec<PagedCacheLayoutData>,
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        den_ok(*d, q as int) && lists.are_of(d.plans@[q as int], d.contracts@),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
    ensures
        r is Ok ==> plan_ok_for(*d, q as int, cs@),
{
    match check_writers(&BySlots, d, q, cs, lists, steps) {
        Ok(()) => {},
        Err(WriterFault::Plan(x)) => return Err(x),
        Err(WriterFault::Event((u, j), i)) => {
            let b = if i < cs.len() {
                cs[i].layout.pool.0
            } else {
                0
            };
            return Err(cache_refusal(CAUSE_CACHE_WRITE, (q, Some(u)), b, vec![j as i64]));
        },
    }
    proof {
        let dn = d.den();
        assert(dn.plans[q as int].units.len() == d.plans@[q as int].units@.len()) by {
            reveal(den_ok);
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        assert forall|i: int| 0 <= i < cs@.len() implies plan_writes_at_slots(
            *d,
            q as int,
            (#[trigger] cs@[i]).den(),
        ) by {
            assert(each_right(BySlots, dn, q as int, cs@[i], i));
            assert forall|u: int|
                0 <= u < d.plans@[q as int].units@.len() implies #[trigger] unit_writes_at_slots(
                *d,
                q as int,
                u,
                cs@[i].den(),
            ) by {
                assert forall|j: int|
                    0 <= j < contract_of(
                        dn,
                        q as nat,
                        u,
                    ).events.len() implies event_writes_at_slots(
                    dn,
                    q as nat,
                    #[trigger] contract_of(dn, q as nat, u).events[j],
                    cs@[i].den(),
                ) by {
                    reveal(each_right);
                    assert(BySlots.right(dn, q as int, (u, j), cs@[i], i));
                }
                reveal(unit_writes_at_slots);
            }
            reveal(plan_writes_at_slots);
        }
        reveal(plan_ok_for);
    }
    Ok(())
}

/// The list has the cache.
#[verifier::opaque]
spec fn in_caches(cs: Seq<PagedCacheLayoutData>, c: PagedCacheLayout) -> bool {
    exists|i: int| 0 <= i < cs.len() && (#[trigger] cs[i]).den() == c
}

/// Cache `c` is dealt with: where the record's number says which page plan `q` leaves of it
/// (`by_number`), the plan stores in that page alone; else the cache is on the list `rest`, whose
/// caches are held against the plan's slots.
#[verifier::opaque]
spec fn sorted_out(
    dx: DeploymentData,
    q: int,
    c: PagedCacheLayout,
    rest: Seq<PagedCacheLayoutData>,
) -> bool {
    if by_number(dx, q, c.layout.pool.0) {
        stores_by_number(dx, q, c)
    } else {
        in_caches(rest, c)
    }
}

/// One cache more on the list.
proof fn lemma_rest_grows(
    dx: DeploymentData,
    q: int,
    cs: Seq<PagedCacheLayoutData>,
    n: int,
    rest: Seq<PagedCacheLayoutData>,
    c: PagedCacheLayoutData,
)
    requires
        0 <= n <= cs.len() && forall|i: int|
            0 <= i < n ==> sorted_out(dx, q, (#[trigger] cs[i]).den(), rest),
    ensures
        in_caches(rest.push(c), c.den()),
        forall|i: int| 0 <= i < n ==> sorted_out(dx, q, (#[trigger] cs[i]).den(), rest.push(c)),
{
    reveal(in_caches);
    let more = rest.push(c);
    assert(more[rest.len() as int] == c);
    assert forall|i: int| 0 <= i < n implies sorted_out(dx, q, (#[trigger] cs[i]).den(), more) by {
        assert(sorted_out(dx, q, cs[i].den(), rest));
        reveal(sorted_out);
        if !by_number(dx, q, cs[i].den().layout.pool.0) {
            let j = choose|j: int| 0 <= j < rest.len() && (#[trigger] rest[j]).den() == cs[i].den();
            assert(more[j] == rest[j]);
        }
    }
}

/// **Every event of plan `q` against every cache.** A cache that the plan leaves a page of by its
/// record's number is held against that number; the others against the plan's slots, all at once.
fn check_plan_stores(
    d: &DeploymentData,
    q: usize,
    cs: &Vec<PagedCacheLayoutData>,
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        den_ok(*d, q as int) && lists.are_of(d.plans@[q as int], d.contracts@),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
    ensures
        r is Ok ==> plan_stores_in_cells(*d, q as int, cs@),
{
    proof {
        reveal(den_ok);
    }
    if !any_number_x(d, q, steps) {
        check_plan(d, q, cs, lists, steps)?;
        proof {
            reveal(plan_stores_in_cells);
            reveal(plan_ok_for);
            reveal(plan_by_cells);
        }
        return Ok(());
    }
    let mut rest: Vec<PagedCacheLayoutData> = Vec::new();
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            den_ok(*d, q as int) && q < d.plans@.len() && i <= cs@.len(),
            lists.are_of(d.plans@[q as int], d.contracts@),
            forall|x: int| 0 <= x < cs@.len() ==> (#[trigger] cs@[x]).wf(),
            forall|x: int| 0 <= x < rest@.len() ==> (#[trigger] rest@[x]).wf(),
            forall|x: int|
                0 <= x < i ==> sorted_out(*d, q as int, (#[trigger] cs@[x]).den(), rest@),
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        assert(c.wf());
        match device_unit_param_x(d, q, c.layout.pool.0, steps) {
            Some(None) => {
                let same = c.again();
                proof {
                    lemma_rest_grows(*d, q as int, cs@, i as int, rest@, same);
                    reveal(sorted_out);
                }
                rest.push(same);
            },
            Some(Some(device_unit)) => {
                match check_plan_stores_in_device_unit(d, q, c, device_unit, lists, steps) {
                    Ok(()) => {},
                    Err(at) => {
                        let (u, j) = match at {
                            Some(x) => (Some(x.0), x.1 as i64),
                            None => (None, -1),
                        };
                        return Err(
                            cache_refusal(CAUSE_CACHE_WRITE, (q, u), c.layout.pool.0, vec![j]),
                        );
                    },
                }
                assert(sorted_out(*d, q as int, cs@[i as int].den(), rest@)) by {
                    reveal(sorted_out);
                    reveal(stores_by_number);
                }
            },
            None => return Err(
                cache_refusal(CAUSE_CACHE_WRITE, (q, None), c.layout.pool.0, vec![]),
            ),
        }
        i += 1;
    }
    check_plan(d, q, &rest, lists, steps)?;
    proof {
        reveal(plan_stores_in_cells);
        assert forall|x: int| 0 <= x < cs@.len() implies plan_by_cells(
            *d,
            q as int,
            (#[trigger] cs@[x]).den(),
        ) by {
            assert(sorted_out(*d, q as int, cs@[x].den(), rest@));
            reveal(sorted_out);
            reveal(plan_by_cells);
            reveal(plan_ok_for);
            reveal(in_caches);
        }
    }
    Ok(())
}

/// Whether cache `c` is listed.
fn seen(cs: &Vec<PagedCacheLayoutData>, c: &PagedCacheLayoutData) -> (r: bool)
    ensures
        r ==> exists|i: int| 0 <= i < cs@.len() && (#[trigger] cs@[i]).den() == c.den(),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
        decreases cs@.len() - i,
    {
        if cs[i].same(c) {
            assert(cs@[i as int].den() == c.den());
            return true;
        }
        i += 1;
    }
    false
}

/// Fact `a` stores the rows of a listed cache.
#[verifier::opaque]
spec fn in_list(a: AssertData, cs: Seq<PagedCacheLayoutData>) -> bool {
    exists|i: int| 0 <= i < cs.len() && stores_cached_positions(a.den(), (#[trigger] cs[i]).den())
}

/// Every entry fact of plan `q` about a value in a page does.
#[verifier::opaque]
spec fn plan_listed(d: DeploymentData, q: int, cs: Seq<PagedCacheLayoutData>) -> bool {
    forall|x: int|
        0 <= x < d.plans@[q].entry@.len() && paged(#[trigger] d.plans@[q].entry@[x]) ==> in_list(
            d.plans@[q].entry@[x],
            cs,
        )
}

/// A longer list still has the fact's cache.
proof fn lemma_list_grows(
    a: AssertData,
    cs: Seq<PagedCacheLayoutData>,
    ds: Seq<PagedCacheLayoutData>,
)
    requires
        in_list(a, cs),
        cs.is_prefix_of(ds),
    ensures
        in_list(a, ds),
{
    reveal(in_list);
    let i = choose|i: int|
        0 <= i < cs.len() && stores_cached_positions(a.den(), (#[trigger] cs[i]).den());
    assert(ds[i] == cs[i]);
}

/// Entry fact `x` of plan `q` is about a value in a page and stores the rows of cache `c`.
spec fn fact_stores_cache(d: DeploymentData, q: int, x: int, c: PagedCacheLayout) -> bool {
    0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && paged(d.plans@[q].entry@[x])
        && stores_cached_positions(d.plans@[q].entry@[x].den(), c)
}

/// Some entry fact of some plan does.
#[verifier::opaque]
spec fn some_fact_stores(d: DeploymentData, c: PagedCacheLayout) -> bool {
    exists|q: int, x: int| #[trigger] fact_stores_cache(d, q, x, c)
}

/// **`cs` has the cache of every entry fact, of any plan, about a value in a page, and no other.**
pub closed spec fn caches_listed(d: DeploymentData, cs: Seq<PagedCacheLayoutData>) -> bool {
    &&& forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_listed(d, q, cs)
    &&& forall|i: int| 0 <= i < cs.len() ==> some_fact_stores(d, (#[trigger] cs[i]).den())
}

/// **Two such lists have the same caches**: each of the one is in the other. So whoever checked the
/// plans by a list of its own said it of every list.
pub proof fn lemma_lists_alike(
    d: DeploymentData,
    cs: Seq<PagedCacheLayoutData>,
    ds: Seq<PagedCacheLayoutData>,
    i: int,
) -> (j: int)
    requires
        caches_listed(d, cs) && caches_listed(d, ds) && 0 <= i < cs.len(),
    ensures
        0 <= j < ds.len() && ds[j].den() == cs[i].den(),
{
    let c = cs[i].den();
    assert(some_fact_stores(d, c));
    reveal(some_fact_stores);
    let (q, x) = choose|q: int, x: int| #[trigger] fact_stores_cache(d, q, x, c);
    lemma_cache_listed(d, ds, q, x, c)
}

/// **Each cache of the list has the rows of an entry fact**: `r.1` of plan `r.0`.
pub proof fn lemma_cache_stored(d: DeploymentData, cs: Seq<PagedCacheLayoutData>, i: int) -> (r: (
    int,
    int,
))
    requires
        caches_listed(d, cs) && 0 <= i < cs.len(),
    ensures
        0 <= r.0 < d.plans@.len() && 0 <= r.1 < d.plans@[r.0].entry@.len(),
        paged(d.plans@[r.0].entry@[r.1]) && stores_cached_positions(
            d.plans@[r.0].entry@[r.1].den(),
            cs[i].den(),
        ),
{
    let c = cs[i].den();
    assert(some_fact_stores(d, c));
    reveal(some_fact_stores);
    let (q, x) = choose|q: int, x: int| #[trigger] fact_stores_cache(d, q, x, c);
    (q, x)
}

/// The cache that an entry fact stores the rows of is one of the list: a fact has the rows of one
/// cache only.
pub proof fn lemma_cache_listed(
    d: DeploymentData,
    cs: Seq<PagedCacheLayoutData>,
    q: int,
    x: int,
    c: PagedCacheLayout,
) -> (i: int)
    requires
        caches_listed(d, cs),
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len(),
        paged(d.plans@[q].entry@[x]),
        stores_cached_positions(d.plans@[q].entry@[x].den(), c),
    ensures
        0 <= i < cs.len() && cs[i].den() == c,
{
    let a = d.plans@[q].entry@[x];
    assert(plan_listed(d, q, cs));
    reveal(plan_listed);
    reveal(in_list);
    let i = choose|i: int|
        0 <= i < cs.len() && stores_cached_positions(a.den(), (#[trigger] cs[i]).den());
    let (e, l) = (cs[i].den(), a.den()->Stores_view.cells[0].offset.linear);
    assert(l.terms[0] == (c.layout.row_bytes, dim(4)) && l.terms[0] == (
        e.layout.row_bytes,
        dim(4),
    ));
    i
}

/// **An entry fact about a value in a page has its cache in the list**, so the list is not empty.
pub proof fn lemma_some_cache(d: DeploymentData, cs: Seq<PagedCacheLayoutData>, q: int, x: int)
    requires
        caches_listed(d, cs),
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len(),
        paged(d.plans@[q].entry@[x]),
    ensures
        cs.len() > 0,
{
    assert(plan_listed(d, q, cs));
    reveal(plan_listed);
    reveal(in_list);
}

/// Adds the caches of plan `q`'s entry facts to the list. `Err`: the fact that has not a cache's
/// form.
fn list_caches(
    d: &DeploymentData,
    q: usize,
    cs: &mut Vec<PagedCacheLayoutData>,
    steps: &mut u64,
) -> (r: Result<(), usize>)
    requires
        q < d.plans@.len(),
        forall|i: int|
            0 <= i < old(cs)@.len() ==> (#[trigger] old(cs)@[i]).wf() && some_fact_stores(
                *d,
                old(cs)@[i].den(),
            ),
    ensures
        forall|i: int|
            0 <= i < final(cs)@.len() ==> (#[trigger] final(cs)@[i]).wf() && some_fact_stores(
                *d,
                final(cs)@[i].den(),
            ),
        old(cs)@.is_prefix_of(final(cs)@),
        r is Ok ==> plan_listed(*d, q as int, final(cs)@),
{
    let es = &d.plans[q].entry;
    let ghost first = cs@;
    let mut x: usize = 0;
    while x < es.len()
        invariant
            q < d.plans@.len() && *es == d.plans@[q as int].entry,
            x <= es@.len(),
            first == old(cs)@,
            first.is_prefix_of(cs@),
            forall|i: int|
                0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf() && some_fact_stores(
                    *d,
                    cs@[i].den(),
                ),
            forall|y: int| 0 <= y < x && paged(#[trigger] es@[y]) ==> in_list(es@[y], cs@),
        decreases es@.len() - x,
    {
        count(steps, 1);
        if paged_x(&es[x]) {
            let c = match cache_of(&es[x]) {
                Some(c) => c,
                None => return Err(x),
            };
            count(steps, cs.len() as u64);
            if !seen(cs, &c) {
                let ghost before = cs@;
                let ghost cd = c.den();
                cs.push(c);
                proof {
                    assert(cs@[before.len() as int].den() == cd);
                    assert(some_fact_stores(*d, cd)) by {
                        reveal(some_fact_stores);
                        assert(fact_stores_cache(*d, q as int, x as int, cd));
                    }
                    assert(before.is_prefix_of(cs@));
                    assert forall|y: int| 0 <= y < x && paged(#[trigger] es@[y]) implies in_list(
                        es@[y],
                        cs@,
                    ) by {
                        lemma_list_grows(es@[y], before, cs@);
                    }
                }
            }
            assert(in_list(es@[x as int], cs@)) by {
                reveal(in_list);
            }
        }
        x += 1;
    }
    proof {
        reveal(plan_listed);
    }
    Ok(())
}

/// The statement, from the list and the plans.
proof fn lemma_all_from(d: DeploymentData, cs: Seq<PagedCacheLayoutData>)
    requires
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_listed(d, q, cs),
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_stores_in_cells(d, q, cs),
    ensures
        cache_writes_at_slots(d),
{
    reveal(cache_writes_at_slots);
    assert forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && paged(
            #[trigger] d.plans@[q].entry@[x],
        ) implies exists|c: PagedCacheLayout|
        stores_cached_positions(d.plans@[q].entry@[x].den(), c)
            && #[trigger] all_plans_write_at_slots(d, c) by {
        let a = d.plans@[q].entry@[x];
        assert(in_list(a, cs)) by {
            assert(plan_listed(d, q, cs));
            reveal(plan_listed);
        }
        reveal(in_list);
        let i = choose|i: int|
            0 <= i < cs.len() && stores_cached_positions(a.den(), (#[trigger] cs[i]).den());
        let c = cs[i].den();
        assert(all_plans_write_at_slots(d, c)) by {
            reveal(all_plans_write_at_slots);
            assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] plan_by_cells(
                d,
                p,
                c,
            ) by {
                assert(plan_stores_in_cells(d, p, cs));
                reveal(plan_stores_in_cells);
            }
        }
    }
}

/// **The kept caches of `d`, each once**: those whose rows some entry fact of some plan stores, and
/// no other. Refused by name: an entry fact about a value in a page that has not the paged form.
pub fn caches_of(d: &DeploymentData, steps: &mut u64) -> (r: Result<
    Vec<PagedCacheLayoutData>,
    Refusal,
>)
    ensures
        r matches Ok(cs) ==> caches_listed(*d, cs@) && forall|i: int|
            0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
{
    let mut cs: Vec<PagedCacheLayoutData> = Vec::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int|
                0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf() && some_fact_stores(
                    *d,
                    cs@[i].den(),
                ),
            forall|p: int| 0 <= p < q ==> #[trigger] plan_listed(*d, p, cs@),
        decreases d.plans@.len() - q,
    {
        let ghost before = cs@;
        if let Err(x) = list_caches(d, q, &mut cs, steps) {
            return Err(cache_refusal(CAUSE_CACHE_FORM, (q, None), 0, vec![q as i64, x as i64]));
        }
        proof {
            assert forall|p: int| 0 <= p < q + 1 implies #[trigger] plan_listed(*d, p, cs@) by {
                if p < q {
                    assert(plan_listed(*d, p, before));
                    reveal(plan_listed);
                    assert forall|x: int|
                        0 <= x < d.plans@[p].entry@.len() && paged(
                            #[trigger] d.plans@[p].entry@[x],
                        ) implies in_list(d.plans@[p].entry@[x], cs@) by {
                        lemma_list_grows(d.plans@[p].entry@[x], before, cs@);
                    }
                }
            }
        }
        q += 1;
    }
    Ok(cs)
}

/// `plan_stores_in_cells`, asked of each plan: `cs` are the caches of all plans.
struct PlanStores<'a> {
    d: &'a DeploymentData,
    cs: Vec<PagedCacheLayoutData>,
    /// What each event touches.
    lists: Arc<Vec<EventTiles>>,
}

impl PerPartCheck for PlanStores<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        &&& input_bounds_ok(*self.d) && plans_listed(*self.d, self.lists@)
        &&& forall|i: int| 0 <= i < self.cs@.len() ==> (#[trigger] self.cs@[i]).wf()
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        plan_stores_in_cells(*self.d, p, self.cs@)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        proof {
            assert forall|u: int| 0 <= u < self.d.plans@[p as int].units@.len() implies (
            #[trigger] self.d.plans@[p as int].units@[u]).contract.0 < self.d.contracts@.len() by {
                lemma_bounds_unit(*self.d, p as int, u);
            }
            reveal(den_ok);
        }
        proof {
            reveal(plans_listed);
        }
        check_plan_stores(self.d, p, &self.cs, &self.lists[p], steps)
    }
}

/// **`cache_writes_at_slots`, decided.** The caches are listed once, over all plans; then each
/// event of each plan is compared with all of them by its `lists`. `hands` ask the plans.
pub fn check_cache_writes<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    lists: &Arc<Vec<EventTiles>>,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d) && plans_listed(*d, lists@),
    ensures
        r is Ok ==> cache_writes_at_slots(*d),
{
    let cs = caches_of(d, steps)?;
    let question = PlanStores { d, cs, lists: Arc::clone(lists) };
    let ghost asked = question;
    let _yeses = hands.every(question, d.plans.len(), steps)?;
    proof {
        assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] plan_stores_in_cells(
            *d,
            p,
            asked.cs@,
        ) by {
            reveal(all_answered);
            assert(asked.answered(p, _yeses@[p]));
        }
        lemma_all_from(*d, asked.cs@);
    }
    Ok(())
}

} // verus!
