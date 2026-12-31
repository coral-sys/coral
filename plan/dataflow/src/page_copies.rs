//! **A copy reads a page by the numbers of its record** (`lemma_device_page_kept`): the entry fact
//! of a plan that copies a page off the card, against the same value's facts in the plans that
//! serve.
//!
//! The pages of a value are kept by every plan (`kept_cells`): each plan that serves finds them by
//! its block table. A plan that copies a page has no table. A parameter of its record says which
//! page of the buffer it is, another where in the request the page begins (`CopyAt`), and the fact
//! speaks of each row of that page and of no other (`device_unit_list`). So it needs no store of
//! its own: the cells are the same, their keys are the same, and an earlier record of any plan left
//! them (`lemma_device_page_kept`).
//!
//! What the check compares: the fact's one cell lies in the rows of the page value's cache, whole
//! (`device_page_form`), and it is that very value, element for element (`moved_value`): a page
//! fact counts a row's elements by its coordinate 1, this one by its coordinate 2.
//!
//! That the page of the record holds those positions is not said here: the session says it of each
//! record (coral-runtime-execution, `session/copied_values_sourced.rs`).
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#[cfg(verus_keep_ghost)]
use crate::restored_unit::{
    restores_unit, by_number, device_unit_cells, device_unit_is, number_in, one_device_unit,
    stores_by_number,
};
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_kind::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_page::*;
use crate::kept_covers::paged_x;
#[cfg(verus_keep_ghost)]
use crate::kept_covers::paged;
use crate::kept_stated::check_same_buffers;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{leaves, same_buffer, same_buffers, same_cells};
#[cfg(verus_keep_ghost)]
use crate::kv_terms::{lemma_aff_w0, lemma_lin0};
use crate::kept_cache_writes::{cache_of, PagedCacheLayoutData};
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{
    lemma_one_cache, stores_cached_positions, plan_by_cells, cached_position_bytes,
    PagedCacheLayout,
};
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_view_parts;
use crate::values_kv_x::{constant_data, linear_data};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::linear_eq;
use coral_plan_units::bindings::node_eq;
use coral_plan_units::key_forms::check_is_param;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_cell_in_rows;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_param;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: a fact that names its request by a parameter is no whole page of a value that a plan
/// that serves reads (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_COPY_PAGE: &'static str =
    "an entry fact that finds its place by the record's parameters is not one whole page of a paged value, row by row, that another plan reads";

// ---------------------------------------------------------------- The form
/// The parameters of a record that say which page a fact reads, and whose.
#[derive(Clone, Copy)]
pub struct CopyAt {
    /// The page of the buffer.
    pub device_unit: u64,
    /// The request's number in the batch.
    pub row: u64,
    /// The position in the request of the page's first row.
    pub first: u64,
}

/// Parameter `p` as a variable.
// verus-lint: allow(no-new-open-spec): one variable
pub open spec fn param(p: u64) -> Var {
    Var::Param(ParamId(p as nat))
}

/// A sum of variables and a constant.
// verus-lint: allow(no-new-open-spec): one term
pub open spec fn sum_of(c: int, ts: Seq<(int, Var)>) -> Linear {
    Linear { constant: c, terms: ts, stride_terms: seq![] }
}

/// The fact names its request by a parameter: the entry fact of a plan that copies.
// verus-lint: allow(no-new-open-spec): one field of the fact, by which the kinds tell it apart
pub open spec fn by_param(a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && is_param(target.group.den())
}

/// A parameter says which unit of its buffer the fact speaks of: the last term of its place. A
/// value in the host's memory has none: there each piece is a buffer of its own.
// verus-lint: allow(no-new-open-spec): one term of the place, by which the kinds tell the two ends of a copy apart
pub open spec fn placed_by_param(a: AssertData) -> bool {
    a matches AssertData::Stores { view, .. } && view.cells@.len() > 0
        && view.cells@[0].offset.linear.terms@.len() > 0
        && view.cells@[0].offset.linear.terms@.last().1 is Param
}

/// The fact is about a value that a copy finds in the host's memory: it names its row by a
/// parameter, and its place by none. That it lies there is not said by its form: whoever takes the
/// fact asks the buffer's device.
#[verifier::opaque]
pub open spec fn position_by_param_only(a: AssertData) -> bool {
    by_param(a) && !placed_by_param(a)
}

/// The fact is about a page that a copy reads: it names its row and its place by parameters, and
/// has more rows than one. (With one row it is about a state.)
#[verifier::opaque]
pub open spec fn page_by_params(a: AssertData) -> bool {
    by_param(a) && placed_by_param(a) && (a matches AssertData::Stores { view, .. }
        && view.bounds@.len() > 0 && view.bounds@[0].constant != 1)
}

/// **The fact reads one page of cache `c`, whole**: the page that parameter `k.device_unit` says,
/// each of its rows (coordinate 0) and each element of a row (coordinate 2), no guard and no word;
/// and it names row `r` by the request's number in the batch (`k.row`) and the position `r` after
/// the page's first. So each position has a row of its own: a value that is kept once in several
/// places is not copied by numbers.
#[verifier::opaque]
pub open spec fn device_page_form(a: MemAssert, c: PagedCacheLayout, k: CopyAt) -> bool {
    a matches MemAssert::Stores { view: v, target: t } && {
        &&& v.rank == 3 && v.bounds == seq![
            number(c.rows_per_page),
            number(1),
            number(c.layout.elements_per_row),
        ] && v.guards.len() == 0
        &&& v.cells.len() == 1 && v.cells[0].buffer == c.layout.pool && v.cells[0].dtype
            == c.layout.cell_type && v.cells[0].offset.words.len() == 0
        &&& v.cells[0].offset.linear == sum_of(
            c.base,
            seq![
                (c.layout.row_bytes, Var::Dim(DimId(0))),
                (c.layout.cell_type.width as int, Var::Dim(DimId(2))),
                (c.layout.page_bytes, param(k.device_unit)),
            ],
        )
        &&& t.group.linear == sum_of(0, seq![(1int, param(k.row))]) && t.group.words.len() == 0
        &&& t.index.linear == sum_of(0, seq![(1int, param(k.first)), (1int, Var::Dim(DimId(0)))])
            && t.index.words.len() == 0
        &&& 0 < c.rows_per_page && 0 < c.layout.cell_type.width && c.places == 1
    }
}

/// `q` is `p` with coordinate 2 in the place of coordinate 1, and neither reads anything else.
#[verifier::opaque]
pub open spec fn moved_term(q: Linear, p: Linear) -> bool {
    &&& q.constant == p.constant && q.stride_terms.len() == 0 && p.stride_terms.len() == 0
        && q.terms.len() == p.terms.len()
    &&& forall|t: int|
        0 <= t < p.terms.len() ==> (#[trigger] p.terms[t]).1 == Var::Dim(DimId(1)) && q.terms[t]
            == (p.terms[t].0, Var::Dim(DimId(2)))
}

/// **`a` is about the value of the page fact `e`**, decoded alike: the element that `e` says by its
/// coordinate 1, `a` says by its coordinate 2.
#[verifier::opaque]
pub open spec fn moved_value(a: MemAssert, e: MemAssert) -> bool {
    match (a, e) {
        (MemAssert::Stores { view: v, target: t }, MemAssert::Stores { view: w, target: s }) => {
            &&& t.node == s.node && v.codec == w.codec && moved_term(v.lane, w.lane)
            &&& t.element.words.len() == 0 && s.element.words.len() == 0 && moved_term(
                t.element.linear,
                s.element.linear,
            )
        },
        _ => false,
    }
}

// ---------------------------------------------------------------- What it speaks of
/// Where a record that copies can be: its three numbers are there, no page is below 0, and the pool
/// has an address.
#[verifier::opaque]
pub open spec fn numbers_there(args: Args, c: PagedCacheLayout, k: CopyAt) -> bool {
    &&& args.ints.contains_key(ParamId(k.device_unit as nat)) && 0 <= args.ints[ParamId(
        k.device_unit as nat,
    )] && args.base.contains_key(c.layout.pool)
    &&& args.ints.contains_key(ParamId(k.row as nat)) && args.ints.contains_key(
        ParamId(k.first as nat),
    )
}

/// The place, for the general sentence.
// verus-lint: allow(no-new-open-spec): the place by the numbers
pub open spec fn device_unit_place(c: PagedCacheLayout, k: CopyAt) -> RecordPlace {
    |m: Mem, args: Args| numbers_there(args, c, k)
}

/// Row `r` of the record's page, with the step that it holds.
// verus-lint: allow(no-new-open-spec): one pair, which the session shows of its record
pub open spec fn device_unit_pair(args: Args, c: PagedCacheLayout, k: CopyAt, r: int) -> (
    int,
    ItemKey,
) {
    let int_of = |p: u64| args.ints[ParamId(p as nat)];
    (
        c.rows_per_page * int_of(k.device_unit) + r,
        ItemKey { group: int_of(k.row), index: int_of(k.first) + r },
    )
}

/// **The list of a copied page**: each of its rows, and nothing else.
// verus-lint: allow(no-new-open-spec): the list by its one pair
pub open spec fn device_unit_list(c: PagedCacheLayout, k: CopyAt) -> PairList {
    |m: Mem, args: Args| ISet::new(|p: (int, ItemKey)| device_unit_listed(args, c, k, p))
}

/// The pair is that of one of the page's rows: the row is as far after the first one as the cell is
/// after the page's first cell.
// verus-lint: allow(no-new-open-spec): one row's pair, which each reader of the list compares with
pub open spec fn device_unit_listed(
    args: Args,
    c: PagedCacheLayout,
    k: CopyAt,
    p: (int, ItemKey),
) -> bool {
    let r = p.0 - device_unit_pair(args, c, k, 0).0;
    0 <= r < c.rows_per_page && p == device_unit_pair(args, c, k, r)
}

/// **What the plans say of a page that a copy reads**: the kind of the page value (`page_kind`),
/// but that this record finds it by its numbers.
// verus-lint: allow(no-new-open-spec): the page's kind with two fields of its own
pub open spec fn device_page_kind(d: DeploymentData, f: PageFacts, k: CopyAt) -> KeptKind {
    KeptKind {
        starts: device_unit_place(f.entry.c, k),
        reads: device_unit_list(f.entry.c, k),
        ..page_kind(d, f)
    }
}

/// A parameter's value.
// verus-lint: allow(no-new-open-spec): one lookup, which the states' copies compute with too
pub open spec fn int_at(args: Args, p: u64) -> int {
    args.ints[ParamId(p as nat)]
}

/// One term more of a sum.
pub(crate) proof fn lemma_sum_step(
    args: Args,
    pt: Point,
    ts: Seq<(int, Var)>,
    n: nat,
    before: int,
    x: int,
)
    requires
        0 < n <= ts.len() && sum_terms(args, pt, ts, (n - 1) as nat) == Some(before) && var_val(
            args,
            pt,
            ts[n - 1].1,
        ) == Some(x),
    ensures
        sum_terms(args, pt, ts, n) == Some(before + ts[n - 1].0 * x),
{
}

/// Where the fact's cell lies at a point.
proof fn lemma_device_page_offset(a: MemAssert, c: PagedCacheLayout, k: CopyAt, x: CellPoint)
    requires
        device_page_form(a, c, k) && x.args.ints.contains_key(ParamId(k.device_unit as nat))
            && x.pt.len() == 3,
    ensures
        eval_affine(x.m, x.args, x.pt, a->Stores_view.cells[0].offset) == Some(
            c.base + c.layout.row_bytes * x.pt[0] + c.layout.cell_type.width * x.pt[2]
                + c.layout.page_bytes * int_at(x.args, k.device_unit),
        ),
{
    reveal(device_page_form);
    let o = a->Stores_view.cells[0].offset;
    let ts = o.linear.terms;
    assert(sum_terms(x.args, x.pt, ts, 0) == Some(0int));
    lemma_sum_step(x.args, x.pt, ts, 1, 0, x.pt[0]);
    lemma_sum_step(x.args, x.pt, ts, 2, c.layout.row_bytes * x.pt[0], x.pt[2]);
    lemma_sum_step(
        x.args,
        x.pt,
        ts,
        3,
        c.layout.row_bytes * x.pt[0] + c.layout.cell_type.width * x.pt[2],
        int_at(x.args, k.device_unit),
    );
    assert(sum_strides(x.args, x.pt, o.linear.stride_terms, 0) == Some(0int));
    assert(o.words =~= seq![]);
    lemma_aff_w0(x.m, x.args, x.pt, o.linear);
}

/// The key of a point.
proof fn lemma_device_page_key(a: MemAssert, c: PagedCacheLayout, k: CopyAt, x: CellPoint)
    requires
        device_page_form(a, c, k) && numbers_there(x.args, c, k) && x.pt.len() == 3,
    ensures
        key_at(a, x) == Some(device_unit_pair(x.args, c, k, x.pt[0]).1),
{
    reveal(device_page_form);
    reveal(numbers_there);
    let (g, i) = (a->Stores_target.group, a->Stores_target.index);
    assert(sum_terms(x.args, x.pt, g.linear.terms, 0) == Some(0int) && sum_terms(
        x.args,
        x.pt,
        i.linear.terms,
        0,
    ) == Some(0int));
    lemma_sum_step(x.args, x.pt, g.linear.terms, 1, 0, int_at(x.args, k.row));
    lemma_sum_step(x.args, x.pt, i.linear.terms, 1, 0, int_at(x.args, k.first));
    lemma_sum_step(x.args, x.pt, i.linear.terms, 2, int_at(x.args, k.first), x.pt[0]);
    assert(sum_strides(x.args, x.pt, g.linear.stride_terms, 0) == Some(0int));
    assert(g.words =~= seq![] && i.words =~= seq![]);
    lemma_aff_w0(x.m, x.args, x.pt, g.linear);
    lemma_aff_w0(x.m, x.args, x.pt, i.linear);
}

/// The box of the fact: the rows of a page, one member, the elements of a row.
proof fn lemma_device_page_box(a: MemAssert, c: PagedCacheLayout, k: CopyAt, args: Args, pt: Point)
    requires
        device_page_form(a, c, k),
    ensures
        a is Stores && in_box(args, pt, a->Stores_view.rank, a->Stores_view.bounds) <==> a is Stores
            && pt.len() == 3 && 0 <= pt[0] < c.rows_per_page && pt[1] == 0 && 0 <= pt[2]
            < c.layout.elements_per_row,
{
    reveal(device_page_form);
    let bs = a->Stores_view.bounds;
    lemma_lin0(args, pt, c.rows_per_page);
    lemma_lin0(args, pt, 1);
    lemma_lin0(args, pt, c.layout.elements_per_row);
    assert(eval_linear(args, pt, bs[0]) == Some(c.rows_per_page) && eval_linear(args, pt, bs[1])
        == Some(1int) && eval_linear(args, pt, bs[2]) == Some(c.layout.elements_per_row));
}

/// The start of the row that a point is in, by its page and its row.
pub(crate) proof fn lemma_device_unit_cell(c: PagedCacheLayout, g: int, r: int)
    requires
        0 <= r < c.rows_per_page,
    ensures
        cell_start(c, c.rows_per_page * g + r) == c.base + c.layout.page_bytes * g
            + c.layout.row_bytes * r,
{
    vstd::arithmetic::mul::lemma_mul_is_commutative(c.rows_per_page, g);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        c.rows_per_page * g + r,
        c.rows_per_page,
        g,
        r,
    );
}

/// **A point of the fact finds the row of the record's page that its first coordinate says.**
proof fn lemma_device_page_finds(a: MemAssert, c: PagedCacheLayout, k: CopyAt, x: CellPoint)
    requires
        device_page_form(a, c, k) && numbers_there(x.args, c, k),
        x.pt.len() == 3 && 0 <= x.pt[0] < c.rows_per_page && x.pt[1] == 0 && 0 <= x.pt[2]
            < c.layout.elements_per_row,
    ensures
        finds(a, c, x, device_unit_pair(x.args, c, k, x.pt[0]).0),
{
    let (g, r, v) = (
        int_at(x.args, k.device_unit),
        x.pt[0],
        c.rows_per_page * int_at(x.args, k.device_unit) + x.pt[0],
    );
    lemma_device_page_box(a, c, k, x.args, x.pt);
    assert(x.args.ints.contains_key(ParamId(k.device_unit as nat))) by {
        reveal(numbers_there);
    }
    lemma_device_page_offset(a, c, k, x);
    lemma_device_unit_cell(c, g, r);
    assert(0 <= v) by {
        reveal(numbers_there);
        assert(0 < c.rows_per_page) by {
            reveal(device_page_form);
        }
        vstd::arithmetic::mul::lemma_mul_nonnegative(c.rows_per_page, g);
    }
    assert(0 < c.layout.cell_type.width) by {
        reveal(device_page_form);
    }
    lemma_cell_in_rows(
        c.layout.cell_type.width as int,
        c.layout.elements_per_row,
        c.layout.elements_per_row * c.layout.cell_type.width,
        1,
        x.pt[2],
        0,
    );
    reveal(device_page_form);
    reveal(numbers_there);
    let cell = a->Stores_view.cells[0];
    assert(cell_bytes(x.m, x.args, x.pt, cell).subset_of(cached_position_bytes(x.args, c, v)));
    reveal(finds);
}

/// **The fact speaks of exactly the rows of the record's page.**
pub proof fn lemma_device_page_speaks(a: MemAssert, c: PagedCacheLayout, k: CopyAt)
    requires
        device_page_form(a, c, k) && 0 < c.layout.elements_per_row,
        forall|m: Mem, args: Args, pt: Point|
            pt.len() == 3 ==> (#[trigger] eval_affine(
                m,
                args,
                pt,
                a->Stores_target.element,
            )) is Some,
    ensures
        speaks_of(a, c, device_unit_place(c, k), device_unit_list(c, k)),
{
    let (w, l) = (device_unit_place(c, k), device_unit_list(c, k));
    assert(a is Stores && a->Stores_view.guards.len() == 0) by {
        reveal(device_page_form);
    }
    let view = a->Stores_view;
    assert forall|x: CellPoint|
        w(x.m, x.args) && #[trigger] in_box(x.args, x.pt, view.rank, view.bounds) implies {
        &&& guards_defined(x.m, x.args, x.pt, view.guards) && eval_affine(
            x.m,
            x.args,
            x.pt,
            a->Stores_target.element,
        ) is Some
        &&& guards_hold(x.m, x.args, x.pt, view.guards) ==> exists|v: int| #[trigger]
            finds(a, c, x, v) && key_at(a, x) is Some && l(x.m, x.args).contains(
                (v, key_at(a, x)->Some_0),
            )
    } by {
        lemma_device_page_box(a, c, k, x.args, x.pt);
        lemma_device_page_finds(a, c, k, x);
        lemma_device_page_key(a, c, k, x);
        let p = device_unit_pair(x.args, c, k, x.pt[0]);
        assert(finds(a, c, x, p.0) && l(x.m, x.args).contains((p.0, key_at(a, x)->Some_0)));
    }
    assert forall|m: Mem, args: Args, p: (int, ItemKey)|
        w(m, args) && #[trigger] l(m, args).contains(p) implies exists|x: CellPoint|
        x.m == m && x.args == args && #[trigger] finds(a, c, x, p.0) && key_at(a, x) == Some(
            p.1,
        ) by {
        let r = choose|r: int|
            0 <= r < c.rows_per_page && p == #[trigger] device_unit_pair(args, c, k, r);
        let x = CellPoint { m, args, pt: seq![r, 0, 0] };
        lemma_device_page_finds(a, c, k, x);
        lemma_device_page_key(a, c, k, x);
    }
    reveal(speaks_of);
    reveal(speaks_within);
}

// ---------------------------------------------------------------- Against a page's fact
/// A moved term has the value of the other where the two elements are one.
proof fn lemma_moved_term(q: Linear, p: Linear, x: (Args, Point), y: (Args, Point))
    requires
        moved_term(q, p) && 2 < x.1.len() && 1 < y.1.len() && x.1[2] == y.1[1],
    ensures
        eval_linear(x.0, x.1, q) == eval_linear(y.0, y.1, p) && eval_linear(x.0, x.1, q) is Some,
{
    lemma_moved_sum(q, p, x, y, p.terms.len());
    reveal(moved_term);
    assert(sum_strides(x.0, x.1, q.stride_terms, 0) == Some(0int) && sum_strides(
        y.0,
        y.1,
        p.stride_terms,
        0,
    ) == Some(0int));
}

/// Its first `n` terms.
proof fn lemma_moved_sum(q: Linear, p: Linear, x: (Args, Point), y: (Args, Point), n: nat)
    requires
        moved_term(q, p) && 2 < x.1.len() && 1 < y.1.len() && x.1[2] == y.1[1],
        n <= p.terms.len(),
    ensures
        sum_terms(x.0, x.1, q.terms, n) == sum_terms(y.0, y.1, p.terms, n) && sum_terms(
            y.0,
            y.1,
            p.terms,
            n,
        ) is Some,
    decreases n,
{
    if n > 0 {
        lemma_moved_sum(q, p, x, y, (n - 1) as nat);
        reveal(moved_term);
        assert(p.terms[n - 1].1 == Var::Dim(DimId(1)) && q.terms[n - 1] == (
            p.terms[n - 1].0,
            Var::Dim(DimId(2)),
        ));
    }
}

/// The element of the fact has a value at every point.
proof fn lemma_element_moved_there(a: MemAssert, e: MemAssert)
    requires
        moved_value(a, e),
    ensures
        forall|m: Mem, args: Args, pt: Point|
            pt.len() == 3 ==> (#[trigger] eval_affine(
                m,
                args,
                pt,
                a->Stores_target.element,
            )) is Some,
{
    reveal(moved_value);
    let (q, p) = (a->Stores_target.element, e->Stores_target.element);
    assert forall|m: Mem, args: Args, pt: Point| pt.len() == 3 implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        q,
    )) is Some by {
        lemma_moved_term(q.linear, p.linear, (args, pt), (args, seq![0, pt[2]]));
        assert(q.words =~= seq![]);
        lemma_aff_w0(m, args, pt, q.linear);
    }
}

/// A point that finds a cell lies there, at its element's place.
proof fn lemma_device_page_found(a: MemAssert, c: PagedCacheLayout, k: CopyAt, x: CellPoint, v: int)
    requires
        device_page_form(a, c, k) && cells_apart(c) && finds(a, c, x, v),
    ensures
        x.pt.len() == 3 && 0 <= x.pt[2] < c.layout.elements_per_row,
        eval_affine(x.m, x.args, x.pt, a->Stores_view.cells[0].offset) == Some(
            cell_start(c, v) + c.layout.cell_type.width * x.pt[2],
        ),
{
    let (view, w) = (a->Stores_view, c.layout.cell_type.width as int);
    assert(a is Stores && in_box(x.args, x.pt, view.rank, view.bounds) && cell_addr(
        x.m,
        x.args,
        x.pt,
        view.cells[0],
    ) is Some && cell_bytes(x.m, x.args, x.pt, view.cells[0]).subset_of(
        cached_position_bytes(x.args, c, v),
    ) && view.cells[0].dtype == c.layout.cell_type && view.cells[0].buffer == c.layout.pool && 0
        < w) by {
        reveal(finds);
        reveal(device_page_form);
    }
    lemma_device_page_box(a, c, k, x.args, x.pt);
    let at = eval_affine(x.m, x.args, x.pt, view.cells[0].offset)->Some_0;
    let lo = addr_plus(x.args.base[c.layout.pool], at);
    assert(cell_bytes(x.m, x.args, x.pt, view.cells[0]).contains(lo));
    assert(cached_position_bytes(x.args, c, v).contains(lo));
    lemma_device_page_somewhere(a, c, k, x);
    let g = int_at(x.args, k.device_unit);
    let u = c.rows_per_page * g + x.pt[0];
    lemma_device_unit_cell(c, g, x.pt[0]);
    lemma_cell_in_rows(w, c.layout.elements_per_row, c.layout.elements_per_row * w, 1, x.pt[2], 0);
    assert(at == cell_start(c, u) + w * x.pt[2]);
    lemma_one_cell(c, u, v, at);
}

/// Where the cell's place has a value, it is by the page's number, whichever numbers are there.
proof fn lemma_device_page_somewhere(a: MemAssert, c: PagedCacheLayout, k: CopyAt, x: CellPoint)
    requires
        device_page_form(a, c, k) && x.pt.len() == 3,
        eval_affine(x.m, x.args, x.pt, a->Stores_view.cells[0].offset) is Some,
    ensures
        x.args.ints.contains_key(ParamId(k.device_unit as nat)),
        eval_affine(x.m, x.args, x.pt, a->Stores_view.cells[0].offset) == Some(
            c.base + c.layout.row_bytes * x.pt[0] + c.layout.cell_type.width * x.pt[2]
                + c.layout.page_bytes * int_at(x.args, k.device_unit),
        ),
{
    assert(x.args.ints.contains_key(ParamId(k.device_unit as nat))) by {
        reveal(device_page_form);
        let ts = a->Stores_view.cells[0].offset.linear.terms;
        assert(ts.len() == 3 && ts[2] == (c.layout.page_bytes, param(k.device_unit)));
        assert(sum_terms(x.args, x.pt, ts, 3) is Some);
        assert(var_val(x.args, x.pt, ts[2].1) is Some);
    }
    lemma_device_page_offset(a, c, k, x);
}

/// **Each element that the fact asks of a cell, a page's exit fact that speaks of the cell
/// states**, at the same bytes and under its own name.
proof fn lemma_device_page_states(a: MemAssert, c: PagedCacheLayout, k: CopyAt, g: PageFact)
    requires
        device_page_form(a, c, k) && moved_value(a, g.a) && cells_apart(c),
        page_form(g) && g.n is All && g.c == c,
    ensures
        states_cells(a, g.a, c),
{
    lemma_fact_cached_positions(g);
    assert forall|x1: CellPoint, z: CellPoint, v: int| #[trigger]
        finds(a, c, x1, v) && #[trigger] finds(g.a, c, z, v) implies exists|x0: CellPoint|
        x0.m == z.m && x0.args == z.args && #[trigger] same_place(a, x1, g.a, x0) && finds(
            g.a,
            c,
            x0,
            v,
        ) && key_at(g.a, x0) == key_at(g.a, z) by {
        lemma_device_page_found(a, c, k, x1, v);
        let e = x1.pt[2];
        lemma_point_elsewhere(g, z, v, e);
        let x0 = CellPoint { pt: z.pt.update(1, e), ..z };
        lemma_same_place(a, c, k, g, x1, x0);
        lemma_found_beside(g, z, x0, v);
        assert(same_place(a, x1, g.a, x0));
    }
    reveal(states_cells);
}

/// A read of one cell finds position `v` where the cell's bytes are among the position's.
proof fn lemma_one_cell_finds(a: MemAssert, c: PagedCacheLayout, x: CellPoint, v: int)
    requires
        a is Stores && 0 <= v && a->Stores_view.cells.len() == 1,
        in_box(x.args, x.pt, a->Stores_view.rank, a->Stores_view.bounds) && guards_hold(
            x.m,
            x.args,
            x.pt,
            a->Stores_view.guards,
        ),
        a->Stores_view.cells[0].buffer == c.layout.pool && 0 < a->Stores_view.cells[0].dtype.width,
        cell_addr(x.m, x.args, x.pt, a->Stores_view.cells[0]) is Some,
        cell_bytes(x.m, x.args, x.pt, a->Stores_view.cells[0]).subset_of(
            cached_position_bytes(x.args, c, v),
        ),
    ensures
        finds(a, c, x, v),
{
    reveal(finds);
}

/// A read that finds position `v` says that it is none below 0, and that the pool has an address.
proof fn lemma_finds_says(a: MemAssert, c: PagedCacheLayout, z: CellPoint, v: int)
    requires
        finds(a, c, z, v),
    ensures
        a is Stores && 0 <= v && 0 < a->Stores_view.cells.len(),
        a->Stores_view.cells[0].buffer == c.layout.pool && 0 < a->Stores_view.cells[0].dtype.width
            && z.args.base.contains_key(c.layout.pool),
{
    reveal(finds);
    assert(cell_addr(z.m, z.args, z.pt, a->Stores_view.cells[0]) is Some);
}

/// The page fact finds the same cell at another element of it.
proof fn lemma_found_beside(g: PageFact, z: CellPoint, x0: CellPoint, v: int)
    requires
        page_form(g) && finds(g.a, g.c, z, v) && x0.m == z.m && x0.args == z.args && x0.pt.len()
            == 5 && 0 <= x0.pt[1] < g.c.layout.elements_per_row,
        in_box(x0.args, x0.pt, g.a->Stores_view.rank, g.a->Stores_view.bounds) && guards_hold(
            x0.m,
            x0.args,
            x0.pt,
            g.a->Stores_view.guards,
        ),
        eval_affine(x0.m, x0.args, x0.pt, g.a->Stores_view.cells[0].offset) == Some(
            cell_start(g.c, v) + g.c.layout.cell_type.width * x0.pt[1],
        ),
    ensures
        finds(g.a, g.c, x0, v),
{
    lemma_offset(g, x0.m, x0.args, x0.pt);
    lemma_finds_says(g.a, g.c, z, v);
    lemma_element_bytes(x0, g.a->Stores_view.cells[0], g.c, v, x0.pt[1]);
    lemma_one_cell_finds(g.a, g.c, x0, v);
}

/// The bytes of one element of a row are the row's.
proof fn lemma_element_bytes(x: CellPoint, cell: Cell, c: PagedCacheLayout, v: int, e: int)
    requires
        cell.buffer == c.layout.pool && cell.dtype == c.layout.cell_type && 0
            < c.layout.cell_type.width && x.args.base.contains_key(c.layout.pool) && 0 <= e
            < c.layout.elements_per_row,
        eval_affine(x.m, x.args, x.pt, cell.offset) == Some(
            cell_start(c, v) + c.layout.cell_type.width * e,
        ),
    ensures
        cell_addr(x.m, x.args, x.pt, cell) is Some && cell_bytes(x.m, x.args, x.pt, cell).subset_of(
            cached_position_bytes(x.args, c, v),
        ),
{
    lemma_cell_in_rows(
        c.layout.cell_type.width as int,
        c.layout.elements_per_row,
        c.layout.elements_per_row * c.layout.cell_type.width,
        1,
        e,
        0,
    );
}

/// Two reads of one cell each are of the same place where the cell, its offset and the names agree.
proof fn lemma_one_cell_same(a: MemAssert, x1: CellPoint, e: MemAssert, x0: CellPoint)
    requires
        a is Stores && e is Stores && a->Stores_view.cells.len() == 1 && e->Stores_view.cells.len()
            == 1,
        a->Stores_view.cells[0].buffer == e->Stores_view.cells[0].buffer
            && a->Stores_view.cells[0].dtype == e->Stores_view.cells[0].dtype,
        eval_affine(x1.m, x1.args, x1.pt, a->Stores_view.cells[0].offset) == eval_affine(
            x0.m,
            x0.args,
            x0.pt,
            e->Stores_view.cells[0].offset,
        ),
        a->Stores_target.node == e->Stores_target.node && a->Stores_view.codec
            == e->Stores_view.codec,
        eval_affine(x1.m, x1.args, x1.pt, a->Stores_target.element) == eval_affine(
            x0.m,
            x0.args,
            x0.pt,
            e->Stores_target.element,
        ),
        eval_linear(x1.args, x1.pt, a->Stores_view.lane) == eval_linear(
            x0.args,
            x0.pt,
            e->Stores_view.lane,
        ),
    ensures
        same_place(a, x1, e, x0),
{
    reveal(same_place);
    assert forall|k: int| 0 <= k < a->Stores_view.cells.len() implies (
    #[trigger] a->Stores_view.cells[k]).buffer == e->Stores_view.cells[k].buffer by {
        assert(k == 0);
    }
}

/// The one cell of a page fact is of the pool, as is the one of a page that a card reads.
proof fn lemma_cells_of_pool(
    a: MemAssert,
    c: PagedCacheLayout,
    k: CopyAt,
    g: PageFact,
    x0: CellPoint,
)
    requires
        device_page_form(a, c, k) && page_form(g) && g.c == c && x0.pt.len() == 5,
    ensures
        a is Stores && g.a is Stores && a->Stores_view.cells.len() == 1
            && g.a->Stores_view.cells.len() == 1,
        a->Stores_view.cells[0].buffer == g.a->Stores_view.cells[0].buffer
            && a->Stores_view.cells[0].dtype == g.a->Stores_view.cells[0].dtype,
{
    lemma_offset(g, x0.m, x0.args, x0.pt);
    reveal(device_page_form);
}

/// A moved value is of the same node, by the same codec.
proof fn lemma_moved_names(a: MemAssert, e: MemAssert)
    requires
        moved_value(a, e),
    ensures
        a is Stores && e is Stores && a->Stores_target.node == e->Stores_target.node
            && a->Stores_view.codec == e->Stores_view.codec,
{
    reveal(moved_value);
}

/// Two points with one element, at one offset, are at one place.
proof fn lemma_same_place(
    a: MemAssert,
    c: PagedCacheLayout,
    k: CopyAt,
    g: PageFact,
    x1: CellPoint,
    x0: CellPoint,
)
    requires
        device_page_form(a, c, k) && moved_value(a, g.a) && page_form(g) && g.c == c,
        x1.pt.len() == 3 && x0.pt.len() == 5 && x0.pt[1] == x1.pt[2],
        eval_affine(x1.m, x1.args, x1.pt, a->Stores_view.cells[0].offset) == eval_affine(
            x0.m,
            x0.args,
            x0.pt,
            g.a->Stores_view.cells[0].offset,
        ),
    ensures
        same_place(a, x1, g.a, x0),
{
    lemma_cells_of_pool(a, c, k, g, x0);
    lemma_moved_names(a, g.a);
    lemma_same_element(a, g.a, x1, x0);
    lemma_one_cell_same(a, x1, g.a, x0);
}

/// The two facts say one element and one lane there.
proof fn lemma_same_element(a: MemAssert, e: MemAssert, x1: CellPoint, x0: CellPoint)
    requires
        moved_value(a, e) && x1.pt.len() == 3 && x0.pt.len() == 5 && x0.pt[1] == x1.pt[2],
    ensures
        eval_affine(x1.m, x1.args, x1.pt, a->Stores_target.element) == eval_affine(
            x0.m,
            x0.args,
            x0.pt,
            e->Stores_target.element,
        ),
        eval_linear(x1.args, x1.pt, a->Stores_view.lane) == eval_linear(
            x0.args,
            x0.pt,
            e->Stores_view.lane,
        ),
{
    let (v1, t1, v0, t0) = (a->Stores_view, a->Stores_target, e->Stores_view, e->Stores_target);
    reveal(moved_value);
    lemma_moved_term(t1.element.linear, t0.element.linear, (x1.args, x1.pt), (x0.args, x0.pt));
    lemma_moved_term(v1.lane, v0.lane, (x1.args, x1.pt), (x0.args, x0.pt));
    assert(t1.element.words =~= seq![] && t0.element.words =~= seq![]);
    lemma_aff_w0(x1.m, x1.args, x1.pt, t1.element.linear);
    lemma_aff_w0(x0.m, x0.args, x0.pt, t0.element.linear);
}

// ---------------------------------------------------------------- Against a page that came back
/// At point `x` fact `a` asks one element of a row, and `e` says the same element of the value at
/// any point whose coordinate 2 is `el`.
#[verifier::opaque]
spec fn asks_element(a: MemAssert, e: MemAssert, x: CellPoint, el: int) -> bool {
    forall|y: CellPoint|
        y.pt.len() == 3 && y.pt[2] == el ==> #[trigger] eval_affine(
            y.m,
            y.args,
            y.pt,
            e->Stores_target.element,
        ) == eval_affine(x.m, x.args, x.pt, a->Stores_target.element) && eval_linear(
            y.args,
            y.pt,
            e->Stores_view.lane,
        ) == eval_linear(x.args, x.pt, a->Stores_view.lane)
}

/// Wherever fact `a` finds a cell, it asks one element of it, which `e` says by its coordinate 2.
#[verifier::opaque]
spec fn asks_elements(a: MemAssert, e: MemAssert, c: PagedCacheLayout) -> bool {
    &&& a is Stores && a->Stores_view.cells.len() == 1 && a->Stores_view.cells[0].buffer
        == c.layout.pool && a->Stores_view.cells[0].dtype == c.layout.cell_type
    &&& e is Stores && a->Stores_target.node == e->Stores_target.node && a->Stores_view.codec
        == e->Stores_view.codec
    &&& forall|x: CellPoint, v: int| #[trigger]
        finds(a, c, x, v) ==> exists|el: int|
            0 <= el < c.layout.elements_per_row && #[trigger] asks_element(a, e, x, el)
                && eval_affine(x.m, x.args, x.pt, a->Stores_view.cells[0].offset) == Some(
                cell_start(c, v) + c.layout.cell_type.width * el,
            )
}

/// The key of a page that came back does not read the element.
proof fn lemma_device_page_key_elsewhere(
    e: MemAssert,
    c: PagedCacheLayout,
    k: CopyAt,
    z: CellPoint,
    el: int,
)
    requires
        device_page_form(e, c, k) && z.pt.len() == 3,
    ensures
        key_at(e, CellPoint { pt: z.pt.update(2, el), ..z }) == key_at(e, z),
{
    reveal(device_page_form);
    let (g, i, q) = (e->Stores_target.group, e->Stores_target.index, z.pt.update(2, el));
    reveal_with_fuel(sum_terms, 3);
    assert(var_val(z.args, q, param(k.row)) == var_val(z.args, z.pt, param(k.row)) && var_val(
        z.args,
        q,
        param(k.first),
    ) == var_val(z.args, z.pt, param(k.first)));
    assert(var_val(z.args, q, Var::Dim(DimId(0))) == var_val(z.args, z.pt, Var::Dim(DimId(0))));
    assert(g.words =~= seq![] && i.words =~= seq![]);
    lemma_aff_w0(z.m, z.args, z.pt, g.linear);
    lemma_aff_w0(z.m, z.args, q, g.linear);
    lemma_aff_w0(z.m, z.args, z.pt, i.linear);
    lemma_aff_w0(z.m, z.args, q, i.linear);
}

/// A point in the box at an element of a cell finds the cell.
proof fn lemma_device_page_there(e: MemAssert, c: PagedCacheLayout, k: CopyAt, x: CellPoint, v: int)
    requires
        device_page_form(e, c, k) && 0 <= v && x.args.base.contains_key(c.layout.pool),
        x.pt.len() == 3 && 0 <= x.pt[0] < c.rows_per_page && x.pt[1] == 0 && 0 <= x.pt[2]
            < c.layout.elements_per_row,
        eval_affine(x.m, x.args, x.pt, e->Stores_view.cells[0].offset) == Some(
            cell_start(c, v) + c.layout.cell_type.width * x.pt[2],
        ),
    ensures
        finds(e, c, x, v),
{
    lemma_device_page_box(e, c, k, x.args, x.pt);
    assert(e is Stores && e->Stores_view.guards.len() == 0 && e->Stores_view.cells.len() == 1
        && e->Stores_view.cells[0].buffer == c.layout.pool && e->Stores_view.cells[0].dtype
        == c.layout.cell_type && 0 < c.layout.cell_type.width) by {
        reveal(device_page_form);
    }
    lemma_element_bytes(x, e->Stores_view.cells[0], c, v, x.pt[2]);
    reveal(finds);
}

/// A point that finds a cell lies in the box of the fact, and the cell has an address there.
proof fn lemma_found_in_box(e: MemAssert, c: PagedCacheLayout, z: CellPoint, v: int)
    requires
        finds(e, c, z, v),
    ensures
        0 <= v && in_box(z.args, z.pt, e->Stores_view.rank, e->Stores_view.bounds) && cell_addr(
            z.m,
            z.args,
            z.pt,
            e->Stores_view.cells[0],
        ) is Some,
{
    reveal(finds);
}

/// Another element of the cell that a point finds: the same row, and the place of that element.
proof fn lemma_device_page_place_beside(
    e: MemAssert,
    c: PagedCacheLayout,
    k: CopyAt,
    z: CellPoint,
    v: int,
    el: int,
)
    requires
        device_page_form(e, c, k) && cells_apart(c) && finds(e, c, z, v),
    ensures
        z.pt.len() == 3 && 0 <= z.pt[0] < c.rows_per_page && z.pt[1] == 0 && 0 <= v
            && z.args.base.contains_key(c.layout.pool),
        eval_affine(z.m, z.args, z.pt.update(2, el), e->Stores_view.cells[0].offset) == Some(
            cell_start(c, v) + c.layout.cell_type.width * el,
        ),
{
    lemma_device_page_found(e, c, k, z, v);
    lemma_device_page_somewhere(e, c, k, z);
    lemma_device_page_offset(e, c, k, CellPoint { pt: z.pt.update(2, el), ..z });
    lemma_device_page_box(e, c, k, z.args, z.pt);
    let cell = e->Stores_view.cells[0];
    assert(e is Stores && cell.buffer == c.layout.pool) by {
        reveal(device_page_form);
    }
    lemma_found_in_box(e, c, z, v);
}

/// It finds a cell at each element of it, under one key.
proof fn lemma_device_page_beside(
    e: MemAssert,
    c: PagedCacheLayout,
    k: CopyAt,
    z: CellPoint,
    v: int,
    el: int,
) -> (x0: CellPoint)
    requires
        device_page_form(e, c, k) && cells_apart(c) && finds(e, c, z, v) && 0 <= el
            < c.layout.elements_per_row,
    ensures
        x0.m == z.m && x0.args == z.args && x0.pt.len() == 3 && x0.pt[2] == el,
        finds(e, c, x0, v) && key_at(e, x0) == key_at(e, z),
        eval_affine(x0.m, x0.args, x0.pt, e->Stores_view.cells[0].offset) == Some(
            cell_start(c, v) + c.layout.cell_type.width * el,
        ),
{
    let x0 = CellPoint { pt: z.pt.update(2, el), ..z };
    lemma_device_page_place_beside(e, c, k, z, v, el);
    lemma_device_page_there(e, c, k, x0, v);
    lemma_device_page_key_elsewhere(e, c, k, z, el);
    x0
}

/// The two facts are about one value, decoded alike, each in one cell of the store's buffer.
#[verifier::opaque]
spec fn one_cell_each(a: MemAssert, e: MemAssert) -> bool {
    match (a, e) {
        (
            MemAssert::Stores { view: v, target: t },
            MemAssert::Stores { view: w, target: s },
        ) => t.node == s.node && v.codec == w.codec && v.cells.len() == 1 && w.cells.len() == 1
            && v.cells[0].buffer == w.cells[0].buffer && v.cells[0].dtype == w.cells[0].dtype,
        _ => false,
    }
}

/// The one cell of a page's fact by numbers.
proof fn lemma_device_page_one(e: MemAssert, c: PagedCacheLayout, k: CopyAt)
    requires
        device_page_form(e, c, k),
    ensures
        e is Stores && e->Stores_view.cells.len() == 1 && e->Stores_view.cells[0].buffer
            == c.layout.pool && e->Stores_view.cells[0].dtype == c.layout.cell_type,
{
    reveal(device_page_form);
}

/// The one cell of the fact that asks, and whose value it is.
proof fn lemma_asks_one(a: MemAssert, e: MemAssert, c: PagedCacheLayout)
    requires
        asks_elements(a, e, c),
    ensures
        a is Stores && a->Stores_view.cells.len() == 1 && a->Stores_view.cells[0].buffer
            == c.layout.pool && a->Stores_view.cells[0].dtype == c.layout.cell_type,
        e is Stores && a->Stores_target.node == e->Stores_target.node && a->Stores_view.codec
            == e->Stores_view.codec,
{
    reveal(asks_elements);
}

/// They are.
proof fn lemma_cell_each(a: MemAssert, e: MemAssert, c: PagedCacheLayout, k: CopyAt)
    requires
        device_page_form(e, c, k) && asks_elements(a, e, c),
    ensures
        one_cell_each(a, e),
{
    lemma_device_page_one(e, c, k);
    lemma_asks_one(a, e, c);
    reveal(one_cell_each);
}

/// Two points at one element of one cell are at one place.
proof fn lemma_restored_place(a: MemAssert, e: MemAssert, x1: CellPoint, x0: CellPoint, el: int)
    requires
        one_cell_each(a, e) && asks_element(a, e, x1, el) && x0.pt.len() == 3 && x0.pt[2] == el,
        eval_affine(x1.m, x1.args, x1.pt, a->Stores_view.cells[0].offset) == eval_affine(
            x0.m,
            x0.args,
            x0.pt,
            e->Stores_view.cells[0].offset,
        ),
    ensures
        same_place(a, x1, e, x0),
{
    reveal(one_cell_each);
    reveal(asks_element);
    reveal(same_place);
}

/// The element that `a` asks of a cell.
proof fn lemma_asked(a: MemAssert, e: MemAssert, c: PagedCacheLayout, x: CellPoint, v: int) -> (el:
    int)
    requires
        asks_elements(a, e, c) && finds(a, c, x, v),
    ensures
        0 <= el < c.layout.elements_per_row && asks_element(a, e, x, el) && eval_affine(
            x.m,
            x.args,
            x.pt,
            a->Stores_view.cells[0].offset,
        ) == Some(cell_start(c, v) + c.layout.cell_type.width * el),
{
    reveal(asks_elements);
    choose|el: int|
        0 <= el < c.layout.elements_per_row && #[trigger] asks_element(a, e, x, el) && eval_affine(
            x.m,
            x.args,
            x.pt,
            a->Stores_view.cells[0].offset,
        ) == Some(cell_start(c, v) + c.layout.cell_type.width * el)
}

/// **A page that came back states whole rows**: each element that `a` asks of a cell that the
/// plan's exit fact `e` speaks of.
proof fn lemma_restored_states(a: MemAssert, e: MemAssert, c: PagedCacheLayout, k: CopyAt)
    requires
        device_page_form(e, c, k) && cells_apart(c) && asks_elements(a, e, c),
    ensures
        states_cells(a, e, c),
{
    lemma_cell_each(a, e, c, k);
    assert forall|x1: CellPoint, z: CellPoint, v: int| #[trigger]
        finds(a, c, x1, v) && #[trigger] finds(e, c, z, v) implies exists|x0: CellPoint|
        x0.m == z.m && x0.args == z.args && #[trigger] same_place(a, x1, e, x0) && finds(
            e,
            c,
            x0,
            v,
        ) && key_at(e, x0) == key_at(e, z) by {
        let el = lemma_asked(a, e, c, x1, v);
        let x0 = lemma_device_page_beside(e, c, k, z, v, el);
        lemma_restored_place(a, e, x1, x0, el);
    }
    reveal(states_cells);
}

/// What a plan that serves asks of a page that came back.
proof fn lemma_page_asks(f: PageFact, e: MemAssert)
    requires
        page_form(f) && cells_apart(f.c) && moved_value(e, f.a),
    ensures
        asks_elements(f.a, e, f.c),
{
    let (a, c) = (f.a, f.c);
    lemma_fact_cached_positions(f);
    assert(a is Stores && a->Stores_view.cells.len() == 1 && a->Stores_view.cells[0].buffer
        == c.layout.pool && a->Stores_view.cells[0].dtype == c.layout.cell_type) by {
        lemma_offset(f, arbitrary(), arbitrary(), seq![0int, 0, 0, 0, 0]);
    }
    assert(e is Stores && a->Stores_target.node == e->Stores_target.node && a->Stores_view.codec
        == e->Stores_view.codec) by {
        reveal(moved_value);
    }
    assert forall|x: CellPoint, v: int| #[trigger] finds(a, c, x, v) implies exists|el: int|
        0 <= el < c.layout.elements_per_row && #[trigger] asks_element(a, e, x, el) && eval_affine(
            x.m,
            x.args,
            x.pt,
            a->Stores_view.cells[0].offset,
        ) == Some(cell_start(c, v) + c.layout.cell_type.width * el) by {
        lemma_found_at(f, x, v);
        let el = x.pt[1];
        assert(asks_element(a, e, x, el)) by {
            assert forall|y: CellPoint|
                y.pt.len() == 3 && y.pt[2] == el implies #[trigger] eval_affine(
                y.m,
                y.args,
                y.pt,
                e->Stores_target.element,
            ) == eval_affine(x.m, x.args, x.pt, a->Stores_target.element) && eval_linear(
                y.args,
                y.pt,
                e->Stores_view.lane,
            ) == eval_linear(x.args, x.pt, a->Stores_view.lane) by {
                lemma_same_element(e, a, y, x);
            }
            reveal(asks_element);
        }
    }
    reveal(asks_elements);
}

/// What a plan that copies a page off the card asks of one that came back: both facts are about the
/// value of page fact `s`.
proof fn lemma_copy_asks(a: MemAssert, s: MemAssert, e: MemAssert, c: PagedCacheLayout, k: CopyAt)
    requires
        device_page_form(a, c, k) && cells_apart(c) && moved_value(a, s) && moved_value(e, s),
    ensures
        asks_elements(a, e, c),
{
    assert(a is Stores && a->Stores_view.cells.len() == 1 && a->Stores_view.cells[0].buffer
        == c.layout.pool && a->Stores_view.cells[0].dtype == c.layout.cell_type) by {
        reveal(device_page_form);
    }
    assert(e is Stores && a->Stores_target.node == e->Stores_target.node && a->Stores_view.codec
        == e->Stores_view.codec) by {
        reveal(moved_value);
    }
    assert forall|x: CellPoint, v: int| #[trigger] finds(a, c, x, v) implies exists|el: int|
        0 <= el < c.layout.elements_per_row && #[trigger] asks_element(a, e, x, el) && eval_affine(
            x.m,
            x.args,
            x.pt,
            a->Stores_view.cells[0].offset,
        ) == Some(cell_start(c, v) + c.layout.cell_type.width * el) by {
        lemma_device_page_found(a, c, k, x, v);
        let el = x.pt[2];
        let w = CellPoint { pt: seq![0int, el, 0, 0, 0], ..x };
        lemma_same_element(a, s, x, w);
        assert(asks_element(a, e, x, el)) by {
            assert forall|y: CellPoint|
                y.pt.len() == 3 && y.pt[2] == el implies #[trigger] eval_affine(
                y.m,
                y.args,
                y.pt,
                e->Stores_target.element,
            ) == eval_affine(x.m, x.args, x.pt, a->Stores_target.element) && eval_linear(
                y.args,
                y.pt,
                e->Stores_view.lane,
            ) == eval_linear(x.args, x.pt, a->Stores_view.lane) by {
                lemma_same_element(e, s, y, w);
            }
            reveal(asks_element);
        }
    }
    reveal(asks_elements);
}

/// The last of three terms, as the plan's data has it.
proof fn lemma_last_param(l: LinearData, a: (int, Var), b: (int, Var), z: (int, u64))
    requires
        l.den().terms == seq![a, b, (z.0, param(z.1))],
    ensures
        l.terms@.len() == 3 && l.terms@.last().1 == VarData::Param(ParamIx(z.1)),
{
    let ts = l.terms@;
    assert(l.den().terms.len() == ts.len());
    assert(l.den().terms[2] == (ts[2].0 as int, ts[2].1.den()));
    assert(ts[2].1.den() == param(z.1));
}

/// A fact of the form says its page by the parameter that its form names.
proof fn lemma_device_page_named(e: AssertData, c: PagedCacheLayout, k: CopyAt)
    requires
        device_page_form(e.den(), c, k) && by_param(e),
    ensures
        number_in(e, c.layout.pool.0),
        forall|device_unit: u64| #[trigger]
            device_unit_is(e, device_unit) ==> device_unit == k.device_unit,
{
    reveal(device_page_form);
    reveal(AssertData::den);
    lemma_one_buffer(e, c.layout.pool);
    let v = e->Stores_view;
    lemma_view_parts(v);
    let l = v.cells@[0].offset.linear;
    assert(cells_den(v.cells@)[0] == v.cells@[0].den());
    assert(l.den() == e.den()->Stores_view.cells[0].offset.linear);
    lemma_last_param(
        l,
        (c.layout.row_bytes, Var::Dim(DimId(0))),
        (c.layout.cell_type.width as int, Var::Dim(DimId(2))),
        (c.layout.page_bytes, k.device_unit),
    );
}

/// **Plan `p` says at its end that one page of the value that `a` reads stands in cache `c`**, the
/// page of the numbers `k` of its record, whole.
#[verifier::opaque]
pub open spec fn says_page(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    k: CopyAt,
) -> bool {
    &&& exists|y: int| #[trigger] about(d, p, y, a, c)
    &&& forall|y: int| #[trigger]
        about(d, p, y, a, c) ==> by_param(d.plans@[p].exit@[y]) && device_page_form(
            d.plans@[p].exit@[y].den(),
            c,
            k,
        ) && moved_value(d.plans@[p].exit@[y].den(), a.den())
}

/// Such a plan says a unit of the buffer by a number.
pub proof fn lemma_says_number(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    k: CopyAt,
)
    requires
        says_page(d, p, a, c, k),
    ensures
        by_number(d, p, c.layout.pool.0),
{
    reveal(says_page);
    let y = choose|y: int| #[trigger] about(d, p, y, a, c);
    lemma_device_page_named(d.plans@[p].exit@[y], c, k);
    reveal(by_number);
}

/// It says one page: a fact's form has room for one set of numbers.
pub(crate) proof fn lemma_says_one(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    k: CopyAt,
    m: CopyAt,
)
    requires
        says_page(d, p, a, c, k) && says_page(d, p, a, c, m),
    ensures
        k == m,
{
    reveal(says_page);
    let y = choose|y: int| #[trigger] about(d, p, y, a, c);
    let e = d.plans@[p].exit@[y].den();
    assert(device_page_form(e, c, k) && device_page_form(e, c, m));
    reveal(device_page_form);
    let (o, g, i) = (
        e->Stores_view.cells[0].offset.linear,
        e->Stores_target.group.linear,
        e->Stores_target.index.linear,
    );
    assert(o.terms[2].1 == param(k.device_unit) && o.terms[2].1 == param(m.device_unit));
    assert(g.terms[0].1 == param(k.row) && g.terms[0].1 == param(m.row));
    assert(i.terms[0].1 == param(k.first) && i.terms[0].1 == param(m.first));
}

/// Such a plan stores into that page alone.
pub proof fn lemma_page_stores(
    d: DeploymentData,
    a: AssertData,
    c: PagedCacheLayout,
    p: int,
    k: CopyAt,
)
    requires
        says_page(d, p, a, c, k) && plan_by_cells(d, p, c),
    ensures
        stores_listed(d.den(), p as nat, c, device_unit_cells(c, k.device_unit)),
{
    reveal(says_page);
    let y = choose|y: int| #[trigger] about(d, p, y, a, c);
    let e = d.plans@[p].exit@[y];
    lemma_device_page_named(e, c, k);
    lemma_says_number(d, p, a, c, k);
    reveal(plan_by_cells);
    reveal(stores_by_number);
    let device_unit = choose|device_unit: u64| #[trigger]
        one_device_unit(d, p, c.layout.pool.0, device_unit) && stores_listed(
            d.den(),
            p as nat,
            c,
            device_unit_cells(c, device_unit),
        );
    assert(device_unit_is(e, device_unit)) by {
        reveal(one_device_unit);
    }
}

/// **So it restores the value as the general sentence asks** (`restored_unit::restores_unit`), for
/// a plan that serves.
pub(crate) proof fn lemma_page_restored(
    d: DeploymentData,
    q: int,
    a: AssertData,
    f: PageFact,
    p: int,
    k: CopyAt,
)
    requires
        same_buffers(d, q, p, a) && says_page(d, p, a, f.c, k) && plan_by_cells(d, p, f.c),
        is_page_fact(f, a.den(), false) && cells_apart(f.c),
    ensures
        restores_unit(d, q, a, f.c, p, k),
{
    let c = f.c;
    lemma_page_stores(d, a, c, p, k);
    reveal(says_page);
    assert(0 < c.layout.elements_per_row) by {
        reveal(page_exact);
    }
    assert forall|y: int| #[trigger] about(d, p, y, a, c) implies speaks_of(
        d.plans@[p].exit@[y].den(),
        c,
        device_unit_place(c, k),
        device_unit_list(c, k),
    ) && states_cells(a.den(), d.plans@[p].exit@[y].den(), c) by {
        let e = d.plans@[p].exit@[y].den();
        lemma_element_moved_there(e, a.den());
        lemma_device_page_speaks(e, c, k);
        lemma_page_asks(f, e);
        lemma_restored_states(a.den(), e, c, k);
    }
    reveal(restores_unit);
}

/// A plan that copies a page of the value off the card finds each element in a page that came back
/// too: its entry fact `a` is about the value that `s` reads.
proof fn lemma_copy_states(
    d: DeploymentData,
    a: AssertData,
    s: AssertData,
    ck: (PagedCacheLayout, CopyAt),
    p: int,
    k: CopyAt,
    y: int,
)
    requires
        says_page(d, p, s, ck.0, k) && about(d, p, y, s, ck.0) && cells_apart(ck.0),
        device_page_form(a.den(), ck.0, ck.1) && moved_value(a.den(), s.den()),
    ensures
        states_cells(a.den(), d.plans@[p].exit@[y].den(), ck.0),
{
    let e = d.plans@[p].exit@[y].den();
    reveal(says_page);
    lemma_copy_asks(a.den(), s.den(), e, ck.0, ck.1);
    lemma_restored_states(a.den(), e, ck.0, k);
}

/// Every exit fact of a plan that serves about the page value states what the copy asks.
proof fn lemma_exits_state(
    d: DeploymentData,
    at: (int, AssertData),
    a: AssertData,
    f: PageFacts,
    k: CopyAt,
    p: int,
    y: int,
)
    requires
        reads_page(at.1.den(), f.entry.c) && plan_keeps(d, at.0, at.1, f.entry.c, p) && about(
            d,
            p,
            y,
            at.1,
            f.entry.c,
        ),
        device_page_form(a.den(), f.entry.c, k) && moved_value(a.den(), at.1.den()),
    ensures
        states_cells(a.den(), d.plans@[p].exit@[y].den(), f.entry.c),
{
    let c = f.entry.c;
    let e = d.plans@[p].exit@[y].den();
    assert(leaves_page(at.1.den(), e, c)) by {
        reveal(plan_keeps);
    }
    reveal(leaves_page);
    let g = choose|g: PageFact| #[trigger] is_page_fact(g, e, true) && g.c == c;
    assert(moved_value(a.den(), e)) by {
        reveal(moved_value);
    }
    assert(cells_apart(c)) by {
        reveal(reads_page);
    }
    lemma_device_page_states(a.den(), c, k, g);
}

/// **The entry fact of a copy is kept by every plan**, if it is one page of the value that entry
/// fact `at.1` of plan `at.0` reads.
pub proof fn lemma_device_page_kept(
    d: DeploymentData,
    q: int,
    a: AssertData,
    at: (int, AssertData),
    f: PageFacts,
    k: CopyAt,
)
    requires
        page_kept(d, at.0, at.1, f.entry.c) && facts_are(d, at.1, f.entry.c, f),
        device_page_form(a.den(), f.entry.c, k) && moved_value(a.den(), at.1.den()) && same_buffers(
            d,
            at.0,
            q,
            a,
        ),
        0 <= q < d.plans@.len() && 0 <= at.0 < d.plans@.len(),
    ensures
        kept_in_cells(d, q, a, device_page_kind(d, f, k)),
{
    let (c, k1, k2) = (f.entry.c, device_page_kind(d, f, k), page_kind(d, f));
    lemma_page_kept(d, at.0, at.1, f);
    assert(0 < c.layout.elements_per_row) by {
        assert(is_page_fact(f.entry, at.1.den(), false)) by {
            reveal(facts_are);
        }
        reveal(page_exact);
    }
    lemma_element_moved_there(a.den(), at.1.den());
    lemma_device_page_speaks(a.den(), c, k);
    assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] kept_by(d, q, a, k1, p) by {
        assert(kept_by(d, at.0, at.1, k2, p)) by {
            reveal(kept_in_cells);
        }
        lemma_device_page_by(d, q, a, at, f, k, p);
    }
    reveal(kept_in_cells);
}

/// One plan.
proof fn lemma_device_page_by(
    d: DeploymentData,
    q: int,
    a: AssertData,
    at: (int, AssertData),
    f: PageFacts,
    k: CopyAt,
    p: int,
)
    requires
        page_kept(d, at.0, at.1, f.entry.c) && facts_are(d, at.1, f.entry.c, f),
        device_page_form(a.den(), f.entry.c, k) && moved_value(a.den(), at.1.den()) && same_buffers(
            d,
            at.0,
            q,
            a,
        ),
        kept_by(d, at.0, at.1, page_kind(d, f), p) && 0 <= p < d.plans@.len(),
    ensures
        kept_by(d, q, a, device_page_kind(d, f, k), p),
{
    let (c, k1, k2) = (f.entry.c, device_page_kind(d, f, k), page_kind(d, f));
    assert(same_buffers(d, at.0, p, at.1)) by {
        reveal(kept_by);
    }
    lemma_which(d, at.0, at.1, f, p);
    lemma_device_page_buffer(d, (q, at.0, p), a, at.1, f, k);
    assert(a.den()->Stores_target.node == at.1.den()->Stores_target.node) by {
        reveal(moved_value);
    }
    assert(forall|y: int| #[trigger] about(d, p, y, a, c) == about(d, p, y, at.1, c));
    assert forall|y: int| #[trigger] about(d, p, y, a, c) implies speaks_within(
        d.plans@[p].exit@[y].den(),
        c,
        (k1.ends)(p),
        (k1.leaves)(p),
    ) && states_cells(a.den(), d.plans@[p].exit@[y].den(), c) by {
        assert(about(d, p, y, at.1, c));
        assert(speaks_within(d.plans@[p].exit@[y].den(), c, (k2.ends)(p), (k2.leaves)(p))) by {
            reveal(kept_by);
        }
        assert(reads_page(at.1.den(), c) && cells_apart(c)) by {
            reveal(page_kept);
            reveal(reads_page);
        }
        match (f.restores)(p) {
            Some(b) => lemma_copy_states(d, a, at.1, (c, k), p, b, y),
            None => lemma_exits_state(d, at, a, f, k, p, y),
        }
    }
    reveal(kept_by);
    assert(each_cell_has_fact(d, p, a, k1)) by {
        reveal(each_cell_has_fact);
        reveal(tells);
        assert forall|m: Mem, args: Args, v: (int, ItemKey)|
            (k1.ends)(p)(m, args) && #[trigger] (k1.leaves)(p)(m, args).contains(v) implies exists|
            y: (int, CellPoint),
        |
            y.1.m == m && y.1.args == args && #[trigger] tells(d, p, a, k1.cells, y, v) by {
            assert((k2.leaves)(p)(m, args).contains(v));
            let y = choose|y: (int, CellPoint)|
                y.1.m == m && y.1.args == args && #[trigger] tells(d, p, at.1, k2.cells, y, v);
            assert(tells(d, p, a, k1.cells, y, v));
        }
    }
    if exists|y: int| #[trigger] about(d, p, y, at.1, c) {
        let y = choose|y: int| #[trigger] about(d, p, y, at.1, c);
        assert(about(d, p, y, a, c));
    }
}

/// The two facts lie in one buffer, which the plans have alike; and who writes nothing there leaves
/// both alone.
proof fn lemma_device_page_buffer(
    d: DeploymentData,
    ps: (int, int, int),
    a: AssertData,
    a0: AssertData,
    f: PageFacts,
    k: CopyAt,
)
    requires
        device_page_form(a.den(), f.entry.c, k) && facts_are(d, a0, f.entry.c, f),
        same_buffers(d, ps.1, ps.0, a) && same_buffers(d, ps.1, ps.2, a0),
    ensures
        same_buffers(d, ps.0, ps.2, a),
        leaves(d, ps.2, a0) ==> leaves(d, ps.2, a),
{
    assert(is_page_fact(f.entry, a0.den(), false)) by {
        reveal(facts_are);
    }
    lemma_fact_cached_positions(f.entry);
    let (va, vb) = (a->Stores_view, a0->Stores_view);
    assert(a.den() matches MemAssert::Stores { view, .. } && view.cells.len() == 1
        && view.cells[0].buffer == f.entry.c.layout.pool) by {
        reveal(device_page_form);
    }
    lemma_one_buffer(a, f.entry.c.layout.pool);
    lemma_one_buffer(a0, f.entry.c.layout.pool);
    reveal(same_buffers);
    assert(same_buffer(d, ps.1, ps.0, va.cells@[0].buffer.0) && same_buffer(
        d,
        ps.1,
        ps.2,
        vb.cells@[0].buffer.0,
    ));
    reveal(leaves);
}

/// The one cell of a fact, as the plan's data has it.
proof fn lemma_one_buffer(a: AssertData, b: BufferId)
    requires
        a.den() matches MemAssert::Stores { view, .. } && view.cells.len() == 1
            && view.cells[0].buffer == b,
    ensures
        a matches AssertData::Stores { view, .. } && view.cells@.len() == 1
            && view.cells@[0].buffer.0 == b.0,
{
    reveal(AssertData::den);
    lemma_view_parts(a->Stores_view);
    assert(cells_den(a->Stores_view.cells@)[0] == a->Stores_view.cells@[0].den());
}

// ---------------------------------------------------------------- The check
/// Entry fact `at.1` of plan `at.0` is one whole page of the paged value that entry fact `of.1` of
/// plan `of.0` reads from cache `c`; the numbers `k` of its record say which.
#[verifier::opaque]
pub open spec fn copies_page_of(
    d: DeploymentData,
    at: (int, int),
    of: (int, int),
    c: PagedCacheLayout,
    k: CopyAt,
) -> bool {
    &&& 0 <= of.0 < d.plans@.len() && 0 <= of.1 < d.plans@[of.0].entry@.len()
    &&& {
        let (a, a0) = (d.plans@[at.0].entry@[at.1], d.plans@[of.0].entry@[of.1]);
        paged(a0) && stores_cached_positions(a0.den(), c) && device_page_form(a.den(), c, k)
            && moved_value(a.den(), a0.den()) && same_buffers(d, of.0, at.0, a)
    }
}

/// **A fact says one place**: read as a page of two values, by two lists of numbers, it names its
/// place by one parameter.
pub proof fn lemma_device_page_one_place(
    d: DeploymentData,
    at: (int, int),
    a: ((int, int), PagedCacheLayout, CopyAt),
    b: ((int, int), PagedCacheLayout, CopyAt),
)
    requires
        copies_page_of(d, at, a.0, a.1, a.2) && copies_page_of(d, at, b.0, b.1, b.2),
    ensures
        a.2.device_unit == b.2.device_unit,
{
    reveal(copies_page_of);
    reveal(device_page_form);
    let l = d.plans@[at.0].entry@[at.1].den()->Stores_view.cells[0].offset.linear;
    assert(l.terms[2].1 == param(a.2.device_unit));
    assert(l.terms[2].1 == param(b.2.device_unit));
}

/// Entry fact `x` of plan `q` is one whole page of a value that some plan's entry fact reads.
#[verifier::opaque]
pub open spec fn copies_a_page(d: DeploymentData, q: int, x: int) -> bool {
    exists|of: (int, int), c: PagedCacheLayout, k: CopyAt| #[trigger]
        copies_page_of(d, (q, x), of, c, k)
}

/// **Every entry fact about a page that a copy reads is one whole page of a paged value.**
#[verifier::opaque]
pub open spec fn copies_followed(d: DeploymentData) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && page_by_params(
            #[trigger] d.plans@[q].entry@[x],
        ) ==> copies_a_page(d, q, x)
}

/// **So it is kept by every plan**, if the paged values are (`kept_cells`): `f` are the numbers of
/// the value's facts.
pub proof fn lemma_device_page_of_kept(
    d: DeploymentData,
    at: (int, int),
    of: (int, int),
    f: PageFacts,
    k: CopyAt,
)
    requires
        kept_cells(d) && copies_page_of(d, at, of, f.entry.c, k) && facts_are(
            d,
            d.plans@[of.0].entry@[of.1],
            f.entry.c,
            f,
        ),
        0 <= at.0 < d.plans@.len(),
    ensures
        kept_in_cells(d, at.0, d.plans@[at.0].entry@[at.1], device_page_kind(d, f, k)),
{
    reveal(copies_page_of);
    let a0 = d.plans@[of.0].entry@[of.1];
    assert(page_kept(d, of.0, a0, f.entry.c)) by {
        reveal(kept_cells);
        let e = choose|e: PagedCacheLayout| #[trigger] page_kept(d, of.0, a0, e);
        assert(stores_cached_positions(a0.den(), e)) by {
            reveal(page_kept);
            reveal(reads_page);
        }
        lemma_one_cache(a0.den(), f.entry.c, e);
    }
    lemma_device_page_kept(d, at.0, d.plans@[at.0].entry@[at.1], (of.0, a0), f, k);
}

/// `by_param`, decided.
pub fn by_param_x(a: &AssertData) -> (r: bool)
    ensures
        r == by_param(*a),
{
    match a {
        AssertData::Stores { target, .. } => check_is_param(&target.group),
        _ => false,
    }
}

/// `placed_by_param`, decided.
pub fn placed_by_param_x(a: &AssertData) -> (r: bool)
    ensures
        r == placed_by_param(*a),
{
    let v = match a {
        AssertData::Stores { view, .. } => view,
        _ => return false,
    };
    if v.cells.len() == 0 || v.cells[0].offset.linear.terms.len() == 0 {
        return false;
    }
    let ts = &v.cells[0].offset.linear.terms;
    matches!(ts[ts.len() - 1].1, VarData::Param(_))
}

/// `position_by_param_only`, decided.
pub fn position_by_param_only_x(a: &AssertData) -> (r: bool)
    ensures
        r == position_by_param_only(*a),
{
    proof {
        reveal(position_by_param_only);
    }
    by_param_x(a) && !placed_by_param_x(a)
}

/// `page_by_params`, decided.
pub fn page_by_params_x(a: &AssertData) -> (r: bool)
    ensures
        r == page_by_params(*a),
{
    proof {
        reveal(page_by_params);
    }
    match a {
        AssertData::Stores { view, .. } => by_param_x(a) && placed_by_param_x(a)
            && view.bounds.len() > 0 && view.bounds[0].constant != 1,
        _ => false,
    }
}

/// The parameter that a variable is.
pub(crate) fn param_of(x: &VarData) -> (r: Option<u64>)
    ensures
        r matches Some(p) ==> x.den() == param(p),
{
    match x {
        VarData::Param(p) => Some(p.0),
        _ => None,
    }
}

/// `device_page_form`, decided, with the parameters that it names.
pub(crate) fn find_device_page_params(a: &AssertData, c: &PagedCacheLayoutData) -> (r: Option<
    CopyAt,
>)
    requires
        c.wf(),
    ensures
        r matches Some(k) ==> device_page_form(a.den(), c.den(), k),
{
    let (v, t) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => return None,
    };
    if v.rank != 3 || v.bounds.len() != 3 || v.guards.len() != 0 || v.cells.len() != 1
        || c.layout.cell_width_bytes == 0 || c.places != 1 {
        return None;
    }
    let o = &v.cells[0].offset;
    if v.cells[0].buffer.0 != c.layout.pool.0 || v.cells[0].width != c.layout.cell_width_bytes
        || o.words.len() != 0 || o.linear.terms.len() != 3 {
        return None;
    }
    if !check_is_param(&t.group) || t.group.linear.terms.len() != 1 || t.index.words.len() != 0
        || t.index.linear.terms.len() != 2 {
        return None;
    }
    let k = CopyAt {
        device_unit: param_of(&o.linear.terms[2].1)?,
        row: param_of(&t.group.linear.terms[0].1)?,
        first: param_of(&t.index.linear.terms[0].1)?,
    };
    let place = linear_data(
        c.layout.first_row_offset,
        vec![
            (c.layout.row_bytes, VarData::Dim(0)),
            (c.layout.cell_width_bytes as i64, VarData::Dim(2)),
            (c.layout.page_bytes, VarData::Param(ParamIx(k.device_unit))),
        ],
    );
    let index = linear_data(0, vec![(1, VarData::Param(ParamIx(k.first))), (1, VarData::Dim(0))]);
    if !linear_eq(&o.linear, &place) || !linear_eq(&t.index.linear, &index) {
        return None;
    }
    if !linear_eq(&v.bounds[0], &constant_data(c.rows_per_page)) || !linear_eq(
        &v.bounds[1],
        &constant_data(1),
    ) || !linear_eq(&v.bounds[2], &constant_data(c.layout.elements_per_row)) {
        return None;
    }
    proof {
        lemma_device_page_read(*a, c.den(), k, place, index);
    }
    Some(k)
}

/// What the comparisons say, in the form's words.
proof fn lemma_device_page_read(
    a: AssertData,
    c: PagedCacheLayout,
    k: CopyAt,
    place: LinearData,
    index: LinearData,
)
    requires
        a matches AssertData::Stores { view: v, target: t } && {
            &&& v.rank == 3 && v.bounds@.len() == 3 && v.guards@.len() == 0 && v.cells@.len() == 1
                && v.cells@[0].offset.words@.len() == 0 && t.index.words@.len() == 0
            &&& v.cells@[0].den().buffer == c.layout.pool && v.cells@[0].den().dtype
                == c.layout.cell_type && 0 < c.rows_per_page && 0 < c.layout.cell_type.width
                && c.places == 1
            &&& v.cells@[0].offset.linear.den() == place.den() && t.index.linear.den()
                == index.den()
            &&& is_param(t.group.den()) && t.group.linear.terms@.len() == 1
                && t.group.linear.terms@[0].1.den() == param(k.row)
            &&& v.bounds@[0].den() == number(c.rows_per_page) && v.bounds@[1].den() == number(1)
                && v.bounds@[2].den() == number(c.layout.elements_per_row)
        },
        place.constant == c.base && place.stride_terms@.len() == 0 && place.terms@.len() == 3
            && place.terms@[0] == (c.layout.row_bytes as i64, VarData::Dim(0)) && c.layout.row_bytes
            == c.layout.row_bytes as i64,
        place.terms@[1] == (c.layout.cell_type.width as i64, VarData::Dim(2))
            && c.layout.cell_type.width == c.layout.cell_type.width as i64,
        place.terms@[2] == (c.layout.page_bytes as i64, VarData::Param(ParamIx(k.device_unit)))
            && c.layout.page_bytes == c.layout.page_bytes as i64,
        index.constant == 0 && index.stride_terms@.len() == 0 && index.terms@.len() == 2
            && index.terms@[0] == (1i64, VarData::Param(ParamIx(k.first))) && index.terms@[1] == (
            1i64,
            VarData::Dim(0),
        ),
    ensures
        device_page_form(a.den(), c, k),
{
    reveal(AssertData::den);
    let (v, t) = (a->Stores_view, a->Stores_target);
    lemma_view_parts(v);
    assert(place.den().terms =~= seq![
        (c.layout.row_bytes, Var::Dim(DimId(0))),
        (c.layout.cell_type.width as int, Var::Dim(DimId(2))),
        (c.layout.page_bytes, param(k.device_unit)),
    ]);
    assert(place.den().stride_terms =~= seq![] && index.den().stride_terms =~= seq![]);
    assert(index.den().terms =~= seq![(1int, param(k.first)), (1int, Var::Dim(DimId(0)))]);
    assert(linears_den(v.bounds@) =~= seq![
        number(c.rows_per_page),
        number(1),
        number(c.layout.elements_per_row),
    ]);
    assert(cells_den(v.cells@)[0] == v.cells@[0].den());
    assert(t.group.den().linear =~= sum_of(0, seq![(1int, param(k.row))])) by {
        reveal(is_param);
        assert(t.group.den().linear.terms[0] == (1int, param(k.row)));
        assert(t.group.den().linear.terms =~= seq![(1int, param(k.row))]);
        assert(t.group.den().linear.stride_terms =~= seq![]);
    }
    assert(t.group.den().words.len() == 0) by {
        reveal(is_param);
    }
    reveal(device_page_form);
}

/// `moved_term`, decided.
fn check_moved_term(q: &LinearData, p: &LinearData) -> (r: bool)
    ensures
        r ==> moved_term(q.den(), p.den()),
{
    if q.constant != p.constant || q.stride_terms.len() != 0 || p.stride_terms.len() != 0
        || q.terms.len() != p.terms.len() {
        return false;
    }
    let mut t: usize = 0;
    while t < p.terms.len()
        invariant
            t <= p.terms@.len() == q.terms@.len(),
            forall|i: int|
                0 <= i < t ==> (#[trigger] p.den().terms[i]).1 == Var::Dim(DimId(1))
                    && q.den().terms[i] == (p.den().terms[i].0, Var::Dim(DimId(2))),
        decreases p.terms@.len() - t,
    {
        if !matches!(p.terms[t].1, VarData::Dim(1)) || !matches!(q.terms[t].1, VarData::Dim(2))
            || p.terms[t].0 != q.terms[t].0 {
            return false;
        }
        assert(p.den().terms[t as int] == (
            p.terms@[t as int].0 as int,
            p.terms@[t as int].1.den(),
        ));
        assert(q.den().terms[t as int] == (
            q.terms@[t as int].0 as int,
            q.terms@[t as int].1.den(),
        ));
        t += 1;
    }
    proof {
        reveal(moved_term);
    }
    true
}

/// `moved_value`, decided.
pub(crate) fn check_moved_value(a: &AssertData, e: &AssertData) -> (r: bool)
    ensures
        r ==> moved_value(a.den(), e.den()),
{
    match (a, e) {
        (AssertData::Stores { view: v, target: t }, AssertData::Stores { view: w, target: s }) => {
            let r = node_eq(&t.node, &s.node) && v.codec == w.codec && t.element.words.len() == 0
                && s.element.words.len() == 0 && check_moved_term(&v.lane, &w.lane)
                && check_moved_term(&t.element.linear, &s.element.linear);
            proof {
                reveal(AssertData::den);
                reveal(ViewData::den);
                reveal(moved_value);
            }
            r
        },
        _ => false,
    }
}

/// Whether entry fact `at.1` of plan `at.0` is one whole page of the value that entry fact `of.1`
/// of plan `of.0` reads.
fn check_copies_page_of(
    d: &DeploymentData,
    at: (usize, usize),
    of: (usize, usize),
    steps: &mut u64,
) -> (r: bool)
    requires
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].entry@.len(),
        of.0 < d.plans@.len() && of.1 < d.plans@[of.0 as int].entry@.len(),
    ensures
        r ==> copies_a_page(*d, at.0 as int, at.1 as int),
{
    let (a, a0) = (&d.plans[at.0].entry[at.1], &d.plans[of.0].entry[of.1]);
    count(steps, 1);
    if !check_moved_value(a, a0) || !paged_x(a0) {
        return false;
    }
    let c = match cache_of(a0) {
        Some(c) => c,
        None => return false,
    };
    let k = match find_device_page_params(a, &c) {
        Some(k) => k,
        None => return false,
    };
    if !check_same_buffers(d, of.0, at.0, a, steps) {
        return false;
    }
    proof {
        let (x, y) = ((at.0 as int, at.1 as int), (of.0 as int, of.1 as int));
        assert(copies_page_of(*d, x, y, c.den(), k)) by {
            reveal(copies_page_of);
        }
        reveal(copies_a_page);
    }
    true
}

/// `copies_a_page`, by the first plan that reads the value.
fn check_copies_a_page(d: &DeploymentData, q: usize, x: usize, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len() && x < d.plans@[q as int].entry@.len(),
    ensures
        r ==> copies_a_page(*d, q as int, x as int),
{
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len(),
            q < d.plans@.len() && x < d.plans@[q as int].entry@.len(),
        decreases d.plans@.len() - p,
    {
        let mut y: usize = 0;
        while y < d.plans[p].entry.len()
            invariant
                p < d.plans@.len() && y <= d.plans@[p as int].entry@.len(),
                q < d.plans@.len() && x < d.plans@[q as int].entry@.len(),
            decreases d.plans@[p as int].entry@.len() - y,
        {
            if check_copies_page_of(d, (q, x), (p, y), steps) {
                return true;
            }
            y += 1;
        }
        p += 1;
    }
    false
}

/// **Every entry fact that finds its place by its record's numbers is one whole page of a paged
/// value**, or the refusal of the first that is not.
pub fn check_copies(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> copies_followed(*d),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|p: int, y: int|
                0 <= p < q && 0 <= y < d.plans@[p].entry@.len() && page_by_params(
                    #[trigger] d.plans@[p].entry@[y],
                ) ==> copies_a_page(*d, p, y),
        decreases d.plans@.len() - q,
    {
        let mut x: usize = 0;
        while x < d.plans[q].entry.len()
            invariant
                q < d.plans@.len() && x <= d.plans@[q as int].entry@.len(),
                forall|p: int, y: int|
                    0 <= p < q && 0 <= y < d.plans@[p].entry@.len() && page_by_params(
                        #[trigger] d.plans@[p].entry@[y],
                    ) ==> copies_a_page(*d, p, y),
                forall|y: int|
                    0 <= y < x && page_by_params(#[trigger] d.plans@[q as int].entry@[y])
                        ==> copies_a_page(*d, q as int, y),
            decreases d.plans@[q as int].entry@.len() - x,
        {
            count(steps, 1);
            if page_by_params_x(&d.plans[q].entry[x]) && !check_copies_a_page(d, q, x, steps) {
                let site = Site {
                    plan: Some(q as u64),
                    unit: None,
                    contract: None,
                    buffer: None,
                    port: None,
                    node: None,
                };
                return Err(
                    Refusal::Failed {
                        rule: Rule::ReachingDefs,
                        cause: CAUSE_COPY_PAGE,
                        site,
                        values: vec![x as i64],
                    },
                );
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(copies_followed);
    }
    Ok(())
}

} // verus!
