//! The forms of a KV write that the check of the kept pages reads (`kept_cache_writes`): the layout
//! of a page pool, the tables that name a row's page, a write's box, guards and cell, and where it
//! puts a row; and that a write which its event's start facts keep in its buffer stays there.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
use crate::entry_page::ReleasedPageCounts;
#[cfg(verus_keep_ghost)]
use crate::entry_page::{first_page, left_words, lemma_left_words, released_count_word};
use crate::kv_terms::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
use coral_plan_analysis::bytes_apart::*;
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::paged::lemma_paged_cell_in;
use coral_plan_analysis::room::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::place::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::packed_out::{lemma_packed_position, packed_guards};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_unary_negation};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The pool's layout: its buffer, the cells' type, page bytes, row bytes, and elements a row.
pub struct KvPoolLayout {
    /// The pool buffer.
    pub pool: BufferId,
    /// The cells' type.
    pub cell_type: DType,
    /// Bytes a page.
    pub page_bytes: int,
    /// Bytes a row of a page.
    pub row_bytes: int,
    /// Elements a row.
    pub elements_per_row: int,
}

/// The step's tables, as words: the slot word (buffer, first index, kind), the block table (buffer,
/// first index, row stride, kind), the lengths and the starts (buffer, first index, kind).
pub struct KvTables {
    /// `slot[t]` is word `slot.1 + t` of buffer `slot.0`.
    pub slot: (BufferId, int, WordKind),
    /// Its entry `[s, p]` is word `block_table.1 + block_table.2 * s + p` of buffer
    /// `block_table.0`.
    pub block_table: (BufferId, int, int, WordKind),
    /// `len[s]` is word `lens.1 + s` of buffer `lens.0`.
    pub lens: (BufferId, int, WordKind),
    /// `T[s]` is word `starts.1 + s` of buffer `starts.0`.
    pub starts: (BufferId, int, WordKind),
    /// Positions a page, which the slots and the block table count in: the rows of a value kept at
    /// every position.
    pub positions_per_page: int,
    /// The buffer the pool fact reads `len` and `T` from, at the same indices: the record's inbox
    /// block, a copy of the device block the KV write's facts read (`copies_at`); or that block
    /// itself.
    pub inbox_buffer: BufferId,
    /// How many pages of each request have left, as the KV write's facts read it; `None` where
    /// every page stays.
    pub first: Option<ReleasedPageCounts>,
    /// The same as the pool fact reads it.
    pub first_in: Option<ReleasedPageCounts>,
}

pub(crate) open spec fn dim(d: nat) -> Var {
    Var::Dim(DimId(d))
}

pub(crate) open spec fn linear_sum(c: int, ts: Seq<(int, Var)>) -> Linear {
    Linear { constant: c, terms: ts, stride_terms: seq![] }
}

pub(crate) open spec fn slot_at(k: KvTables, d: nat) -> Word {
    Word { buffer: k.slot.0, index: linear_sum(k.slot.1, seq![(1, dim(d))]), kind: k.slot.2 }
}

#[verifier::opaque]
pub(crate) open spec fn wr_live(k: KvTables) -> Affine {
    Affine { linear: linear_sum(0, seq![]), words: seq![(1, slot_at(k, 0))] }
}

#[verifier::opaque]
pub(crate) open spec fn wr_lo(k: KvTables) -> Affine {
    Affine {
        linear: linear_sum(0, seq![(k.positions_per_page, dim(3)), (1, dim(4))]),
        words: seq![(-1, slot_at(k, 0))],
    }
}

#[verifier::opaque]
pub(crate) open spec fn wr_hi(k: KvTables) -> Affine {
    Affine {
        linear: linear_sum(0, seq![(-k.positions_per_page, dim(3)), (-1, dim(4))]),
        words: seq![(1, slot_at(k, 0))],
    }
}

/// The coordinate of a write view that is the page, for rows of `n` positions: after the element,
/// and after the slot's quotient where a view has one. The row in the page is the next.
// verus-lint: allow(no-new-open-spec): a coordinate, which the terms of a write name
pub open spec fn page_dim(n: int) -> nat {
    if n == 1 {
        3
    } else {
        4
    }
}

/// The guards of a write of rows of `n` positions, `r` rows a page: a row is stored at its slot, or
/// where its slot ends its block (`packed_guards`).
pub(crate) open spec fn wr_guards(k: KvTables, n: int, r: int) -> Seq<Affine> {
    if n == 1 {
        seq![wr_live(k), wr_lo(k), wr_hi(k)]
    } else {
        packed_guards(slot_at(k, 0), n, r)
    }
}

/// A view of a write's form, its page at coordinate `d`: `ne` elements a row, `r` rows a page.
#[verifier::opaque]
pub(crate) open spec fn wr_box(v: View, d: nat, r: int, ne: int) -> bool {
    &&& 3 <= d && v.rank == d + 2 && v.bounds.len() == d + 2
    &&& v.bounds[2] == linear_sum(ne, seq![]) && v.bounds[d as int + 1] == linear_sum(r, seq![])
}

/// A write of rows of `n` positions, `r` rows a page, at the slots of table `k`: its guards, and as
/// many positions in a page as the slots count.
#[verifier::opaque]
pub(crate) open spec fn wr_rows(gs: Seq<Affine>, k: KvTables, n: int, r: int) -> bool {
    1 <= n && k.positions_per_page == n * r && gs == wr_guards(k, n, r)
}

/// A bound that reads only parameters.
// verus-lint: allow(closed-by-default): the case reads it at each coordinate; the quantifier is over the bound's few terms
pub(crate) open spec fn params_only(l: Linear) -> bool {
    &&& forall|k: int| 0 <= k < l.terms.len() ==> (#[trigger] l.terms[k]).1 is Param
    &&& l.stride_terms.len() == 0
}

/// Three guards that hold each evaluate to a value at least 0.
pub(crate) proof fn lemma_guards3(
    m: Mem,
    args: Args,
    pt: Point,
    gs: Seq<Affine>,
    g3: (Affine, Affine, Affine),
)
    requires
        guards_hold(m, args, pt, gs),
        gs == seq![g3.0, g3.1, g3.2],
    ensures
        eval_affine(m, args, pt, g3.0) matches Some(x) && x >= 0,
        eval_affine(m, args, pt, g3.1) matches Some(x) && x >= 0,
        eval_affine(m, args, pt, g3.2) matches Some(x) && x >= 0,
{
    assert(gs[0] == g3.0 && gs[1] == g3.1 && gs[2] == g3.2);
    assert(eval_affine(m, args, pt, gs[0]) matches Some(x) && x >= 0);
    assert(eval_affine(m, args, pt, gs[1]) matches Some(x) && x >= 0);
    assert(eval_affine(m, args, pt, gs[2]) matches Some(x) && x >= 0);
}

/// A point of a rank-5 box lies below each bound.
pub(crate) proof fn lemma_box5(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        in_box(args, pt, 5, bs),
    ensures
        pt.len() == 5 && bs.len() == 5,
        eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b,
        eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b,
        eval_linear(args, pt, bs[2]) matches Some(b) && 0 <= pt[2] < b,
        eval_linear(args, pt, bs[3]) matches Some(b) && 0 <= pt[3] < b,
        eval_linear(args, pt, bs[4]) matches Some(b) && 0 <= pt[4] < b,
{
    assert(eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b);
    assert(eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b);
    assert(eval_linear(args, pt, bs[2]) matches Some(b) && 0 <= pt[2] < b);
    assert(eval_linear(args, pt, bs[3]) matches Some(b) && 0 <= pt[3] < b);
    assert(eval_linear(args, pt, bs[4]) matches Some(b) && 0 <= pt[4] < b);
}

/// A view's fields as the data gives them.
pub(crate) proof fn lemma_view_parts(v: ViewData)
    ensures
        v.den().rank == v.rank as nat,
        v.den().bounds == linears_den(v.bounds@),
        v.den().guards == affines_den(v.guards@),
        v.den().cells == cells_den(v.cells@),
        v.den().write_units == cells_den(v.write_units@),
{
    reveal(ViewData::den);
}

pub(crate) proof fn lemma_eval_write_guard_live(m: Mem, args: Args, k: KvTables, pt: Point)
    requires
        pt.len() >= 1,
    ensures
        eval_affine(m, args, pt, wr_live(k)) == word_value(m, args, pt, slot_at(k, 0)),
{
    reveal(wr_live);
    lemma_lin0(args, pt, 0);
    lemma_aff_w1(m, args, pt, linear_sum(0, seq![]), (1, slot_at(k, 0)));
}

pub(crate) proof fn lemma_ev_wr_pins(m: Mem, args: Args, k: KvTables, pt: Point, slot: int)
    requires
        pt.len() == 5,
        word_value(m, args, pt, slot_at(k, 0)) == Some(slot),
    ensures
        eval_affine(m, args, pt, wr_lo(k)) == Some(k.positions_per_page * pt[3] + pt[4] - slot),
        eval_affine(m, args, pt, wr_hi(k)) == Some(slot - k.positions_per_page * pt[3] - pt[4]),
{
    reveal(wr_lo);
    reveal(wr_hi);
    let llo = linear_sum(0, seq![(k.positions_per_page, dim(3)), (1, dim(4))]);
    let lhi = linear_sum(0, seq![(-k.positions_per_page, dim(3)), (-1, dim(4))]);
    lemma_lin2(args, pt, 0, (k.positions_per_page, 3), (1, 4));
    assert(eval_linear(args, pt, llo) == Some(k.positions_per_page * pt[3] + pt[4]));
    lemma_aff_w1(m, args, pt, llo, (-1, slot_at(k, 0)));
    assert(eval_affine(m, args, pt, Affine { linear: llo, words: seq![(-1, slot_at(k, 0))] })
        == Some((k.positions_per_page * pt[3] + pt[4]) + (-1) * slot));
    assert(wr_lo(k) == Affine { linear: llo, words: seq![(-1, slot_at(k, 0))] });
    lemma_lin2(args, pt, 0, (-k.positions_per_page, 3), (-1, 4));
    assert(eval_linear(args, pt, lhi) == Some(-k.positions_per_page * pt[3] - pt[4]));
    lemma_aff_w1(m, args, pt, lhi, (1, slot_at(k, 0)));
    assert(eval_affine(m, args, pt, Affine { linear: lhi, words: seq![(1, slot_at(k, 0))] })
        == Some((-k.positions_per_page * pt[3] - pt[4]) + 1 * slot));
    assert(wr_hi(k) == Affine { linear: lhi, words: seq![(1, slot_at(k, 0))] });
    lemma_mul_unary_negation(k.positions_per_page, pt[3]);
    lemma_mul_basics(slot);
}

/// A point of a write view's box: its token, its element, and its row in a page.
pub(crate) proof fn lemma_wr_box(args: Args, v: View, d: nat, r: int, ne: int, pt: Point)
    requires
        wr_box(v, d, r, ne),
        in_box(args, pt, v.rank, v.bounds),
    ensures
        pt.len() == d + 2 && v.bounds.len() == d + 2 && 3 <= d,
        eval_linear(args, pt, v.bounds[0]) matches Some(b) && 0 <= pt[0] < b,
        0 <= pt[2] < ne && 0 <= pt[d as int] && 0 <= pt[d as int + 1] < r,
{
    reveal(wr_box);
    let bs = v.bounds;
    lemma_lin0(args, pt, ne);
    lemma_lin0(args, pt, r);
    assert(eval_linear(args, pt, bs[0]) is Some && eval_linear(args, pt, bs[2]) is Some);
    assert(eval_linear(args, pt, bs[d as int]) is Some && eval_linear(
        args,
        pt,
        bs[d as int + 1],
    ) is Some);
}

/// **The row that a write stores at a point of its view**: the token's slot is the last position of
/// the row that the point's page and row name.
pub(crate) proof fn lemma_wr_row(
    m: Mem,
    args: Args,
    gs: Seq<Affine>,
    k: KvTables,
    n: int,
    r: int,
    pt: Point,
) -> (slot: int)
    requires
        wr_rows(gs, k, n, r),
        guards_hold(m, args, pt, gs),
        pt.len() == page_dim(n) + 2,
    ensures
        word_value(m, args, pt, slot_at(k, 0)) == Some(slot) && 0 <= slot,
        slot == closing_place(n, r * pt[page_dim(n) as int] + pt[page_dim(n) as int + 1]),
{
    reveal(wr_rows);
    if n == 1 {
        lemma_guards3(m, args, pt, gs, (wr_live(k), wr_lo(k), wr_hi(k)));
        lemma_eval_write_guard_live(m, args, k, pt);
        let slot = word_value(m, args, pt, slot_at(k, 0))->Some_0;
        lemma_ev_wr_pins(m, args, k, pt, slot);
        lemma_mul_basics(r);
        lemma_mul_basics(r * pt[3] + pt[4]);
        slot
    } else {
        lemma_packed_position(m, args, slot_at(k, 0), n, r, pt)
    }
}

/// One write view's buffer, base, shift past the pool fact's buffer, pages, and its own rows.
pub ghost struct KvWrite {
    /// The write's buffer.
    pub written_pool: BufferId,
    /// Its base.
    pub write_base: int,
    /// Its buffer's shift.
    pub buffer_shift: int,
    /// Its pages.
    pub page_shift: int,
    /// The type of its cells.
    pub cell_type: DType,
    /// Bytes a row.
    pub row_bytes: int,
    /// Elements a row.
    pub elements_per_row: int,
    /// Positions a row.
    pub positions_per_stored_row: int,
    /// Rows a page.
    pub rows_per_page: int,
}

/// The layout of write `x`'s rows: the pages of `g`, with the write's own cells, row bytes and
/// elements a row.
pub(crate) open spec fn write_rows(g: KvPoolLayout, x: KvWrite) -> KvPoolLayout {
    KvPoolLayout {
        cell_type: x.cell_type,
        row_bytes: x.row_bytes,
        elements_per_row: x.elements_per_row,
        ..g
    }
}

/// A byte a one-cell view writes is a byte of that cell at one of the view's points. (Generic: no
/// frame, no deployment.)
pub(crate) proof fn lemma_one_cell_point(m: Mem, args: Args, wd: View, cell: Cell, y: Addr) -> (wp:
    Point)
    requires
        wd.write_units == seq![cell],
        view_write_bytes(m, args, wd).contains(y),
    ensures
        point_ok(m, args, wd, wp),
        cell_bytes(m, args, wp, cell).contains(y),
{
    let wp = choose|wp: Point| #[trigger]
        point_ok(m, args, wd, wp) && cells_bytes(m, args, wp, wd.write_units).contains(y);
    assert(seq![cell][0] == cell);
    wp
}

/// A pool cell of a KV write's form: `b + PB q + RB r + w e` on buffer `buf`, `q` and `r` the
/// coordinates `d` and `d + 1` (`page_dim`).
#[verifier::opaque]
pub(crate) open spec fn kv_write_cell(g: KvPoolLayout, buf: BufferId, b: int, d: nat) -> Cell {
    Cell {
        buffer: buf,
        offset: Affine {
            linear: linear_sum(
                b,
                seq![
                    (g.page_bytes, dim(d)),
                    (g.row_bytes, dim(d + 1)),
                    (g.cell_type.width as int, dim(2)),
                ],
            ),
            words: seq![],
        },
        dtype: g.cell_type,
    }
}

/// A pool cell (`kv_write_cell`) at a point of a view of a KV write's form, whose page is the
/// coordinate `at.0` and which has `at.1` rows a page: its row, element and offset (at every
/// memory: it loads no word).
pub(crate) proof fn lemma_kv_write_point(
    m: Mem,
    args: Args,
    v: View,
    cg: (KvPoolLayout, BufferId, int),
    pt: Point,
    at: (nat, int),
)
    requires
        in_box(args, pt, v.rank, v.bounds),
        wr_box(v, at.0, at.1, cg.0.elements_per_row),
    ensures
        ({
            let (d, c) = (at.0 as int, kv_write_cell(cg.0, cg.1, cg.2, at.0));
            &&& pt.len() == d + 2 && 0 <= pt[2] < cg.0.elements_per_row && 0 <= pt[d] && 0 <= pt[d
                + 1] < at.1
            &&& c.buffer == cg.1 && c.dtype == cg.0.cell_type && c.offset.words.len() == 0
            &&& eval_affine(m, args, pt, c.offset) == Some(
                cg.2 + cg.0.page_bytes * pt[d] + cg.0.row_bytes * pt[d + 1]
                    + cg.0.cell_type.width as int * pt[2],
            )
        }),
{
    let ((g, buf, b), (d, pr)) = (cg, at);
    reveal(kv_write_cell);
    lemma_wr_box(args, v, d, pr, g.elements_per_row, pt);
    lemma_lin3(
        args,
        pt,
        b,
        ((g.page_bytes, d), (g.row_bytes, d + 1), (g.cell_type.width as int, 2)),
    );
    lemma_aff_w0(
        m,
        args,
        pt,
        linear_sum(
            b,
            seq![
                (g.page_bytes, dim(d)),
                (g.row_bytes, dim(d + 1)),
                (g.cell_type.width as int, dim(2)),
            ],
        ),
    );
}

/// Buffers on apart tiles share no byte.
pub(crate) proof fn lemma_bufs_miss(
    d: Deployment,
    q: nat,
    args: Args,
    f: FrameData,
    b1: BufferIx,
    b2: BufferIx,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        bufs_apart(f, b1, b2),
        buffer_bytes(args, f.den(), BufferId(b1.0 as nat)).contains(x),
    ensures
        !buffer_bytes(args, f.den(), BufferId(b2.0 as nat)).contains(x),
{
    reveal(bufs_apart);
    reveal(FrameData::den);
    lemma_tiles_disjoint(d, q, args, BufferId(b1.0 as nat), BufferId(b2.0 as nat));
}

/// A byte that a write view writes lies in the buffer of one of its write units, at a memory where
/// the facts `pre` that keep it there hold.
pub proof fn lemma_write_buffer(
    at: (Deployment, nat, Args),
    m: Mem,
    f: FrameData,
    w: ViewData,
    pre: Seq<AssertData>,
    y: Addr,
) -> (k: int)
    requires
        args_ok(at.0, at.1, at.2),
        at.0.plans[at.1 as int].frame == f.den(),
        view_fits_pre(f, w, pre),
        ints_hold(asserts_den(pre), m, at.2),
        view_write_bytes(m, at.2, w.den()).contains(y),
    ensures
        0 <= k < w.write_units@.len(),
        buffer_bytes(at.2, f.den(), BufferId(w.write_units@[k].buffer.0 as nat)).contains(y),
{
    let (d, q, args) = at;
    reveal(ViewData::den);
    let (wd, bs) = (w.den(), linears_den(w.bounds@));
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, wd, pt) && cells_bytes(m, args, pt, wd.write_units).contains(y);
    let k = choose|k: int|
        0 <= k < wd.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            wd.write_units[k],
        ).contains(y);
    let c = w.write_units@[k];
    assert(wd.write_units[k] == c.den());
    assert(w.rank == w.bounds@.len() && cell_fits(f, c, bs, w, pre)) by {
        reveal(view_fits_pre);
        reveal(cells_fit_pre);
    }
    assert(at_box(args, pt, bs));
    lemma_frame_params(d, q, args, f);
    assert(buf_ready(args, f, c.buffer.0 as int));
    if c.offset.words@.len() == 0 {
        reveal(coral_plan_analysis::paged::paged_fits);
        lemma_cell_in(m, args, f, pt, c, bs);
    } else {
        lemma_paged_cell_in(m, args, f, pt, c, w, pre);
    }
    k
}

} // verus!
