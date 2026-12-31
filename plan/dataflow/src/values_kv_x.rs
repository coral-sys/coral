//! `values_kv`'s forms as plan data, and their checks.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
use crate::entry_page::{left_words_x, ReleasedPageCounts};
#[cfg(verus_keep_ghost)]
use crate::entry_page::left_words;
use crate::kv_terms::*;
use crate::values_kv::*;
use coral_plan_analysis::tiles::*;
use coral_plan_analysis::bytes_apart::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_tiles_apart;
use coral_plan_ir::ids::*;
use coral_plan_ir::terms::{affine_eq, affines_eq, kind_eq, linear_eq};
use coral_plan_units::packed_out::build_packed_guards;
#[cfg(verus_keep_ghost)]
use coral_plan_units::packed_out::slot_word;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_nonnegative, lemma_mul_unary_negation, lemma_mul_upper_bound,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The pool's layout as plan numbers (`KvPoolLayout`), with the pool fact's base
/// `first_row_offset`. The rows are the pool fact's.
pub struct KvPoolLayoutData {
    /// The pool buffer.
    pub pool: BufferIx,
    /// Bytes a cell.
    pub cell_width_bytes: u64,
    /// Bytes a page.
    pub page_bytes: i64,
    /// Bytes a row of a page.
    pub row_bytes: i64,
    /// Elements a row.
    pub elements_per_row: i64,
    /// Where row 0 of a page starts.
    pub first_row_offset: i64,
}

impl KvPoolLayoutData {
    /// The layout that the numbers are.
    // verus-lint: allow(no-new-open-spec): the numbers of one layout, field by field
    pub open spec fn den(self) -> KvPoolLayout {
        KvPoolLayout {
            pool: BufferId(self.pool.0 as nat),
            cell_type: DType { width: self.cell_width_bytes as nat },
            page_bytes: self.page_bytes as int,
            row_bytes: self.row_bytes as int,
            elements_per_row: self.elements_per_row as int,
        }
    }
}

/// The step's tables as plan numbers (`KvTables`).
pub(crate) struct KvTablesData {
    pub(crate) slot: (BufferIx, i64, WordKindData),
    pub(crate) block_table: (BufferIx, i64, i64, WordKindData),
    pub(crate) lens: (BufferIx, i64, WordKindData),
    pub(crate) starts: (BufferIx, i64, WordKindData),
    pub(crate) inbox_buffer: BufferIx,
    pub(crate) first: Option<ReleasedPageCounts>,
    pub(crate) first_in: Option<ReleasedPageCounts>,
    pub(crate) positions_per_page: i64,
}

impl KvTablesData {
    pub(crate) open spec fn den(self) -> KvTables {
        KvTables {
            slot: (BufferId(self.slot.0.0 as nat), self.slot.1 as int, self.slot.2.den()),
            block_table: (
                BufferId(self.block_table.0.0 as nat),
                self.block_table.1 as int,
                self.block_table.2 as int,
                self.block_table.3.den(),
            ),
            lens: (BufferId(self.lens.0.0 as nat), self.lens.1 as int, self.lens.2.den()),
            starts: (BufferId(self.starts.0.0 as nat), self.starts.1 as int, self.starts.2.den()),
            inbox_buffer: BufferId(self.inbox_buffer.0 as nat),
            first: self.first,
            first_in: self.first_in,
            positions_per_page: self.positions_per_page as int,
        }
    }
}

pub(crate) fn linear_data(c: i64, ts: Vec<(i64, VarData)>) -> (r: LinearData)
    ensures
        r.constant == c && r.terms@ == ts@ && r.stride_terms@.len() == 0,
{
    LinearData { constant: c, terms: ts, stride_terms: Vec::new() }
}

pub(crate) fn constant_data(c: i64) -> (r: LinearData)
    ensures
        r.den() == linear_sum(c as int, seq![]),
{
    let r = linear_data(c, vec![]);
    proof {
        assert(r.den().terms =~= seq![]);
        assert(r.den().stride_terms =~= seq![]);
    }
    r
}

/// A word whose index is `c + d` for coordinate `d`.
fn word_at_coordinate_data(b: BufferIx, c: i64, d: u64, kind: WordKindData) -> (r: WordData)
    ensures
        r.den() == (Word {
            buffer: BufferId(b.0 as nat),
            index: linear_sum(c as int, seq![(1, dim(d as nat))]),
            kind: kind.den(),
        }),
{
    let r = WordData { buffer: b, index: linear_data(c, vec![(1, VarData::Dim(d))]), kind };
    proof {
        assert(r.index.den().terms =~= seq![(1int, dim(d as nat))]);
        assert(r.index.den().stride_terms =~= seq![]);
    }
    r
}

pub(crate) fn disjoint_write_guard_live_data(k: &KvTablesData) -> (r: AffineData)
    ensures
        r.den() == wr_live(k.den()),
{
    reveal(wr_live);
    let r = AffineData {
        linear: constant_data(0),
        words: vec![(1, word_at_coordinate_data(k.slot.0, k.slot.1, 0, k.slot.2))],
    };
    proof {
        assert(r.den().words =~= seq![(1int, slot_at(k.den(), 0))]);
    }
    r
}

pub(crate) fn disjoint_write_guard_upper_data(k: &KvTablesData) -> (r: AffineData)
    requires
        0 < k.positions_per_page <= 0x8000_0000,
    ensures
        r.den() == wr_lo(k.den()),
{
    reveal(wr_lo);
    let r = AffineData {
        linear: linear_data(0, vec![(k.positions_per_page, VarData::Dim(3)), (1, VarData::Dim(4))]),
        words: vec![(-1, word_at_coordinate_data(k.slot.0, k.slot.1, 0, k.slot.2))],
    };
    proof {
        assert(r.linear.den().terms =~= seq![
            (k.positions_per_page as int, dim(3)),
            (1int, dim(4)),
        ]);
        assert(r.linear.den().stride_terms =~= seq![]);
        assert(r.den().words =~= seq![(-1int, slot_at(k.den(), 0))]);
    }
    r
}

pub(crate) fn disjoint_write_guard_lower_data(k: &KvTablesData) -> (r: AffineData)
    requires
        0 < k.positions_per_page <= 0x8000_0000,
    ensures
        r.den() == wr_hi(k.den()),
{
    reveal(wr_hi);
    let r = AffineData {
        linear: linear_data(
            0,
            vec![(-k.positions_per_page, VarData::Dim(3)), (-1, VarData::Dim(4))],
        ),
        words: vec![(1, word_at_coordinate_data(k.slot.0, k.slot.1, 0, k.slot.2))],
    };
    proof {
        assert(r.linear.den().terms =~= seq![
            (-k.positions_per_page as int, dim(3)),
            (-1int, dim(4)),
        ]);
        assert(r.linear.den().stride_terms =~= seq![]);
        assert(r.den().words =~= seq![(1int, slot_at(k.den(), 0))]);
    }
    r
}

/// `page_dim`, computed.
pub(crate) fn compute_page_dim(n: i64) -> (d: u64)
    ensures
        d == page_dim(n as int) && 3 <= d <= 4,
{
    if n == 1 {
        3
    } else {
        4
    }
}

/// The slot word of the tables is the word that `build_packed_guards` writes.
proof fn lemma_slot_word_at(k: KvTablesData)
    ensures
        slot_word(k.slot) == slot_at(k.den(), 0),
{
    assert(slot_word(k.slot).index.terms =~= slot_at(k.den(), 0).index.terms);
    assert(slot_word(k.slot).index.stride_terms =~= slot_at(k.den(), 0).index.stride_terms);
}

/// `wr_rows`, computed: the guards are those of a write of rows of `n` positions, `r` rows a page,
/// at the slots of table `k`.
pub(crate) fn check_wr_rows(gs: &Vec<AffineData>, k: &KvTablesData, n: i64, r: i64) -> (ok: bool)
    requires
        0 < k.positions_per_page <= 0x8000_0000 && 0 < n <= 0x8000_0000 && 0 < r <= 0x8000_0000,
    ensures
        ok ==> wr_rows(affines_den(gs@), k.den(), n as int, r as int),
{
    proof {
        lemma_mul_upper_bound(n as int, 0x8000_0000, r as int, 0x8000_0000);
        lemma_mul_nonnegative(n as int, r as int);
        lemma_slot_word_at(*k);
        reveal(wr_rows);
    }
    if n * r != k.positions_per_page {
        return false;
    }
    let want = if n == 1 {
        vec![disjoint_write_guard_live_data(k), disjoint_write_guard_upper_data(k), disjoint_write_guard_lower_data(k)]
    } else {
        build_packed_guards(k.slot, n, r)
    };
    proof {
        if n == 1 {
            lemma_three_guards_den(want@, wr_live(k.den()), wr_lo(k.den()), wr_hi(k.den()));
        }
    }
    affines_eq(gs, &want)
}

/// `wr_box`, computed.
pub(crate) fn check_wr_box(v: &ViewData, d: u64, r: i64, ne: i64) -> (ok: bool)
    requires
        3 <= d <= 4,
    ensures
        ok ==> wr_box(v.den(), d as nat, r as int, ne as int) && v.bounds@.len() == d + 2,
{
    let ok = v.rank == d + 2 && v.bounds.len() as u64 == d + 2 && linear_eq(
        &v.bounds[2],
        &constant_data(ne),
    ) && linear_eq(&v.bounds[d as usize + 1], &constant_data(r));
    proof {
        if ok {
            reveal(ViewData::den);
            reveal(wr_box);
            assert(v.den().bounds[2] == v.bounds@[2].den() && v.den().bounds[d as int + 1]
                == v.bounds@[d as int + 1].den());
        }
    }
    ok
}

pub(crate) fn check_cell_eq(a: &CellData, b: &CellData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    a.buffer.0 == b.buffer.0 && a.width == b.width && affine_eq(&a.offset, &b.offset)
}

/// `params_only`, computed.
pub(crate) fn check_params_only(l: &LinearData) -> (r: bool)
    ensures
        r ==> params_only(l.den()),
{
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            forall|i2: int| 0 <= i2 < i ==> (#[trigger] l.terms@[i2]).1 is Param,
        decreases l.terms@.len() - i,
    {
        match &l.terms[i].1 {
            VarData::Param(_) => {},
            _ => return false,
        }
        i += 1;
    }
    proof {
        assert forall|i2: int| 0 <= i2 < l.den().terms.len() implies (
        #[trigger] l.den().terms[i2]).1 is Param by {
            assert(l.den().terms[i2] == (l.terms@[i2].0 as int, l.terms@[i2].1.den()));
        }
    }
    l.stride_terms.len() == 0
}

/// The three guards are `gs`, as core terms.
proof fn lemma_three_guards_den(gs: Seq<AffineData>, a0: Affine, a1: Affine, a2: Affine)
    requires
        gs.len() == 3 && gs[0].den() == a0 && gs[1].den() == a1 && gs[2].den() == a2,
    ensures
        affines_den(gs) == seq![a0, a1, a2],
{
    assert(affines_den(gs) =~= seq![a0, a1, a2]);
}

/// One write view as plan numbers (`KvWrite`).
pub(crate) struct KvWriteData {
    pub(crate) written_pool: BufferIx,
    pub(crate) write_base: i64,
    pub(crate) buffer_shift: i64,
    pub(crate) page_shift: i64,
    pub(crate) cell_width_bytes: u64,
    pub(crate) row_bytes: i64,
    pub(crate) elements_per_row: i64,
    pub(crate) positions_per_stored_row: i64,
    pub(crate) rows_per_page: i64,
}

impl KvWriteData {
    /// The positions a row, the rows a page and the bytes a cell can be counted with.
    pub(crate) open spec fn counts(self) -> bool {
        0 < self.positions_per_stored_row <= 0x8000_0000 && 0 < self.rows_per_page <= 0x8000_0000
            && self.cell_width_bytes <= i64::MAX
    }

    pub(crate) open spec fn den(self) -> KvWrite {
        KvWrite {
            written_pool: BufferId(self.written_pool.0 as nat),
            write_base: self.write_base as int,
            buffer_shift: self.buffer_shift as int,
            page_shift: self.page_shift as int,
            cell_type: DType { width: self.cell_width_bytes as nat },
            row_bytes: self.row_bytes as int,
            elements_per_row: self.elements_per_row as int,
            positions_per_stored_row: self.positions_per_stored_row as int,
            rows_per_page: self.rows_per_page as int,
        }
    }
}

/// `write_rows`, as plan numbers.
pub(crate) fn written_layout_data(g: &KvPoolLayoutData, x: &KvWriteData) -> (r: KvPoolLayoutData)
    ensures
        r.den() == write_rows(g.den(), x.den()) && r.cell_width_bytes == x.cell_width_bytes,
{
    KvPoolLayoutData {
        pool: g.pool,
        cell_width_bytes: x.cell_width_bytes,
        page_bytes: g.page_bytes,
        row_bytes: x.row_bytes,
        elements_per_row: x.elements_per_row,
        first_row_offset: g.first_row_offset,
    }
}

/// Write view `w` as numbers, against a fact in buffer `pool`: its one unit's buffer, base and row
/// bytes, its elements a row, its shift past `pool`, the rows of a page, and the positions of a
/// row: 1 in a view with five coordinates; in one with six, the slot's quotient is by it. Where the
/// shift puts its base before the page (an earlier layer), one page is added.
pub(crate) fn find_kv_write(f: &FrameData, w: &ViewData, pool: BufferIx) -> (r: Option<KvWriteData>)
    ensures
        r matches Some(x) ==> x.counts() && w.bounds@.len() >= 5 && w.write_units@.len() == 1
            && w.write_units@[0].buffer.0 < f.buffers@.len() && shift_ok(
            *f,
            w.write_units@[0].buffer,
            pool,
            x.den().buffer_shift,
        ),
{
    if w.write_units.len() != 1 || w.write_units[0].offset.linear.terms.len() != 3
        || w.write_units[0].width > i64::MAX as u64 {
        return None;
    }
    let k = if w.bounds.len() == 5 {
        1
    } else if w.bounds.len() == 6 && w.guards.len() == 6 && w.guards[3].linear.terms.len() == 1 && 2
        <= w.guards[3].linear.terms[0].0 && w.guards[3].linear.terms[0].0 <= 0x8000_0000 {
        w.guards[3].linear.terms[0].0
    } else {
        return None;
    };
    let r = w.bounds[w.bounds.len() - 1].constant;
    if r <= 0 || r > 0x8000_0000 {
        return None;
    }
    let at = &w.write_units[0].offset.linear;
    let (wb, bw) = (w.write_units[0].buffer, at.constant);
    let sh = match find_buffer_shift(f, wb, pool) {
        Some(sh) => sh,
        None => {
            return None;
        },
    };
    proof {
        reveal(shift_ok);
    }
    let np: i64 = if (bw as i128) + (sh as i128) < 0 {
        1
    } else {
        0
    };
    Some(
        KvWriteData {
            written_pool: wb,
            write_base: bw,
            buffer_shift: sh,
            page_shift: np,
            cell_width_bytes: w.write_units[0].width,
            row_bytes: at.terms[1].0,
            elements_per_row: w.bounds[2].constant,
            positions_per_stored_row: k,
            rows_per_page: r,
        },
    )
}

/// `np * pb` for `np` in `{-1, 0, 1}`, in i128.
pub(crate) fn compute_page_shift(np: i64, pb: i64) -> (r: i128)
    requires
        -1 <= np <= 1,
    ensures
        r == np * pb,
        -0x8000_0000_0000_0000 <= r <= 0x8000_0000_0000_0000,
{
    proof {
        lemma_mul_basics(pb as int);
        lemma_mul_unary_negation(1, pb as int);
    }
    if np == 1 {
        pb as i128
    } else if np == -1 {
        -(pb as i128)
    } else {
        0
    }
}

/// The tables, read from an `Apart` fact's two values and its right guard.
pub(crate) fn find_kv_tables(a: &AssertData) -> (r: Option<KvTablesData>)
    ensures
        r is Some ==> r->Some_0.starts.1 < i64::MAX && 0 < r->Some_0.positions_per_page
            <= 0x8000_0000,
{
    match a {
        AssertData::Apart { left, right } => {
            if left.value.words.len() != 1 || right.value.words.len() != 1 || right.guards.len()
                != 1 || right.guards[0].words.len() < 3 {
                return None;
            }
            let (s, b) = (&left.value.words[0].1, &right.value.words[0].1);
            let (l, t) = (&right.guards[0].words[0].1, &right.guards[0].words[2].1);
            let pr = right.value.words[0].0;
            if b.index.terms.len() != 2 || t.index.constant == i64::MAX || pr <= 0 || pr
                > 0x8000_0000 {
                return None;
            }
            // A fourth word counts the pages that have left; the caller compares the whole guard.

            let first = if right.guards[0].words.len() > 3 {
                let w = &right.guards[0].words[3].1;
                Some(ReleasedPageCounts { buffer: w.buffer.0, at: w.index.constant, kind: w.kind })
            } else {
                None
            };
            Some(
                KvTablesData {
                    slot: (s.buffer, s.index.constant, s.kind),
                    block_table: (b.buffer, b.index.constant, b.index.terms[0].0, b.kind),
                    lens: (l.buffer, l.index.constant, l.kind),
                    starts: (t.buffer, t.index.constant, t.kind),
                    inbox_buffer: l.buffer,
                    first,
                    first_in: first,
                    positions_per_page: pr,
                },
            )
        },
        _ => None,
    }
}

/// `kv_write_cell`, as plan data.
fn kv_write_cell_data(g: &KvPoolLayoutData, buf: BufferIx, b: i64, d: u64) -> (r: CellData)
    requires
        g.cell_width_bytes <= i64::MAX && d <= 4,
    ensures
        r.den() == kv_write_cell(g.den(), BufferId(buf.0 as nat), b as int, d as nat),
{
    let r = CellData {
        buffer: buf,
        offset: AffineData {
            linear: linear_data(
                b,
                vec![(g.page_bytes, VarData::Dim(d)), (g.row_bytes, VarData::Dim(d + 1)), (g.cell_width_bytes as i64, VarData::Dim(2))],
            ),
            words: vec![],
        },
        width: g.cell_width_bytes,
    };
    proof {
        reveal(kv_write_cell);
        assert(r.offset.linear.den().terms =~= seq![
            (g.page_bytes as int, dim(d as nat)),
            (g.row_bytes as int, dim(d as nat + 1)),
            (g.cell_width_bytes as int, dim(2)),
        ]);
        assert(r.offset.linear.den().stride_terms =~= seq![]);
        assert(r.offset.den().words =~= seq![]);
    }
    r
}

/// `v` has a KV write's box, its page at coordinate `form.0` and `form.1` rows a page, and `cells`
/// is the one cell of its form at base `at.1` of `at.0`; computed.
pub(crate) fn check_kv_write_form(
    v: &ViewData,
    cells: &[CellData],
    g: &KvPoolLayoutData,
    at: (BufferIx, i64),
    form: (u64, i64),
) -> (r: bool)
    requires
        g.cell_width_bytes <= i64::MAX && 3 <= form.0 <= 4,
    ensures
        r ==> wr_box(v.den(), form.0 as nat, form.1 as int, g.elements_per_row as int) && cells_den(
            cells@,
        ) == seq![kv_write_cell(g.den(), BufferId(at.0.0 as nat), at.1 as int, form.0 as nat)],
{
    if !check_wr_box(v, form.0, form.1, g.elements_per_row) || cells.len() != 1 || !check_cell_eq(
        &cells[0],
        &kv_write_cell_data(g, at.0, at.1, form.0),
    ) {
        return false;
    }
    assert(cells_den(cells@) =~= seq![
        kv_write_cell(g.den(), BufferId(at.0.0 as nat), at.1 as int, form.0 as nat),
    ]);
    true
}

/// `bufs_apart`, computed.
pub(crate) fn check_bufs_apart(f: &FrameData, x: BufferIx, y: BufferIx) -> (r: bool)
    ensures
        r ==> bufs_apart(*f, x, y),
{
    proof {
        reveal(bufs_apart);
    }
    x.0 < f.buffers.len() as u64 && y.0 < f.buffers.len() as u64 && check_tiles_apart(f, x.0, y.0)
}

} // verus!
