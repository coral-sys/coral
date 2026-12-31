//! `layout`, second half: what the page table holds, the KV pool's views at a page, how the prefix
//! page and a step's own page cover the attention's window, the page table's integer facts, and
//! what two bytes of a dense vector decode to.
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use crate::terms::{aff, dim, lin};
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Page-table contents
/// The page of position `j` in step `step`: the prefix page 0, or the decode step's own page (step
/// 2 page 1, step 3 page 2).
pub open spec fn b1_pt_page(step: nat, j: int) -> int {
    if j == 0 {
        0
    } else {
        step - 1
    }
}

/// The low byte of a page number (pages are below 3).
pub open spec fn b1_page_byte(p: int) -> u8 {
    if p == 1 {
        1u8
    } else if p == 2 {
        2u8
    } else {
        0u8
    }
}

/// Word `j` of rank `r`'s page-table row holds `b1_pt_page(step, j)` (little-endian) in `m`, at its
/// address under `b1_args(step)`.
#[verifier::opaque]
pub open spec fn b1_pt_word_stored(m: Mem, r: nat, step: nat, j: int) -> bool {
    forall|k: int|
        0 <= k < 4 ==> #[trigger] m.bytes.contains_key(
            addr_plus(addr_plus(b1_base(b1_b_pt(r), step), 4 * j), k),
        ) && m.bytes[addr_plus(addr_plus(b1_base(b1_b_pt(r), step), 4 * j), k)] == if k == 0 {
            b1_page_byte(b1_pt_page(step, j))
        } else {
            0u8
        }
}

/// The step's whole page-table row (positions `0..=pos`) is stored on rank `r`.
pub open spec fn b1_pt_row_stored(m: Mem, r: nat, step: nat) -> bool {
    &&& b1_pt_word_stored(m, r, step, 0)
    &&& step >= 2 ==> b1_pt_word_stored(m, r, step, 1)
}

/// A stored page-table word reads back its page.
pub proof fn lemma_b1_pt_read(m: Mem, r: nat, step: nat, j: int)
    requires
        step <= 3,
        j == 0 || step >= 2,
        b1_pt_word_stored(m, r, step, j),
    ensures
        read_bytes(m, addr_plus(b1_base(b1_b_pt(r), step), 4 * j), 4) is Some,
        le_u32(read_bytes(m, addr_plus(b1_base(b1_b_pt(r), step), 4 * j), 4).unwrap())
            == b1_pt_page(step, j),
{
    reveal(b1_pt_word_stored);
    let a = addr_plus(b1_base(b1_b_pt(r), step), 4 * j);
    assert(m.bytes.contains_key(addr_plus(a, 0)) && m.bytes.contains_key(addr_plus(a, 1)));
    assert(m.bytes.contains_key(addr_plus(a, 2)) && m.bytes.contains_key(addr_plus(a, 3)));
    let bs = read_bytes(m, a, 4).unwrap();
    assert(bs[0] == b1_page_byte(b1_pt_page(step, j)) && bs[1] == 0u8 && bs[2] == 0u8 && bs[3]
        == 0u8);
}

/// Under `b1_args(step)`, a word of rank `r`'s page-table row whose index evaluates to `j` loads
/// page `j`.
pub proof fn lemma_b1_pt_word_value(m: Mem, r: nat, step: nat, pt: Point, idx: Linear, j: int)
    requires
        step <= 3,
        r < 2,
        j == 0 || (j == 1 && step >= 2),
        eval_linear(b1_args(step), pt, idx) == Some(j),
        b1_pt_word_stored(m, r, step, j),
    ensures
        word_value(m, b1_args(step), pt, b1_pt_word(r, idx)) == Some(b1_pt_page(step, j)),
{
    lemma_b1_args(step);
    assert(b1_args(step).base.contains_key(b1_b_pt(r)));
    lemma_b1_pt_read(m, r, step, j);
    assert(word_width(WordKind::U32) * j == 4 * j);
}

/// In a stored page-table row, the KV write view's word `PT[pos]` loads the step's own page.
pub proof fn lemma_b1_pos_word_value(m: Mem, r: nat, step: nat)
    requires
        step <= 3,
        r < 2,
        b1_pt_row_stored(m, r, step),
    ensures
        word_value(m, b1_args(step), seq![0int, 0int, 0int], b1_pt_word(r, b1_pos_lin())) == Some(
            b1_pt_page(step, b1_pos(step)),
        ),
{
    reveal_with_fuel(sum_terms, 2);
    lemma_b1_args(step);
    let l = b1_pos_lin();
    assert(l.terms[0] == (1int, Var::Param(b1_p_pos())));
    assert(eval_linear(b1_args(step), seq![0int, 0int, 0int], l) == Some(b1_pos(step)));
    lemma_b1_pt_word_value(m, r, step, seq![0int, 0int, 0int], l, b1_pos(step));
}

pub proof fn lemma_b1_v_pt(r: nat)
    ensures
        b1_v_pt(r).rank == 1,
        b1_v_pt(r).bounds == seq![lin(1, seq![(1int, Var::Param(b1_p_pos()))])],
        b1_v_pt(r).guards.len() == 0,
        b1_v_pt(r).cells.len() == 1,
        b1_v_pt(r).cells[0] == b1_pt_cell(r),
        b1_v_pt(r).write_units.len() == 1,
        b1_v_pt(r).write_units[0] == b1_pt_cell(r),
        b1_v_pt(r).codec == b1_codec_byte(),
        b1_v_pt(r).lane == b1_konst(0),
{
    reveal(b1_v_pt);
}

/// The KV member cell at a point: bytes `16 * PT[idx] + 2 * pt[2]` of the pool, when `PT[idx]`
/// loads `page`.
pub proof fn lemma_b1_kv_cell_at(m: Mem, args: Args, r: nat, idx: Linear, pt: Point, page: PageNo)
    requires
        pt.len() == 3,
        args.base.contains_key(b1_b_kv(r)),
        word_value(m, args, pt, b1_pt_word(r, idx)) == Some(page.0),
    ensures
        cell_addr(m, args, pt, b1_kv_cell(r, idx)) == Some(
            addr_plus(args.base[b1_b_kv(r)], 16int * page.0 + 2 * pt[2]),
        ),
        cell_bytes(m, args, pt, b1_kv_cell(r, idx)) == byte_range(
            addr_plus(args.base[b1_b_kv(r)], 16int * page.0 + 2 * pt[2]),
            2,
        ),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_words, 2);
    let c = b1_kv_cell(r, idx);
    assert(c.offset.linear.terms[0] == (2int, dim(2)));
    assert(c.offset.words[0] == (16int, b1_pt_word(r, idx)));
    assert(eval_linear(args, pt, c.offset.linear) == Some(2 * pt[2]));
    assert(sum_words(m, args, pt, c.offset.words, 1) == Some(16int * page.0));
    assert(eval_affine(m, args, pt, c.offset) == Some(2 * pt[2] + 16int * page.0));
}

pub proof fn lemma_b1_v_kv_page(r: nat, len: nat, page: PageNo)
    ensures
        b1_v_kv_page(r, len, page).rank == 3,
        b1_v_kv_page(r, len, page).bounds == seq![b1_konst(1), b1_konst(1), b1_konst(len as int)],
        b1_v_kv_page(r, len, page).guards.len() == 0,
        b1_v_kv_page(r, len, page).cells.len() == 1,
        b1_v_kv_page(r, len, page).cells[0] == b1_kv_page_cell(r, page),
        b1_v_kv_page(r, len, page).write_units.len() == 1,
        b1_v_kv_page(r, len, page).write_units[0] == b1_kv_page_cell(r, page),
        b1_v_kv_page(r, len, page).codec == b1_codec_byte(),
        b1_v_kv_page(r, len, page).lane == b1_konst(0),
{
    reveal(b1_v_kv_page);
}

/// The fixed-page KV cell at a point: bytes `16 * page + 2 * pt[2]` of the pool, in any memory (no
/// word read), the same bytes the page-table cell names when its word loads `page`
/// (`lemma_b1_kv_cell_at`).
pub proof fn lemma_b1_kv_page_cell_at(m: Mem, args: Args, r: nat, page: PageNo, pt: Point)
    requires
        pt.len() == 3,
        args.base.contains_key(b1_b_kv(r)),
    ensures
        cell_addr(m, args, pt, b1_kv_page_cell(r, page)) == Some(
            addr_plus(args.base[b1_b_kv(r)], 16int * page.0 + 2 * pt[2]),
        ),
        cell_bytes(m, args, pt, b1_kv_page_cell(r, page)) == byte_range(
            addr_plus(args.base[b1_b_kv(r)], 16int * page.0 + 2 * pt[2]),
            2,
        ),
        affine_reads(args, pt, b1_kv_page_cell(r, page).offset) == ISet::<Addr>::empty(),
{
    reveal_with_fuel(sum_terms, 2);
    let c = b1_kv_page_cell(r, page);
    assert(c.offset.linear.terms[0] == (2int, dim(2)));
    assert(eval_linear(args, pt, c.offset.linear) == Some(16 * page.0 + 2 * pt[2]));
    assert(eval_affine(m, args, pt, c.offset) == Some(16 * page.0 + 2 * pt[2]));
    assert(affine_reads(args, pt, c.offset) =~= ISet::<Addr>::empty());
}

// ---------------------------------------------------------------- Prefix cover: member 0 read as
// fixed page 0
/// `b1_pt_prefix_zero` holding means word `PT[0]` loads 0.
pub proof fn lemma_b1_pt_prefix_zero(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    r: nat,
)
    requires
        holds(cx, m, args, names, b1_pt_prefix_zero(r), env),
    ensures
        word_value(m, args, Seq::<int>::empty(), b1_pt_word(r, b1_konst(0))) == Some(0int),
{
    reveal(b1_pt_prefix_zero);
    let a = b1_pt_prefix_zero(r);
    let e = Seq::<int>::empty();
    let w = b1_pt_word(r, b1_konst(0));
    let c = aff(b1_konst(0), seq![(-1int, w)]);
    assert(a->AllHold_rank == 0 && a->AllHold_bounds == Seq::<Linear>::empty() && a->AllHold_guards
        == Seq::<Affine>::empty());
    assert(a->AllHold_conclusion == c);
    assert(in_box(args, e, 0, Seq::<Linear>::empty()));
    assert(guards_hold(m, args, e, Seq::<Affine>::empty()));
    // The fact at the one point: the conclusion evaluates, to a value >= 0.
    let cv = eval_affine(m, args, e, c);
    assert(cv is Some && cv->Some_0 >= 0);
    assert(c.words.len() == 1 && c.words[0] == (-1int, w));
    assert(eval_linear(args, e, b1_konst(0)) == Some(0int));
    reveal_with_fuel(sum_words, 2);
    assert(sum_words(m, args, e, c.words, 0) == Some(0int));
    let wv = word_value(m, args, e, w);
    assert(wv is Some);
    assert(sum_words(m, args, e, c.words, 1) == Some(-1int * wv->Some_0));
    assert(cv->Some_0 == -wv->Some_0);
    // The word is unsigned, so its value is >= 0, hence 0.
    assert(w.kind == WordKind::U32 && word_width(w.kind) == 4);
    let bs = read_bytes(m, word_addr(args, e, w)->Some_0, 4).unwrap();
    assert(wv->Some_0 == decode_word(WordKind::U32, bs));
    assert(decode_word(WordKind::U32, bs) == le_u32(bs));
    assert(le_u32(bs) >= 0);
}

/// The member coordinate as an index term.
pub proof fn lemma_b1_dim1(args: Args, pt: Point)
    requires
        pt.len() == 3,
    ensures
        eval_linear(args, pt, lin(0, seq![(1int, dim(1))])) == Some(pt[1]),
{
    reveal_with_fuel(sum_terms, 2);
    let l = lin(0, seq![(1int, dim(1))]);
    assert(l.terms[0] == (1int, dim(1)));
    assert(eval_linear(args, pt, l) == Some(pt[1]));
}

/// A word whose index evaluates to the same value at two points loads the same.
pub proof fn lemma_b1_word_same(m: Mem, args: Args, p1: Point, p2: Point, w1: Word, w2: Word)
    requires
        w1.buffer == w2.buffer,
        w1.kind == w2.kind,
        eval_linear(args, p1, w1.index) == eval_linear(args, p2, w2.index),
    ensures
        word_value(m, args, p1, w1) == word_value(m, args, p2, w2),
{
}

/// A one-cell view's cells decode iff its one cell reads.
pub proof fn lemma_b1_cells_defined(m: Mem, args: Args, v: View, pt: Point)
    requires
        v.cells.len() == 1,
    ensures
        (forall|k: int|
            0 <= k < v.cells.len() ==> (#[trigger] cell_value(m, args, pt, v.cells[k])) is Some)
            <==> cell_value(m, args, pt, v.cells[0]) is Some,
{
}

/// Two one-cell views whose cells read the same bytes (at their own points) give the same byte
/// sequence to the codec.
pub proof fn lemma_b1_cells_seq(m: Mem, args: Args, v1: View, p1: Point, v2: View, p2: Point)
    requires
        v1.cells.len() == 1,
        v2.cells.len() == 1,
        cell_value(m, args, p1, v1.cells[0]) == cell_value(m, args, p2, v2.cells[0]),
    ensures
        Seq::new(v1.cells.len(), |k: int| cell_value(m, args, p1, v1.cells[k]).unwrap())
            == Seq::new(v2.cells.len(), |k: int| cell_value(m, args, p2, v2.cells[k]).unwrap()),
{
    let s1 = Seq::new(v1.cells.len(), |k: int| cell_value(m, args, p1, v1.cells[k]).unwrap());
    let s2 = Seq::new(v2.cells.len(), |k: int| cell_value(m, args, p2, v2.cells[k]).unwrap());
    assert(s1.len() == s2.len());
    assert forall|k: int| 0 <= k < s1.len() implies s1[k] == s2[k] by {
        assert(k == 0);
    }
    assert(s1 =~= s2);
}

/// Two one-cell views with the same codec decode the same at points whose lanes and cells agree.
pub proof fn lemma_b1_scalar_one_cell(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v1: View,
    p1: Point,
    v2: View,
    p2: Point,
)
    requires
        v1.cells.len() == 1,
        v2.cells.len() == 1,
        v1.codec == v2.codec,
        eval_linear(args, p1, v1.lane) == eval_linear(args, p2, v2.lane),
        cell_value(m, args, p1, v1.cells[0]) == cell_value(m, args, p2, v2.cells[0]),
    ensures
        view_scalar(cx, m, args, v1, p1) == view_scalar(cx, m, args, v2, p2),
{
    lemma_b1_cells_defined(m, args, v1, p1);
    lemma_b1_cells_defined(m, args, v2, p2);
    lemma_b1_cells_seq(m, args, v1, p1, v2, p2);
}

/// Prefix cover, the box: a window point at member 0 is `(0, 0, e)`, a point of the fixed-page
/// view.
pub proof fn lemma_b1_cover_prefix_box(args: Args, pt: Point, r: nat, len: nat)
    requires
        in_box(args, pt, b1_v_kv_read(r, len).rank, b1_v_kv_read(r, len).bounds),
        0 <= pt[1] < 1,
    ensures
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < len,
        in_box(
            args,
            pt,
            b1_v_kv_page(r, len, PageNo(0)).rank,
            b1_v_kv_page(r, len, PageNo(0)).bounds,
        ),
{
    lemma_b1_v_kv_read(r, len);
    lemma_b1_v_kv_page(r, len, PageNo(0));
    let vd = b1_v_kv_read(r, len);
    let vs = b1_v_kv_page(r, len, PageNo(0));
    assert(eval_linear(args, pt, b1_konst(1)) == Some(1int));
    assert(eval_linear(args, pt, b1_konst(len as int)) == Some(len as int));
    assert(eval_linear(args, pt, vd.bounds[0]) is Some);
    assert(eval_linear(args, pt, vd.bounds[2]) is Some);
    assert(in_box(args, pt, vs.rank, vs.bounds));
}

/// Prefix cover, the cell: with `PT[0]` loading 0, the window's member-0 cell and the fixed page-0
/// cell read the same bytes.
pub proof fn lemma_b1_cover_prefix_cell(m: Mem, args: Args, r: nat, pt: Point)
    requires
        pt.len() == 3,
        pt[1] == 0,
        word_value(m, args, Seq::<int>::empty(), b1_pt_word(r, b1_konst(0))) == Some(0int),
    ensures
        cell_value(m, args, pt, b1_kv_cell(r, lin(0, seq![(1int, dim(1))]))) == cell_value(
            m,
            args,
            pt,
            b1_kv_page_cell(r, PageNo(0)),
        ),
{
    let idx = lin(0, seq![(1int, dim(1))]);
    lemma_b1_dim1(args, pt);
    assert(eval_linear(args, Seq::<int>::empty(), b1_konst(0)) == Some(0int));
    lemma_b1_word_same(
        m,
        args,
        pt,
        Seq::<int>::empty(),
        b1_pt_word(r, idx),
        b1_pt_word(r, b1_konst(0)),
    );
    if args.base.contains_key(b1_b_kv(r)) {
        lemma_b1_kv_cell_at(m, args, r, idx, pt, PageNo(0));
        lemma_b1_kv_page_cell_at(m, args, r, PageNo(0), pt);
        assert(16int * 0 + 2 * pt[2] == 2 * pt[2]);
    }
    assert(cell_addr(m, args, pt, b1_kv_cell(r, idx)) == cell_addr(
        m,
        args,
        pt,
        b1_kv_page_cell(r, PageNo(0)),
    ));
}

/// Prefix cover, the target: key `(0, pt[1])` at member 0 is the prefix key `(0, 0)`.
pub proof fn lemma_b1_cover_prefix_target(
    m: Mem,
    args: Args,
    names: Names,
    node: GraphNodeId,
    pt: Point,
)
    requires
        pt.len() == 3,
        pt[1] == 0,
    ensures
        target_id(m, args, names, b1_t_window(node), pt) == target_id(
            m,
            args,
            names,
            b1_t_prefix(node),
            pt,
        ),
{
    lemma_b1_t_window(node);
    lemma_b1_t_prefix(node);
    lemma_b1_dim1(args, pt);
    assert(eval_linear(args, pt, b1_konst(0)) == Some(0int));
    assert(eval_affine(m, args, pt, aff(lin(0, seq![(1int, dim(1))]), Seq::empty())) == Some(0int));
    assert(eval_affine(m, args, pt, aff(b1_konst(0), Seq::empty())) == Some(0int));
}

/// The prefix half of the attention's KV cover: the window `b1_v_kv_read(r, len)` restricted to
/// member 0 has, at every point, the cell and the target of `b1_v_kv_page(r, len, PageNo(0))` named
/// by `b1_t_prefix`, wherever `PT[0] == 0`.
pub proof fn lemma_cover_kv_prefix(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    pt: Point,
    r: nat,
    len: nat,
    node: GraphNodeId,
)
    requires
        in_box(args, pt, b1_v_kv_read(r, len).rank, b1_v_kv_read(r, len).bounds),
        0 <= pt[1] < 1,
        holds(cx, m, args, names, b1_pt_prefix_zero(r), env),
    ensures
        in_box(
            args,
            pt,
            b1_v_kv_page(r, len, PageNo(0)).rank,
            b1_v_kv_page(r, len, PageNo(0)).bounds,
        ),
        guards_defined(m, args, pt, b1_v_kv_page(r, len, PageNo(0)).guards) ==> guards_defined(
            m,
            args,
            pt,
            b1_v_kv_read(r, len).guards,
        ),
        guards_hold(m, args, pt, b1_v_kv_read(r, len).guards) ==> guards_hold(
            m,
            args,
            pt,
            b1_v_kv_page(r, len, PageNo(0)).guards,
        ) && view_scalar(cx, m, args, b1_v_kv_read(r, len), pt) == view_scalar(
            cx,
            m,
            args,
            b1_v_kv_page(r, len, PageNo(0)),
            pt,
        ) && target_id(m, args, names, b1_t_window(node), pt) == target_id(
            m,
            args,
            names,
            b1_t_prefix(node),
            pt,
        ),
{
    lemma_b1_pt_prefix_zero(cx, m, args, names, env, r);
    lemma_b1_cover_prefix_box(args, pt, r, len);
    lemma_b1_v_kv_read(r, len);
    lemma_b1_v_kv_page(r, len, PageNo(0));
    lemma_b1_cover_prefix_cell(m, args, r, pt);
    assert(eval_linear(args, pt, b1_konst(0)) == Some(0int));
    lemma_b1_scalar_one_cell(
        cx,
        m,
        args,
        b1_v_kv_read(r, len),
        pt,
        b1_v_kv_page(r, len, PageNo(0)),
        pt,
    );
    lemma_b1_cover_prefix_target(m, args, names, node, pt);
}

// ---------------------------------------------------------------- Own-position cover: member `pos`
/// Two page-table KV cells read the same bytes at points with the same element when their page
/// words load the same.
pub proof fn lemma_b1_kv_cells_same(
    m: Mem,
    args: Args,
    r: nat,
    idx1: Linear,
    p1: Point,
    idx2: Linear,
    p2: Point,
)
    requires
        p1.len() == 3,
        p2.len() == 3,
        p1[2] == p2[2],
        word_value(m, args, p1, b1_pt_word(r, idx1)) == word_value(
            m,
            args,
            p2,
            b1_pt_word(r, idx2),
        ),
    ensures
        cell_value(m, args, p1, b1_kv_cell(r, idx1)) == cell_value(
            m,
            args,
            p2,
            b1_kv_cell(r, idx2),
        ),
{
    reveal_with_fuel(sum_words, 2);
    let c1 = b1_kv_cell(r, idx1);
    let c2 = b1_kv_cell(r, idx2);
    assert(c1.offset.words[0] == (16int, b1_pt_word(r, idx1)));
    assert(c2.offset.words[0] == (16int, b1_pt_word(r, idx2)));
    match word_value(m, args, p1, b1_pt_word(r, idx1)) {
        Some(page) => {
            if args.base.contains_key(b1_b_kv(r)) {
                lemma_b1_kv_cell_at(m, args, r, idx1, p1, PageNo(page));
                lemma_b1_kv_cell_at(m, args, r, idx2, p2, PageNo(page));
            }
        },
        None => {
            assert(sum_words(m, args, p1, c1.offset.words, 1) is None);
            assert(sum_words(m, args, p2, c2.offset.words, 1) is None);
        },
    }
    assert(cell_addr(m, args, p1, c1) == cell_addr(m, args, p2, c2));
}

/// Own-position cover, the box: a window point at member `pos` is `(0, pos, e)`; its source point
/// `(0, 0, e)` is a point of the write view.
pub proof fn lemma_b1_cover_cur_box(m: Mem, args: Args, pt: Point, spt: Point, r: nat, len: nat)
    requires
        in_box(args, pt, b1_v_kv_read(r, len).rank, b1_v_kv_read(r, len).bounds),
        args.ints.contains_key(b1_p_pos()),
        args.ints[b1_p_pos()] <= pt[1] < args.ints[b1_p_pos()] + 1,
        spt.len() == 3,
        spt[0] == pt[0],
        spt[1] == pt[1] - args.ints[b1_p_pos()],
        spt[2] == pt[2],
    ensures
        pt.len() == 3 && pt[0] == 0 && pt[1] == args.ints[b1_p_pos()] && 0 <= pt[2] < len,
        spt[0] == 0 && spt[1] == 0 && 0 <= spt[2] < len,
        in_box(args, spt, b1_v_kv_write(r, len).rank, b1_v_kv_write(r, len).bounds),
{
    lemma_b1_v_kv_read(r, len);
    let vd = b1_v_kv_read(r, len);
    assert(eval_linear(args, pt, b1_konst(1)) == Some(1int));
    assert(eval_linear(args, pt, b1_konst(len as int)) == Some(len as int));
    assert(eval_linear(args, pt, vd.bounds[0]) is Some);
    assert(eval_linear(args, pt, vd.bounds[2]) is Some);
    lemma_b1_kv_write_point(m, args, r, len, spt);
    lemma_b1_v_kv_write_units(r, len);
}

/// Own-position cover, the cell: the window's member `pos` reads `PT[pt[1]] = PT[pos]`, the same
/// word as the write view.
pub proof fn lemma_b1_cover_cur_cell(m: Mem, args: Args, r: nat, pt: Point, spt: Point)
    requires
        pt.len() == 3,
        spt.len() == 3,
        args.ints.contains_key(b1_p_pos()),
        pt[1] == args.ints[b1_p_pos()],
        spt[2] == pt[2],
    ensures
        cell_value(m, args, pt, b1_kv_cell(r, lin(0, seq![(1int, dim(1))]))) == cell_value(
            m,
            args,
            spt,
            b1_kv_cell(r, b1_pos_lin()),
        ),
{
    reveal_with_fuel(sum_terms, 2);
    let idx = lin(0, seq![(1int, dim(1))]);
    lemma_b1_dim1(args, pt);
    let l = b1_pos_lin();
    assert(l.terms[0] == (1int, Var::Param(b1_p_pos())));
    assert(eval_linear(args, spt, l) == Some(args.ints[b1_p_pos()]));
    lemma_b1_word_same(m, args, pt, spt, b1_pt_word(r, idx), b1_pt_word(r, l));
    lemma_b1_kv_cells_same(m, args, r, idx, pt, l, spt);
}

/// Own-position cover, the target: key `(0, pt[1]) = (0, pos)` at the window point and key
/// `(0, pos)` at the source point.
pub proof fn lemma_b1_cover_cur_target(
    m: Mem,
    args: Args,
    names: Names,
    node: GraphNodeId,
    pt: Point,
    spt: Point,
)
    requires
        pt.len() == 3,
        spt.len() == 3,
        args.ints.contains_key(b1_p_pos()),
        pt[1] == args.ints[b1_p_pos()],
        spt[2] == pt[2],
    ensures
        target_id(m, args, names, b1_t_window(node), pt) == target_id(
            m,
            args,
            names,
            b1_t_cur(node),
            spt,
        ),
{
    reveal_with_fuel(sum_terms, 2);
    lemma_b1_t_window(node);
    lemma_b1_t_cur(node);
    lemma_b1_dim1(args, pt);
    let l = b1_pos_lin();
    assert(l.terms[0] == (1int, Var::Param(b1_p_pos())));
    assert(eval_linear(args, spt, l) == Some(args.ints[b1_p_pos()]));
    assert(eval_linear(args, pt, b1_konst(0)) == Some(0int));
    assert(eval_linear(args, spt, b1_konst(0)) == Some(0int));
    let e = elem_affine();
    assert(e.linear.terms[0] == (1int, Var::Dim(DimId(2))));
    assert(eval_affine(m, args, pt, e) == Some(pt[2]));
    assert(eval_affine(m, args, spt, e) == Some(spt[2]));
    assert(eval_affine(m, args, pt, aff(lin(0, seq![(1int, dim(1))]), Seq::empty())) == Some(
        pt[1],
    ));
    assert(eval_affine(m, args, spt, aff(l, Seq::empty())) == Some(args.ints[b1_p_pos()]));
}

/// The own-position half of the attention's KV cover: the window `b1_v_kv_read(r, len)` restricted
/// to member `pos` has, at every point `pt`, the cell and the target that the step's own write
/// `b1_v_kv_write(r, len)` (named by `b1_t_cur`) has at the source point
/// `spt = (pt[0], pt[1] - pos, pt[2])`. No premise.
pub proof fn lemma_cover_kv_cur(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    pt: Point,
    spt: Point,
    r: nat,
    len: nat,
    node: GraphNodeId,
)
    requires
        in_box(args, pt, b1_v_kv_read(r, len).rank, b1_v_kv_read(r, len).bounds),
        args.ints.contains_key(b1_p_pos()),
        args.ints[b1_p_pos()] <= pt[1] < args.ints[b1_p_pos()] + 1,
        spt.len() == 3,
        spt[0] == pt[0],
        spt[1] == pt[1] - args.ints[b1_p_pos()],
        spt[2] == pt[2],
    ensures
        in_box(args, spt, b1_v_kv_write(r, len).rank, b1_v_kv_write(r, len).bounds),
        guards_defined(m, args, spt, b1_v_kv_write(r, len).guards) ==> guards_defined(
            m,
            args,
            pt,
            b1_v_kv_read(r, len).guards,
        ),
        guards_hold(m, args, pt, b1_v_kv_read(r, len).guards) ==> guards_hold(
            m,
            args,
            spt,
            b1_v_kv_write(r, len).guards,
        ) && view_scalar(cx, m, args, b1_v_kv_read(r, len), pt) == view_scalar(
            cx,
            m,
            args,
            b1_v_kv_write(r, len),
            spt,
        ) && target_id(m, args, names, b1_t_window(node), pt) == target_id(
            m,
            args,
            names,
            b1_t_cur(node),
            spt,
        ),
{
    lemma_b1_cover_cur_box(m, args, pt, spt, r, len);
    lemma_b1_v_kv_read(r, len);
    lemma_b1_v_kv_write_units(r, len);
    lemma_b1_cover_cur_cell(m, args, r, pt, spt);
    assert(eval_linear(args, pt, b1_konst(0)) == Some(0int));
    assert(eval_linear(args, spt, b1_konst(0)) == Some(0int));
    lemma_b1_scalar_one_cell(cx, m, args, b1_v_kv_read(r, len), pt, b1_v_kv_write(r, len), spt);
    lemma_b1_cover_cur_target(m, args, names, node, pt, spt);
}

// ---------------------------------------------------------------- Page-table integer facts (unit
// 0's posts)
pub proof fn lemma_b1_v_pt_tail_nonzero(r: nat)
    ensures
        b1_pt_tail_nonzero(r) == (MemAssert::AllHold {
            rank: 1,
            bounds: seq![lin(0, seq![(1int, Var::Param(b1_p_pos()))])],
            guards: Seq::empty(),
            conclusion: aff(
                b1_konst(-1),
                seq![(1int, b1_pt_word(r, lin(1, seq![(1int, dim(0))])))],
            ),
        }),
{
    reveal(b1_pt_tail_nonzero);
}

/// `c + k * pt[d]` for one coordinate term.
pub proof fn lemma_b1_lin_dim(args: Args, q: Point, c: int, k: int, d: nat)
    requires
        d < q.len(),
    ensures
        eval_linear(args, q, lin(c, seq![(k, dim(d))])) == Some(c + k * q[d as int]),
{
    reveal_with_fuel(sum_terms, 2);
    let l = lin(c, seq![(k, dim(d))]);
    assert(l.terms.len() == 1 && l.terms[0] == (k, dim(d)));
    assert(var_val(args, q, dim(d)) == Some(q[d as int]));
    assert(sum_terms(args, q, l.terms, 1) == Some(0 + k * q[d as int]));
}

/// `c + pos` (any point).
pub proof fn lemma_b1_lin_pos(args: Args, q: Point, c: int)
    requires
        args.ints.contains_key(b1_p_pos()),
    ensures
        eval_linear(args, q, lin(c, seq![(1int, Var::Param(b1_p_pos()))])) == Some(
            c + args.ints[b1_p_pos()],
        ),
{
    reveal_with_fuel(sum_terms, 2);
    let l = lin(c, seq![(1int, Var::Param(b1_p_pos()))]);
    assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Param(b1_p_pos())));
    assert(sum_terms(args, q, l.terms, 1) == Some(0 + 1 * args.ints[b1_p_pos()]));
}

/// The tail index `1 + pt[0]` and the position as index terms.
pub proof fn lemma_b1_tail_index(args: Args, q: Point)
    requires
        q.len() == 1,
        args.ints.contains_key(b1_p_pos()),
    ensures
        eval_linear(args, q, lin(1, seq![(1int, dim(0))])) == Some(1 + q[0]),
        eval_linear(args, q, lin(0, seq![(1int, Var::Param(b1_p_pos()))])) == Some(
            args.ints[b1_p_pos()],
        ),
        eval_linear(args, q, lin(1, seq![(1int, Var::Param(b1_p_pos()))])) == Some(
            1 + args.ints[b1_p_pos()],
        ),
        eval_linear(args, q, lin(0, seq![(1int, dim(0))])) == Some(q[0]),
        eval_linear(args, Seq::<int>::empty(), b1_pos_lin()) == Some(args.ints[b1_p_pos()]),
{
    lemma_b1_lin_dim(args, q, 1, 1, 0);
    lemma_b1_lin_dim(args, q, 0, 1, 0);
    lemma_b1_lin_pos(args, q, 0);
    lemma_b1_lin_pos(args, q, 1);
    lemma_b1_lin_pos(args, Seq::<int>::empty(), 0);
}

/// `b1_pt_tail_nonzero` holding in a decode step means word `PT[pos]` loads a page `>= 1`.
pub proof fn lemma_b1_pt_tail_nonzero(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    r: nat,
)
    requires
        holds(cx, m, args, names, b1_pt_tail_nonzero(r), env),
        args.ints.contains_key(b1_p_pos()),
        args.ints[b1_p_pos()] >= 1,
    ensures
        word_value(m, args, Seq::<int>::empty(), b1_pt_word(r, b1_pos_lin())) is Some,
        word_value(m, args, Seq::<int>::empty(), b1_pt_word(r, b1_pos_lin())).unwrap() >= 1,
{
    reveal_with_fuel(sum_words, 2);
    lemma_b1_v_pt_tail_nonzero(r);
    let a = b1_pt_tail_nonzero(r);
    let p = args.ints[b1_p_pos()];
    let q = seq![p - 1];
    let w = b1_pt_word(r, lin(1, seq![(1int, dim(0))]));
    let c = aff(b1_konst(-1), seq![(1int, w)]);
    assert(a->AllHold_rank == 1 && a->AllHold_guards == Seq::<Affine>::empty() && a->conclusion
        == c);
    let bs = a->AllHold_bounds;
    assert(bs.len() == 1 && bs[0] == lin(0, seq![(1int, Var::Param(b1_p_pos()))]));
    lemma_b1_tail_index(args, q);
    assert(eval_linear(args, q, bs[0]) == Some(p));
    assert(in_box(args, q, 1, bs));
    assert(guards_hold(m, args, q, Seq::<Affine>::empty()));
    assert(eval_linear(args, q, b1_konst(-1)) == Some(-1int));
    assert(c.words.len() == 1 && c.words[0] == (1int, w));
    assert(q.len() == 1 && q[0] == p - 1);
    assert(in_box(args, q, a->AllHold_rank, a->AllHold_bounds));
    assert(match eval_affine(m, args, q, c) {
        Some(v) => v >= 0,
        None => false,
    });
    assert(sum_words(m, args, q, c.words, 1) is Some);
    assert(word_value(m, args, q, w) is Some);
    let x = word_value(m, args, q, w).unwrap();
    assert(sum_words(m, args, q, c.words, 1) == Some(0 + 1 * x));
    assert(eval_affine(m, args, q, c) == Some(-1 + x));
    assert(x >= 1);
    lemma_b1_word_same(m, args, q, Seq::<int>::empty(), w, b1_pt_word(r, b1_pos_lin()));
}

/// A stored page-table row of step `step <= 3` satisfies `b1_pt_tail_nonzero` under the step's
/// arguments.
pub proof fn lemma_b1_pt_tail_stored(
    cx: CodecEnv,
    m: Mem,
    names: Names,
    env: Env,
    r: nat,
    step: nat,
)
    requires
        step <= 3,
        r < 2,
        b1_pt_row_stored(m, r, step),
    ensures
        holds(cx, m, b1_args(step), names, b1_pt_tail_nonzero(r), env),
{
    reveal_with_fuel(sum_words, 2);
    lemma_b1_v_pt_tail_nonzero(r);
    lemma_b1_args(step);
    let args = b1_args(step);
    let a = b1_pt_tail_nonzero(r);
    let w = b1_pt_word(r, lin(1, seq![(1int, dim(0))]));
    let c = aff(b1_konst(-1), seq![(1int, w)]);
    let bs = seq![lin(0, seq![(1int, Var::Param(b1_p_pos()))])];
    assert(bs[0] == lin(0, seq![(1int, Var::Param(b1_p_pos()))]));
    assert(c.words[0] == (1int, w));
    assert forall|q: Point| #[trigger] in_box(args, q, 1, bs) implies guards_defined(
        m,
        args,
        q,
        Seq::<Affine>::empty(),
    ) && (guards_hold(m, args, q, Seq::<Affine>::empty()) ==> match eval_affine(m, args, q, c) {
        Some(v) => v >= 0,
        None => false,
    }) by {
        lemma_b1_tail_index(args, q);
        assert(eval_linear(args, q, bs[0]) is Some);
        assert(step >= 2 && q[0] == 0);
        lemma_b1_pt_word_value(m, r, step, q, lin(1, seq![(1int, dim(0))]), 1);
        assert(eval_linear(args, q, b1_konst(-1)) == Some(-1int));
        assert(c.words.len() == 1);
        assert(word_value(m, args, q, w) == Some(step - 1));
        assert(sum_words(m, args, q, c.words, 1) == Some(0 + 1 * (step - 1)));
        assert(eval_affine(m, args, q, c) == Some(step - 2));
    }
    assert(a == MemAssert::AllHold {
        rank: 1,
        bounds: bs,
        guards: Seq::<Affine>::empty(),
        conclusion: c,
    });
}

/// A stored page-table row satisfies `b1_pt_prefix_zero` under the step's arguments.
pub proof fn lemma_b1_pt_prefix_stored(
    cx: CodecEnv,
    m: Mem,
    names: Names,
    env: Env,
    r: nat,
    step: nat,
)
    requires
        1 <= step <= 3,
        r < 2,
        b1_pt_row_stored(m, r, step),
    ensures
        holds(cx, m, b1_args(step), names, b1_pt_prefix_zero(r), env),
{
    reveal(b1_pt_prefix_zero);
    reveal_with_fuel(sum_words, 2);
    lemma_b1_args(step);
    let args = b1_args(step);
    let w = b1_pt_word(r, b1_konst(0));
    let c = aff(b1_konst(0), seq![(-1int, w)]);
    assert(c.words[0] == (-1int, w));
    assert forall|q: Point| #[trigger]
        in_box(args, q, 0, Seq::<Linear>::empty()) implies guards_defined(
        m,
        args,
        q,
        Seq::<Affine>::empty(),
    ) && (guards_hold(m, args, q, Seq::<Affine>::empty()) ==> match eval_affine(m, args, q, c) {
        Some(v) => v >= 0,
        None => false,
    }) by {
        assert(eval_linear(args, q, b1_konst(0)) == Some(0int));
        lemma_b1_pt_word_value(m, r, step, q, b1_konst(0), 0);
    }
}

/// A stored page-table row satisfies `b1_pt_in_range` under the step's arguments.
pub proof fn lemma_b1_pt_range_stored(
    cx: CodecEnv,
    m: Mem,
    names: Names,
    env: Env,
    r: nat,
    step: nat,
)
    requires
        1 <= step <= 3,
        r < 2,
        b1_pt_row_stored(m, r, step),
    ensures
        holds(cx, m, b1_args(step), names, b1_pt_in_range(r), env),
{
    reveal(b1_pt_in_range);
    reveal_with_fuel(sum_words, 2);
    lemma_b1_args(step);
    let args = b1_args(step);
    let w = b1_pt_word(r, lin(0, seq![(1int, dim(0))]));
    let c = aff(b1_konst(b1_npage() as int - 1), seq![(-1int, w)]);
    let bs = seq![lin(1, seq![(1int, Var::Param(b1_p_pos()))])];
    assert(bs[0] == lin(1, seq![(1int, Var::Param(b1_p_pos()))]));
    assert(c.words[0] == (-1int, w));
    assert forall|q: Point| #[trigger] in_box(args, q, 1, bs) implies guards_defined(
        m,
        args,
        q,
        Seq::<Affine>::empty(),
    ) && (guards_hold(m, args, q, Seq::<Affine>::empty()) ==> match eval_affine(m, args, q, c) {
        Some(v) => v >= 0,
        None => false,
    }) by {
        lemma_b1_tail_index(args, q);
        assert(eval_linear(args, q, bs[0]) is Some);
        assert(q[0] == 0 || (q[0] == 1 && step >= 2));
        lemma_b1_pt_word_value(m, r, step, q, lin(0, seq![(1int, dim(0))]), q[0]);
        assert(eval_linear(args, q, b1_konst(b1_npage() as int - 1)) == Some(2int));
    }
}

// ---------------------------------------------------------------- Elements (BF16, two bytes each)
/// The two bytes at `a` are initialized and decode (BF16) to `v`.
pub open spec fn b1_bytes_are(m: Mem, a: Addr, v: Scalar) -> bool {
    &&& m.bytes.contains_key(a)
    &&& m.bytes.contains_key(addr_plus(a, 1))
    &&& b1_bf16(m.bytes[a], m.bytes[addr_plus(a, 1)]) == v
}

/// Element `e` of dense buffer `b` at step `s`.
pub open spec fn b1_vec_elem_is(m: Mem, s: nat, b: BufferId, e: int, v: Scalar) -> bool {
    b1_bytes_are(m, addr_plus(b1_base(b, s), 2 * e), v)
}

/// Element `e` of rank 0's KV page `p` at step `s` (the pool is shared: one base for every step).
pub open spec fn b1_page_elem_is(m: Mem, s: nat, p: int, e: int, v: Scalar) -> bool {
    b1_bytes_are(m, addr_plus(b1_base(b1_b_kv(0), s), 16 * p + 2 * e), v)
}

/// Two initialized bytes read back.
pub proof fn lemma_b1_read_two_bytes(m: Mem, a: Addr, v: Scalar)
    requires
        b1_bytes_are(m, a, v),
    ensures
        read_bytes(m, a, 2) == Some(seq![m.bytes[a], m.bytes[addr_plus(a, 1)]]),
{
    assert(addr_plus(a, 0) == a);
    assert forall|k: int| 0 <= k < 2 implies #[trigger] m.bytes.contains_key(addr_plus(a, k)) by {
        assert(k == 0 || k == 1);
    }
    assert(Seq::new(2, |k: int| m.bytes[addr_plus(a, k)]) =~= seq![
        m.bytes[a],
        m.bytes[addr_plus(a, 1)],
    ]);
}

/// One BF16 cell read at a point decodes to the cell's bytes.
pub proof fn lemma_b1_decode_one(m: Mem, args: Args, pt: Point, v: View, a: Addr, x: Scalar)
    requires
        v.codec == b1_codec_bf16(),
        eval_linear(args, pt, v.lane) == Some(0int),
        v.cells.len() == 1,
        cell_value(m, args, pt, v.cells[0]) == Some(seq![m.bytes[a], m.bytes[addr_plus(a, 1)]]),
        b1_bytes_are(m, a, x),
    ensures
        view_scalar(b1_codecs(), m, args, v, pt) == Some(x),
{
    let bs = seq![m.bytes[a], m.bytes[addr_plus(a, 1)]];
    assert(forall|k: int|
        0 <= k < v.cells.len() ==> #[trigger] cell_value(m, args, pt, v.cells[k]) is Some);
    assert(Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap()) =~= seq![
        bs,
    ]);
    lemma_b1_codecs_decode(b1_codec_bf16(), 0, seq![bs]);
}

} // verus!
