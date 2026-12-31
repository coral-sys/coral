//! `meets_kit`: what the core's decode functions give on the miniature's views, from the bytes of a
//! memory, for the `meets` proofs (`meets_units`, `meets`). Elements are BF16 (`model::b1_bf16`),
//! two bytes each: a dense buffer's element `e` at `base + 2e`, a KV page `p`'s element `e` at
//! `pool + 16p + 2e`.
//!
//! Every statement is over "the two bytes at this address decode to `v`" (`b1_bytes_are`), so it
//! holds for any memory the run builds (the stored value tables).
use crate::contracts::*;
use crate::layout::*;
use crate::model::*;

use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::terms::*;
use crate::chains::*;
use crate::plans::*;
use crate::names::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Element points
/// A rank-3 view with a point for element `(i, j, e)` reads that element at a point of it
/// (`elem_point`, which the core's `elem_at` uses).
pub proof fn lemma_b1_element_point(
    m: Mem,
    args: Args,
    v: View,
    i: int,
    j: int,
    e: int,
    pt: Point,
) -> (c: Point)
    requires
        v.rank == 3,
        at_ije(m, args, v, i, j, e, pt),
    ensures
        elem_point(m, args, v, i, j, e) == Some(c),
        at_ije(m, args, v, i, j, e, c),
{
    lemma_elem_point(m, args, v, i, j, e);
    assert(has_point(m, args, v, i, j, e));
    elem_point(m, args, v, i, j, e).unwrap()
}

// ---------------------------------------------------------------- Dense vectors
/// Element `e` of a dense vector view at step `s` is what its two bytes decode to.
pub proof fn lemma_b1_vec_elem(m: Mem, s: nat, b: BufferId, len: nat, e: int, x: Scalar)
    requires
        b.0 < b1_nbuf(),
        0 <= e < len,
        b1_vec_elem_is(m, s, b, e, x),
    ensures
        elem_at(b1_codecs(), m, b1_args(s), b1_port(b1_v_vec(b, len)), 0, 0, e) == Some(x),
{
    let (args, vw) = (b1_args(s), b1_v_vec(b, len));
    lemma_b1_args(s);
    let pt = seq![0int, 0int, e];
    lemma_b1_vec_point(m, args, b, len, pt);
    assert(at_ije(m, args, vw, 0, 0, e, pt));
    lemma_b1_v_vec(b, len);
    let c = lemma_b1_element_point(m, args, vw, 0, 0, e, pt);
    lemma_b1_vec_point(m, args, b, len, c);
    lemma_b1_pt3_eq(c, pt);
    lemma_b1_v_vec(b, len);
    lemma_b1_cell_at(m, args, b, pt);
    let a = addr_plus(b1_base(b, s), 2 * e);
    lemma_b1_read_two_bytes(m, a, x);
    assert(vw.cells[0] == b1_cell(b));
    assert(cell_value(m, args, pt, vw.cells[0]) == Some(
        seq![m.bytes[a], m.bytes[addr_plus(a, 1)]],
    ));
    lemma_b1_const_eval(m, args, pt, 0);
    lemma_b1_decode_one(m, args, pt, vw, a, x);
}

/// A dense vector whose every element decodes finite reads as that tensor.
pub proof fn lemma_b1_vec_tensor(m: Mem, s: nat, b: BufferId, len: nat, x: Seq<real>)
    requires
        b.0 < b1_nbuf(),
        x.len() == len,
        forall|e: int| 0 <= e < len ==> #[trigger] b1_vec_elem_is(m, s, b, e, Scalar::Finite(x[e])),
    ensures
        member_tensor(b1_codecs(), m, b1_args(s), b1_port(b1_v_vec(b, len)), 0, 0) == Some(x),
{
    let (args, vw) = (b1_args(s), b1_v_vec(b, len));
    lemma_b1_vec_shape(m, args, b, len, 0, 0);
    assert forall|e: int| 0 <= e < len implies #[trigger] elem_at(
        b1_codecs(),
        m,
        args,
        b1_port(vw),
        0,
        0,
        e,
    ) == Some(Scalar::Finite(x[e])) by {
        lemma_b1_vec_elem(m, s, b, len, e, Scalar::Finite(x[e]));
    }
    assert(member_tensor(b1_codecs(), m, args, b1_port(vw), 0, 0)->Some_0 =~= x);
}

// ---------------------------------------------------------------- The KV window
/// The KV window's point `(0, j, e)` at step `s` is in its box, and is the only point there.
pub proof fn lemma_b1_win_pt(m: Mem, s: nat, j: int, e: int)
    requires
        1 <= s <= 3,
        j == 0 || (j == 1 && s >= 2),
        0 <= e < 2,
    ensures
        at_ije(m, b1_args(s), b1_v_kv_read(0, 2), 0, j, e, seq![0int, j, e]),
        forall|q: Point| #[trigger]
            at_ije(m, b1_args(s), b1_v_kv_read(0, 2), 0, j, e, q) ==> q == seq![0int, j, e],
{
    reveal_with_fuel(sum_terms, 2);
    let (args, kvr) = (b1_args(s), b1_v_kv_read(0, 2));
    let pt = seq![0int, j, e];
    lemma_b1_args(s);
    lemma_b1_pos_eval_lin(s, pt);
    lemma_b1_v_kv_read(0, 2);
    let bd = lin(1, seq![(1int, Var::Param(b1_p_pos()))]);
    assert(kvr.bounds[1] == bd);
    assert(bd.terms.len() == 1 && bd.stride_terms.len() == 0);
    assert(sum_terms(args, pt, bd.terms, 1) == Some(b1_pos(s)));
    assert(eval_linear(args, pt, bd) == Some(1 + b1_pos(s)));
    lemma_b1_const_eval(m, args, pt, 1);
    lemma_b1_const_eval(m, args, pt, 2);
    assert(in_box(args, pt, kvr.rank, kvr.bounds));
    assert(point_ok(m, args, kvr, pt));
    assert forall|q: Point| #[trigger] at_ije(m, args, kvr, 0, j, e, q) implies q == pt by {
        assert(q.len() == 3);
        lemma_b1_pt3_eq(q, pt);
    }
}

/// The KV window's cell at `(0, j, e)` decodes to what page `PT[j]`'s two bytes there decode to.
pub proof fn lemma_b1_win_cell(m: Mem, s: nat, j: int, e: int, x: Scalar)
    requires
        1 <= s <= 3,
        j == 0 || (j == 1 && s >= 2),
        0 <= e < 2,
        b1_pt_word_stored(m, 0, s, j),
        b1_page_elem_is(m, s, b1_pt_page(s, j), e, x),
        in_box(b1_args(s), seq![0int, j, e], b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds),
    ensures
        view_scalar(b1_codecs(), m, b1_args(s), b1_v_kv_read(0, 2), seq![0int, j, e]) == Some(x),
{
    let (args, kvr) = (b1_args(s), b1_v_kv_read(0, 2));
    let pt = seq![0int, j, e];
    lemma_b1_args(s);
    lemma_b1_v_kv_read(0, 2);
    lemma_b1_win_idx_def();
    lemma_b1_window_idx(s, pt);
    let page = b1_pt_page(s, j);
    lemma_b1_pt_word_value(m, 0, s, pt, b1_win_idx(), j);
    assert(kvr.cells[0] == b1_kv_cell(0, b1_win_idx()));
    lemma_b1_kv_cell_at(m, args, 0, b1_win_idx(), pt, PageNo(page));
    let a = addr_plus(b1_base(b1_b_kv(0), s), 16 * page + 2 * e);
    lemma_b1_read_two_bytes(m, a, x);
    assert(cell_value(m, args, pt, kvr.cells[0]) == Some(
        seq![m.bytes[a], m.bytes[addr_plus(a, 1)]],
    ));
    lemma_b1_const_eval(m, args, pt, 0);
    lemma_b1_decode_one(m, args, pt, kvr, a, x);
}

/// Member `j` of the KV window (attention's KV port, `b1_v_kv_read(0, 2)`) at decode or prefill
/// step `s`, element `e`, is what page `PT[j]`'s two bytes there decode to (the stored page-table
/// row).
pub proof fn lemma_b1_window_elem(m: Mem, s: nat, j: int, e: int, x: Scalar)
    requires
        1 <= s <= 3,
        j == 0 || (j == 1 && s >= 2),
        0 <= e < 2,
        b1_pt_word_stored(m, 0, s, j),
        b1_page_elem_is(m, s, b1_pt_page(s, j), e, x),
    ensures
        elem_at(b1_codecs(), m, b1_args(s), port(b1_v_kv_read(0, 2), b1_kv_members()), 0, j, e)
            == Some(x),
{
    let (args, kvr) = (b1_args(s), b1_v_kv_read(0, 2));
    lemma_b1_win_pt(m, s, j, e);
    lemma_b1_v_kv_read(0, 2);
    let c = lemma_b1_element_point(m, args, kvr, 0, j, e, seq![0int, j, e]);
    assert(c == seq![0int, j, e]);
    lemma_b1_win_cell(m, s, j, e, x);
}

/// Member `j` of the KV window reads as the tensor its page holds, when both elements decode
/// finite.
pub proof fn lemma_b1_window_tensor(m: Mem, s: nat, j: int, x: Seq<real>)
    requires
        1 <= s <= 3,
        j == 0 || (j == 1 && s >= 2),
        x.len() == 2,
        b1_pt_word_stored(m, 0, s, j),
        forall|e: int|
            0 <= e < 2 ==> #[trigger] b1_page_elem_is(
                m,
                s,
                b1_pt_page(s, j),
                e,
                Scalar::Finite(x[e]),
            ),
    ensures
        member_tensor(b1_codecs(), m, b1_args(s), port(b1_v_kv_read(0, 2), b1_kv_members()), 0, j)
            == Some(x),
{
    let (args, kvr) = (b1_args(s), b1_v_kv_read(0, 2));
    lemma_b1_v_kv_read(0, 2);
    lemma_b1_const_eval(m, args, seq![0int, j], 2);
    assert(member_len(args, kvr, 0, j) == 2);
    assert forall|e: int| 0 <= e < 2 implies #[trigger] elem_at(
        b1_codecs(),
        m,
        args,
        port(kvr, b1_kv_members()),
        0,
        j,
        e,
    ) == Some(Scalar::Finite(x[e])) by {
        lemma_b1_window_elem(m, s, j, e, Scalar::Finite(x[e]));
    }
    assert(member_tensor(b1_codecs(), m, args, port(kvr, b1_kv_members()), 0, j)->Some_0 =~= x);
}

// ---------------------------------------------------------------- The KV write view (the kv unit's
// output)
/// The KV write view's point `(0, 0, e)` at step `s` decodes to what the step's own page
/// (`PT[pos]`) holds there.
pub proof fn lemma_b1_kvw_scalar(m: Mem, s: nat, e: int, x: Scalar)
    requires
        1 <= s <= 3,
        0 <= e < 2,
        b1_pt_row_stored(m, 0, s),
        b1_page_elem_is(m, s, b1_pt_page(s, b1_pos(s)), e, x),
    ensures
        view_scalar(b1_codecs(), m, b1_args(s), b1_v_kv_write(0, 2), seq![0int, 0int, e]) == Some(
            x,
        ),
{
    let (args, kvw) = (b1_args(s), b1_v_kv_write(0, 2));
    let pt = seq![0int, 0int, e];
    lemma_b1_args(s);
    lemma_b1_v_kv_write(0, 2);
    lemma_b1_pos_eval_lin(s, pt);
    let j = b1_pos(s);
    let page = b1_pt_page(s, j);
    assert(b1_pt_word_stored(m, 0, s, j));
    lemma_b1_pt_word_value(m, 0, s, pt, b1_pos_lin(), j);
    lemma_b1_kv_write_cell(m, args, 0, pt, PageNo(page));
    let a = addr_plus(b1_base(b1_b_kv(0), s), 16 * page + 2 * e);
    lemma_b1_read_two_bytes(m, a, x);
    assert(kvw.cells[0] == b1_kv_cell(0, b1_pos_lin()));
    assert(cell_value(m, args, pt, kvw.cells[0]) == Some(
        seq![m.bytes[a], m.bytes[addr_plus(a, 1)]],
    ));
    lemma_b1_const_eval(m, args, pt, 0);
    lemma_b1_decode_one(m, args, pt, kvw, a, x);
}

/// A KV write output whose page holds `t` stores it, and has no non-finite element.
pub proof fn lemma_b1_kvw_stored(m: Mem, s: nat, source: Operand, t: Tensor)
    requires
        1 <= s <= 3,
        t.len() == 2,
        b1_pt_row_stored(m, 0, s),
        forall|e: int|
            0 <= e < 2 ==> #[trigger] b1_page_elem_is(
                m,
                s,
                b1_pt_page(s, b1_pos(s)),
                e,
                Scalar::Finite(t[e]),
            ),
    ensures
        output_stored(b1_codecs(), m, b1_args(s), out(b1_v_kv_write(0, 2), source), 0, seq![t]),
        forall|pt: Point| #[trigger]
            point_ok(m, b1_args(s), b1_v_kv_write(0, 2), pt) ==> view_scalar(
                b1_codecs(),
                m,
                b1_args(s),
                b1_v_kv_write(0, 2),
                pt,
            ) != Some(Scalar::NonFinite),
{
    let (args, kvw) = (b1_args(s), b1_v_kv_write(0, 2));
    assert forall|pt: Point| #[trigger] point_ok(m, args, kvw, pt) implies pt.len() == 3 && pt[0]
        == 0 && pt[1] == 0 && 0 <= pt[2] < 2 && view_scalar(b1_codecs(), m, args, kvw, pt) == Some(
        Scalar::Finite(t[pt[2]]),
    ) by {
        lemma_b1_kv_write_point(m, args, 0, 2, pt);
        lemma_b1_pt3_eq(pt, seq![0int, 0int, pt[2]]);
        lemma_b1_kvw_scalar(m, s, pt[2], Scalar::Finite(t[pt[2]]));
    }
}

// ---------------------------------------------------------------- The index terms of the KV views
/// The KV read view's window index (member `pt[1]`), named so no ensures carries its sequence
/// literal.
#[verifier::opaque]
pub open spec fn b1_win_idx() -> Linear {
    lin(0, seq![(1int, dim(1))])
}

/// On the KV read box at step `s`, the window index is defined and below `1 + pos <= 2`.
pub proof fn lemma_b1_window_idx(s: nat, pt: Point)
    requires
        in_box(b1_args(s), pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds),
    ensures
        eval_linear(b1_args(s), pt, b1_win_idx()) == Some(pt[1]),
        0 <= pt[1] < 2,
        0 <= eval_linear(b1_args(s), pt, b1_win_idx())->Some_0 < 64,
{
    reveal_with_fuel(sum_terms, 2);
    reveal(b1_win_idx);
    let args = b1_args(s);
    lemma_b1_args(s);
    lemma_b1_pos_eval_lin(s, pt);
    lemma_b1_v_kv_read(0, 2);
    let bd = lin(1, seq![(1int, Var::Param(b1_p_pos()))]);
    assert(b1_v_kv_read(0, 2).bounds[1] == bd);
    assert(bd.terms.len() == 1 && bd.stride_terms.len() == 0);
    assert(sum_terms(args, pt, bd.terms, 1) == Some(b1_pos(s)));
    assert(eval_linear(args, pt, bd) == Some(1 + b1_pos(s)));
    assert(pt.len() == 3);
    assert(0 <= pt[1] < 1 + b1_pos(s));
    let idx = b1_win_idx();
    assert(idx.terms.len() == 1 && idx.stride_terms.len() == 0);
    assert(idx.terms[0].0 == 1int && idx.terms[0].1 == Var::Dim(DimId(1)));
    assert(var_val(args, pt, idx.terms[0].1) == Some(pt[1]));
    assert(sum_terms(args, pt, idx.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, idx.terms, 1) == Some(pt[1]));
    assert(sum_strides(args, pt, idx.stride_terms, 0) == Some(0int));
}

pub proof fn lemma_b1_win_idx_def()
    ensures
        b1_win_idx() == lin(0, seq![(1int, dim(1))]),
{
    reveal(b1_win_idx);
}

/// The position term, as a linear term, evaluates at step `s` to the step's position, 0 or 1.
pub proof fn lemma_b1_pos_eval_lin(s: nat, pt: Point)
    ensures
        eval_linear(b1_args(s), pt, b1_pos_lin()) == Some(b1_pos(s)),
        0 <= b1_pos(s) <= 1,
{
    reveal_with_fuel(sum_terms, 2);
    lemma_b1_args(s);
}

/// A dense vector port and output view: one member of `len` elements, a point at every element.
pub proof fn lemma_b1_vec_shape(m: Mem, args: Args, b: BufferId, len: nat, i: int, j: int)
    ensures
        members_defined(m, args, b1_port(b1_v_vec(b, len)), i),
        member_count(m, args, b1_port(b1_v_vec(b, len)), i) == 1,
        member_len_defined(args, b1_v_vec(b, len), i, j),
        member_len(args, b1_v_vec(b, len), i, j) == len,
        b1_v_vec(b, len).bounds.len() == 3,
        eval_linear(args, Seq::empty(), b1_v_vec(b, len).bounds[0]) == Some(1int),
        eval_linear(args, seq![i], b1_v_vec(b, len).bounds[1]) == Some(1int),
        forall|e: int| 0 <= e < len ==> #[trigger] has_point(m, args, b1_v_vec(b, len), 0, 0, e),
{
    lemma_no_pin();
    lemma_b1_v_vec(b, len);
    let v = b1_v_vec(b, len);
    assert(v.bounds[0] == b1_konst(1) && v.bounds[1] == b1_konst(1) && v.bounds[2] == b1_konst(
        len as int,
    ));
    lemma_b1_const_eval(m, args, seq![i, j], len as int);
    lemma_b1_const_eval(m, args, Seq::empty(), 1);
    lemma_b1_const_eval(m, args, seq![i], 1);
    assert forall|e: int| 0 <= e < len implies #[trigger] has_point(m, args, v, 0, 0, e) by {
        let pt = seq![0int, 0int, e];
        lemma_b1_vec_point(m, args, b, len, pt);
        assert(at_ije(m, args, v, 0, 0, e, pt));
    }
}

} // verus!
