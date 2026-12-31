//! `plan_accesses_safe` for the miniature: two events that the plan leaves unordered never touch
//! each other's bytes, at any arguments the frame admits. Every event's bytes lie in the buffers of
//! a small table (`reads_buf`, `writes_buf`; index words in the page-table row), every buffer has
//! 256 bytes of its own (`bind_paged::buffers_ok`), and the tables of unordered events have no
//! written buffer in common (`lemma_unordered_apart`).
#[cfg(verus_keep_ghost)]
use crate::bindings::*;
#[cfg(verus_keep_ghost)]
use crate::bind_paged::*;
#[cfg(verus_keep_ghost)]
use crate::contracts_table_copy_head::*;
#[cfg(verus_keep_ghost)]
use crate::optimized_graph::*;
#[cfg(verus_keep_ghost)]
use crate::bind_dense::*;
#[cfg(verus_keep_ghost)]
use crate::chains::*;
#[cfg(verus_keep_ghost)]
use crate::contracts::*;
#[cfg(verus_keep_ghost)]
use crate::dense::*;
#[cfg(verus_keep_ghost)]
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::terms::{aff, dim, lin};
#[cfg(verus_keep_ghost)]
use crate::unit::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
pub use crate::conflict_rules::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The buffers of each event
/// Event `j` of contract `n` reads buffer `b`.
#[verifier::opaque]
pub open spec fn reads_buf(n: nat, j: int, b: BufferId) -> bool {
    if n == 0 {
        false
    } else if n == 1 {
        b == b1_b_tok(0) || b == b1_b_w_norm(0)
    } else if n == 2 {
        b == b1_b_tok(1) || b == b1_b_w_norm(1)
    } else if n == 3 {
        b == b1_b_x(0) || b == b1_b_w_attn(0) || b == b1_b_pt(0)
    } else if n == 4 {
        b == b1_b_x(1) || b == b1_b_table(1)
    } else if n == 5 {
        b == b1_b_q(1)
    } else if n == 6 {
        if j == 0 {
            b == b1_b_q(0) || b == b1_b_kv(0) || b == b1_b_pt(0)
        } else {
            b == b1_b_scr(0)
        }
    } else if n == 7 {
        b == b1_b_tok(0) || b == b1_b_att(0)
    } else if n == 8 {
        b == b1_b_act(0)
    } else if n == 9 {
        b == b1_b_act(0) || b == b1_b_w_mlp(0)
    } else if n == 10 {
        b == b1_b_act(1) || b == b1_b_w_mlp(1)
    } else if n == 11 {
        b == b1_b_ar(0) || b == b1_b_ar(1)
    } else if n == 12 {
        b == b1_b_ar(0) || b == b1_b_w_head(0)
    } else if n == 13 {
        b == b1_b_log(0)
    } else if n == 14 {
        b == b1_b_prefix()
    } else if n == 15 {
        b == b1_b_next(0)
    } else {
        b == b1_b_next_host()
    }
}

/// Event `j` of contract `n` writes buffer `b`.
#[verifier::opaque]
pub open spec fn writes_buf(n: nat, j: int, b: BufferId) -> bool {
    if n == 0 {
        b == b1_b_table(1)
    } else if n == 1 {
        b == b1_b_x(0)
    } else if n == 2 {
        b == b1_b_x(1)
    } else if n == 3 {
        b == b1_b_kv(0)
    } else if n == 4 {
        b == b1_b_q(1)
    } else if n == 5 {
        b == b1_b_q(0)
    } else if n == 6 {
        if j == 0 {
            b == b1_b_scr(0)
        } else {
            b == b1_b_att(0)
        }
    } else if n == 7 {
        b == b1_b_act(0)
    } else if n == 8 {
        b == b1_b_act(1)
    } else if n == 9 {
        b == b1_b_ar(0)
    } else if n == 10 {
        b == b1_b_ar(1)
    } else if n == 11 {
        b == b1_b_ar(0) || b == b1_b_ar(1)
    } else if n == 12 {
        b == b1_b_log(0)
    } else if n == 13 {
        b == b1_b_next(0)
    } else if n == 14 {
        b == b1_b_pt(0)
    } else if n == 15 {
        b == b1_b_next_host()
    } else {
        false
    }
}

/// Event `j` of contract `n` cites the page-table row in an integer fact or as an index word.
pub open spec fn cites_table(n: nat, j: int) -> bool {
    n == 3 || n == 6 && j == 0 || n == 14
}

/// Event `j` of contract `n` cites buffer `b` in an integer fact or as an index word: the
/// page-table row, or the prefix's page word.
pub open spec fn cites_buf(n: nat, j: int, b: BufferId) -> bool {
    cites_table(n, j) && b == b1_b_pt(0) || n == 14 && b == b1_b_prefix()
}

/// The bytes of the buffers that `p` picks.
#[verifier::opaque]
pub open spec fn rooms(args: Args, p: spec_fn(BufferId) -> bool) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|b: BufferId| b.0 < b1_nbuf() && p(b) && #[trigger] room(args, b).contains(x),
    )
}

/// Two choices with no buffer in common have no byte in common.
pub proof fn lemma_rooms_apart(
    args: Args,
    p: spec_fn(BufferId) -> bool,
    r: spec_fn(BufferId) -> bool,
)
    requires
        buffers_ok(args),
        forall|b: BufferId| !(#[trigger] p(b) && r(b)),
    ensures
        rooms(args, p).disjoint(rooms(args, r)),
{
    reveal(buffers_ok);
    reveal(rooms);
    assert forall|x: Addr| #[trigger] rooms(args, p).contains(x) implies !rooms(args, r).contains(
        x,
    ) by {
        let b = choose|b: BufferId| b.0 < b1_nbuf() && p(b) && #[trigger] room(args, b).contains(x);
        if rooms(args, r).contains(x) {
            let c = choose|c: BufferId|
                c.0 < b1_nbuf() && r(c) && #[trigger] room(args, c).contains(x);
            assert(b != c);
            assert(room(args, b).disjoint(room(args, c)));
        }
    }
}

// ---------------------------------------------------------------- One view
/// The page-table row.
pub open spec fn table_buf() -> spec_fn(BufferId) -> bool {
    |b: BufferId| b == b1_b_pt(0)
}

/// Reading through `v`, its index words included, stays in the buffers of `p`, and `v` is defined.
#[verifier::opaque]
pub open spec fn read_in(m: Mem, args: Args, v: View, p: spec_fn(BufferId) -> bool) -> bool {
    view_footprint(m, args, v).subset_of(rooms(args, p)) && view_defined(m, args, v)
}

/// Writing through `v` stays in the buffers of `p`, and `v` is defined.
#[verifier::opaque]
pub open spec fn write_in(m: Mem, args: Args, v: View, p: spec_fn(BufferId) -> bool) -> bool {
    view_write_bytes(m, args, v).subset_of(rooms(args, p)) && view_defined(m, args, v)
}

/// `s` lies in buffer `b`, which `p` picks.
proof fn lemma_in_rooms(args: Args, s: ISet<Addr>, b: BufferId, p: spec_fn(BufferId) -> bool)
    requires
        s.subset_of(room(args, b)),
        b.0 < b1_nbuf(),
        p(b),
    ensures
        s.subset_of(rooms(args, p)),
{
    reveal(rooms);
    assert forall|x: Addr| s.contains(x) implies rooms(args, p).contains(x) by {
        assert(room(args, b).contains(x));
    }
}

/// A dense vector's cells stay in its buffer.
proof fn lemma_vec_bytes(m: Mem, args: Args, b: BufferId, len: nat, pt: Point)
    requires
        buffers_ok(args),
        b.0 < b1_nbuf(),
        len <= 4,
        in_box(args, pt, 3, b1_v_vec(b, len).bounds),
    ensures
        cells_bytes(m, args, pt, b1_v_vec(b, len).cells).subset_of(room(args, b)),
        cells_bytes(m, args, pt, b1_v_vec(b, len).write_units).subset_of(room(args, b)),
{
    reveal(based);
    reveal(buffers_ok);
    let v = b1_v_vec(b, len);
    lemma_vec_dense(b, len);
    lemma_b1_v_vec(b, len);
    assert(args.base.contains_key(b));
    lemma_konst(args, Seq::empty(), 1);
    lemma_box(m, args, v, konst(1), len, pt);
    lemma_dense_bytes(m, args, v, len, pt);
    assert(cell_bytes(m, args, pt, b1_cell(b)).subset_of(room(args, b)));
}

/// A dense vector, read or written.
pub proof fn lemma_vec_in(m: Mem, args: Args, b: BufferId, len: nat, p: spec_fn(BufferId) -> bool)
    requires
        buffers_ok(args),
        b.0 < b1_nbuf(),
        len <= 4,
        p(b),
    ensures
        read_in(m, args, b1_v_vec(b, len), p),
        write_in(m, args, b1_v_vec(b, len), p),
{
    reveal(based);
    reveal(buffers_ok);
    let v = b1_v_vec(b, len);
    reveal(read_in);
    reveal(write_in);
    lemma_vec_dense(b, len);
    lemma_vec_words(args, b, len);
    assert(v.rank == 3 && v.guards.len() == 0 && based(args, v)) by {
        lemma_b1_v_vec(b, len);
        assert(args.base.contains_key(b));
    }
    lemma_dense_defined(m, args, v, len);
    assert(view_footprint(m, args, v).subset_of(room(args, b))) by {
        assert forall|x: Addr| #[trigger] view_footprint(m, args, v).contains(x) implies room(
            args,
            b,
        ).contains(x) by {
            lemma_footprint_split(m, args, v, x);
            if !view_index_words(args, v).contains(x) {
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, v.rank, v.bounds) && cells_bytes(
                        m,
                        args,
                        pt,
                        v.cells,
                    ).contains(x);
                lemma_vec_bytes(m, args, b, len, pt);
            }
        }
    }
    assert(view_write_bytes(m, args, v).subset_of(room(args, b))) by {
        assert forall|x: Addr| #[trigger] view_write_bytes(m, args, v).contains(x) implies room(
            args,
            b,
        ).contains(x) by {
            let pt = choose|pt: Point| #[trigger]
                point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
            lemma_vec_bytes(m, args, b, len, pt);
        }
    }
    lemma_in_rooms(args, view_footprint(m, args, v), b, p);
    lemma_in_rooms(args, view_write_bytes(m, args, v), b, p);
}

/// A byte of a view's footprint is an index word's or a cell's.
proof fn lemma_footprint_split(m: Mem, args: Args, v: View, x: Addr)
    requires
        view_footprint(m, args, v).contains(x),
    ensures
        view_index_words(args, v).contains(x) || exists|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && cells_bytes(m, args, pt, v.cells).contains(x),
{
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
            || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
            args,
            pt,
            v.write_units,
        ).contains(x) || (guards_hold(m, args, pt, v.guards) && cells_bytes(
            m,
            args,
            pt,
            v.cells,
        ).contains(x)));
    assert(in_box(args, pt, v.rank, v.bounds));
}

/// The KV write.
proof fn lemma_kv_write_in(m: Mem, args: Args, p: spec_fn(BufferId) -> bool)
    requires
        buffers_ok(args),
        pages_ok(m, args),
        p(b1_b_kv(0)),
    ensures
        write_in(m, args, b1_v_kv_write(0, 2), p),
{
    reveal(write_in);
    lemma_kv_writes(m, args);
    lemma_kv_defined(m, args);
    lemma_in_rooms(args, view_write_bytes(m, args, b1_v_kv_write(0, 2)), b1_b_kv(0), p);
}

/// The KV window's cell at a point: in the pool.
proof fn lemma_window_cell(m: Mem, args: Args, pt: Point)
    requires
        buffers_ok(args),
        pages_ok(m, args),
        in_box(args, pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds),
    ensures
        cell_addr(m, args, pt, b1_kv_cell(0, lin(0, seq![(1int, dim(1))]))) is Some,
        cell_bytes(m, args, pt, b1_kv_cell(0, lin(0, seq![(1int, dim(1))]))).subset_of(
            room(args, b1_b_kv(0)),
        ),
        pt.len() == 3,
{
    reveal(index_ok);
    reveal(pages_ok);
    let idx = lin(0, seq![(1int, dim(1))]);
    lemma_kv_read_view(args);
    lemma_box(m, args, b1_v_kv_read(0, 2), window(), 2, pt);
    let i = eval_linear(args, pt, idx)->Some_0;
    assert(eval_linear(args, pt, idx) is Some && 0 <= i <= args.ints[b1_p_pos()]);
    lemma_kv_addr(m, args, pt, idx, i);
    assert(page(m, args, i) is Some);
}

/// The KV window.
proof fn lemma_kv_read_in(m: Mem, args: Args, p: spec_fn(BufferId) -> bool)
    requires
        buffers_ok(args),
        pages_ok(m, args),
        p(b1_b_kv(0)) && p(b1_b_pt(0)),
    ensures
        read_in(m, args, b1_v_kv_read(0, 2), p),
{
    let v = b1_v_kv_read(0, 2);
    let idx = lin(0, seq![(1int, dim(1))]);
    reveal(read_in);
    lemma_kv_read_view(args);
    lemma_paged_words(args, v, idx);
    lemma_in_rooms(args, view_index_words(args, v), b1_b_pt(0), p);
    lemma_in_rooms(args, room(args, b1_b_kv(0)), b1_b_kv(0), p);
    assert(v.cells == seq![b1_kv_cell(0, idx)] && v.write_units == seq![b1_kv_cell(0, idx)]
        && v.lane == konst(0)) by {
        reveal(paged);
    }
    assert forall|x: Addr| #[trigger] view_footprint(m, args, v).contains(x) implies rooms(
        args,
        p,
    ).contains(x) by {
        lemma_footprint_split(m, args, v, x);
        if !view_index_words(args, v).contains(x) {
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, v.rank, v.bounds) && cells_bytes(m, args, pt, v.cells).contains(x);
            lemma_window_cell(m, args, pt);
        }
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies {
        &&& guards_defined(m, args, pt, v.guards)
        &&& eval_linear(args, pt, v.lane) is Some
        &&& forall|k: int|
            0 <= k < v.cells.len() ==> (#[trigger] cell_addr(m, args, pt, v.cells[k])) is Some
        &&& forall|k: int|
            0 <= k < v.write_units.len() ==> (#[trigger] cell_addr(
                m,
                args,
                pt,
                v.write_units[k],
            )) is Some
    } by {
        lemma_window_cell(m, args, pt);
        lemma_konst(args, pt, 0);
    }
}

/// The page-table row's cell at a point: four bytes at `4 * pt[0]`.
proof fn lemma_table_cell(m: Mem, args: Args, pt: Point)
    requires
        buffers_ok(args),
        in_box(args, pt, 1, b1_v_pt(0).bounds),
    ensures
        cell_addr(m, args, pt, b1_pt_cell(0)) is Some,
        cell_bytes(m, args, pt, b1_pt_cell(0)).subset_of(room(args, b1_b_pt(0))),
{
    reveal(buffers_ok);
    reveal(b1_v_pt);
    lemma_pos(args, pt, 1);
    assert(eval_linear(args, pt, b1_v_pt(0).bounds[0]) == Some(1 + args.ints[b1_p_pos()]));
    let o = b1_pt_cell(0).offset;
    assert(o.linear.terms[0] == (4int, dim(0)));
    assert(sum_terms(args, pt, o.linear.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, o.linear.terms, 1) == Some(0 + 4 * pt[0]));
    assert(sum_strides(args, pt, o.linear.stride_terms, 0) == Some(0int));
    assert(sum_words(m, args, pt, o.words, 0) == Some(0int));
    assert(args.base.contains_key(b1_b_pt(0)));
}

/// The page-table row, read or written.
pub proof fn lemma_table_in(m: Mem, args: Args, p: spec_fn(BufferId) -> bool)
    requires
        buffers_ok(args),
        p(b1_b_pt(0)),
    ensures
        read_in(m, args, b1_v_pt(0), p),
        write_in(m, args, b1_v_pt(0), p),
        view_index_words(args, b1_v_pt(0)) == ISet::<Addr>::empty(),
{
    let v = b1_v_pt(0);
    reveal(read_in);
    reveal(write_in);
    assert(v.rank == 1 && v.guards.len() == 0 && v.cells == seq![b1_pt_cell(0)] && v.write_units
        == seq![b1_pt_cell(0)] && v.lane == konst(0)) by {
        reveal(b1_v_pt);
    }
    lemma_in_rooms(args, room(args, b1_b_pt(0)), b1_b_pt(0), p);
    assert(view_index_words(args, v) =~= ISet::<Addr>::empty()) by {
        assert(b1_pt_cell(0).offset.words.len() == 0);
        assert(forall|c: int|
            0 <= c < v.cells.len() ==> (#[trigger] v.cells[c]).offset.words.len() == 0);
        assert(forall|c: int|
            0 <= c < v.write_units.len() ==> (#[trigger] v.write_units[c]).offset.words.len() == 0);
    }
    assert forall|x: Addr| #[trigger] view_footprint(m, args, v).contains(x) implies rooms(
        args,
        p,
    ).contains(x) by {
        lemma_footprint_split(m, args, v, x);
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && cells_bytes(m, args, pt, v.cells).contains(x);
        lemma_table_cell(m, args, pt);
    }
    assert forall|x: Addr| #[trigger] view_write_bytes(m, args, v).contains(x) implies rooms(
        args,
        p,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
        lemma_table_cell(m, args, pt);
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies {
        &&& guards_defined(m, args, pt, v.guards)
        &&& eval_linear(args, pt, v.lane) is Some
        &&& forall|k: int|
            0 <= k < v.cells.len() ==> (#[trigger] cell_addr(m, args, pt, v.cells[k])) is Some
        &&& forall|k: int|
            0 <= k < v.write_units.len() ==> (#[trigger] cell_addr(
                m,
                args,
                pt,
                v.write_units[k],
            )) is Some
    } by {
        lemma_table_cell(m, args, pt);
        lemma_konst(args, pt, 0);
    }
}

// ---------------------------------------------------------------- Integer facts
/// A fact without guards that loads one word of the page-table row, entry 0 or 1, cites only that
/// row.
proof fn lemma_fact_in(m: Mem, args: Args, rank: nat, bounds: Seq<Linear>, c: Affine, idx: Linear)
    requires
        buffers_ok(args),
        c.words.len() == 1 && c.words[0].1 == b1_pt_word(0, idx),
        forall|pt: Point| #[trigger]
            in_box(args, pt, rank, bounds) ==> (eval_linear(args, pt, idx) matches Some(i) && 0 <= i
                <= 1),
    ensures
        footprint(
            m,
            args,
            MemAssert::AllHold { rank, bounds, guards: Seq::empty(), conclusion: c },
        ).subset_of(room(args, b1_b_pt(0))),
{
    let a = MemAssert::AllHold { rank, bounds, guards: Seq::empty(), conclusion: c };
    assert(a->AllHold_rank == rank && a->AllHold_bounds == bounds && a->AllHold_guards == Seq::<
        Affine,
    >::empty() && a->AllHold_conclusion == c);
    assert forall|x: Addr| #[trigger] footprint(m, args, a).contains(x) implies room(
        args,
        b1_b_pt(0),
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, rank, bounds) && (guards_reads(args, pt, Seq::empty()).contains(x) || (
            guards_hold(m, args, pt, Seq::empty()) && affine_reads(args, pt, c).contains(x)));
        assert(affine_reads(args, pt, c).contains(x));
        lemma_entry(m, args, pt, idx, eval_linear(args, pt, idx)->Some_0);
        assert(word_bytes(args, pt, b1_pt_word(0, idx)).contains(x));
    }
}

/// The miniature's three facts about the page-table row cite only that row.
proof fn lemma_facts_in(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        footprint(m, args, b1_pt_in_range(0)).subset_of(room(args, b1_b_pt(0))),
        footprint(m, args, b1_pt_prefix_zero(0)).subset_of(room(args, b1_b_pt(0))),
        footprint(m, args, b1_pt_tail_nonzero(0)).subset_of(room(args, b1_b_pt(0))),
{
    reveal(buffers_ok);
    reveal(b1_pt_in_range);
    reveal(b1_pt_prefix_zero);
    reveal(b1_pt_tail_nonzero);
    let d0 = lin(0, seq![(1int, dim(0))]);
    let b1 = seq![lin(1, seq![(1int, Var::Param(b1_p_pos()))])];
    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, b1) implies (eval_linear(
        args,
        pt,
        d0,
    ) matches Some(i) && 0 <= i <= 1) by {
        lemma_pos(args, pt, 1);
        lemma_dim(args, pt, 0);
        assert(eval_linear(args, pt, b1[0]) == Some(1 + args.ints[b1_p_pos()]));
    }
    lemma_fact_in(
        m,
        args,
        1,
        b1,
        aff(b1_konst(b1_npage() as int - 1), seq![(-1int, b1_pt_word(0, d0))]),
        d0,
    );
    assert forall|pt: Point| #[trigger] in_box(args, pt, 0, Seq::empty()) implies (eval_linear(
        args,
        pt,
        b1_konst(0),
    ) matches Some(i) && 0 <= i <= 1) by {
        lemma_konst(args, pt, 0);
        assert(b1_konst(0) == konst(0));
    }
    lemma_fact_in(
        m,
        args,
        0,
        Seq::empty(),
        aff(b1_konst(0), seq![(-1int, b1_pt_word(0, b1_konst(0)))]),
        b1_konst(0),
    );
    let d1 = lin(1, seq![(1int, dim(0))]);
    let b0 = seq![lin(0, seq![(1int, Var::Param(b1_p_pos()))])];
    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, b0) implies (eval_linear(
        args,
        pt,
        d1,
    ) matches Some(i) && 0 <= i <= 1) by {
        lemma_pos(args, pt, 0);
        assert(eval_linear(args, pt, b0[0]) == Some(args.ints[b1_p_pos()]));
        assert(d1.terms[0] == (1int, dim(0)));
        assert(sum_terms(args, pt, d1.terms, 0) == Some(0int));
        assert(sum_terms(args, pt, d1.terms, 1) == Some(0 + 1 * pt[0]));
        assert(sum_strides(args, pt, d1.stride_terms, 0) == Some(0int));
    }
    lemma_fact_in(m, args, 1, b0, aff(b1_konst(-1), seq![(1int, b1_pt_word(0, d1))]), d1);
}

// ---------------------------------------------------------------- Events
/// The buffers that event `j` of contract `n` reads.
pub open spec fn read_bufs(n: nat, j: int) -> spec_fn(BufferId) -> bool {
    |b: BufferId| reads_buf(n, j, b)
}

/// The buffers it writes.
pub open spec fn written_bufs(n: nat, j: int) -> spec_fn(BufferId) -> bool {
    |b: BufferId| writes_buf(n, j, b)
}

/// The page-table row and the prefix's page word, if the event cites them.
pub open spec fn cited_bufs(n: nat, j: int) -> spec_fn(BufferId) -> bool {
    |b: BufferId| cites_buf(n, j, b)
}

/// Every view of the event is defined and stays in the event's buffers.
#[verifier::opaque]
pub open spec fn event_in(n: nat, j: int, m: Mem, args: Args) -> bool {
    let e = b1_contract_of(n).events[j];
    &&& forall|k: int|
        0 <= k < e.reads.len() ==> read_in(m, args, #[trigger] e.reads[k], read_bufs(n, j))
    &&& forall|k: int|
        0 <= k < e.writes.len() ==> write_in(m, args, #[trigger] e.writes[k], written_bufs(n, j))
}

/// The event's integer facts and index words are in the page-table row and the prefix's page word,
/// if it cites them, and nowhere otherwise.
#[verifier::opaque]
pub open spec fn tables_in(n: nat, j: int, m: Mem, args: Args) -> bool {
    let e = b1_contract_of(n).events[j];
    &&& forall|k: int|
        0 <= k < e.int_pre.len() ==> footprint(m, args, #[trigger] e.int_pre[k]).subset_of(
            rooms(args, cited_bufs(n, j)),
        )
    &&& forall|k: int|
        0 <= k < e.int_post.len() ==> footprint(m, args, #[trigger] e.int_post[k]).subset_of(
            rooms(args, cited_bufs(n, j)),
        )
    &&& forall|k: int|
        0 <= k < e.reads.len() ==> view_index_words(args, #[trigger] e.reads[k]).subset_of(
            rooms(args, cited_bufs(n, j)),
        )
    &&& forall|k: int|
        0 <= k < e.writes.len() ==> view_index_words(args, #[trigger] e.writes[k]).subset_of(
            rooms(args, cited_bufs(n, j)),
        )
}

/// Contracts with n < 5.
proof fn lemma_count_low(n: nat)
    requires
        n < 5,
    ensures
        b1_contract_of(n).events.len() == 1,
{
    reveal(b1_contract_of);
    reveal(b1_k_table);
    reveal(b1_k_norm);
    reveal(b1_k_kv);
    reveal(b1_k_q);
}

/// Contracts with n == 5 || 7 <= n < 11.
proof fn lemma_count_mid(n: nat)
    requires
        n == 5 || 7 <= n < 11,
    ensures
        b1_contract_of(n).events.len() == 1,
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_k_copy_q);
    reveal(b1_k_fused);
    reveal(b1_k_copy_act);
    reveal(b1_k_mlp_part);
}

/// Contracts with 11 <= n < 17.
proof fn lemma_count_high(n: nat)
    requires
        11 <= n < 17,
    ensures
        b1_contract_of(n).events.len() == 1,
{
    reveal(b1_contract_of);
    reveal(b1_k_allreduce);
    reveal(b1_k_logits);
    reveal(b1_k_next);
    reveal(b1_k_pt);
    reveal(b1_k_readback);
    reveal(b1_k_host_read);
}

/// Contracts with n == 6.
proof fn lemma_count_attn(n: nat)
    requires
        n == 6,
    ensures
        b1_contract_of(n).events.len() == 2 && b1_contract_of(n).events[1].preds == seq![
            EventId(0),
        ],
{
    reveal(b1_contract_of);
    reveal(b1_k_attn);
}

/// Every contract has one event, but the attention, whose second launch follows its first.
pub proof fn lemma_event_count(n: nat)
    requires
        n < 17,
    ensures
        n != 6 ==> b1_contract_of(n).events.len() == 1,
        n == 6 ==> b1_contract_of(n).events.len() == 2 && b1_contract_of(n).events[1].preds == seq![
            EventId(0),
        ],
{
    if n < 5 {
        lemma_count_low(n);
    } else if n == 6 {
        lemma_count_attn(n);
    } else if n < 11 {
        lemma_count_mid(n);
    } else {
        lemma_count_high(n);
    }
}

/// Contract 0: dense vectors only.
proof fn lemma_views_of_contract_0(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(0).events.len() == 1,
        event_in(0, 0, m, args),
        tables_in(0, 0, m, args),
{
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_table);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(0).events[0];
    lemma_vec_words(args, b1_b_table(1), 2);
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(0, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_table(1), 2, written_bufs(0, 0));
    }
}

/// Contract 1: dense vectors only.
proof fn lemma_views_of_contract_1(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(1).events.len() == 1,
        event_in(1, 0, m, args),
        tables_in(1, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_norm);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(1).events[0];
    lemma_vec_words(args, b1_b_tok(0), 2);
    lemma_vec_words(args, b1_b_w_norm(0), 2);
    lemma_vec_words(args, b1_b_x(0), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(1, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_tok(0), 2, read_bufs(1, 0));
        } else {
            lemma_vec_in(m, args, b1_b_w_norm(0), 2, read_bufs(1, 0));
        }
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(1, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_x(0), 2, written_bufs(1, 0));
    }
}

/// Contract 2: dense vectors only.
proof fn lemma_views_of_contract_2(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(2).events.len() == 1,
        event_in(2, 0, m, args),
        tables_in(2, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_norm);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(2).events[0];
    lemma_vec_words(args, b1_b_tok(1), 2);
    lemma_vec_words(args, b1_b_w_norm(1), 2);
    lemma_vec_words(args, b1_b_x(1), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(2, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_tok(1), 2, read_bufs(2, 0));
        } else {
            lemma_vec_in(m, args, b1_b_w_norm(1), 2, read_bufs(2, 0));
        }
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(2, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_x(1), 2, written_bufs(2, 0));
    }
}

/// Contract 4: dense vectors only.
proof fn lemma_views_of_contract_4(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(4).events.len() == 1,
        event_in(4, 0, m, args),
        tables_in(4, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_q);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(4).events[0];
    lemma_vec_words(args, b1_b_x(1), 2);
    lemma_vec_words(args, b1_b_table(1), 2);
    lemma_vec_words(args, b1_b_q(1), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(4, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_x(1), 2, read_bufs(4, 0));
        } else {
            lemma_vec_in(m, args, b1_b_table(1), 2, read_bufs(4, 0));
        }
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(4, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_q(1), 2, written_bufs(4, 0));
    }
}

/// Contract 5: dense vectors only.
proof fn lemma_views_of_contract_5(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(5).events.len() == 1,
        event_in(5, 0, m, args),
        tables_in(5, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_k_copy_q);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(5).events[0];
    lemma_vec_words(args, b1_b_q(1), 2);
    lemma_vec_words(args, b1_b_q(0), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(5, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_q(1), 2, read_bufs(5, 0));
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(5, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_q(0), 2, written_bufs(5, 0));
    }
}

/// Contract 7: dense vectors only.
proof fn lemma_views_of_contract_7(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(7).events.len() == 1,
        event_in(7, 0, m, args),
        tables_in(7, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_fused);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(7).events[0];
    lemma_vec_words(args, b1_b_tok(0), 2);
    lemma_vec_words(args, b1_b_att(0), 2);
    lemma_vec_words(args, b1_b_act(0), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(7, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_tok(0), 2, read_bufs(7, 0));
        } else {
            lemma_vec_in(m, args, b1_b_att(0), 2, read_bufs(7, 0));
        }
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(7, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_act(0), 2, written_bufs(7, 0));
    }
}

/// Contract 8: dense vectors only.
proof fn lemma_views_of_contract_8(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(8).events.len() == 1,
        event_in(8, 0, m, args),
        tables_in(8, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_k_copy_act);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(8).events[0];
    lemma_vec_words(args, b1_b_act(0), 2);
    lemma_vec_words(args, b1_b_act(1), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(8, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_act(0), 2, read_bufs(8, 0));
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(8, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_act(1), 2, written_bufs(8, 0));
    }
}

/// Contract 9: dense vectors only.
proof fn lemma_views_of_contract_9(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(9).events.len() == 1,
        event_in(9, 0, m, args),
        tables_in(9, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_mlp_part);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(9).events[0];
    lemma_vec_words(args, b1_b_act(0), 2);
    lemma_vec_words(args, b1_b_w_mlp(0), 4);
    lemma_vec_words(args, b1_b_ar(0), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(9, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_act(0), 2, read_bufs(9, 0));
        } else {
            lemma_vec_in(m, args, b1_b_w_mlp(0), 4, read_bufs(9, 0));
        }
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(9, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_ar(0), 2, written_bufs(9, 0));
    }
}

/// Contract 10: dense vectors only.
proof fn lemma_views_of_contract_10(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(10).events.len() == 1,
        event_in(10, 0, m, args),
        tables_in(10, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_mlp_part);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(10).events[0];
    lemma_vec_words(args, b1_b_act(1), 2);
    lemma_vec_words(args, b1_b_w_mlp(1), 4);
    lemma_vec_words(args, b1_b_ar(1), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(10, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_act(1), 2, read_bufs(10, 0));
        } else {
            lemma_vec_in(m, args, b1_b_w_mlp(1), 4, read_bufs(10, 0));
        }
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(10, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_ar(1), 2, written_bufs(10, 0));
    }
}

/// Contract 11: dense vectors only.
proof fn lemma_views_of_contract_11(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(11).events.len() == 1,
        event_in(11, 0, m, args),
        tables_in(11, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_allreduce);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(11).events[0];
    lemma_vec_words(args, b1_b_ar(0), 2);
    lemma_vec_words(args, b1_b_ar(1), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(11, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_ar(0), 2, read_bufs(11, 0));
        } else {
            lemma_vec_in(m, args, b1_b_ar(1), 2, read_bufs(11, 0));
        }
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(11, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_ar(0), 2, written_bufs(11, 0));
        } else {
            lemma_vec_in(m, args, b1_b_ar(1), 2, written_bufs(11, 0));
        }
    }
}

/// Contract 12: dense vectors only.
proof fn lemma_views_of_contract_12(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(12).events.len() == 1,
        event_in(12, 0, m, args),
        tables_in(12, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_logits);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(12).events[0];
    lemma_vec_words(args, b1_b_ar(0), 2);
    lemma_vec_words(args, b1_b_w_head(0), 4);
    lemma_vec_words(args, b1_b_log(0), 2);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(12, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_ar(0), 2, read_bufs(12, 0));
        } else {
            lemma_vec_in(m, args, b1_b_w_head(0), 4, read_bufs(12, 0));
        }
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(12, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_log(0), 2, written_bufs(12, 0));
    }
}

/// Contract 13: dense vectors only.
proof fn lemma_views_of_contract_13(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(13).events.len() == 1,
        event_in(13, 0, m, args),
        tables_in(13, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_next);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(13).events[0];
    lemma_vec_words(args, b1_b_log(0), 2);
    lemma_vec_words(args, b1_b_next(0), 1);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(13, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_log(0), 2, read_bufs(13, 0));
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(13, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_next(0), 1, written_bufs(13, 0));
    }
}

/// Contract 15, the readback: one token to the host.
proof fn lemma_views_of_contract_15(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(15).events.len() == 1,
        event_in(15, 0, m, args),
        tables_in(15, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_readback);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(15).events[0];
    lemma_vec_words(args, b1_b_next(0), 1);
    lemma_vec_words(args, b1_b_next_host(), 1);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(15, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_next(0), 1, read_bufs(15, 0));
    }
    assert forall|k: int| 0 <= k < e.writes.len() implies write_in(
        m,
        args,
        #[trigger] e.writes[k],
        written_bufs(15, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_next_host(), 1, written_bufs(15, 0));
    }
}

/// Contract 16, the host's read of the token: it writes nothing.
proof fn lemma_views_of_contract_16(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(16).events.len() == 1,
        event_in(16, 0, m, args),
        tables_in(16, 0, m, args),
{
    reveal(reads_buf);
    reveal(b1_contract_of);
    reveal(b1_k_host_read);
    reveal(event_in);
    reveal(tables_in);
    let e = b1_contract_of(16).events[0];
    lemma_vec_words(args, b1_b_next_host(), 1);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(16, 0),
    ) by {
        lemma_vec_in(m, args, b1_b_next_host(), 1, read_bufs(16, 0));
    }
}

/// The KV write's views.
proof fn lemma_views_of_contract_3(m: Mem, args: Args)
    requires
        buffers_ok(args),
        ints_hold(b1_contract_of(3).events[0].int_pre, m, args),
    ensures
        event_in(3, 0, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_kv);
    reveal(event_in);
    let e = b1_contract_of(3).events[0];
    lemma_pages(m, args, e.int_pre);
    assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
        m,
        args,
        #[trigger] e.reads[k],
        read_bufs(3, 0),
    ) by {
        if k == 0 {
            lemma_vec_in(m, args, b1_b_x(0), 2, read_bufs(3, 0));
        } else if k == 1 {
            lemma_vec_in(m, args, b1_b_w_attn(0), 4, read_bufs(3, 0));
        } else {
            lemma_table_in(m, args, read_bufs(3, 0));
        }
    }
    lemma_kv_write_in(m, args, written_bufs(3, 0));
}

/// What the KV write cites.
proof fn lemma_tables_of_contract_3(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(3).events.len() == 1,
        tables_in(3, 0, m, args),
{
    reveal(b1_contract_of);
    reveal(b1_k_kv);
    reveal(tables_in);
    lemma_facts_in(m, args);
    lemma_vec_words(args, b1_b_x(0), 2);
    lemma_vec_words(args, b1_b_w_attn(0), 4);
    lemma_table_in(m, args, table_buf());
    lemma_kv_write_view(args);
    lemma_paged_words(args, b1_v_kv_write(0, 2), b1_pos_lin());
    lemma_in_rooms(args, room(args, b1_b_pt(0)), b1_b_pt(0), cited_bufs(3, 0));
}

/// The attention's views, launch by launch.
proof fn lemma_views_of_contract_6(m: Mem, args: Args, j: int)
    requires
        buffers_ok(args),
        0 <= j < 2,
        ints_hold(b1_contract_of(6).events[j].int_pre, m, args),
    ensures
        event_in(6, j, m, args),
{
    reveal(reads_buf);
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_attn);
    reveal(event_in);
    let e = b1_contract_of(6).events[j];
    if j == 0 {
        lemma_pages(m, args, e.int_pre);
        assert forall|k: int| 0 <= k < e.reads.len() implies read_in(
            m,
            args,
            #[trigger] e.reads[k],
            read_bufs(6, 0),
        ) by {
            if k == 0 {
                lemma_vec_in(m, args, b1_b_q(0), 2, read_bufs(6, 0));
            } else {
                lemma_kv_read_in(m, args, read_bufs(6, 0));
            }
        }
        lemma_vec_in(m, args, b1_b_scr(0), 2, written_bufs(6, 0));
    } else {
        lemma_vec_in(m, args, b1_b_scr(0), 2, read_bufs(6, 1));
        lemma_vec_in(m, args, b1_b_att(0), 2, written_bufs(6, 1));
    }
}

/// The attention's first launch.
pub proof fn lemma_lists_of_contract_6_event_0()
    ensures
        b1_contract_of(6).events[0].reads == seq![b1_v_q(0, 2), b1_v_kv_read(0, 2)],
        b1_contract_of(6).events[0].writes == seq![b1_v_scr(0, 2)],
        b1_contract_of(6).events[0].int_pre == seq![b1_pt_in_range(0)],
        b1_contract_of(6).events[0].int_post == Seq::<MemAssert>::empty(),
{
    reveal(b1_contract_of);
    reveal(b1_k_attn);
}

/// Its second.
proof fn lemma_lists_of_contract_6_event_1()
    ensures
        b1_contract_of(6).events[1].reads == seq![b1_v_scr(0, 2)],
        b1_contract_of(6).events[1].writes == seq![b1_v_att(0, 2)],
        b1_contract_of(6).events[1].int_pre == Seq::<MemAssert>::empty(),
        b1_contract_of(6).events[1].int_post == Seq::<MemAssert>::empty(),
{
    reveal(b1_contract_of);
    reveal(b1_k_attn);
}

/// The page-table write.
proof fn lemma_lists_of_contract_14_event_0()
    ensures
        b1_contract_of(14).events[0].reads == seq![b1_v_prefix()],
        b1_contract_of(14).events[0].writes == seq![b1_v_pt(0)],
        b1_contract_of(14).events[0].int_pre == seq![b1_prefix_zero()],
        b1_contract_of(14).events[0].int_post == seq![
            b1_pt_in_range(0),
            b1_pt_prefix_zero(0),
            b1_pt_tail_nonzero(0),
        ],
{
    reveal(b1_contract_of);
    reveal(b1_k_pt);
}

/// A choice that holds the page-table row holds what lies in it, and every choice holds the empty
/// set.
proof fn lemma_table_rooms(args: Args, p: spec_fn(BufferId) -> bool)
    requires
        p(b1_b_pt(0)),
    ensures
        room(args, b1_b_pt(0)).subset_of(rooms(args, p)),
{
    lemma_in_rooms(args, room(args, b1_b_pt(0)), b1_b_pt(0), p);
}

/// The KV window's index words are in the page-table row.
proof fn lemma_window_words(args: Args)
    requires
        buffers_ok(args),
    ensures
        view_index_words(args, b1_v_kv_read(0, 2)).subset_of(room(args, b1_b_pt(0))),
{
    lemma_kv_read_view(args);
    lemma_paged_words(args, b1_v_kv_read(0, 2), lin(0, seq![(1int, dim(1))]));
}

/// What the attention's first launch cites.
proof fn lemma_tables_of_contract_6_event_0(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        tables_in(6, 0, m, args),
{
    lemma_facts_in(m, args);
    lemma_vec_words(args, b1_b_q(0), 2);
    lemma_vec_words(args, b1_b_scr(0), 2);
    lemma_window_words(args);
    lemma_table_rooms(args, cited_bufs(6, 0));
    lemma_lists_of_contract_6_event_0();
    reveal(tables_in);
}

/// Its second launch cites nothing.
proof fn lemma_tables_of_contract_6_event_1(m: Mem, args: Args)
    ensures
        tables_in(6, 1, m, args),
{
    lemma_vec_words(args, b1_b_scr(0), 2);
    lemma_vec_words(args, b1_b_att(0), 2);
    lemma_lists_of_contract_6_event_1();
    reveal(tables_in);
}

/// What the attention cites.
proof fn lemma_tables_of_contract_6(m: Mem, args: Args, j: int)
    requires
        buffers_ok(args),
        0 <= j < 2,
    ensures
        tables_in(6, j, m, args),
{
    if j == 0 {
        lemma_tables_of_contract_6_event_0(m, args);
    } else {
        lemma_tables_of_contract_6_event_1(m, args);
    }
}

/// The page-table write.
proof fn lemma_views_of_contract_14(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        b1_contract_of(14).events.len() == 1,
        event_in(14, 0, m, args),
{
    reveal(writes_buf);
    reveal(b1_contract_of);
    reveal(b1_k_pt);
    reveal(event_in);
    reveal(reads_buf);
    lemma_table_in(m, args, written_bufs(14, 0));
    lemma_vec_in(m, args, b1_b_prefix(), 2, read_bufs(14, 0));
}

/// The page-table row's own view loads no word.
proof fn lemma_table_view_words(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        view_index_words(args, b1_v_pt(0)) == ISet::<Addr>::empty(),
{
    lemma_table_in(m, args, table_buf());
}

/// The fact about the prefix's page word cites that word.
proof fn lemma_prefix_in(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        footprint(m, args, b1_prefix_zero()).subset_of(rooms(args, cited_bufs(14, 0))),
{
    assert(args.base.contains_key(b1_b_prefix())) by {
        reveal(buffers_ok);
    }
    assert forall|x: Addr| #[trigger] footprint(m, args, b1_prefix_zero()).contains(x) implies room(
        args,
        b1_b_prefix(),
    ).contains(x) by {
        crate::prefix_word::lemma_prefix_fp(m, args, x);
    }
    lemma_in_rooms(args, footprint(m, args, b1_prefix_zero()), b1_b_prefix(), cited_bufs(14, 0));
}

/// Two steps of being part of.
proof fn lemma_part_of(a: ISet<Addr>, b: ISet<Addr>, c: ISet<Addr>)
    requires
        a.subset_of(b),
        b.subset_of(c),
    ensures
        a.subset_of(c),
{
}

/// Three facts about the row lie in any choice that holds the row.
proof fn lemma_row_facts(m: Mem, args: Args, p: spec_fn(BufferId) -> bool)
    requires
        buffers_ok(args),
        p(b1_b_pt(0)),
    ensures
        footprint(m, args, b1_pt_in_range(0)).subset_of(rooms(args, p)),
        footprint(m, args, b1_pt_prefix_zero(0)).subset_of(rooms(args, p)),
        footprint(m, args, b1_pt_tail_nonzero(0)).subset_of(rooms(args, p)),
{
    let (row, all) = (room(args, b1_b_pt(0)), rooms(args, p));
    lemma_facts_in(m, args);
    lemma_table_rooms(args, p);
    lemma_part_of(footprint(m, args, b1_pt_in_range(0)), row, all);
    lemma_part_of(footprint(m, args, b1_pt_prefix_zero(0)), row, all);
    lemma_part_of(footprint(m, args, b1_pt_tail_nonzero(0)), row, all);
}

/// What holds of three facts holds of each in their list.
proof fn lemma_of_three(m: Mem, args: Args, l: Seq<MemAssert>, s: ISet<Addr>)
    requires
        l.len() == 3,
        footprint(m, args, l[0]).subset_of(s) && footprint(m, args, l[1]).subset_of(s) && footprint(
            m,
            args,
            l[2],
        ).subset_of(s),
    ensures
        forall|k: int| 0 <= k < l.len() ==> footprint(m, args, #[trigger] l[k]).subset_of(s),
{
    assert forall|k: int| 0 <= k < l.len() implies footprint(m, args, #[trigger] l[k]).subset_of(
        s,
    ) by {
        assert(k == 0 || k == 1 || k == 2);
    }
}

/// The page-table write's facts after it are about the row.
proof fn lemma_posts_of_contract_14(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        ({
            let post = b1_contract_of(14).events[0].int_post;
            forall|k: int|
                0 <= k < post.len() ==> footprint(m, args, #[trigger] post[k]).subset_of(
                    rooms(args, cited_bufs(14, 0)),
                )
        }),
{
    lemma_row_facts(m, args, cited_bufs(14, 0));
    lemma_lists_of_contract_14_event_0();
    lemma_of_three(m, args, b1_contract_of(14).events[0].int_post, rooms(args, cited_bufs(14, 0)));
}

/// The index words of its two views lie in the buffers it cites: the page-table row and the
/// prefix's page word.
proof fn lemma_index_words_of_contract_14(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        view_index_words(args, b1_v_prefix()).subset_of(rooms(args, cited_bufs(14, 0))),
        view_index_words(args, b1_v_pt(0)).subset_of(rooms(args, cited_bufs(14, 0))),
{
    lemma_table_view_words(m, args);
    lemma_vec_words(args, b1_b_prefix(), 2);
}

/// What the page-table write cites: its integer facts, about the row and the prefix's page word.
proof fn lemma_tables_of_contract_14(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        tables_in(14, 0, m, args),
{
    lemma_posts_of_contract_14(m, args);
    lemma_index_words_of_contract_14(m, args);
    lemma_prefix_in(m, args);
    lemma_lists_of_contract_14_event_0();
    reveal(tables_in);
}

/// Every event of every contract.
pub proof fn lemma_event(n: nat, j: int, m: Mem, args: Args)
    requires
        buffers_ok(args),
        n < 17,
        0 <= j < b1_contract_of(n).events.len(),
        ints_hold(b1_contract_of(n).events[j].int_pre, m, args),
    ensures
        event_in(n, j, m, args),
{
    if n == 16 {
        lemma_views_of_contract_16(m, args);
    } else if n == 15 {
        lemma_views_of_contract_15(m, args);
    } else if n == 0 {
        lemma_views_of_contract_0(m, args);
    } else if n == 1 {
        lemma_views_of_contract_1(m, args);
    } else if n == 2 {
        lemma_views_of_contract_2(m, args);
    } else if n == 4 {
        lemma_views_of_contract_4(m, args);
    } else if n == 5 {
        lemma_views_of_contract_5(m, args);
    } else if n == 7 {
        lemma_views_of_contract_7(m, args);
    } else if n == 8 {
        lemma_views_of_contract_8(m, args);
    } else if n == 9 {
        lemma_views_of_contract_9(m, args);
    } else if n == 10 {
        lemma_views_of_contract_10(m, args);
    } else if n == 11 {
        lemma_views_of_contract_11(m, args);
    } else if n == 12 {
        lemma_views_of_contract_12(m, args);
    } else if n == 13 {
        lemma_views_of_contract_13(m, args);
    } else if n == 3 {
        lemma_tables_of_contract_3(m, args);
        lemma_views_of_contract_3(m, args);
    } else if n == 6 {
        lemma_event_count(6);
        lemma_views_of_contract_6(m, args, j);
    } else {
        lemma_views_of_contract_14(m, args);
    }
}

/// Every event whose views load no page number is in its buffers, with no integer fact assumed.
pub proof fn lemma_event_free(n: nat, j: int, m: Mem, args: Args)
    requires
        buffers_ok(args),
        n < 17,
        0 <= j < b1_contract_of(n).events.len(),
        n != 3 && (n == 6 ==> j == 1),
    ensures
        event_in(n, j, m, args),
{
    if n == 16 {
        lemma_views_of_contract_16(m, args);
    } else if n == 15 {
        lemma_views_of_contract_15(m, args);
    } else if n == 0 {
        lemma_views_of_contract_0(m, args);
    } else if n == 1 {
        lemma_views_of_contract_1(m, args);
    } else if n == 2 {
        lemma_views_of_contract_2(m, args);
    } else if n == 4 {
        lemma_views_of_contract_4(m, args);
    } else if n == 5 {
        lemma_views_of_contract_5(m, args);
    } else if n == 7 {
        lemma_views_of_contract_7(m, args);
    } else if n == 8 {
        lemma_views_of_contract_8(m, args);
    } else if n == 9 {
        lemma_views_of_contract_9(m, args);
    } else if n == 10 {
        lemma_views_of_contract_10(m, args);
    } else if n == 11 {
        lemma_views_of_contract_11(m, args);
    } else if n == 12 {
        lemma_views_of_contract_12(m, args);
    } else if n == 13 {
        lemma_views_of_contract_13(m, args);
    } else if n == 6 {
        lemma_event_count(6);
        lemma_lists_of_contract_6_event_1();
        lemma_views_of_contract_6(m, args, 1);
    } else {
        lemma_views_of_contract_14(m, args);
    }
}

/// What every event of every contract cites, in any memory.
pub proof fn lemma_tables(n: nat, j: int, m: Mem, args: Args)
    requires
        buffers_ok(args),
        n < 17,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        tables_in(n, j, m, args),
{
    if n == 16 {
        lemma_views_of_contract_16(m, args);
    } else if n == 15 {
        lemma_views_of_contract_15(m, args);
    } else if n == 0 {
        lemma_views_of_contract_0(m, args);
    } else if n == 1 {
        lemma_views_of_contract_1(m, args);
    } else if n == 2 {
        lemma_views_of_contract_2(m, args);
    } else if n == 4 {
        lemma_views_of_contract_4(m, args);
    } else if n == 5 {
        lemma_views_of_contract_5(m, args);
    } else if n == 7 {
        lemma_views_of_contract_7(m, args);
    } else if n == 8 {
        lemma_views_of_contract_8(m, args);
    } else if n == 9 {
        lemma_views_of_contract_9(m, args);
    } else if n == 10 {
        lemma_views_of_contract_10(m, args);
    } else if n == 11 {
        lemma_views_of_contract_11(m, args);
    } else if n == 12 {
        lemma_views_of_contract_12(m, args);
    } else if n == 13 {
        lemma_views_of_contract_13(m, args);
    } else if n == 3 {
        lemma_tables_of_contract_3(m, args);
    } else if n == 6 {
        lemma_event_count(6);
        lemma_tables_of_contract_6(m, args, j);
    } else {
        lemma_views_of_contract_14(m, args);
        lemma_tables_of_contract_14(m, args);
    }
}

/// An event's bytes, as the core counts them, are in its buffers.
pub proof fn lemma_event_bytes(n: nat, j: int, m: Mem, args: Args)
    requires
        event_in(n, j, m, args),
    ensures
        views_footprint(m, args, b1_contract_of(n).events[j].reads).subset_of(
            rooms(args, read_bufs(n, j)),
        ),
        views_write_bytes(m, args, b1_contract_of(n).events[j].writes).subset_of(
            rooms(args, written_bufs(n, j)),
        ),
        views_defined(m, args, b1_contract_of(n).events[j].reads),
        views_defined(m, args, b1_contract_of(n).events[j].writes),
{
    reveal(event_in);
    reveal(read_in);
    reveal(write_in);
}

/// What an event cites, as the core counts it, is in the page-table row and the prefix's page word
/// if anywhere.
pub proof fn lemma_table_bytes(n: nat, j: int, m: Mem, args: Args)
    requires
        tables_in(n, j, m, args),
    ensures
        pre_tables(m, args, b1_contract_of(n).events[j]).subset_of(rooms(args, cited_bufs(n, j))),
        asserts_footprint(m, args, b1_contract_of(n).events[j].int_post).subset_of(
            rooms(args, cited_bufs(n, j)),
        ),
{
    reveal(tables_in);
}

} // verus!
