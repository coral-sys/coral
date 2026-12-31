//! The miniature's two paged units, the KV write and the attention, are bound right at every valid
//! record. A KV member lies in the page that an entry of the page-table row names, so these views
//! load an index word. Two facts carry the proof:
//!
//! - the unit's own integer precondition (`b1_pt_in_range`) says that every entry the step uses
//!   evaluates and names a page of the pool (`pages_ok`);
//! - the frame puts every buffer in 256 bytes of its own (`buffers_ok`), so a unit that writes
//!   other buffers leaves the page-table row alone.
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
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The buffers
/// The 256 bytes of buffer `b`.
pub open spec fn room(args: Args, b: BufferId) -> ISet<Addr> {
    byte_range(args.base[b], 256)
}

/// What the miniature's frame says of the arguments: every buffer has a base, any two have no byte
/// in common, and `pos` is 0 or 1.
#[verifier::opaque]
pub open spec fn buffers_ok(args: Args) -> bool {
    &&& forall|b: BufferId| b.0 < b1_nbuf() ==> #[trigger] args.base.contains_key(b)
    &&& forall|b: BufferId, c: BufferId|
        b.0 < b1_nbuf() && c.0 < b1_nbuf() && b != c ==> (#[trigger] room(args, b)).disjoint(
            #[trigger] room(args, c),
        )
    &&& args.ints.contains_key(b1_p_pos()) && 0 <= args.ints[b1_p_pos()] <= 1
}

/// A buffer's bytes, as the core counts them, are its 256.
pub proof fn lemma_room_bytes(d: Deployment, q: nat, args: Args, b: BufferId)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == b1_frame(),
        b.0 < b1_nbuf(),
    ensures
        args.base.contains_key(b),
        buffer_bytes(args, b1_frame(), b) == room(args, b),
{
    let f = b1_frame();
    assert(f.buffers.contains_key(b));
    let ts = f.allocs[f.buffers[b].alloc].tiles;
    assert(ts.len() == 1 && ts[0] == lin(b1_stripe() as int, Seq::empty()));
    lemma_konst(args, Seq::empty(), 256);
    assert(ts[0] == konst(256));
    assert(tile_offset(args, ts, 0) == Some(0int));
    assert(tile_offset(args, ts, 1) == Some(256int));
}

/// Arguments that the miniature's frame admits have that layout.
pub proof fn lemma_buffers_ok(d: Deployment, q: nat, args: Args)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == b1_frame(),
    ensures
        buffers_ok(args),
{
    reveal(buffers_ok);
    let f = b1_frame();
    assert(f.params.contains_key(b1_p_pos()));
    assert forall|b: BufferId| b.0 < b1_nbuf() implies #[trigger] args.base.contains_key(b)
        && buffer_bytes(args, f, b) == room(args, b) by {
        lemma_room_bytes(d, q, args, b);
    }
    assert forall|b: BufferId, c: BufferId| b.0 < b1_nbuf() && c.0 < b1_nbuf() && b != c implies (
    #[trigger] room(args, b)).disjoint(#[trigger] room(args, c)) by {
        assert(args.base.contains_key(b) && args.base.contains_key(c));
        assert(f.buffers.contains_key(b) && f.buffers.contains_key(c));
        assert(f.buffers[b].alloc != f.buffers[c].alloc);
    }
}

// ---------------------------------------------------------------- The page table
/// Entry `i` of the page-table row on rank 0.
pub open spec fn page(m: Mem, args: Args, i: int) -> Option<int> {
    word_value(m, args, seq![i], b1_pt_word(0, lin(0, seq![(1int, dim(0))])))
}

/// Every entry that the step uses names a page of the pool.
#[verifier::opaque]
pub open spec fn pages_ok(m: Mem, args: Args) -> bool {
    forall|i: int|
        0 <= i <= args.ints[b1_p_pos()] ==> (#[trigger] page(m, args, i)) is Some && 0 <= page(
            m,
            args,
            i,
        )->Some_0 < b1_npage()
}

/// `1 * dim(d)` is the coordinate.
pub proof fn lemma_dim(args: Args, pt: Point, d: nat)
    requires
        d < pt.len(),
    ensures
        eval_linear(args, pt, lin(0, seq![(1int, dim(d))])) == Some(pt[d as int]),
{
    let l = lin(0, seq![(1int, dim(d))]);
    assert(l.terms[0] == (1int, dim(d)));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + 1 * pt[d as int]));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// `c + pos`, at any point.
pub proof fn lemma_pos(args: Args, pt: Point, c: int)
    requires
        buffers_ok(args),
    ensures
        eval_linear(args, pt, lin(c, seq![(1int, Var::Param(b1_p_pos()))])) == Some(
            c + args.ints[b1_p_pos()],
        ),
{
    reveal(buffers_ok);
    let l = lin(c, seq![(1int, Var::Param(b1_p_pos()))]);
    assert(l.terms[0] == (1int, Var::Param(b1_p_pos())));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + 1 * args.ints[b1_p_pos()]));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// A fact without guards over a one-coordinate box, at a point of it.
proof fn lemma_fact_at(m: Mem, args: Args, bounds: Seq<Linear>, c: Affine, pt: Point)
    requires
        holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            MemAssert::AllHold { rank: 1, bounds, guards: Seq::empty(), conclusion: c },
            IMap::empty(),
        ),
        in_box(args, pt, 1, bounds),
    ensures
        eval_affine(m, args, pt, c) matches Some(v) && v >= 0,
{
    let a = MemAssert::AllHold { rank: 1, bounds, guards: Seq::empty(), conclusion: c };
    assert(a->AllHold_rank == 1 && a->AllHold_bounds == bounds && a->AllHold_guards == Seq::<
        Affine,
    >::empty() && a->AllHold_conclusion == c);
    assert(in_box(args, pt, a->AllHold_rank, a->AllHold_bounds));
    assert(guards_hold(m, args, pt, a->AllHold_guards));
}

/// The integer precondition gives the pages.
pub proof fn lemma_pages(m: Mem, args: Args, pre: Seq<MemAssert>)
    requires
        buffers_ok(args),
        pre.len() == 1 && pre[0] == b1_pt_in_range(0),
        ints_hold(pre, m, args),
    ensures
        pages_ok(m, args),
{
    reveal(pages_ok);
    reveal(b1_pt_in_range);
    let bounds = seq![lin(1, seq![(1int, Var::Param(b1_p_pos()))])];
    let w = b1_pt_word(0, lin(0, seq![(1int, dim(0))]));
    let c = aff(b1_konst(b1_npage() as int - 1), seq![(-1int, w)]);
    let a = pre[0];
    assert(a == (MemAssert::AllHold { rank: 1, bounds, guards: Seq::empty(), conclusion: c }));
    assert(holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()));
    assert forall|i: int| 0 <= i <= args.ints[b1_p_pos()] implies (#[trigger] page(
        m,
        args,
        i,
    )) is Some && 0 <= page(m, args, i)->Some_0 < b1_npage() by {
        let pt: Point = seq![i];
        lemma_pos(args, pt, 1);
        assert(eval_linear(args, pt, bounds[0]) == Some(1 + args.ints[b1_p_pos()]));
        assert(in_box(args, pt, 1, bounds));
        lemma_fact_at(m, args, bounds, c, pt);
        lemma_konst(args, pt, 2);
        assert(c.linear == konst(2));
        assert(c.words[0] == (-1int, w));
        assert(sum_words(m, args, pt, c.words, 0) == Some(0int));
        assert(eval_affine(m, args, pt, c) is Some && eval_affine(m, args, pt, c)->Some_0 >= 0);
        assert(sum_words(m, args, pt, c.words, 1) is Some);
        assert(word_value(m, args, pt, w) is Some);
        assert(sum_words(m, args, pt, c.words, 1) == Some(
            0 + (-1) * word_value(m, args, pt, w)->Some_0,
        ));
    }
}

/// The word that index `idx` reads is entry `i`, at a point where `idx` is `i`.
pub proof fn lemma_entry(m: Mem, args: Args, pt: Point, idx: Linear, i: int)
    requires
        buffers_ok(args),
        eval_linear(args, pt, idx) == Some(i),
    ensures
        word_value(m, args, pt, b1_pt_word(0, idx)) == page(m, args, i),
        0 <= i <= 1 ==> word_bytes(args, pt, b1_pt_word(0, idx)).subset_of(room(args, b1_b_pt(0))),
{
    reveal(buffers_ok);
    lemma_dim(args, seq![i], 0);
    assert(args.base.contains_key(b1_b_pt(0)));
}

// ---------------------------------------------------------------- A paged view
/// `v` stores element `pt[2]` of the page that entry `idx` names, and `idx` lies in `0..=pos` over
/// the view's box.
#[verifier::opaque]
pub open spec fn paged(v: View, idx: Linear) -> bool {
    v.lane == konst(0) && v.cells == seq![b1_kv_cell(0, idx)] && v.write_units == seq![
        b1_kv_cell(0, idx),
    ]
}

/// `idx` names an entry the step uses, at every point of the box.
#[verifier::opaque]
pub open spec fn index_ok(args: Args, v: View, idx: Linear) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) ==> eval_linear(args, pt, idx) is Some && 0
            <= eval_linear(args, pt, idx)->Some_0 <= args.ints[b1_p_pos()]
}

/// The address of a KV cell: element `pt[2]` of its page.
pub proof fn lemma_kv_addr(m: Mem, args: Args, pt: Point, idx: Linear, i: int)
    requires
        buffers_ok(args),
        pages_ok(m, args),
        pt.len() == 3,
        eval_linear(args, pt, idx) == Some(i),
        0 <= i <= args.ints[b1_p_pos()],
    ensures
        cell_addr(m, args, pt, b1_kv_cell(0, idx)) == Some(
            addr_plus(args.base[b1_b_kv(0)], 2 * pt[2] + 16 * page(m, args, i)->Some_0),
        ),
{
    reveal(buffers_ok);
    reveal(pages_ok);
    let o = b1_kv_cell(0, idx).offset;
    lemma_elem_bytes(m, args, pt);
    lemma_entry(m, args, pt, idx, i);
    assert(o.linear == elem_bytes().linear);
    assert(eval_linear(args, pt, o.linear) == Some(2 * pt[2])) by {
        assert(sum_words(m, args, pt, elem_bytes().words, 0) == Some(0int));
    }
    assert(page(m, args, i) is Some);
    assert(o.words[0] == (16int, b1_pt_word(0, idx)));
    assert(sum_words(m, args, pt, o.words, 0) == Some(0int));
    assert(sum_words(m, args, pt, o.words, 1) == Some(0 + 16 * page(m, args, i)->Some_0));
    assert(args.base.contains_key(b1_b_kv(0)));
}

/// The index words of a paged view lie in the page-table row.
pub proof fn lemma_paged_words(args: Args, v: View, idx: Linear)
    requires
        buffers_ok(args),
        paged(v, idx),
        v.guards.len() == 0,
        index_ok(args, v, idx),
    ensures
        view_index_words(args, v).subset_of(room(args, b1_b_pt(0))),
{
    reveal(buffers_ok);
    reveal(index_ok);
    reveal(paged);
    let w = b1_pt_word(0, idx);
    assert forall|x: Addr| #[trigger] view_index_words(args, v).contains(x) implies room(
        args,
        b1_b_pt(0),
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
                || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                args,
                pt,
                v.write_units,
            ).contains(x));
        lemma_entry(arbitrary(), args, pt, idx, eval_linear(args, pt, idx)->Some_0);
        let o = b1_kv_cell(0, idx).offset;
        assert(o.words.len() == 1 && o.words[0].1 == w);
        assert(affine_reads(args, pt, o).contains(x));
        assert(word_bytes(args, pt, w).contains(x));
    }
}

// ---------------------------------------------------------------- What a unit writes
/// A dense vector's writes stay in its buffer.
pub proof fn lemma_vec_writes(m: Mem, args: Args, b: BufferId)
    requires
        buffers_ok(args),
        b.0 < b1_nbuf(),
    ensures
        view_write_bytes(m, args, b1_v_vec(b, 2)).subset_of(room(args, b)),
{
    reveal(based);
    reveal(buffers_ok);
    let v = b1_v_vec(b, 2);
    lemma_vec_dense(b, 2);
    lemma_b1_v_vec(b, 2);
    assert(args.base.contains_key(b));
    lemma_konst(args, Seq::empty(), 1);
    assert forall|x: Addr| #[trigger] view_write_bytes(m, args, v).contains(x) implies room(
        args,
        b,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
        lemma_dense_bytes(m, args, v, 2, pt);
        lemma_box(m, args, v, konst(1), 2, pt);
        assert(cell_bytes(m, args, pt, v.write_units[0]).contains(x));
    }
}

/// The KV write's index is `pos`, and its writes stay in the pool.
pub proof fn lemma_kv_writes(m: Mem, args: Args)
    requires
        buffers_ok(args),
        pages_ok(m, args),
    ensures
        view_write_bytes(m, args, b1_v_kv_write(0, 2)).subset_of(room(args, b1_b_kv(0))),
{
    reveal(buffers_ok);
    reveal(pages_ok);
    let v = b1_v_kv_write(0, 2);
    lemma_kv_write_view(args);
    lemma_konst(args, Seq::empty(), 1);
    assert forall|x: Addr| #[trigger] view_write_bytes(m, args, v).contains(x) implies room(
        args,
        b1_b_kv(0),
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
        lemma_box(m, args, v, konst(1), 2, pt);
        lemma_pos(args, pt, 0);
        lemma_kv_addr(m, args, pt, b1_pos_lin(), args.ints[b1_p_pos()]);
        reveal(paged);
        assert(cell_bytes(m, args, pt, v.write_units[0]).contains(x));
        assert(page(m, args, args.ints[b1_p_pos()]) is Some);
    }
}

/// The KV write's view: a box of one member, paged by entry `pos`.
pub proof fn lemma_kv_write_view(args: Args)
    requires
        buffers_ok(args),
    ensures
        boxed(b1_v_kv_write(0, 2), konst(1), 2),
        b1_v_kv_write(0, 2).guards.len() == 0,
        paged(b1_v_kv_write(0, 2), b1_pos_lin()),
        index_ok(args, b1_v_kv_write(0, 2), b1_pos_lin()),
{
    reveal(buffers_ok);
    reveal(index_ok);
    reveal(params_only);
    lemma_b1_v_kv_write(0, 2);
    reveal(boxed);
    reveal(paged);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, 3, b1_v_kv_write(0, 2).bounds) implies eval_linear(
        args,
        pt,
        b1_pos_lin(),
    ) is Some && 0 <= eval_linear(args, pt, b1_pos_lin())->Some_0 <= args.ints[b1_p_pos()] by {
        lemma_pos(args, pt, 0);
    }
}

/// `1 + pos`: the members of the KV window.
pub open spec fn window() -> Linear {
    lin(1, seq![(1int, Var::Param(b1_p_pos()))])
}

/// The KV window's view: a box of `1 + pos` members, member `j` paged by entry `j`.
pub proof fn lemma_kv_read_view(args: Args)
    requires
        buffers_ok(args),
    ensures
        boxed(b1_v_kv_read(0, 2), window(), 2),
        b1_v_kv_read(0, 2).guards.len() == 0,
        b1_v_kv_read(0, 2).bounds[1] == window(),
        value(args, window()) == Some(1 + args.ints[b1_p_pos()]),
        paged(b1_v_kv_read(0, 2), lin(0, seq![(1int, dim(1))])),
        index_ok(args, b1_v_kv_read(0, 2), lin(0, seq![(1int, dim(1))])),
{
    reveal(index_ok);
    reveal(params_only);
    let v = b1_v_kv_read(0, 2);
    lemma_b1_v_kv_read(0, 2);
    lemma_pos(args, Seq::empty(), 1);
    assert(boxed(v, window(), 2)) by {
        reveal(boxed);
        assert(window().terms[0].1 is Param);
    }
    reveal(paged);
    let idx = lin(0, seq![(1int, dim(1))]);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies eval_linear(
        args,
        pt,
        idx,
    ) is Some && 0 <= eval_linear(args, pt, idx)->Some_0 <= args.ints[b1_p_pos()] by {
        lemma_box(arbitrary(), args, v, window(), 2, pt);
        lemma_dim(args, pt, 1);
    }
}

// ---------------------------------------------------------------- Index words stay put
/// Every view of the unit loads its words from the page-table row, or none.
#[verifier::opaque]
pub open spec fn words_in_table(args: Args, k: KernelContract) -> bool {
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> view_index_words(args, (#[trigger] k.inputs[p]).view).subset_of(
            room(args, b1_b_pt(0)),
        )
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> view_index_words(
            args,
            (#[trigger] k.outputs[o]).view,
        ).subset_of(room(args, b1_b_pt(0)))
}

/// No event of the unit writes the page-table row.
#[verifier::opaque]
pub open spec fn table_unwritten(k: KernelContract, ev: UnitEvent) -> bool {
    forall|j: int|
        0 <= j < k.events.len() && ints_hold(k.events[j].int_pre, ev.events[j].m0, ev.args)
            ==> views_write_bytes(
            ev.events[j].m0,
            ev.args,
            (#[trigger] k.events[j]).writes,
        ).disjoint(room(ev.args, b1_b_pt(0)))
}

/// `words_stable`, from those two.
proof fn lemma_table_stable(k: KernelContract, b: Binding, ev: UnitEvent)
    requires
        one_item(k, b, b1_node_len()),
        words_in_table(ev.args, k),
        table_unwritten(k, ev),
    ensures
        words_stable(k, b, ev),
{
    reveal(boxed_out);
    reveal(table_unwritten);
    reveal(words_in_table);
    lemma_unit_count_words(k, b, b1_node_len(), ev.args, entry(ev));
    assert forall|p: int| 0 <= p < k.inputs.len() implies view_words(
        ev.args,
        (#[trigger] k.inputs[p]).view,
        b.inputs[p],
    ).subset_of(room(ev.args, b1_b_pt(0))) by {
        lemma_port_at(k, b, b1_node_len(), p);
        lemma_plain_words(ev.args, k.inputs[p].view, b.inputs[p]);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies view_words(
        ev.args,
        (#[trigger] k.outputs[o]).view,
        b.outputs[o],
    ).subset_of(room(ev.args, b1_b_pt(0))) by {
        lemma_out_at(k, b, b1_node_len(), o);
        lemma_plain_words(ev.args, k.outputs[o].view, b.outputs[o]);
    }
}

/// One dense vector written, in another buffer than the page-table row.
proof fn lemma_vec_event(m: Mem, args: Args, ws: Seq<View>, b: BufferId)
    requires
        buffers_ok(args),
        b.0 < b1_nbuf() && b != b1_b_pt(0),
        ws.len() == 1 && ws[0] == b1_v_vec(b, 2),
    ensures
        views_write_bytes(m, args, ws).disjoint(room(args, b1_b_pt(0))),
{
    reveal(buffers_ok);
    lemma_vec_writes(m, args, b);
    assert(room(args, b).disjoint(room(args, b1_b_pt(0))));
}

/// A dense vector loads no word.
pub proof fn lemma_vec_words(args: Args, b: BufferId, len: nat)
    ensures
        view_index_words(args, b1_v_vec(b, len)) == ISet::<Addr>::empty(),
{
    lemma_vec_dense(b, len);
    lemma_dense_words(args, b1_v_vec(b, len), len);
}

// ---------------------------------------------------------------- The KV write
/// The KV write is a one-item unit.
pub proof fn lemma_kv_unit(args: Args)
    requires
        buffers_ok(args),
    ensures
        one_item(b1_k_kv(), b1_bind_kv(), b1_node_len()),
        members_ok(args, b1_k_kv()),
{
    reveal(b1_width_of);
    reveal(boxed_out);
    reveal(members_ok);
    lemma_no_pin();
    let (k, b, nl) = (b1_k_kv(), b1_bind_kv(), b1_node_len());
    lemma_b1_k_kv();
    lemma_targets_plain(b1_n2_norm(0));
    lemma_targets_plain(b1_n_w_attn());
    lemma_targets_plain(b1_n_kv());
    lemma_b1_t_cur(b1_n_kv());
    lemma_vec_dense(b1_b_x(0), 2);
    lemma_vec_dense(b1_b_w_attn(0), 4);
    lemma_kv_write_view(args);
    lemma_konst(args, Seq::empty(), 1);
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1));
    lemma_used(k);
    assert(boxed_port(k, b, nl, 0) && boxed_port(k, b, nl, 1));
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] boxed_port(k, b, nl, p) by {
        assert(p == 0 || p == 1);
    }
    assert(boxed_out(k, b, nl, 0));
    assert(one_item(k, b, nl)) by {
        reveal(one_item);
    }
}

/// The KV write's address at a point: element `pt[2]` of the page that entry `pos` names.
proof fn lemma_kv_point(m: Mem, args: Args, pt: Point)
    requires
        buffers_ok(args),
        pages_ok(m, args),
        in_box(args, pt, b1_v_kv_write(0, 2).rank, b1_v_kv_write(0, 2).bounds),
    ensures
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0,
        cell_addr(m, args, pt, b1_kv_cell(0, b1_pos_lin())) == Some(
            addr_plus(kv_page(m, args), 2 * pt[2]),
        ),
{
    reveal(buffers_ok);
    lemma_kv_write_view(args);
    lemma_konst(args, Seq::empty(), 1);
    lemma_box(m, args, b1_v_kv_write(0, 2), konst(1), 2, pt);
    lemma_pos(args, pt, 0);
    lemma_kv_addr(m, args, pt, b1_pos_lin(), args.ints[b1_p_pos()]);
}

/// The start of the page that the KV write fills.
pub open spec fn kv_page(m: Mem, args: Args) -> Addr {
    addr_plus(args.base[b1_b_kv(0)], 16 * page(m, args, args.ints[b1_p_pos()])->Some_0)
}

/// Every offset of the KV write evaluates.
pub proof fn lemma_kv_defined(m: Mem, args: Args)
    requires
        buffers_ok(args),
        pages_ok(m, args),
    ensures
        view_defined(m, args, b1_v_kv_write(0, 2)),
{
    let v = b1_v_kv_write(0, 2);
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
        lemma_kv_point(m, args, pt);
        lemma_konst(args, pt, 0);
        lemma_b1_v_kv_write(0, 2);
    }
}

/// A point's two bytes in the KV write.
proof fn lemma_kv_bytes(m: Mem, args: Args, pt: Point)
    requires
        buffers_ok(args),
        pages_ok(m, args),
        point_ok(m, args, b1_v_kv_write(0, 2), pt),
    ensures
        b1_v_kv_write(0, 2).write_units.len() == 1,
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0,
        cell_bytes(m, args, pt, b1_v_kv_write(0, 2).write_units[0]) == byte_range(
            addr_plus(kv_page(m, args), 2 * pt[2]),
            2,
        ),
{
    lemma_kv_point(m, args, pt);
    lemma_b1_v_kv_write(0, 2);
}

/// No two elements of the KV write share a byte.
// verus-lint: allow(spinoff-prover-cap): rlimit 992861 -> 133174 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
proof fn lemma_kv_injective(m: Mem, args: Args)
    requires
        buffers_ok(args),
        pages_ok(m, args),
    ensures
        view_injective(m, args, b1_v_kv_write(0, 2)),
{
    hide(byte_range);
    hide(addr_plus);
    hide(point_ok);
    hide(kv_page);
    hide(cell_bytes);
    let v = b1_v_kv_write(0, 2);
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v.write_units[k1]), cell_bytes(m, args, p2, v.write_units[k2])]
        point_ok(m, args, v, p1) && point_ok(m, args, v, p2) && (p1 != p2 || k1 != k2) && 0 <= k1
            < v.write_units.len() && 0 <= k2 < v.write_units.len() implies units_separate(
        m,
        args,
        v,
        p1,
        k1,
        v,
        p2,
        k2,
    ) by {
        lemma_kv_bytes(m, args, p1);
        lemma_kv_bytes(m, args, p2);
        if p1[2] == p2[2] {
            assert(p1 =~= p2);
        }
        lemma_bytes_apart(kv_page(m, args), p1[2], p2[2]);
        assert(k1 == 0 && k2 == 0);
    }
}

/// The KV write's index words, and its writes, are where they should be.
proof fn lemma_kv_words(ev: UnitEvent)
    requires
        buffers_ok(ev.args),
        all_int_pre(b1_k_kv(), ev),
    ensures
        words_in_table(ev.args, b1_k_kv()),
        table_unwritten(b1_k_kv(), ev),
{
    reveal(buffers_ok);
    reveal(table_unwritten);
    reveal(words_in_table);
    let (k, args) = (b1_k_kv(), ev.args);
    lemma_b1_k_kv();
    lemma_vec_words(args, b1_b_x(0), 2);
    lemma_vec_words(args, b1_b_w_attn(0), 4);
    lemma_kv_write_view(args);
    lemma_paged_words(args, b1_v_kv_write(0, 2), b1_pos_lin());
    assert(ints_hold(k.events[0].int_pre, ev.events[0].m0, args));
    lemma_pages(ev.events[0].m0, args, k.events[0].int_pre);
    lemma_kv_writes(ev.events[0].m0, args);
    assert(room(args, b1_b_kv(0)).disjoint(room(args, b1_b_pt(0))));
}

/// One output's storage is the unit's.
// verus-lint: allow(spinoff-prover-cap): rlimit 900642 -> 38442 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
proof fn lemma_one_out(m: Mem, args: Args, k: KernelContract, v: View)
    requires
        k.outputs.len() == 1 && k.outputs[0].view == v,
        view_injective(m, args, v),
        view_defined(m, args, v),
    ensures
        outs_stored(m, args, k),
        outs_apart(m, args, k),
{
    hide(view_injective);
    hide(view_defined);
    reveal(outs_apart);
    reveal(outs_stored);
}

/// What a world and a valid record say of the unit.
#[verifier::opaque]
pub open spec fn world_fits(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    x: UnitSite,
) -> bool {
    graph_fits(w.operator_graph, k, b) && lens_are(w.operator_graph, b1_node_len()) && names_fit(
        w,
        k,
        b,
        x,
    )
}

/// A one-item unit with one output, stored right.
#[verifier::opaque]
pub open spec fn one_out_ready(k: KernelContract, b: Binding, x: UnitSite) -> bool {
    &&& one_item(k, b, b1_node_len()) && members_ok(x.args, k)
    &&& outs_stored(x.m, x.args, k) && outs_apart(x.m, x.args, k)
}

/// The two give `binding_ok`.
proof fn lemma_ready_binding(w: EvaluationContext, k: KernelContract, b: Binding, x: UnitSite)
    requires
        one_out_ready(k, b, x),
        world_fits(w, k, b, x),
    ensures
        binding_ok(w, k, b, x.args, x.names, x.m),
{
    reveal(one_out_ready);
    reveal(world_fits);
    lemma_unit_binding(w, k, b, b1_node_len(), x);
}

/// One output, by its view.
proof fn lemma_ready(k: KernelContract, b: Binding, x: UnitSite, v: View)
    requires
        one_item(k, b, b1_node_len()),
        members_ok(x.args, k),
        k.outputs.len() == 1 && k.outputs[0].view == v,
        view_injective(x.m, x.args, v),
        view_defined(x.m, x.args, v),
    ensures
        one_out_ready(k, b, x),
{
    lemma_one_out(x.m, x.args, k, v);
    reveal(one_out_ready);
}

/// The KV write's output, stored right, where its pages are in the pool.
proof fn lemma_kv_ready(x: UnitSite)
    requires
        buffers_ok(x.args),
        pages_ok(x.m, x.args),
    ensures
        one_out_ready(b1_k_kv(), b1_bind_kv(), x),
{
    lemma_kv_unit(x.args);
    lemma_kv_injective(x.m, x.args);
    lemma_kv_defined(x.m, x.args);
    assert(b1_k_kv().outputs.len() == 1 && b1_k_kv().outputs[0].view == b1_v_kv_write(0, 2)) by {
        lemma_b1_k_kv();
    }
    lemma_ready(b1_k_kv(), b1_bind_kv(), x, b1_v_kv_write(0, 2));
}

/// **The KV write is bound right at every valid record.**
pub proof fn lemma_kv_bound(w: EvaluationContext, x: UnitSite, ev: UnitEvent)
    requires
        buffers_ok(x.args),
        ev.args == x.args && entry(ev) == x.m,
        all_int_pre(b1_k_kv(), ev),
        graph_fits(w.operator_graph, b1_k_kv(), b1_bind_kv()),
        lens_are(w.operator_graph, b1_node_len()),
        names_fit(w, b1_k_kv(), b1_bind_kv(), x),
    ensures
        binding_ok(w, b1_k_kv(), b1_bind_kv(), x.args, x.names, x.m),
        words_stable(b1_k_kv(), b1_bind_kv(), ev),
{
    assert(pages_ok(x.m, x.args)) by {
        lemma_b1_k_kv();
        assert(ints_hold(b1_k_kv().events[0].int_pre, ev.events[0].m0, ev.args));
        lemma_pages(x.m, x.args, b1_k_kv().events[0].int_pre);
    }
    lemma_kv_ready(x);
    assert(world_fits(w, b1_k_kv(), b1_bind_kv(), x)) by {
        reveal(world_fits);
    }
    lemma_ready_binding(w, b1_k_kv(), b1_bind_kv(), x);
    lemma_kv_unit(x.args);
    lemma_kv_words(ev);
    lemma_table_stable(b1_k_kv(), b1_bind_kv(), ev);
}

// ---------------------------------------------------------------- The attention
/// The attention is a one-item unit, its second port the window.
pub proof fn lemma_attn_unit(args: Args)
    requires
        buffers_ok(args),
    ensures
        one_item(b1_k_attn(), b1_bind_attn(), b1_node_len()),
        members_ok(args, b1_k_attn()),
{
    reveal(b1_width_of);
    reveal(boxed_out);
    reveal(buffers_ok);
    reveal(members_ok);
    lemma_no_pin();
    let (k, b, nl) = (b1_k_attn(), b1_bind_attn(), b1_node_len());
    lemma_b1_k_attn();
    lemma_targets_plain(b1_n_q());
    lemma_targets_plain(b1_n_attn());
    lemma_b1_t_cur(b1_n_attn());
    assert(plain_target(b1_t_window(b1_n_kv())) && b1_t_window(b1_n_kv()).node == b1_n_kv()) by {
        reveal(b1_t_window);
    }
    lemma_vec_dense(b1_b_q(0), 2);
    lemma_vec_dense(b1_b_att(0), 2);
    lemma_kv_read_view(args);
    lemma_konst(args, Seq::empty(), 1);
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1));
    lemma_used(k);
    assert(boxed_port(k, b, nl, 0) && boxed_port(k, b, nl, 1));
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] boxed_port(k, b, nl, p) by {
        assert(p == 0 || p == 1);
    }
    assert(boxed_out(k, b, nl, 0));
    assert(one_item(k, b, nl)) by {
        reveal(one_item);
    }
}

/// Neither launch of the attention writes the page-table row.
proof fn lemma_attn_unwritten(ev: UnitEvent)
    requires
        buffers_ok(ev.args),
    ensures
        table_unwritten(b1_k_attn(), ev),
{
    reveal(table_unwritten);
    let k = b1_k_attn();
    lemma_b1_k_attn();
    assert forall|j: int| 0 <= j < k.events.len() implies views_write_bytes(
        ev.events[j].m0,
        ev.args,
        (#[trigger] k.events[j]).writes,
    ).disjoint(room(ev.args, b1_b_pt(0))) by {
        if j == 0 {
            lemma_vec_event(ev.events[0].m0, ev.args, k.events[0].writes, b1_b_scr(0));
        } else {
            lemma_vec_event(ev.events[1].m0, ev.args, k.events[1].writes, b1_b_att(0));
        }
    }
}

/// The attention's index words are in the page-table row.
proof fn lemma_attn_words(args: Args)
    requires
        buffers_ok(args),
    ensures
        words_in_table(args, b1_k_attn()),
{
    reveal(words_in_table);
    lemma_b1_k_attn();
    lemma_vec_words(args, b1_b_q(0), 2);
    lemma_vec_words(args, b1_b_att(0), 2);
    lemma_kv_read_view(args);
    lemma_paged_words(args, b1_v_kv_read(0, 2), lin(0, seq![(1int, dim(1))]));
}

/// The attention's output, stored right.
proof fn lemma_attn_ready(x: UnitSite)
    requires
        buffers_ok(x.args),
    ensures
        one_out_ready(b1_k_attn(), b1_bind_attn(), x),
{
    reveal(based);
    reveal(buffers_ok);
    let att = b1_v_vec(b1_b_att(0), 2);
    lemma_attn_unit(x.args);
    lemma_vec_dense(b1_b_att(0), 2);
    assert(based(x.args, att)) by {
        lemma_b1_v_vec(b1_b_att(0), 2);
        assert(x.args.base.contains_key(b1_b_att(0)));
    }
    lemma_dense_injective(x.m, x.args, att, 2);
    lemma_dense_defined(x.m, x.args, att, 2);
    assert(b1_k_attn().outputs.len() == 1 && b1_k_attn().outputs[0].view == att) by {
        lemma_b1_k_attn();
    }
    lemma_ready(b1_k_attn(), b1_bind_attn(), x, att);
}

/// **The attention is bound right at every valid record.**
pub proof fn lemma_attn_bound(w: EvaluationContext, x: UnitSite, ev: UnitEvent)
    requires
        buffers_ok(x.args),
        ev.args == x.args && entry(ev) == x.m,
        graph_fits(w.operator_graph, b1_k_attn(), b1_bind_attn()),
        lens_are(w.operator_graph, b1_node_len()),
        names_fit(w, b1_k_attn(), b1_bind_attn(), x),
    ensures
        binding_ok(w, b1_k_attn(), b1_bind_attn(), x.args, x.names, x.m),
        words_stable(b1_k_attn(), b1_bind_attn(), ev),
{
    lemma_attn_ready(x);
    assert(world_fits(w, b1_k_attn(), b1_bind_attn(), x)) by {
        reveal(world_fits);
    }
    lemma_ready_binding(w, b1_k_attn(), b1_bind_attn(), x);
    lemma_attn_unit(x.args);
    lemma_attn_words(x.args);
    lemma_attn_unwritten(ev);
    lemma_table_stable(b1_k_attn(), b1_bind_attn(), ev);
}

} // verus!
