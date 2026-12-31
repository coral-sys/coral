//! The views at every argument the frame admits: every buffer base and the position 0 or 1, not
//! only the concrete run's `b1_args(s)`. The static checks (`reaching_defs_ok`,
//! `bindings_static_ok`) quantify over every valid record, so they need these.
//!
//! What this file gives: under `args_ok`, buffer `b` occupies the 256 bytes at `args.base[b]` and
//! different buffers are apart; each write view of the miniature writes inside its own buffer (the
//! KV write under its event's `int_pre`); the page-table range fact reads only page-table rank 0's
//! buffer. So every event but the page-table unit's writes nothing `b1_pt_in_range(0)` reads
//! (`lemma_b1_writes_miss_pt`).
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::run::*;
use crate::chains::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::layout::*;
use crate::plans::*;
use coral_plan_dataflow::reach_values::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

/// Buffer `b`'s bytes at `args`: its one 256-byte tile.
pub open spec fn b1_bytes_of(args: Args, b: BufferId) -> ISet<Addr> {
    byte_range(args.base[b], b1_stripe())
}

/// What `args_ok` says of the miniature's arguments that the view facts read: the position is 0 or
/// 1 and every buffer has a base.
#[verifier::opaque]
pub open spec fn b1_args_any(args: Args) -> bool {
    &&& args.ints.contains_key(b1_p_pos())
    &&& 0 <= args.ints[b1_p_pos()] <= 1
    &&& forall|b: BufferId| b.0 < b1_nbuf() ==> #[trigger] args.base.contains_key(b)
}

// ---------------------------------------------------------------- The frame
/// Every plan's frame is `b1_frame()`.
pub proof fn lemma_b1_frames(q: nat)
    requires
        q < 3,
    ensures
        b1_deployment().plans.len() == 3,
        b1_deployment().plans[q as int].frame == b1_frame(),
{
    lemma_b1_deployment();
}

/// Buffer `b`'s bytes under `args_ok` are its 256-byte tile at its base.
pub proof fn lemma_b1_buffer_bytes(q: nat, args: Args, b: BufferId)
    requires
        q < 3,
        args_ok(b1_deployment(), q, args),
        b.0 < b1_nbuf(),
    ensures
        args.base.contains_key(b),
        buffer_bytes(args, b1_frame(), b) == b1_bytes_of(args, b),
{
    lemma_b1_frames(q);
    let f = b1_frame();
    assert(f.buffers.contains_key(b));
    let bf = f.buffers[b];
    assert(bf == BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 });
    let tiles = f.allocs[bf.alloc].tiles;
    assert(tiles == seq![lin(b1_stripe() as int, Seq::empty())]);
    reveal_with_fuel(tile_offset, 2);
    assert(eval_linear(args, Seq::empty(), tiles[0]) == Some(b1_stripe() as int));
    assert(tile_offset(args, tiles, 0) == Some(0int));
    assert(tile_offset(args, tiles, 1) == Some(b1_stripe() as int));
    assert(buffer_span(args, f, bf) == Some((0int, b1_stripe() as int)));
}

/// `args_ok` gives `b1_args_any`, and two different buffers' bytes are apart.
pub proof fn lemma_b1_args_ok_any(q: nat, args: Args)
    requires
        q < 3,
        args_ok(b1_deployment(), q, args),
    ensures
        b1_args_any(args),
        forall|b1: BufferId, b2: BufferId|
            b1.0 < b1_nbuf() && b2.0 < b1_nbuf() && b1 != b2 ==> #[trigger] b1_bytes_of(
                args,
                b1,
            ).disjoint(#[trigger] b1_bytes_of(args, b2)),
{
    reveal(b1_args_any);
    lemma_b1_frames(q);
    let f = b1_frame();
    assert(f.params.contains_key(b1_p_pos()));
    assert forall|b: BufferId| b.0 < b1_nbuf() implies #[trigger] args.base.contains_key(b) by {
        assert(f.buffers.contains_key(b));
    }
    assert forall|b1: BufferId, b2: BufferId|
        b1.0 < b1_nbuf() && b2.0 < b1_nbuf() && b1 != b2 implies #[trigger] b1_bytes_of(
        args,
        b1,
    ).disjoint(#[trigger] b1_bytes_of(args, b2)) by {
        assert(f.buffers.contains_key(b1) && f.buffers.contains_key(b2));
        assert(f.buffers[b1].alloc != f.buffers[b2].alloc);
        lemma_b1_buffer_bytes(q, args, b1);
        lemma_b1_buffer_bytes(q, args, b2);
    }
}

// ---------------------------------------------------------------- Index terms at any arguments
pub proof fn lemma_b1_konst_any(args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, b1_konst(c)) == Some(c),
{
}

/// `pos` at any arguments that have it.
pub proof fn lemma_b1_pos_any(args: Args, pt: Point)
    requires
        args.ints.contains_key(b1_p_pos()),
    ensures
        eval_linear(args, pt, b1_pos_lin()) == Some(args.ints[b1_p_pos()]),
        eval_linear(args, pt, lin(1, seq![(1int, Var::Param(b1_p_pos()))])) == Some(
            1 + args.ints[b1_p_pos()],
        ),
{
    reveal_with_fuel(sum_terms, 2);
    assert(b1_pos_lin().terms[0] == (1int, Var::Param(b1_p_pos())));
    let more = seq![(1int, Var::Param(b1_p_pos()))];
    assert(more[0] == (1int, Var::Param(b1_p_pos())));
}

/// Coordinate 0 as an index term.
pub proof fn lemma_b1_dim0_any(args: Args, pt: Point)
    requires
        pt.len() >= 1,
    ensures
        eval_linear(args, pt, lin(0, seq![(1int, dim(0))])) == Some(pt[0]),
{
    reveal_with_fuel(sum_terms, 2);
}

// ---------------------------------------------------------------- Write extents
/// A dense view writes inside its buffer.
pub proof fn lemma_b1_vec_wb(m: Mem, args: Args, b: BufferId, len: nat, x: Addr)
    requires
        len <= 4,
        args.base.contains_key(b),
        view_write_bytes(m, args, b1_v_vec(b, len)).contains(x),
    ensures
        b1_bytes_of(args, b).contains(x),
{
    lemma_b1_v_vec(b, len);
    let v = b1_v_vec(b, len);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
    assert(v.bounds[2] == b1_konst(len as int));
    lemma_b1_konst_any(args, pt, len as int);
    assert(0 <= pt[2] < len);
    let k = choose|k: int|
        0 <= k < v.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.write_units[k],
        ).contains(x);
    assert(k == 0);
    assert(v.write_units[0] == b1_cell(b));
    lemma_b1_cell_at(m, args, b, pt);
}

/// The page-table range fact at point `[j]` bounds word `j`: `0 <= PT[j] <= b1_npage() - 1`.
pub proof fn lemma_b1_pt_range_word(m: Mem, args: Args, j: int)
    requires
        args.ints.contains_key(b1_p_pos()),
        0 <= j <= args.ints[b1_p_pos()],
        holds(no_codecs(), m, args, IMap::empty(), b1_pt_in_range(0), IMap::empty()),
    ensures
        word_value(m, args, seq![j], b1_pt_word(0, lin(0, seq![(1int, dim(0))]))) is Some,
        0 <= word_value(m, args, seq![j], b1_pt_word(0, lin(0, seq![(1int, dim(0))])))->Some_0
            <= b1_npage() - 1,
{
    reveal(b1_pt_in_range);
    let a = b1_pt_in_range(0);
    let w = b1_pt_word(0, lin(0, seq![(1int, dim(0))]));
    let c = aff(b1_konst(b1_npage() as int - 1), seq![(-1int, w)]);
    let pt = seq![j];
    assert(a->AllHold_rank == 1 && a->AllHold_guards == Seq::<Affine>::empty()
        && a->AllHold_conclusion == c);
    assert(a->AllHold_bounds == seq![lin(1, seq![(1int, Var::Param(b1_p_pos()))])]);
    lemma_b1_pos_any(args, pt);
    assert(in_box(args, pt, 1, a->AllHold_bounds));
    assert(guards_hold(m, args, pt, Seq::<Affine>::empty()));
    let cv = eval_affine(m, args, pt, c);
    assert(cv is Some && cv->Some_0 >= 0);
    assert(c.words.len() == 1 && c.words[0] == (-1int, w));
    lemma_b1_konst_any(args, pt, b1_npage() as int - 1);
    reveal_with_fuel(sum_words, 2);
    assert(sum_words(m, args, pt, c.words, 0) == Some(0int));
    let wv = word_value(m, args, pt, w);
    assert(wv is Some);
    assert(cv->Some_0 == b1_npage() as int - 1 - wv->Some_0);
    assert(w.kind == WordKind::U32 && word_width(w.kind) == 4);
    lemma_b1_dim0_any(args, pt);
    let bs = read_bytes(m, word_addr(args, pt, w)->Some_0, 4).unwrap();
    assert(wv->Some_0 == decode_word(WordKind::U32, bs));
    assert(decode_word(WordKind::U32, bs) == le_u32(bs));
    assert(le_u32(bs) >= 0);
}

/// The KV write view writes inside rank 0's KV pool, where its event's page-table range fact holds.
pub proof fn lemma_b1_kvw_wb(m: Mem, args: Args, x: Addr)
    requires
        b1_args_any(args),
        holds(no_codecs(), m, args, IMap::empty(), b1_pt_in_range(0), IMap::empty()),
        view_write_bytes(m, args, b1_v_kv_write(0, 2)).contains(x),
    ensures
        b1_bytes_of(args, b1_b_kv(0)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_v_kv_write(0, 2);
    let v = b1_v_kv_write(0, 2);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
    assert(v.bounds[2] == b1_konst(2));
    lemma_b1_konst_any(args, pt, 2);
    assert(pt.len() == 3 && 0 <= pt[2] < 2);
    let k = choose|k: int|
        0 <= k < v.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.write_units[k],
        ).contains(x);
    assert(k == 0);
    assert(v.write_units[0] == b1_kv_cell(0, b1_pos_lin()));
    // The word the cell reads is PT[pos], the same word the range fact bounds at point [pos].
    let p = args.ints[b1_p_pos()];
    let wp = b1_pt_word(0, b1_pos_lin());
    let wd = b1_pt_word(0, lin(0, seq![(1int, dim(0))]));
    lemma_b1_pos_any(args, pt);
    lemma_b1_dim0_any(args, seq![p]);
    assert(args.base.contains_key(b1_b_pt(0)));
    assert(word_addr(args, pt, wp) == word_addr(args, seq![p], wd));
    assert(word_value(m, args, pt, wp) == word_value(m, args, seq![p], wd));
    lemma_b1_pt_range_word(m, args, p);
    let page = word_value(m, args, pt, wp)->Some_0;
    assert(args.base.contains_key(b1_b_kv(0)));
    lemma_b1_kv_cell_at(m, args, 0, b1_pos_lin(), pt, PageNo(page));
}

// ---------------------------------------------------------------- What the page-table range fact
// reads
/// `b1_pt_in_range(0)` reads only page-table rank 0's words `PT[0..=pos]`, in any memory.
pub proof fn lemma_b1_pt_fp(m: Mem, args: Args, x: Addr)
    requires
        b1_args_any(args),
        footprint(m, args, b1_pt_in_range(0)).contains(x),
    ensures
        b1_bytes_of(args, b1_b_pt(0)).contains(x),
{
    reveal(b1_args_any);
    reveal(b1_pt_in_range);
    let a = b1_pt_in_range(0);
    let w = b1_pt_word(0, lin(0, seq![(1int, dim(0))]));
    let c = aff(b1_konst(b1_npage() as int - 1), seq![(-1int, w)]);
    let bounds = seq![lin(1, seq![(1int, Var::Param(b1_p_pos()))])];
    assert(a->AllHold_rank == 1 && a->AllHold_guards == Seq::<Affine>::empty()
        && a->AllHold_conclusion == c && a->AllHold_bounds == bounds);
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, 1, bounds) && (guards_reads(args, pt, Seq::<Affine>::empty()).contains(x)
            || (guards_hold(m, args, pt, Seq::<Affine>::empty()) && affine_reads(
            args,
            pt,
            c,
        ).contains(x)));
    lemma_b1_pos_any(args, pt);
    assert(bounds[0] == lin(1, seq![(1int, Var::Param(b1_p_pos()))]));
    assert(eval_linear(args, pt, bounds[0]) == Some(1 + args.ints[b1_p_pos()]));
    assert(0 <= pt[0] <= 1);
    assert(!guards_reads(args, pt, Seq::<Affine>::empty()).contains(x));
    let k = choose|k: int|
        0 <= k < c.words.len() && #[trigger] word_bytes(args, pt, c.words[k].1).contains(x);
    assert(c.words[0] == (-1int, w));
    assert(k == 0);
    lemma_b1_dim0_any(args, pt);
    assert(args.base.contains_key(b1_b_pt(0)));
    assert(word_width(w.kind) == 4);
    assert(word_addr(args, pt, w) == Some(addr_plus(args.base[b1_b_pt(0)], 4 * pt[0])));
}

// ---------------------------------------------------------------- Every event but the page-table
// unit's
/// The buffer write `i` of event `j` of contract `c` lands in, for every contract but 14, the
/// page-table unit. Contract 16, the host's read, writes nothing.
#[verifier::opaque]
pub open spec fn b1_wbuf(c: nat, j: int, i: int) -> BufferId {
    if c == 0 {
        b1_b_table(1)
    } else if c == 1 {
        b1_b_x(0)
    } else if c == 2 {
        b1_b_x(1)
    } else if c == 3 {
        b1_b_kv(0)
    } else if c == 4 {
        b1_b_q(1)
    } else if c == 5 {
        b1_b_q(0)
    } else if c == 6 {
        if j == 0 {
            b1_b_scr(0)
        } else {
            b1_b_att(0)
        }
    } else if c == 7 {
        b1_b_act(0)
    } else if c == 8 {
        b1_b_act(1)
    } else if c == 9 {
        b1_b_ar(0)
    } else if c == 10 {
        b1_b_ar(1)
    } else if c == 11 {
        if i == 0 {
            b1_b_ar(0)
        } else {
            b1_b_ar(1)
        }
    } else if c == 12 {
        b1_b_log(0)
    } else if c == 13 {
        b1_b_next(0)
    } else if c == 15 {
        b1_b_next_host()
    } else {
        // The host's read (contract 16) has no write; no statement reads this value.
        b1_b_scr(0)
    }
}

/// Those buffers are real buffers and none is page-table rank 0's.
pub proof fn lemma_b1_wbuf_ok(c: nat, j: int, i: int)
    requires
        c != 14,
        c <= 16,
    ensures
        b1_wbuf(c, j, i).0 < b1_nbuf(),
        b1_wbuf(c, j, i) != b1_b_pt(0),
{
    reveal(b1_wbuf);
}

// ---------------------------------------------------------------- One lemma per contract
pub proof fn lemma_b1_writes_inside_table(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_table().events.len(),
        0 <= i < b1_k_table().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_table().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_table(1)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_table();
    lemma_b1_vec_wb(m, args, b1_b_table(1), 2, x);
}

pub proof fn lemma_b1_writes_inside_norm(j: int, i: int, m: Mem, args: Args, x: Addr, r: nat)
    requires
        r < 2,
        0 <= j < b1_k_norm(r).events.len(),
        0 <= i < b1_k_norm(r).events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_norm(r).events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_x(r)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_norm(r);
    lemma_b1_vec_wb(m, args, b1_b_x(r), 2, x);
}

pub proof fn lemma_b1_writes_inside_kv(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_kv().events.len(),
        0 <= i < b1_k_kv().events[j].writes.len(),
        b1_args_any(args),
        ints_hold(b1_k_kv().events[j].int_pre, m, args),
        view_write_bytes(m, args, b1_k_kv().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_kv(0)).contains(x),
{
    lemma_b1_k_kv();
    assert(b1_k_kv().events[j].int_pre[0] == b1_pt_in_range(0));
    lemma_b1_kvw_wb(m, args, x);
}

pub proof fn lemma_b1_writes_inside_q(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_q().events.len(),
        0 <= i < b1_k_q().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_q().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_q(1)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_q();
    lemma_b1_vec_wb(m, args, b1_b_q(1), 2, x);
}

pub proof fn lemma_b1_writes_inside_copy_q(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_copy_q().events.len(),
        0 <= i < b1_k_copy_q().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_copy_q().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_q(0)).contains(x),
{
    reveal(b1_copy);
    reveal(b1_args_any);
    lemma_b1_k_copy_q();
    lemma_b1_vec_wb(m, args, b1_b_q(0), 2, x);
}

pub proof fn lemma_b1_writes_inside_attn(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_attn().events.len(),
        0 <= i < b1_k_attn().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_attn().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(
            args,
            if j == 0 {
                b1_b_scr(0)
            } else {
                b1_b_att(0)
            },
        ).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_attn();
    if j == 0 {
        lemma_b1_vec_wb(m, args, b1_b_scr(0), 2, x);
    } else {
        lemma_b1_vec_wb(m, args, b1_b_att(0), 2, x);
    }
}

pub proof fn lemma_b1_writes_inside_fused(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_fused().events.len(),
        0 <= i < b1_k_fused().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_fused().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_act(0)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_fused();
    lemma_b1_vec_wb(m, args, b1_b_act(0), 2, x);
}

pub proof fn lemma_b1_writes_inside_copy_act(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_copy_act().events.len(),
        0 <= i < b1_k_copy_act().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_copy_act().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_act(1)).contains(x),
{
    reveal(b1_copy);
    reveal(b1_args_any);
    lemma_b1_k_copy_act();
    lemma_b1_vec_wb(m, args, b1_b_act(1), 2, x);
}

pub proof fn lemma_b1_writes_inside_mlp_part(j: int, i: int, m: Mem, args: Args, x: Addr, r: nat)
    requires
        r < 2,
        0 <= j < b1_k_mlp_part(r).events.len(),
        0 <= i < b1_k_mlp_part(r).events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_mlp_part(r).events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_ar(r)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_mlp_part(r);
    lemma_b1_vec_wb(m, args, b1_b_ar(r), 2, x);
}

pub proof fn lemma_b1_writes_inside_allreduce(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_allreduce().events.len(),
        0 <= i < b1_k_allreduce().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_allreduce().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(
            args,
            if i == 0 {
                b1_b_ar(0)
            } else {
                b1_b_ar(1)
            },
        ).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_allreduce();
    if i == 0 {
        lemma_b1_vec_wb(m, args, b1_b_ar(0), 2, x);
    } else {
        lemma_b1_vec_wb(m, args, b1_b_ar(1), 2, x);
    }
}

pub proof fn lemma_b1_writes_inside_logits(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_logits().events.len(),
        0 <= i < b1_k_logits().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_logits().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_log(0)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_logits();
    lemma_b1_vec_wb(m, args, b1_b_log(0), 2, x);
}

pub proof fn lemma_b1_writes_inside_next(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_next().events.len(),
        0 <= i < b1_k_next().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_next().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_next(0)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_next();
    lemma_b1_vec_wb(m, args, b1_b_next(0), 1, x);
}

/// Write `i` of event `j` of contract `c` (not the page-table unit) lands in `b1_wbuf(c, j, i)`.
pub proof fn lemma_b1_write_in(c: nat, j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        c != 14,
        c <= 16,
        0 <= j < b1_contract_of(c).events.len(),
        0 <= i < b1_contract_of(c).events[j].writes.len(),
        b1_args_any(args),
        ints_hold(b1_contract_of(c).events[j].int_pre, m, args),
        view_write_bytes(m, args, b1_contract_of(c).events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_wbuf(c, j, i)).contains(x),
{
    reveal(b1_contract_of);
    reveal(b1_wbuf);
    if c == 0 {
        lemma_b1_writes_inside_table(j, i, m, args, x);
    } else if c == 1 || c == 2 {
        lemma_b1_writes_inside_norm(j, i, m, args, x, (c - 1) as nat);
    } else if c == 3 {
        lemma_b1_writes_inside_kv(j, i, m, args, x);
    } else if c == 4 {
        lemma_b1_writes_inside_q(j, i, m, args, x);
    } else if c == 5 {
        lemma_b1_writes_inside_copy_q(j, i, m, args, x);
    } else if c == 6 {
        lemma_b1_writes_inside_attn(j, i, m, args, x);
    } else if c == 7 {
        lemma_b1_writes_inside_fused(j, i, m, args, x);
    } else if c == 8 {
        lemma_b1_writes_inside_copy_act(j, i, m, args, x);
    } else if c == 9 || c == 10 {
        lemma_b1_writes_inside_mlp_part(j, i, m, args, x, (c - 9) as nat);
    } else if c == 11 {
        lemma_b1_writes_inside_allreduce(j, i, m, args, x);
    } else if c == 12 {
        lemma_b1_writes_inside_logits(j, i, m, args, x);
    } else if c == 13 {
        lemma_b1_writes_inside_next(j, i, m, args, x);
    } else if c == 15 {
        lemma_b1_writes_inside_readback(j, i, m, args, x);
    } else {
        lemma_b1_k_host_read();
    }
}

/// The host readback (contract 15) writes inside the host buffer.
pub proof fn lemma_b1_writes_inside_readback(j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        0 <= j < b1_k_readback().events.len(),
        0 <= i < b1_k_readback().events[j].writes.len(),
        b1_args_any(args),
        view_write_bytes(m, args, b1_k_readback().events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_b_next_host()).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_k_readback();
    lemma_b1_vec_wb(m, args, b1_b_next_host(), 1, x);
}

/// Unit `u` of plan `q` runs contract `b1_unit_cid(q, u)`.
pub open spec fn b1_unit_cid(q: nat, u: int) -> nat {
    if q == 0 {
        0
    } else if q == 1 {
        b1_prefill_contract(u as nat).0
    } else {
        b1_decode_contract(u as nat).0
    }
}

pub proof fn lemma_b1_unit_cid(q: nat, u: int)
    requires
        q < 3,
        0 <= u < b1_deployment().plans[q as int].units.len(),
    ensures
        contract_of(b1_deployment(), q, u) == b1_contract_of(b1_unit_cid(q, u)),
        b1_unit_cid(q, u) <= 16,
{
    reveal(b1_contract_of);
    if q == 0 {
        lemma_b1_load_unit(u);
    } else if q == 1 {
        lemma_b1_prefill_unit(u);
    } else {
        lemma_b1_decode_unit(u);
    }
}

/// **Every event but the page-table unit's writes nothing `b1_pt_in_range(0)` reads**, at every
/// argument the plan's frame admits. The range fact is what the KV write and the attention's first
/// launch ask for in their `int_pre`; the page-table unit, which posts it, asks for the prefix's
/// page word instead.
pub proof fn lemma_b1_writes_miss_pt(q: nat, args: Args, u: int, j: int)
    requires
        q < 3,
        args_ok(b1_deployment(), q, args),
        plan_event(b1_deployment(), q, u, j),
        b1_unit_cid(q, u) != 14,
    ensures
        writes_disjoint_from_fact(
            contract_of(b1_deployment(), q, u).events[j],
            args,
            b1_pt_in_range(0),
        ),
{
    lemma_b1_unit_cid(q, u);
    lemma_b1_args_ok_any(q, args);
    let c = b1_unit_cid(q, u);
    assert(c != 14 && c <= 16);
    let e = b1_contract_of(c).events[j];
    assert forall|m1: Mem, m2: Mem| #[trigger]
        ints_hold(e.int_pre, m1, args) implies views_write_bytes(m1, args, e.writes).disjoint(
        #[trigger] footprint(m2, args, b1_pt_in_range(0)),
    ) by {
        assert forall|x: Addr| views_write_bytes(m1, args, e.writes).contains(x) implies !footprint(
            m2,
            args,
            b1_pt_in_range(0),
        ).contains(x) by {
            let i = choose|i: int|
                0 <= i < e.writes.len() && #[trigger] view_write_bytes(
                    m1,
                    args,
                    e.writes[i],
                ).contains(x);
            lemma_b1_write_in(c, j, i, m1, args, x);
            lemma_b1_wbuf_ok(c, j, i);
            if footprint(m2, args, b1_pt_in_range(0)).contains(x) {
                lemma_b1_pt_fp(m2, args, x);
                assert(b1_bytes_of(args, b1_wbuf(c, j, i)).disjoint(b1_bytes_of(args, b1_b_pt(0))));
            }
        }
    }
}

// ---------------------------------------------------------------- Every contract, and reads of a
// dense Stores (value half)
/// The page-table row view writes inside page-table rank 0's tile.
pub proof fn lemma_b1_ptv_wb(m: Mem, args: Args, x: Addr)
    requires
        b1_args_any(args),
        view_write_bytes(m, args, b1_v_pt(0)).contains(x),
    ensures
        b1_bytes_of(args, b1_b_pt(0)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_v_pt(0);
    let v = b1_v_pt(0);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
    lemma_b1_pos_any(args, pt);
    assert(v.bounds[0] == lin(1, seq![(1int, Var::Param(b1_p_pos()))]));
    assert(eval_linear(args, pt, v.bounds[0]) == Some(1 + args.ints[b1_p_pos()]));
    assert(pt.len() == 1 && 0 <= pt[0] <= 1);
    let k = choose|k: int|
        0 <= k < v.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.write_units[k],
        ).contains(x);
    assert(k == 0);
    let c = b1_pt_cell(0);
    reveal_with_fuel(sum_terms, 2);
    assert(c.offset.linear.terms[0] == (4int, dim(0)));
    assert(eval_linear(args, pt, c.offset.linear) == Some(4 * pt[0]));
    assert(eval_affine(m, args, pt, c.offset) == Some(4 * pt[0]));
    assert(args.base.contains_key(b1_b_pt(0)));
    assert(cell_addr(m, args, pt, c) == Some(addr_plus(args.base[b1_b_pt(0)], 4 * pt[0])));
}

/// The buffer write `i` of event `j` of any contract lands in (the page-table unit, contract 14,
/// writes page-table rank 0's row).
pub open spec fn b1_wbuf_all(c: nat, j: int, i: int) -> BufferId {
    if c == 14 {
        b1_b_pt(0)
    } else {
        b1_wbuf(c, j, i)
    }
}

/// Write `i` of event `j` of any contract lands in `b1_wbuf_all(c, j, i)`, a buffer of the frame.
pub proof fn lemma_b1_write_all(c: nat, j: int, i: int, m: Mem, args: Args, x: Addr)
    requires
        c <= 16,
        0 <= j < b1_contract_of(c).events.len(),
        0 <= i < b1_contract_of(c).events[j].writes.len(),
        b1_args_any(args),
        ints_hold(b1_contract_of(c).events[j].int_pre, m, args),
        view_write_bytes(m, args, b1_contract_of(c).events[j].writes[i]).contains(x),
    ensures
        b1_bytes_of(args, b1_wbuf_all(c, j, i)).contains(x),
        b1_wbuf_all(c, j, i).0 < b1_nbuf(),
{
    reveal(b1_contract_of);
    if c == 14 {
        lemma_b1_k_pt();
        lemma_b1_ptv_wb(m, args, x);
    } else {
        lemma_b1_write_in(c, j, i, m, args, x);
        lemma_b1_wbuf_ok(c, j, i);
    }
}

/// Event `j` of contract `c` writes no byte of buffer `b` (its writes land in
/// `b1_wbuf_all(c, j, 0)` and `b1_wbuf_all(c, j, 1)`).
pub open spec fn b1_avoid(c: nat, j: int, b: BufferId) -> bool {
    b1_wbuf_all(c, j, 0) != b && b1_wbuf_all(c, j, 1) != b
}

/// A target that reads no index word.
pub open spec fn b1_wordless(t: TargetName) -> bool {
    t.group.words.len() == 0 && t.index.words.len() == 0 && t.element.words.len() == 0
}

/// Current-step and load-step targets read no index word.
pub proof fn lemma_b1_wordless_all()
    ensures
        forall|n: GraphNodeId| #[trigger] b1_wordless(b1_t_cur(n)),
        forall|n: GraphNodeId| #[trigger] b1_wordless(b1_t_load(n)),
{
    assert forall|n: GraphNodeId| #[trigger] b1_wordless(b1_t_cur(n)) by {
        lemma_b1_t_cur(n);
    }
    assert forall|n: GraphNodeId| #[trigger] b1_wordless(b1_t_load(n)) by {
        lemma_b1_t_load(n);
    }
}

/// A dense `Stores` reads only its buffer's tile (no index word: its cell offset and its target are
/// word-free).
pub proof fn lemma_b1_dense_fp(m: Mem, args: Args, b: BufferId, len: nat, t: TargetName, x: Addr)
    requires
        len <= 4,
        args.base.contains_key(b),
        b1_wordless(t),
        footprint(m, args, MemAssert::Stores { view: b1_v_vec(b, len), target: t }).contains(x),
    ensures
        b1_bytes_of(args, b).contains(x),
{
    lemma_b1_v_vec(b, len);
    let v = b1_v_vec(b, len);
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x) || (
        guards_hold(m, args, pt, v.guards) && (cells_reads(args, pt, v.cells).contains(x)
            || target_reads(args, pt, t).contains(x) || cells_bytes(m, args, pt, v.cells).contains(
            x,
        ))));
    assert(!guards_reads(args, pt, v.guards).contains(x));
    assert(v.cells[0] == b1_cell(b));
    assert(!cells_reads(args, pt, v.cells).contains(x));
    assert(!affine_reads(args, pt, t.group).contains(x));
    assert(!affine_reads(args, pt, t.index).contains(x));
    assert(!affine_reads(args, pt, t.element).contains(x));
    assert(!target_reads(args, pt, t).contains(x));
    assert(v.bounds[2] == b1_konst(len as int));
    lemma_b1_konst_any(args, pt, len as int);
    assert(0 <= pt[2] < len);
    let k = choose|k: int|
        0 <= k < v.cells.len() && #[trigger] cell_bytes(m, args, pt, v.cells[k]).contains(x);
    assert(k == 0);
    lemma_b1_cell_at(m, args, b, pt);
}

/// **An event that avoids buffer `b` writes nothing a dense `Stores` of `b` reads**, at every
/// admitted argument (the value half's quietness, `vals_quiet`).
pub proof fn lemma_b1_miss_dense(
    q: nat,
    args: Args,
    u: int,
    j: int,
    b: BufferId,
    len: nat,
    t: TargetName,
)
    requires
        q < 3,
        args_ok(b1_deployment(), q, args),
        plan_event(b1_deployment(), q, u, j),
        b.0 < b1_nbuf(),
        len <= 4,
        b1_wordless(t),
        b1_avoid(b1_unit_cid(q, u), j, b),
    ensures
        writes_miss_at(
            contract_of(b1_deployment(), q, u).events[j],
            args,
            MemAssert::Stores { view: b1_v_vec(b, len), target: t },
        ),
{
    reveal(b1_args_any);
    reveal(b1_wbuf);
    reveal(writes_miss_at);
    lemma_b1_unit_cid(q, u);
    lemma_b1_args_ok_any(q, args);
    let c = b1_unit_cid(q, u);
    let e = b1_contract_of(c).events[j];
    let a = MemAssert::Stores { view: b1_v_vec(b, len), target: t };
    assert forall|m: Mem| #[trigger] ints_hold(e.int_pre, m, args) implies views_write_bytes(
        m,
        args,
        e.writes,
    ).disjoint(footprint(m, args, a)) by {
        assert forall|x: Addr| views_write_bytes(m, args, e.writes).contains(x) implies !footprint(
            m,
            args,
            a,
        ).contains(x) by {
            let i = choose|i: int|
                0 <= i < e.writes.len() && #[trigger] view_write_bytes(
                    m,
                    args,
                    e.writes[i],
                ).contains(x);
            lemma_b1_write_all(c, j, i, m, args, x);
            assert(b1_wbuf_all(c, j, i) == b1_wbuf_all(c, j, 0) || b1_wbuf_all(c, j, i)
                == b1_wbuf_all(c, j, 1));
            if footprint(m, args, a).contains(x) {
                lemma_b1_dense_fp(m, args, b, len, t, x);
                assert(b1_bytes_of(args, b1_wbuf_all(c, j, i)).disjoint(b1_bytes_of(args, b)));
            }
        }
    }
}

} // verus!
