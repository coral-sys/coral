//! The run's head units meet their contracts: the final norms, the shares, the joint gather and
//! both permutes, at a serving record's arguments (`run_args(rec)`: one item, a share of one
//! element, two logits, one row a block). Also the local kernels' and the rank-major view's helpers
//! the body and head share.
//!
//! Each lemma takes any execution whose memories hold the given values, by their bytes, and which
//! touched only what the unit's views cover (`wh_touched`). The run (`serve_run`) supplies both.
#[cfg(verus_keep_ghost)]
use crate::buffers::{lemma_row_is_tile, t_acc};
use crate::head_model::*;
use crate::head_units::*;
use crate::head_view::*;
use crate::joint::*;
use crate::local::*;
use crate::model::*;
use crate::one_item::*;
use crate::packed_rows::*;
#[cfg(verus_keep_ghost)]
use crate::serve_run::{lemma_run_base, lemma_run_ints, run_args, run_buffer};
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the run supplies
/// One event at the witness's arguments, which loaded and stored only what the unit's views cover.
#[verifier::opaque]
pub open spec fn wh_touched(rec: nat, k: KernelContract, ev: UnitEvent) -> bool {
    &&& ev.args == run_args(rec)
    &&& ev.events.len() == 1
    &&& ev.events[0].loads.subset_of(views_footprint(ev.events[0].m0, ev.args, k.events[0].reads))
    &&& ev.events[0].stores.subset_of(
        views_write_bytes(ev.events[0].m0, ev.args, k.events[0].writes),
    )
    &&& same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores)
}

/// Buffer `b` holds the elements of `x`, from its first byte.
pub open spec fn wh_holds(
    rec: nat,
    sem: Sem,
    codec: CodecId,
    m: Mem,
    b: BufferId,
    x: Tensor,
) -> bool {
    row_decodes(sem.codecs, codec, m, run_args(rec).base[b], elem_bytes(), x)
}

/// The body value of item 0.
pub open spec fn wh_body(ev: UnitEvent, y: Tensor) -> bool {
    ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == y
}

/// A touched unit's events are safe, when its one event has no integer postcondition.
pub proof fn lemma_head_events(rec: nat, k: KernelContract, ev: UnitEvent)
    requires
        wh_touched(rec, k, ev),
        k.events.len() == 1,
        k.events[0].int_post.len() == 0,
    ensures
        events_safe(k, ev),
        ev.args == run_args(rec),
{
    reveal(wh_touched);
    reveal(events_safe);
    assert(ints_hold(k.events[0].int_post, ev.events[0].m1, ev.args));
}

// ---------------------------------------------------------------- The witness's tiles
/// The head's tiles and the sum's rows at the witness's arguments: one item, and one or two
/// elements.
pub proof fn lemma_head_tiles(rec: nat, r: nat)
    requires
        rec >= 1,
        r < 2,
    ensures
        tile_ok(run_args(rec), t_hslice(r), 1, 1),
        tile_ok(run_args(rec), t_acc(r), 1, 1),
        tile_ok(run_args(rec), t_fnorm(r), 1, 1),
        tile_ok(run_args(rec), t_share(r), 1, 1),
        tile_ok(run_args(rec), t_logits(r), 1, 2),
        rm_ok(run_args(rec), r, 1, 1, 1),
{
    lemma_run_ints(rec);
    lemma_run_base(rec);
    assert(run_buffer(b_hslice(r)) && run_buffer(b_acc(r)) && run_buffer(b_fnorm(r)) && run_buffer(
        b_share(r),
    ) && run_buffer(b_gather(r)) && run_buffer(b_logits(r)));
    assert(elem_bytes() * 1 == elem_bytes() && elem_bytes() * 1 * (1 - 1) == 0);
}

/// One item, and the two lengths the head's body nodes declare.
pub proof fn lemma_head_counts(rec: nat, pt: Point)
    ensures
        eval_linear(run_args(rec), pt, param(p_b())) == Some(1int),
        eval_linear(run_args(rec), pt, param(p_n())) == Some(1int),
        eval_linear(run_args(rec), pt, param(p_share())) == Some(1int),
        eval_linear(run_args(rec), pt, param(p_v())) == Some(2int),
{
    lemma_run_ints(rec);
    lemma_lin_var(run_args(rec), pt, Var::Param(p_b()), 1);
    lemma_lin_var(run_args(rec), pt, Var::Param(p_n()), 1);
    lemma_lin_var(run_args(rec), pt, Var::Param(p_share()), 1);
    lemma_lin_var(run_args(rec), pt, Var::Param(p_v()), 2);
}

// ---------------------------------------------------------------- The final norms
/// Rank `r`'s final norm: its copy `s` of the sum in, `y` out.
pub proof fn lemma_head_fnorm(
    rec: nat,
    r: nat,
    codec: CodecId,
    sem: Sem,
    ev: UnitEvent,
    s: Tensor,
    y: Tensor,
)
    requires
        rec >= 1,
        r < 2,
        s.len() == 1 && y.len() == 1,
        wh_touched(rec, local_contract(fnorm_local(r, codec)), ev),
        wh_holds(rec, sem, codec, entry(ev), b_acc(r), s),
        wh_holds(rec, sem, codec, exit(ev), b_fnorm(r), y),
        wh_body(ev, y),
        (sem.policy.rel)(op_fnorm(), one_member_each(seq![s]), y),
    ensures
        meets(local_contract(fnorm_local(r, codec)), sem, ev),
        no_item_faulted(sem.codecs, local_contract(fnorm_local(r, codec)), ev),
{
    let (l, cx) = (fnorm_local(r, codec), sem.codecs);
    let xs = seq![s];
    lemma_fnorm_local(r, codec);
    lemma_head_local_events(rec, l, ev);
    lemma_head_tiles(rec, r);
    lemma_head_counts(rec, Seq::empty());
    lemma_head_counts(rec, seq![0int]);
    lemma_row_is_tile(r, codec);
    lemma_tile_holds(cx, entry(ev), run_args(rec), t_acc(r), codec, s);
    lemma_tile_holds(cx, exit(ev), run_args(rec), t_fnorm(r), codec, y);
    assert forall|p: int| 0 <= p < xs.len() implies row_reads(
        cx,
        entry(ev),
        ev.args,
        #[trigger] l.ins[p],
        xs[p],
    ) by {
        assert(p == 0);
    }
    lemma_local_meets(l, sem, ev, xs, y);
}

// ---------------------------------------------------------------- The shares
/// The share's three views read its three tensors.
pub proof fn lemma_head_share_views(
    rec: nat,
    r: nat,
    codec: CodecId,
    sem: Sem,
    m0: Mem,
    m1: Mem,
    w: Tensor,
    s: Tensor,
    y: Tensor,
)
    requires
        rec >= 1,
        r < 2,
        w.len() == 1 && s.len() == 1 && y.len() == 1,
        wh_holds(rec, sem, codec, m0, b_hslice(r), w),
        wh_holds(rec, sem, codec, m0, b_fnorm(r), s),
        wh_holds(rec, sem, codec, m1, b_share(r), y),
    ensures
        row_reads(sem.codecs, m0, run_args(rec), tile_view(t_hslice(r), codec), w),
        row_reads(sem.codecs, m0, run_args(rec), tile_view(t_fnorm(r), codec), s),
        row_stores(sem.codecs, m1, run_args(rec), tile_view(t_share(r), codec), y),
{
    lemma_head_tiles(rec, r);
    lemma_tile_holds(sem.codecs, m0, run_args(rec), t_hslice(r), codec, w);
    lemma_tile_holds(sem.codecs, m0, run_args(rec), t_fnorm(r), codec, s);
    lemma_tile_holds(sem.codecs, m1, run_args(rec), t_share(r), codec, y);
}

/// Rank `r`'s share: its head slice `w` and its final norm `s` in, `y` out.
pub proof fn lemma_head_share(
    rec: nat,
    r: nat,
    codec: CodecId,
    sem: Sem,
    ev: UnitEvent,
    w: Tensor,
    s: Tensor,
    y: Tensor,
)
    requires
        rec >= 1,
        r < 2,
        w.len() == 1 && s.len() == 1 && y.len() == 1,
        wh_touched(rec, local_contract(share_local(r, codec)), ev),
        wh_holds(rec, sem, codec, entry(ev), b_hslice(r), w),
        wh_holds(rec, sem, codec, entry(ev), b_fnorm(r), s),
        wh_holds(rec, sem, codec, exit(ev), b_share(r), y),
        wh_body(ev, y),
        (sem.policy.rel)(op_hpart(r), one_member_each(seq![w, s]), y),
    ensures
        meets(local_contract(share_local(r, codec)), sem, ev),
        no_item_faulted(sem.codecs, local_contract(share_local(r, codec)), ev),
{
    let l = share_local(r, codec);
    lemma_share_local(r, codec);
    lemma_head_local_events(rec, l, ev);
    lemma_head_counts(rec, Seq::empty());
    lemma_head_counts(rec, seq![0int]);
    lemma_head_share_views(rec, r, codec, sem, entry(ev), exit(ev), w, s, y);
    lemma_local_meets_two_ports(l, sem, ev, w, s, y);
}

/// A touched local kernel's events are safe.
pub proof fn lemma_head_local_events(rec: nat, l: Local, ev: UnitEvent)
    requires
        wh_touched(rec, local_contract(l), ev),
    ensures
        events_safe(local_contract(l), ev),
        ev.args == run_args(rec),
{
    lemma_local_event_shape(l);
    lemma_head_events(rec, local_contract(l), ev);
}

/// The gather's body reads its inputs in order, and both outputs are its result.
proof fn lemma_head_gather_order(codec: CodecId)
    ensures
        computes_in_order(gather_contract(codec)),
{
    let k = gather_contract(codec);
    lemma_gather_contract(codec);
    assert(computes_in_order(k)) by {
        reveal(computes_in_order);
        assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] k.body[0].args[p]
            == Operand::Input(p as nat) by {
            assert(p == 0 || p == 1);
        }
        assert forall|o: int| 0 <= o < k.outputs.len() implies (#[trigger] k.outputs[o]).source
            == Operand::Body(0) by {
            assert(o == 0 || o == 1);
        }
    }
}

// ---------------------------------------------------------------- The joint gather
/// The gather is a computing unit of one event.
pub proof fn lemma_head_gather_shape(rec: nat, codec: CodecId, ev: UnitEvent)
    requires
        ev.args == run_args(rec),
    ensures
        one_item(gather_contract(codec), ev),
        computes_in_order(gather_contract(codec)),
        body_len(entry(ev), ev.args, gather_contract(codec), 0, 0) == Some(2int),
{
    lemma_no_pin();
    let k = gather_contract(codec);
    lemma_gather_contract(codec);
    lemma_head_counts(rec, Seq::empty());
    lemma_head_counts(rec, seq![0int]);
    lemma_aff_without_words(entry(ev), ev.args, Seq::empty(), param(p_b()));
    lemma_aff_without_words(entry(ev), ev.args, seq![0int], param(p_v()));
    assert(one_item(k, ev)) by {
        reveal(one_item);
        assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).members
            == one_member() && k.inputs[p].zero.len() == 0 by {
            assert(p == 0 || p == 1);
        }
    }
    lemma_head_gather_order(codec);
}

/// The gather's ports are the two ranks' shares.
pub proof fn lemma_head_gather_ports(
    rec: nat,
    codec: CodecId,
    cx: CodecEnv,
    ev: UnitEvent,
    a0: Tensor,
    a1: Tensor,
)
    requires
        rec >= 1,
        ev.args == run_args(rec),
        a0.len() == 1 && a1.len() == 1,
        row_decodes(cx, codec, entry(ev), run_args(rec).base[b_share(0)], elem_bytes(), a0),
        row_decodes(cx, codec, entry(ev), run_args(rec).base[b_share(1)], elem_bytes(), a1),
    ensures
        ports_read(cx, gather_contract(codec), ev, seq![a0, a1]),
{
    let (k, xs) = (gather_contract(codec), seq![a0, a1]);
    lemma_gather_contract(codec);
    lemma_head_tiles(rec, 0);
    lemma_head_tiles(rec, 1);
    lemma_tile_holds(cx, entry(ev), run_args(rec), t_share(0), codec, a0);
    lemma_tile_holds(cx, entry(ev), run_args(rec), t_share(1), codec, a1);
    reveal(ports_read);
    assert forall|p: int| 0 <= p < xs.len() implies row_reads(
        cx,
        entry(ev),
        ev.args,
        (#[trigger] k.inputs[p]).view,
        xs[p],
    ) by {
        assert(p == 0 || p == 1);
    }
}

/// The gather's outputs are both ranks' gather buffers.
pub proof fn lemma_head_gather_outs(
    rec: nat,
    codec: CodecId,
    cx: CodecEnv,
    ev: UnitEvent,
    y: Tensor,
)
    requires
        rec >= 1,
        ev.args == run_args(rec),
        y.len() == 2,
        row_decodes(cx, codec, exit(ev), run_args(rec).base[b_gather(0)], elem_bytes(), y),
        row_decodes(cx, codec, exit(ev), run_args(rec).base[b_gather(1)], elem_bytes(), y),
    ensures
        outputs_store(
            cx,
            gather_contract(codec),
            ev,
            Seq::new(gather_contract(codec).outputs.len(), |o: int| y),
        ),
{
    let k = gather_contract(codec);
    let ys = Seq::new(k.outputs.len(), |o: int| y);
    lemma_gather_contract(codec);
    lemma_head_tiles(rec, 0);
    lemma_head_tiles(rec, 1);
    lemma_rank_major_holds(cx, exit(ev), run_args(rec), 0, codec, 1, y);
    lemma_rank_major_holds(cx, exit(ev), run_args(rec), 1, codec, 1, y);
    reveal(outputs_store);
    assert forall|o: int| 0 <= o < ys.len() implies row_stores(
        cx,
        exit(ev),
        ev.args,
        (#[trigger] k.outputs[o]).view,
        ys[o],
    ) by {
        assert(o == 0 || o == 1);
    }
}

/// The joint gather: the two shares in, the whole logits `y` in both ranks' gather buffers.
pub proof fn lemma_head_gather(
    rec: nat,
    codec: CodecId,
    sem: Sem,
    ev: UnitEvent,
    a0: Tensor,
    a1: Tensor,
    y: Tensor,
)
    requires
        rec >= 1,
        a0.len() == 1 && a1.len() == 1 && y.len() == 2,
        wh_touched(rec, gather_contract(codec), ev),
        wh_holds(rec, sem, codec, entry(ev), b_share(0), a0),
        wh_holds(rec, sem, codec, entry(ev), b_share(1), a1),
        wh_holds(rec, sem, codec, exit(ev), b_gather(0), y),
        wh_holds(rec, sem, codec, exit(ev), b_gather(1), y),
        wh_body(ev, y),
        (sem.policy.rel)(op_concat(), one_member_each(seq![a0, a1]), y),
    ensures
        meets(gather_contract(codec), sem, ev),
        no_item_faulted(sem.codecs, gather_contract(codec), ev),
{
    let (k, xs) = (gather_contract(codec), seq![a0, a1]);
    lemma_gather_contract(codec);
    lemma_head_events(rec, k, ev);
    lemma_head_gather_shape(rec, codec, ev);
    lemma_head_gather_ports(rec, codec, sem.codecs, ev, a0, a1);
    lemma_head_gather_outs(rec, codec, sem.codecs, ev, y);
    assert(body_value_is(k, sem, ev, xs, y)) by {
        reveal(body_value_is);
    }
    lemma_compute_meets(k, sem, ev, xs, y);
}

// ---------------------------------------------------------------- The permutes
/// Rank `q`'s permute: the logits `x` from the gather buffer into its row.
pub proof fn lemma_head_permute(
    rec: nat,
    q: nat,
    codec: CodecId,
    sem: Sem,
    ev: UnitEvent,
    x: Tensor,
)
    requires
        rec >= 1,
        q < 2,
        x.len() == 2,
        wh_touched(rec, permute_contract(q, codec), ev),
        wh_holds(rec, sem, codec, entry(ev), b_gather(q), x),
        wh_holds(rec, sem, codec, exit(ev), b_logits(q), x),
    ensures
        meets(permute_contract(q, codec), sem, ev),
        no_item_faulted(sem.codecs, permute_contract(q, codec), ev),
{
    lemma_no_pin();
    let (k, cx) = (permute_contract(q, codec), sem.codecs);
    lemma_permute_contract(q, codec);
    lemma_head_events(rec, k, ev);
    lemma_head_tiles(rec, q);
    lemma_head_counts(rec, Seq::empty());
    lemma_aff_without_words(entry(ev), ev.args, Seq::empty(), param(p_b()));
    lemma_rank_major_holds(cx, entry(ev), run_args(rec), q, codec, 1, x);
    lemma_tile_holds(cx, exit(ev), run_args(rec), t_logits(q), codec, x);
    assert(one_item(k, ev)) by {
        reveal(one_item);
    }
    assert(copies_port(k)) by {
        reveal(copies_port);
    }
    lemma_copy_meets(k, sem, ev, x);
}

// ---------------------------------------------------------------- The rank-major view, the local
// kernels
/// Rank `q`'s rank-major logits at one item and one row a block: consecutive elements, so one row
/// of `2 * s`.
pub proof fn lemma_rank_major_holds(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    s: nat,
    x: Tensor,
)
    requires
        rm_ok(args, q, 1, s, 1),
        x.len() == 2 * s,
        row_decodes(cx, codec, m, args.base[b_gather(q)], elem_bytes(), x),
    ensures
        row_stores(cx, m, args, rm_view(q, codec), x),
        row_reads(cx, m, args, rm_view(q, codec), x),
{
    let (v, a) = (rm_view(q, codec), args.base[b_gather(q)]);
    lemma_rank_major_view(q, codec);
    assert(row_stores(cx, m, args, v, x)) by {
        reveal(row_stores);
        reveal(row_decodes);
        assert forall|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && pt.len() >= 1 && pt[0] == 0 implies pt.len() >= 3 && pt[1]
            == 0 && 0 <= pt[2] < x.len() && view_scalar(cx, m, args, v, pt) == Some(
            Scalar::Finite(x[pt[2]]),
        ) by {
            lemma_rank_major_point(m, args, q, codec, 1, s, 1, pt);
            lemma_rank_major_cell(m, args, q, 1, s, 1, pt);
            assert(0 * (elem_bytes() * s) == 0 && elem_bytes() * s * (1 - 1) == 0);
            assert(pt[3] * 0 == 0);
            assert(cell_decodes(
                cx,
                codec,
                m,
                addr_plus(a, elem_bytes() * pt[2]),
                elem_bytes(),
                Scalar::Finite(x[pt[2]]),
            ));
            lemma_cell_decodes(
                cx,
                m,
                args,
                v,
                pt,
                addr_plus(a, elem_bytes() * pt[2]),
                Scalar::Finite(x[pt[2]]),
            );
        }
    }
    lemma_rank_major_row(m, args, q, codec, 1, s, 1, 0);
    assert(bounds_in_order(v));
    lemma_row_reads(cx, m, args, v, x);
}

/// A local kernel's one event reads its ports' views and its side views, writes its output view and
/// its side views, and has no integer condition.
pub proof fn lemma_local_event_shape(l: Local)
    ensures
        local_contract(l).events.len() == 1,
        local_contract(l).events[0].reads == l.ins + l.side_reads,
        local_contract(l).events[0].writes == seq![l.out] + l.side_writes,
        local_contract(l).events[0].int_pre.len() == 0,
        local_contract(l).events[0].int_post.len() == 0,
{
    reveal(local_contract);
    reveal(joint_contract);
}

/// A local kernel's ports have no zero points and no pinned coordinate.
pub proof fn lemma_local_plain(l: Local, p: int)
    requires
        0 <= p < l.ins.len(),
    ensures
        local_contract(l).inputs[p].zero.len() == 0,
        local_contract(l).inputs[p].pin.get() is None,
{
    lemma_no_pin();
    reveal(local_contract);
    reveal(joint_contract);
}

/// A local kernel run on one item is a computing unit of one item.
pub proof fn lemma_local_one_item(l: Local, ev: UnitEvent)
    requires
        eval_linear(ev.args, Seq::empty(), l.items) == Some(1int),
        l.ins.len() > 0,
    ensures
        one_item(local_contract(l), ev),
        computes_in_order(local_contract(l)),
{
    lemma_no_pin();
    lemma_local_contract(l);
    lemma_aff_without_words(entry(ev), ev.args, Seq::empty(), l.items);
    lemma_local_plain(l, 0);
    assert forall|p: int| 0 <= p < l.ins.len() implies (#[trigger] local_contract(
        l,
    ).inputs[p]).members == one_member() && local_contract(l).inputs[p].pin.get() is None
        && local_contract(l).inputs[p].zero.len() == 0 by {
        lemma_local_plain(l, p);
        lemma_local_port(l, p);
    }
    assert forall|p: int| 0 <= p < l.ins.len() implies #[trigger] local_contract(l).body[0].args[p]
        == Operand::Input(p as nat) by {
        lemma_local_port(l, p);
    }
    reveal(one_item);
    reveal(computes_in_order);
}

/// **A local kernel meets its contract**: its views decode to `xs` before and to `y` after, `y` is
/// the body value, of the declared length, and the relation accepts it.
pub proof fn lemma_local_meets(l: Local, sem: Sem, ev: UnitEvent, xs: Seq<Tensor>, y: Tensor)
    requires
        events_safe(local_contract(l), ev),
        eval_linear(ev.args, Seq::empty(), l.items) == Some(1int),
        eval_linear(ev.args, seq![0int], l.len) == Some(y.len() as int),
        xs.len() == l.ins.len(),
        xs.len() > 0,
        forall|p: int|
            0 <= p < xs.len() ==> row_reads(
                sem.codecs,
                entry(ev),
                ev.args,
                #[trigger] l.ins[p],
                xs[p],
            ),
        row_stores(sem.codecs, exit(ev), ev.args, l.out, y),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == y,
        (sem.policy.rel)(l.op, one_member_each(xs), y),
    ensures
        meets(local_contract(l), sem, ev),
        no_item_faulted(sem.codecs, local_contract(l), ev),
{
    let k = local_contract(l);
    lemma_local_one_item(l, ev);
    lemma_local_contract(l);
    lemma_aff_without_words(entry(ev), ev.args, seq![0int], l.len);
    assert(ports_read(sem.codecs, k, ev, xs)) by {
        reveal(ports_read);
        assert forall|p: int| 0 <= p < xs.len() implies row_reads(
            sem.codecs,
            entry(ev),
            ev.args,
            (#[trigger] k.inputs[p]).view,
            xs[p],
        ) by {
            lemma_local_port(l, p);
            assert(row_reads(sem.codecs, entry(ev), ev.args, l.ins[p], xs[p]));
        }
    }
    assert(body_value_is(k, sem, ev, xs, y)) by {
        reveal(body_value_is);
    }
    let ys = Seq::new(k.outputs.len(), |o: int| y);
    assert(outputs_store(sem.codecs, k, ev, ys)) by {
        reveal(outputs_store);
        assert forall|o: int| 0 <= o < ys.len() implies row_stores(
            sem.codecs,
            exit(ev),
            ev.args,
            (#[trigger] k.outputs[o]).view,
            ys[o],
        ) by {
            assert(o == 0);
        }
    }
    lemma_compute_meets(k, sem, ev, xs, y);
}

/// The same for two ports, one fact a port.
pub proof fn lemma_local_meets_two_ports(
    l: Local,
    sem: Sem,
    ev: UnitEvent,
    x0: Tensor,
    x1: Tensor,
    y: Tensor,
)
    requires
        events_safe(local_contract(l), ev),
        eval_linear(ev.args, Seq::empty(), l.items) == Some(1int),
        eval_linear(ev.args, seq![0int], l.len) == Some(y.len() as int),
        l.ins.len() == 2,
        row_reads(sem.codecs, entry(ev), ev.args, l.ins[0], x0),
        row_reads(sem.codecs, entry(ev), ev.args, l.ins[1], x1),
        row_stores(sem.codecs, exit(ev), ev.args, l.out, y),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == y,
        (sem.policy.rel)(l.op, one_member_each(seq![x0, x1]), y),
    ensures
        meets(local_contract(l), sem, ev),
        no_item_faulted(sem.codecs, local_contract(l), ev),
{
    hide(row_reads);
    let xs = seq![x0, x1];
    assert forall|p: int| 0 <= p < xs.len() implies row_reads(
        sem.codecs,
        entry(ev),
        ev.args,
        #[trigger] l.ins[p],
        xs[p],
    ) by {
        assert(p == 0 || p == 1);
    }
    lemma_local_meets(l, sem, ev, xs, y);
}

} // verus!
