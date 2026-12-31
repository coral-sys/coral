//! The run's body units meet their contracts: the load record's four host cuts and four copies, and
//! each serving record's norms, parts and all-reduce. The argument per unit is `one_item`'s; this
//! file supplies the run's values (`lemma_serving_state_row`), shows each event touched only its
//! views (`lemma_serving_state_touched`), and checks the policy's relation at those values. A
//! serving record `rec` (1 or 2) runs body unit `w` as unit `12 + w`, at event
//! `rec_base(rec) + 12 + w`.
#[cfg(verus_keep_ghost)]
use crate::buffers::{lemma_row_is_tile, t_acc};
use crate::deploy::*;
#[cfg(verus_keep_ghost)]
use crate::instance::lemma_right_accepted;
use crate::head_model::*;
use crate::head_units::*;
use crate::joint::*;
use crate::local::*;
use crate::model::*;
use crate::ranks::*;
use crate::serve_meets_head::*;
use crate::serve_meets_head_run::*;
use crate::one_item::*;
use crate::packed_rows::*;
use crate::serve_meets_ingress::*;
use crate::serve_meets_run::*;
use crate::serve_run::*;
use crate::serve_trace::*;
use crate::uploads::*;
use crate::block::*;
use crate::copy::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The body's tiles and lengths
/// The load record's tiles: both host weights, the cuts, and the ranks' slices.
pub proof fn lemma_body_tiles_load(r: nat)
    requires
        r < 2,
    ensures
        tile_ok(run_args(0), t_host(), 1, 2),
        tile_ok(run_args(0), t_hhost(), 1, 2),
        tile_ok(run_args(0), t_upload(r), 1, 1),
        tile_ok(run_args(0), t_hupload(r), 1, 1),
        tile_ok(run_args(0), w_shard(r).cut, 1, 1),
        tile_ok(run_args(0), hw_shard(r).cut, 1, 1),
        wit_elems(w_shard(r).cut.buffer.0) == 1 && wit_elems(hw_shard(r).cut.buffer.0) == 1,
        wit_elems(t_host().buffer.0) == 2 && wit_elems(t_hhost().buffer.0) == 2,
        wit_elems(t_upload(r).buffer.0) == 1 && wit_elems(t_hupload(r).buffer.0) == 1,
{
    lemma_run_ints(0);
    lemma_run_base(0);
    assert(run_buffer(t_host().buffer) && run_buffer(t_hhost().buffer) && run_buffer(
        t_upload(r).buffer,
    ) && run_buffer(t_hupload(r).buffer) && run_buffer(w_shard(r).cut.buffer) && run_buffer(
        hw_shard(r).cut.buffer,
    ));
}

/// The norm's tiles: its row, its output, the residual in and out, the norm weight and the error
/// word.
pub proof fn lemma_body_tiles_norm(rec: nat, r: nat)
    requires
        rec >= 1,
        r < 2,
    ensures
        tile_ok(run_args(rec), t_x(r), 1, 1),
        tile_ok(run_args(rec), t_norm(r), 1, 1),
        tile_ok(run_args(rec), t_resid(r), 1, 1),
        tile_ok(run_args(rec), t_nweight(r), 1, 1),
        tile_ok(run_args(rec), t_resid_out(r), 1, 1),
        tile_ok(run_args(rec), t_err(r), 1, 2),
        wit_elems(t_x(r).buffer.0) == 1 && wit_elems(t_norm(r).buffer.0) == 1,
        wit_elems(t_resid(r).buffer.0) == 1 && wit_elems(t_nweight(r).buffer.0) == 1,
        wit_elems(t_resid_out(r).buffer.0) == 1 && wit_elems(t_err(r).buffer.0) == 2,
{
    lemma_run_ints(rec);
    lemma_run_base(rec);
    assert(run_buffer(t_x(r).buffer) && run_buffer(t_norm(r).buffer) && run_buffer(
        t_resid(r).buffer,
    ) && run_buffer(t_nweight(r).buffer) && run_buffer(t_resid_out(r).buffer) && run_buffer(
        t_err(r).buffer,
    ));
}

/// The part's tiles: the slice, the norm and the accumulator.
pub proof fn lemma_body_tiles_part(rec: nat, r: nat)
    requires
        rec >= 1,
        r < 2,
    ensures
        tile_ok(run_args(rec), t_slice(r), 1, 1),
        tile_ok(run_args(rec), t_norm(r), 1, 1),
        tile_ok(run_args(rec), t_acc(r), 1, 1),
        wit_elems(t_slice(r).buffer.0) == 1 && wit_elems(t_norm(r).buffer.0) == 1 && wit_elems(
            t_acc(r).buffer.0,
        ) == 1,
{
    lemma_run_ints(rec);
    lemma_run_base(rec);
    assert(run_buffer(t_slice(r).buffer) && run_buffer(t_norm(r).buffer) && run_buffer(
        t_acc(r).buffer,
    ));
}

/// The body's declared counts at the witness's arguments.
pub proof fn lemma_body_counts(rec: nat, pt: Point)
    ensures
        eval_linear(run_args(rec), pt, lin(1, seq![])) == Some(1int),
        eval_linear(run_args(rec), pt, param(p_b())) == Some(1int),
        eval_linear(run_args(rec), pt, param(p_s())) == Some(1int),
        eval_linear(run_args(rec), pt, param(p_hs())) == Some(1int),
        eval_linear(run_args(rec), pt, param(p_h())) == Some(1int),
        eval_linear(run_args(rec), pt, param(p_n())) == Some(1int),
{
    lemma_run_ints(rec);
    lemma_lin_const(run_args(rec), pt, 1);
    lemma_lin_var(run_args(rec), pt, Var::Param(p_b()), 1);
    lemma_lin_var(run_args(rec), pt, Var::Param(p_s()), 1);
    lemma_lin_var(run_args(rec), pt, Var::Param(p_hs()), 1);
    lemma_lin_var(run_args(rec), pt, Var::Param(p_h()), 1);
    lemma_lin_var(run_args(rec), pt, Var::Param(p_n()), 1);
}

// ---------------------------------------------------------------- The policy at the run's values
/// Slice `r` of `[1, 2]` is `[r + 1]`.
pub proof fn lemma_body_slice_rel(op: OpId, r: nat, w: Tensor, y: Tensor)
    requires
        r < 2,
        op == op_slice(r) || op == op_hslice(r),
        w == seq![1real, 2real],
        y == seq![(r + 1) as real],
    ensures
        (wit_policy().rel)(op, one_member_each(seq![w]), y),
{
    lemma_witness_policy();
    let ins = one_member_each(seq![w]);
    assert(ins.len() == 1 && ins[0] == seq![w]);
    assert(w.subrange(r as int, (r + 1) as int) =~= y);
    assert(op_slice(0) != op_slice(1) && op_hslice(0) != op_hslice(1) && op_slice(0) != op_hslice(1)
        && op_slice(1) != op_hslice(0));
    assert(slice_ok(r, ins, y));
    lemma_right_accepted(op, ins, y);
}

/// The norm of `[v]` is `[1]` (root mean square `v`), for the run's rows 1 and 2.
pub proof fn lemma_body_norm_rel(v: nat, x: Tensor, y: Tensor)
    requires
        v == 1 || v == 2,
        x == seq![v as real],
        y == seq![1real],
    ensures
        (wit_policy().rel)(op_norm(), one_member_each(seq![x]), y),
{
    lemma_witness_policy();
    reveal_with_fuel(sum_sq, 2);
    let ins = one_member_each(seq![x]);
    assert(ins.len() == 1 && ins[0] == seq![x]);
    assert(x.drop_first().len() == 0);
    if v == 1 {
        assert(x[0] == 1real);
        assert(sum_sq(x) == 1real);
        assert(scale_ok(x, y, 1real));
    } else {
        assert(x[0] == 2real);
        coral_math::index::lemma_real_two_squared(x[0]);
        assert(sum_sq(x) == 4real);
        assert(scale_ok(x, y, 2real));
    }
    assert(op_norm() != op_slice(0) && op_norm() != op_slice(1) && op_norm() != op_hslice(0)
        && op_norm() != op_hslice(1));
    assert(rms_ok(ins, y));
    lemma_right_accepted(op_norm(), ins, y);
}

/// Rank `r`'s part: its slice `[s]` times the norm `[n]`.
pub proof fn lemma_body_part_rel(r: nat, s: Tensor, n: Tensor, y: Tensor)
    requires
        r < 2,
        s.len() == 1 && n.len() == 1 && y.len() == 1,
        y[0] == s[0] * n[0],
    ensures
        (wit_policy().rel)(op_part(r), one_member_each(seq![s, n]), y),
{
    lemma_witness_policy();
    let ins = one_member_each(seq![s, n]);
    assert(ins.len() == 2 && ins[0] == seq![s] && ins[1] == seq![n]);
    assert(s.subrange(0, 1) =~= s);
    lemma_share_dot_one_element(s, n);
    assert(op_part(r) != op_slice(0) && op_part(r) != op_slice(1) && op_part(r) != op_hslice(0)
        && op_part(r) != op_hslice(1) && op_part(r) != op_norm());
    assert(matvec_ok(ins, y));
    lemma_right_accepted(op_part(r), ins, y);
}

/// The all-reduce: `[1] + [2] = [3]`, exactly.
pub proof fn lemma_body_add_rel(a0: Tensor, a1: Tensor, y: Tensor)
    requires
        a0 == seq![1real],
        a1 == seq![2real],
        y == seq![3real],
    ensures
        (wit_policy().rel)(op_add(), one_member_each(seq![a0, a1]), y),
{
    lemma_witness_policy();
    let ins = one_member_each(seq![a0, a1]);
    assert(ins.len() == 2 && ins[0] == seq![a0] && ins[1] == seq![a1]);
    assert forall|e: int| 0 <= e < y.len() implies #[trigger] y[e] == ins[0][0][e]
        + ins[1][0][e] by {
        assert(e == 0);
    }
    assert(add_ok(ins, y));
    lemma_right_accepted(op_add(), ins, y);
}

// ---------------------------------------------------------------- One local unit
/// A tile of a buffer that record `rec` places, of cells as wide as the buffer's.
pub open spec fn in_frame(rec: nat, t: Tile) -> bool {
    &&& rec_buffer(rec, t.buffer)
    &&& t.width == cell_width(t.buffer.0)
}

/// A touched one-event unit of a contract with no integer postcondition has safe events.
pub proof fn lemma_body_events(rec: nat, k: KernelContract, ev: UnitEvent)
    requires
        wh_touched(rec, k, ev),
        k.events.len() == 1,
        k.events[0].int_post.len() == 0,
    ensures
        events_safe(k, ev),
{
    lemma_head_events(rec, k, ev);
}

/// A one-item tile of the run in state `j` reads as, and decodes to, the values of its buffer's
/// slot.
pub proof fn lemma_body_in(rec: nat, j: nat, t: Tile, x: Tensor)
    requires
        tile_ok(run_args(rec), t, 1, x.len()),
        in_frame(rec, t),
        x == sr_vals(j, rec_slot(rec, t.buffer.0)),
    ensures
        row_reads(wit_codecs(), wit_mem(j), run_args(rec), tile_view(t, cell_codec(t.buffer.0)), x),
        row_stores(
            wit_codecs(),
            wit_mem(j),
            run_args(rec),
            tile_view(t, cell_codec(t.buffer.0)),
            x,
        ),
{
    let k = rec_slot(rec, t.buffer.0);
    lemma_run_base(rec);
    lemma_rec_slot(rec, t.buffer.0);
    lemma_run_row(j, k);
    assert(cell_width(k) == cell_width(t.buffer.0) && cell_codec(k) == cell_codec(t.buffer.0));
    lemma_tile_holds(wit_codecs(), wit_mem(j), run_args(rec), t, cell_codec(t.buffer.0), x);
}

/// **A one-input local unit of the run meets its contract**, from its touched event, its buffers'
/// values, its counts and the policy's relation.
pub proof fn lemma_body_local_unit_one_input(
    l: Local,
    rec: nat,
    u: nat,
    ti: Tile,
    to: Tile,
    x: Tensor,
    y: Tensor,
)
    requires
        rec < 3,
        u < wit_n_units(rec),
        wit_n_events(rec, u) == 1,
        wh_touched(rec, local_contract(l), wit_unit(rec, u)),
        l.ins == seq![tile_view(ti, cell_codec(ti.buffer.0))],
        l.out == tile_view(to, wit_codec()) && to.width == elem_bytes(),
        tile_ok(run_args(rec), ti, 1, x.len()),
        tile_ok(run_args(rec), to, 1, y.len()),
        in_frame(rec, ti) && in_frame(rec, to),
        x == sr_vals(op_index(rec, u, 0), rec_slot(rec, ti.buffer.0)),
        y == sr_vals(op_index(rec, u, 0) + 1, rec_slot(rec, to.buffer.0)),
        y == wit_body(op_index(rec, u, 0)),
        has_body(op_index(rec, u, 0)),
        eval_linear(run_args(rec), Seq::empty(), l.items) == Some(1int),
        eval_linear(run_args(rec), seq![0int], l.len) == Some(y.len() as int),
        (wit_policy().rel)(l.op, one_member_each(seq![x]), y),
    ensures
        meets(local_contract(l), wit_sem(), wit_unit(rec, u)),
        no_item_faulted(wit_codecs(), local_contract(l), wit_unit(rec, u)),
{
    let j = op_index(rec, u, 0);
    let ev = wit_unit(rec, u);
    let cx = wit_codecs();
    lemma_local_event_shape(l);
    lemma_body_events(rec, local_contract(l), ev);
    lemma_witness_unit_ends(rec, u);
    lemma_witness_unit(rec, u);
    lemma_body_in(rec, j, ti, x);
    lemma_body_in(rec, j + 1, to, y);
    assert(forall|p: int|
        0 <= p < 1 ==> row_reads(cx, entry(ev), ev.args, #[trigger] l.ins[p], seq![x][p]));
    lemma_local_meets(l, wit_sem(), ev, seq![x], y);
}

/// **A two-input local unit of the run meets its contract.**
pub proof fn lemma_body_local_unit_two_inputs(
    l: Local,
    rec: nat,
    u: nat,
    t0: Tile,
    t1: Tile,
    to: Tile,
    x0: Tensor,
    x1: Tensor,
    y: Tensor,
)
    requires
        rec < 3,
        u < wit_n_units(rec),
        wit_n_events(rec, u) == 1,
        wh_touched(rec, local_contract(l), wit_unit(rec, u)),
        l.ins == seq![tile_view(t0, wit_codec()), tile_view(t1, wit_codec())] && t0.width
            == elem_bytes() && t1.width == elem_bytes(),
        l.out == tile_view(to, wit_codec()) && to.width == elem_bytes(),
        tile_ok(run_args(rec), t0, 1, x0.len()),
        tile_ok(run_args(rec), t1, 1, x1.len()),
        tile_ok(run_args(rec), to, 1, y.len()),
        in_frame(rec, t0) && in_frame(rec, t1) && in_frame(rec, to),
        x0 == sr_vals(op_index(rec, u, 0), rec_slot(rec, t0.buffer.0)),
        x1 == sr_vals(op_index(rec, u, 0), rec_slot(rec, t1.buffer.0)),
        y == sr_vals(op_index(rec, u, 0) + 1, rec_slot(rec, to.buffer.0)),
        y == wit_body(op_index(rec, u, 0)),
        has_body(op_index(rec, u, 0)),
        eval_linear(run_args(rec), Seq::empty(), l.items) == Some(1int),
        eval_linear(run_args(rec), seq![0int], l.len) == Some(y.len() as int),
        (wit_policy().rel)(l.op, one_member_each(seq![x0, x1]), y),
    ensures
        meets(local_contract(l), wit_sem(), wit_unit(rec, u)),
        no_item_faulted(wit_codecs(), local_contract(l), wit_unit(rec, u)),
{
    let j = op_index(rec, u, 0);
    let ev = wit_unit(rec, u);
    let cx = wit_codecs();
    lemma_local_event_shape(l);
    lemma_body_events(rec, local_contract(l), ev);
    lemma_witness_unit_ends(rec, u);
    lemma_witness_unit(rec, u);
    lemma_body_in(rec, j, t0, x0);
    lemma_body_in(rec, j, t1, x1);
    lemma_body_in(rec, j + 1, to, y);
    assert forall|p: int| 0 <= p < 2 implies row_reads(
        cx,
        entry(ev),
        ev.args,
        #[trigger] l.ins[p],
        seq![x0, x1][p],
    ) by {
        assert(p == 0 || p == 1);
    }
    lemma_local_meets(l, wit_sem(), ev, seq![x0, x1], y);
}

// ---------------------------------------------------------------- The run's values at each body
// unit
pub proof fn lemma_body_upload_vals(r: nat)
    requires
        r < 2,
    ensures
        sr_vals(r, 114) == seq![1real, 2real],
        sr_vals(r + 1, (70 + r) as nat) == seq![(r + 1) as real],
        wit_body(r) == seq![(r + 1) as real],
        sr_vals(4 + r, 115) == seq![1real, 2real],
        sr_vals(5 + r, (72 + r) as nat) == seq![(r + 1) as real],
        wit_body(4 + r) == seq![(r + 1) as real],
        has_body(r) && has_body(4 + r),
        sr_vals(2 + r, (70 + r) as nat) == seq![(r + 1) as real],
        sr_vals(3 + r, (24 + r) as nat) == seq![(r + 1) as real],
        sr_vals(6 + r, (72 + r) as nat) == seq![(r + 1) as real],
        sr_vals(7 + r, (30 + r) as nat) == seq![(r + 1) as real],
{
    reveal(sr_vals);
    assert(sr_vals(r, 114) =~= seq![1real, 2real]);
    assert(sr_vals(r + 1, (70 + r) as nat) =~= seq![(r + 1) as real]);
    assert(sr_vals(4 + r, 115) =~= seq![1real, 2real]);
    assert(sr_vals(5 + r, (72 + r) as nat) =~= seq![(r + 1) as real]);
    assert(sr_vals(2 + r, (70 + r) as nat) =~= seq![(r + 1) as real]);
    assert(sr_vals(3 + r, (24 + r) as nat) =~= seq![(r + 1) as real]);
    assert(sr_vals(6 + r, (72 + r) as nat) =~= seq![(r + 1) as real]);
    assert(sr_vals(7 + r, (30 + r) as nat) =~= seq![(r + 1) as real]);
}

/// Serving record `rec`'s norm `r` (unit `12 + r`): row `rec` in, norm 1 out.
pub proof fn lemma_body_norm_vals(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        sr_vals(op_index(rec, 12 + r, 0), (20 + r) as nat) == seq![rec as real],
        sr_vals(op_index(rec, 12 + r, 0) + 1, (22 + r) as nat) == seq![1real],
        wit_body(op_index(rec, 12 + r, 0)) == seq![1real],
        has_body(op_index(rec, 12 + r, 0)),
{
    let b = op_index(rec, 12 + r, 0);
    reveal(sr_vals);
    assert(op_record(b) == rec && op_place(b) == 12 + r);
    assert(sr_vals(b, (20 + r) as nat) =~= seq![rec as real]);
    assert(sr_vals(b + 1, (22 + r) as nat) =~= seq![1real]);
}

/// Serving record `rec`'s part `r` (unit `14 + r`): slice `r + 1` and norm 1 in, part `r + 1` out.
pub proof fn lemma_body_part_vals(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        sr_vals(op_index(rec, 14 + r, 0), (24 + r) as nat) == seq![(r + 1) as real],
        sr_vals(op_index(rec, 14 + r, 0), (22 + r) as nat) == seq![1real],
        sr_vals(op_index(rec, 14 + r, 0) + 1, (10 + r) as nat) == seq![(r + 1) as real],
        wit_body(op_index(rec, 14 + r, 0)) == seq![(r + 1) as real],
        has_body(op_index(rec, 14 + r, 0)),
{
    let b = op_index(rec, 14 + r, 0);
    reveal(sr_vals);
    assert(op_record(b) == rec && op_place(b) == 14 + r);
    assert(sr_vals(b, (24 + r) as nat) =~= seq![(r + 1) as real]);
    assert(sr_vals(b, (22 + r) as nat) =~= seq![1real]);
    assert(sr_vals(b + 1, (10 + r) as nat) =~= seq![(r + 1) as real]);
}

/// Serving record `rec`'s all-reduce (unit 16): parts 1 and 2 in, the sum 3 on both ranks out.
pub proof fn lemma_body_reduce_vals(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        sr_vals(op_index(rec, 16, 0), 10) == seq![1real],
        sr_vals(op_index(rec, 16, 0), 11) == seq![2real],
        sr_vals(op_index(rec, 16, 0) + 1, 10) == seq![3real],
        sr_vals(op_index(rec, 16, 0) + 1, 11) == seq![3real],
        wit_body(op_index(rec, 16, 0)) == seq![3real],
        has_body(op_index(rec, 16, 0)),
{
    let b = op_index(rec, 16, 0);
    reveal(sr_vals);
    assert(op_record(b) == rec && op_place(b) == 16);
    assert(sr_vals(b, 10) =~= seq![1real]);
    assert(sr_vals(b, 11) =~= seq![2real]);
    assert(sr_vals(b + 1, 10) =~= seq![3real]);
    assert(sr_vals(b + 1, 11) =~= seq![3real]);
}

// ---------------------------------------------------------------- The host cuts (load record)
/// Shard `s` (`w_shard(r)` or `hw_shard(r)`) of load unit `u`: the cut's event touched the whole
/// weight and its host buffer.
pub proof fn lemma_body_cut_touched(s: Shard, r: nat, u: nat)
    requires
        r < 2,
        (u == r && s == w_shard(r)) || (u == 4 + r && s == hw_shard(r)),
    ensures
        wh_touched(0, local_contract(shard_local(s, wit_codec())), wit_unit(0, u)),
{
    let (l, c, m) = (shard_local(s, wit_codec()), wit_codec(), wit_mem(u));
    let k = local_contract(l);
    lemma_local_event_shape(l);
    lemma_body_tiles_load(r);
    lemma_serving_state_reads_tile(0, k.events[0], m, 0, s.src, c);
    lemma_serving_state_writes_tile(0, k.events[0], m, 0, s.cut, c);
    lemma_serving_state_touched(k, 0, u);
}

/// What one cut's meets needs: the shard's tiles and values in the run, and the slice relation.
pub open spec fn cut_facts(s: Shard, r: nat, u: nat) -> bool {
    &&& r < 2 && u < 8
    &&& tile_ok(run_args(0), s.src, 1, 2) && tile_ok(run_args(0), s.cut, 1, 1)
    &&& in_frame(0, s.src) && in_frame(0, s.cut) && s.src.width == elem_bytes() && s.cut.width
        == elem_bytes()
    &&& sr_vals(u, rec_slot(0, s.src.buffer.0)) == seq![1real, 2real]
    &&& sr_vals(u + 1, rec_slot(0, s.cut.buffer.0)) == seq![(r + 1) as real]
    &&& wit_body(u) == seq![(r + 1) as real] && has_body(u)
    &&& (wit_policy().rel)(s.op, one_member_each(seq![seq![1real, 2real]]), seq![(r + 1) as real])
    &&& s.len == p_s() || s.len == p_hs()
}

/// One cut meets its contract, from its facts.
pub proof fn lemma_meets_cut_from(s: Shard, r: nat, u: nat)
    requires
        cut_facts(s, r, u),
        wh_touched(0, local_contract(shard_local(s, wit_codec())), wit_unit(0, u)),
    ensures
        meets(local_contract(shard_local(s, wit_codec())), wit_sem(), wit_unit(0, u)),
        no_item_faulted(wit_codecs(), local_contract(shard_local(s, wit_codec())), wit_unit(0, u)),
{
    lemma_body_counts(0, Seq::empty());
    lemma_body_counts(0, seq![0int]);
    lemma_body_local_unit_one_input(
        shard_local(s, wit_codec()),
        0,
        u,
        s.src,
        s.cut,
        seq![1real, 2real],
        seq![(r + 1) as real],
    );
}

/// The body weight's cut facts (unit `r`) and the head weight's (unit `4 + r`).
pub proof fn lemma_body_cut_facts(r: nat)
    requires
        r < 2,
    ensures
        cut_facts(w_shard(r), r, r),
        cut_facts(hw_shard(r), r, 4 + r),
{
    lemma_body_upload_vals(r);
    lemma_body_tiles_load(r);
    lemma_body_slice_rel(op_slice(r), r, seq![1real, 2real], seq![(r + 1) as real]);
    lemma_body_slice_rel(op_hslice(r), r, seq![1real, 2real], seq![(r + 1) as real]);
}

/// **The host cuts rank `r`'s shard of the body weight (load unit `r`).**
pub proof fn lemma_meets_wcut(r: nat)
    requires
        r < 2,
    ensures
        meets(local_contract(shard_local(w_shard(r), wit_codec())), wit_sem(), wit_unit(0, r)),
        no_item_faulted(
            wit_codecs(),
            local_contract(shard_local(w_shard(r), wit_codec())),
            wit_unit(0, r),
        ),
{
    lemma_body_cut_facts(r);
    lemma_body_cut_touched(w_shard(r), r, r);
    lemma_meets_cut_from(w_shard(r), r, r);
}

/// **The host cuts rank `r`'s shard of the head weight (load unit `4 + r`).**
pub proof fn lemma_meets_hcut(r: nat)
    requires
        r < 2,
    ensures
        meets(local_contract(shard_local(hw_shard(r), wit_codec())), wit_sem(), wit_unit(0, 4 + r)),
        no_item_faulted(
            wit_codecs(),
            local_contract(shard_local(hw_shard(r), wit_codec())),
            wit_unit(0, 4 + r),
        ),
{
    lemma_body_cut_facts(r);
    lemma_body_cut_touched(hw_shard(r), r, 4 + r);
    lemma_meets_cut_from(hw_shard(r), r, 4 + r);
}

// ---------------------------------------------------------------- The copies (load record)
/// A copy is a one-port copy of one item.
pub proof fn lemma_body_copy_shape(s: Shard, ev: UnitEvent)
    requires
        ev.args == run_args(0),
    ensures
        one_item(copy_contract(shard_copy(s, wit_codec())), ev),
        copies_port(copy_contract(shard_copy(s, wit_codec()))),
        copy_contract(shard_copy(s, wit_codec())).events.len() == 1,
        copy_contract(shard_copy(s, wit_codec())).events[0].reads == seq![
            block_read(whole_of(s.cut.buffer, s.bytes)),
        ],
        copy_contract(shard_copy(s, wit_codec())).events[0].writes == seq![
            block_write(whole_of(s.dst.buffer, s.bytes)),
        ],
        copy_contract(shard_copy(s, wit_codec())).events[0].int_post.len() == 0,
{
    lemma_no_pin();
    let k = copy_contract(shard_copy(s, wit_codec()));
    lemma_copy_contract(shard_copy(s, wit_codec()));
    reveal(copy_contract);
    lemma_body_counts(0, Seq::empty());
    lemma_aff_without_words(entry(ev), ev.args, Seq::empty(), lin(1, seq![]));
    assert(one_item(k, ev)) by {
        reveal(one_item);
    }
    assert(copies_port(k)) by {
        reveal(copies_port);
    }
}

/// The copy's one event covers its cut's buffer when it reads, and its rank buffer when it writes.
proof fn lemma_body_copy_covers(s: Shard, r: nat, u: nat)
    requires
        r < 2,
        (u == 2 + r && s == w_shard(r)) || (u == 6 + r && s == hw_shard(r)),
    ensures
        sr_reads(
            0,
            copy_contract(shard_copy(s, wit_codec())).events[0],
            wit_mem(u),
            s.cut.buffer.0,
        ),
        sr_writes(
            0,
            copy_contract(shard_copy(s, wit_codec())).events[0],
            wit_mem(u),
            s.dst.buffer.0,
        ),
{
    let k = copy_contract(shard_copy(s, wit_codec()));
    let (from, to) = (whole_of(s.cut.buffer, s.bytes), whole_of(s.dst.buffer, s.bytes));
    lemma_witness_unit(0, u);
    lemma_body_copy_shape(s, wit_unit(0, u));
    lemma_body_tiles_load(r);
    lemma_run_ints(0);
    lemma_run_base(0);
    lemma_block_param(run_args(0), s.cut.buffer, s.bytes);
    lemma_block_param(run_args(0), s.dst.buffer, s.bytes);
    lemma_serving_state_blocks(
        0,
        k.events[0],
        wit_mem(u),
        (from, to),
        (s.cut.buffer.0, s.dst.buffer.0),
    );
}

/// Shard `s`'s copy (load unit `u`): it touched the host buffer and the rank's slice.
pub proof fn lemma_body_copy_touched(s: Shard, r: nat, u: nat)
    requires
        r < 2,
        (u == 2 + r && s == w_shard(r)) || (u == 6 + r && s == hw_shard(r)),
    ensures
        wh_touched(0, copy_contract(shard_copy(s, wit_codec())), wit_unit(0, u)),
{
    lemma_body_copy_covers(s, r, u);
    lemma_serving_state_touched(copy_contract(shard_copy(s, wit_codec())), 0, u);
}

/// **Rank `r`'s body-weight copy moves its host shard onto the rank's slice** (load unit `2 + r`).
pub proof fn lemma_meets_wcopy(r: nat)
    requires
        r < 2,
    ensures
        meets(copy_contract(shard_copy(w_shard(r), wit_codec())), wit_sem(), wit_unit(0, 2 + r)),
        no_item_faulted(
            wit_codecs(),
            copy_contract(shard_copy(w_shard(r), wit_codec())),
            wit_unit(0, 2 + r),
        ),
{
    lemma_body_upload_vals(r);
    lemma_body_tiles_load(r);
    lemma_body_copy_touched(w_shard(r), r, 2 + r);
    lemma_meets_copy_from(w_shard(r), 2 + r, seq![(r + 1) as real]);
}

/// **Rank `r`'s head-weight copy moves its host shard onto the rank's head slice** (load unit
/// `6 + r`).
pub proof fn lemma_meets_hcopy(r: nat)
    requires
        r < 2,
    ensures
        meets(copy_contract(shard_copy(hw_shard(r), wit_codec())), wit_sem(), wit_unit(0, 6 + r)),
        no_item_faulted(
            wit_codecs(),
            copy_contract(shard_copy(hw_shard(r), wit_codec())),
            wit_unit(0, 6 + r),
        ),
{
    lemma_body_upload_vals(r);
    lemma_body_tiles_load(r);
    lemma_body_copy_touched(hw_shard(r), r, 6 + r);
    lemma_meets_copy_from(hw_shard(r), 6 + r, seq![(r + 1) as real]);
}

/// A copy meets its contract when it touched only its views and moved `y` from its host buffer to
/// its slice.
pub proof fn lemma_meets_copy_from(s: Shard, u: nat, y: Tensor)
    requires
        u < 8,
        wh_touched(0, copy_contract(shard_copy(s, wit_codec())), wit_unit(0, u)),
        tile_ok(run_args(0), s.cut, 1, y.len()) && tile_ok(run_args(0), s.dst, 1, y.len()),
        in_frame(0, s.cut) && in_frame(0, s.dst) && s.cut.width == elem_bytes() && s.dst.width
            == elem_bytes(),
        y == sr_vals(u, rec_slot(0, s.cut.buffer.0)),
        y == sr_vals(u + 1, rec_slot(0, s.dst.buffer.0)),
    ensures
        meets(copy_contract(shard_copy(s, wit_codec())), wit_sem(), wit_unit(0, u)),
        no_item_faulted(wit_codecs(), copy_contract(shard_copy(s, wit_codec())), wit_unit(0, u)),
{
    let k = copy_contract(shard_copy(s, wit_codec()));
    let ev = wit_unit(0, u);
    lemma_witness_unit(0, u);
    lemma_witness_unit_ends(0, u);
    lemma_body_copy_shape(s, ev);
    lemma_body_events(0, k, ev);
    lemma_body_in(0, u, s.cut, y);
    lemma_body_in(0, u + 1, s.dst, y);
    lemma_copy_contract(shard_copy(s, wit_codec()));
    lemma_copy_meets(k, wit_sem(), ev, y);
}

// ---------------------------------------------------------------- The norms and parts (body units
// 0 to 3)
/// The norm's read views cover the buffers the run says it reads.
pub proof fn lemma_body_norm_reads(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        forall|b: nat| #[trigger]
            reads_at(op_index(rec, 12 + r, 0), b) ==> sr_reads(
                rec,
                local_contract(norm_local(r, wit_codec())).events[0],
                wit_mem(op_index(rec, 12 + r, 0)),
                b,
            ),
{
    let (l, c, m) = (norm_local(r, wit_codec()), wit_codec(), wit_mem(op_index(rec, 12 + r, 0)));
    let k = local_contract(l);
    lemma_local_event_shape(l);
    lemma_body_tiles_norm(rec, r);
    assert(k.events[0].reads[1] == tile_view(t_resid(r), c) && k.events[0].reads[2] == tile_view(
        t_nweight(r),
        c,
    ) && k.events[0].reads[3] == tile_view(t_err(r), c));
    lemma_serving_state_reads_tile(rec, k.events[0], m, 0, t_x(r), row_codec(c));
    lemma_serving_state_reads_tile(rec, k.events[0], m, 1, t_resid(r), c);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 2, t_nweight(r), c);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 3, t_err(r), c);
    let j = op_index(rec, 12 + r, 0);
    assert(op_record(j) == rec && op_place(j) == 12 + r);
}

/// The norm's written views cover the buffers the run says it writes.
pub proof fn lemma_body_norm_writes(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        forall|b: nat| #[trigger]
            writes_at(op_index(rec, 12 + r, 0), b) ==> sr_writes(
                rec,
                local_contract(norm_local(r, wit_codec())).events[0],
                wit_mem(op_index(rec, 12 + r, 0)),
                b,
            ),
{
    let (l, c, m) = (norm_local(r, wit_codec()), wit_codec(), wit_mem(op_index(rec, 12 + r, 0)));
    let k = local_contract(l);
    lemma_local_event_shape(l);
    lemma_body_tiles_norm(rec, r);
    assert(k.events[0].writes[1] == tile_view(t_resid_out(r), c) && k.events[0].writes[2]
        == tile_view(t_err(r), c));
    lemma_serving_state_writes_tile(rec, k.events[0], m, 0, t_norm(r), c);
    lemma_serving_state_writes_tile(rec, k.events[0], m, 1, t_resid_out(r), c);
    lemma_serving_state_writes_tile(rec, k.events[0], m, 2, t_err(r), c);
    let j = op_index(rec, 12 + r, 0);
    assert(op_record(j) == rec && op_place(j) == 12 + r);
}

pub proof fn lemma_body_norm_touched(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        wh_touched(rec, local_contract(norm_local(r, wit_codec())), wit_unit(rec, 12 + r)),
{
    lemma_body_norm_reads(rec, r);
    lemma_body_norm_writes(rec, r);
    lemma_local_event_shape(norm_local(r, wit_codec()));
    lemma_serving_state_touched(local_contract(norm_local(r, wit_codec())), rec, 12 + r);
}

/// The norm counts one item of one element.
proof fn lemma_body_norm_counts(rec: nat, r: nat)
    ensures
        eval_linear(run_args(rec), Seq::empty(), norm_local(r, wit_codec()).items) == Some(1int),
        eval_linear(run_args(rec), seq![0int], norm_local(r, wit_codec()).len) == Some(1int),
{
    lemma_body_counts(rec, Seq::empty());
    lemma_body_counts(rec, seq![0int]);
}

/// What the norm's meets needs besides its event: its port and output as tiles, its values, counts
/// and relation.
pub proof fn lemma_body_norm_pre(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        norm_local(r, wit_codec()).ins == seq![tile_view(t_x(r), cell_codec(t_x(r).buffer.0))],
        norm_local(r, wit_codec()).out == tile_view(t_norm(r), wit_codec()),
        tile_ok(run_args(rec), t_x(r), 1, 1),
        tile_ok(run_args(rec), t_norm(r), 1, 1),
        in_frame(rec, t_x(r)) && in_frame(rec, t_norm(r)),
        sr_vals(op_index(rec, 12 + r, 0), t_x(r).buffer.0) == seq![rec as real],
        sr_vals(op_index(rec, 12 + r, 0) + 1, t_norm(r).buffer.0) == seq![1real],
        wit_body(op_index(rec, 12 + r, 0)) == seq![1real],
        has_body(op_index(rec, 12 + r, 0)),
        eval_linear(run_args(rec), Seq::empty(), norm_local(r, wit_codec()).items) == Some(1int),
        eval_linear(run_args(rec), seq![0int], norm_local(r, wit_codec()).len) == Some(1int),
        (wit_policy().rel)(
            norm_local(r, wit_codec()).op,
            one_member_each(seq![seq![rec as real]]),
            seq![1real],
        ),
{
    let c = wit_codec();
    lemma_body_norm_vals(rec, r);
    lemma_body_tiles_norm(rec, r);
    lemma_body_norm_counts(rec, r);
    lemma_body_norm_rel(rec, seq![rec as real], seq![1real]);
}

/// **Rank `r`'s norm meets its contract on the run.**
pub proof fn lemma_meets_norm(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        meets(local_contract(norm_local(r, wit_codec())), wit_sem(), wit_unit(rec, 12 + r)),
        no_item_faulted(
            wit_codecs(),
            local_contract(norm_local(r, wit_codec())),
            wit_unit(rec, 12 + r),
        ),
{
    lemma_body_norm_touched(rec, r);
    lemma_body_norm_pre(rec, r);
    lemma_body_local_unit_one_input(
        norm_local(r, wit_codec()),
        rec,
        12 + r,
        t_x(r),
        t_norm(r),
        seq![rec as real],
        seq![1real],
    );
}

pub proof fn lemma_body_part_touched(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        wh_touched(rec, local_contract(part_local(r, wit_codec())), wit_unit(rec, 14 + r)),
{
    let (l, c, m) = (part_local(r, wit_codec()), wit_codec(), wit_mem(op_index(rec, 14 + r, 0)));
    let k = local_contract(l);
    lemma_part_local(r, c);
    lemma_local_event_shape(l);
    lemma_body_tiles_part(rec, r);
    lemma_row_is_tile(r, c);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 0, t_slice(r), c);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 1, t_norm(r), c);
    lemma_serving_state_writes_tile(rec, k.events[0], m, 0, t_acc(r), c);
    lemma_serving_state_touched(k, rec, 14 + r);
}

/// What the part's meets needs besides its event: its ports and output as tiles, its counts and its
/// relation.
pub proof fn lemma_body_part_pre(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        part_local(r, wit_codec()).ins == seq![
            tile_view(t_slice(r), wit_codec()),
            tile_view(t_norm(r), wit_codec()),
        ],
        part_local(r, wit_codec()).out == tile_view(t_acc(r), wit_codec()),
        tile_ok(run_args(rec), t_slice(r), 1, 1),
        tile_ok(run_args(rec), t_norm(r), 1, 1),
        tile_ok(run_args(rec), t_acc(r), 1, 1),
        sr_vals(op_index(rec, 14 + r, 0), t_slice(r).buffer.0) == seq![(r + 1) as real],
        sr_vals(op_index(rec, 14 + r, 0), t_norm(r).buffer.0) == seq![1real],
        sr_vals(op_index(rec, 14 + r, 0) + 1, t_acc(r).buffer.0) == seq![(r + 1) as real],
        wit_body(op_index(rec, 14 + r, 0)) == seq![(r + 1) as real],
        has_body(op_index(rec, 14 + r, 0)),
        eval_linear(run_args(rec), Seq::empty(), part_local(r, wit_codec()).items) == Some(1int),
        eval_linear(run_args(rec), seq![0int], part_local(r, wit_codec()).len) == Some(1int),
        (wit_policy().rel)(
            part_local(r, wit_codec()).op,
            one_member_each(seq![seq![(r + 1) as real], seq![1real]]),
            seq![(r + 1) as real],
        ),
{
    let c = wit_codec();
    let (s, n, y) = (seq![(r + 1) as real], seq![1real], seq![(r + 1) as real]);
    lemma_body_part_vals(rec, r);
    lemma_part_local(r, c);
    lemma_row_is_tile(r, c);
    assert(part_local(r, c).ins =~= seq![tile_view(t_slice(r), c), tile_view(t_norm(r), c)]);
    lemma_body_tiles_part(rec, r);
    lemma_body_counts(rec, Seq::empty());
    lemma_body_counts(rec, seq![0int]);
    let v = (r + 1) as real;
    assert(s[0] == v && n[0] == 1real && y[0] == v);
    assert(v == v * 1real);
    lemma_body_part_rel(r, s, n, y);
}

/// **Rank `r`'s part of the sum meets its contract on the run.**
pub proof fn lemma_meets_part(rec: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        r < 2,
    ensures
        meets(local_contract(part_local(r, wit_codec())), wit_sem(), wit_unit(rec, 14 + r)),
        no_item_faulted(
            wit_codecs(),
            local_contract(part_local(r, wit_codec())),
            wit_unit(rec, 14 + r),
        ),
{
    let c = wit_codec();
    let (s, n, y) = (seq![(r + 1) as real], seq![1real], seq![(r + 1) as real]);
    lemma_body_part_touched(rec, r);
    lemma_body_part_pre(rec, r);
    lemma_body_local_unit_two_inputs(
        part_local(r, c),
        rec,
        14 + r,
        t_slice(r),
        t_norm(r),
        t_acc(r),
        s,
        n,
        y,
    );
}

// ---------------------------------------------------------------- The all-reduce (body unit 4)
pub proof fn lemma_body_reduce_touched(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        wh_touched(rec, reduce_contract(wit_codec()), wit_unit(rec, 16)),
{
    let (k, c, m) = (reduce_contract(wit_codec()), wit_codec(), wit_mem(op_index(rec, 16, 0)));
    lemma_reduce_contract(c);
    lemma_head_tiles(rec, 0);
    lemma_head_tiles(rec, 1);
    lemma_row_is_tile(0, c);
    lemma_row_is_tile(1, c);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 0, t_acc(0), c);
    lemma_serving_state_reads_tile(rec, k.events[0], m, 1, t_acc(1), c);
    lemma_serving_state_writes_tile(rec, k.events[0], m, 0, t_acc(0), c);
    lemma_serving_state_writes_tile(rec, k.events[0], m, 1, t_acc(1), c);
    lemma_serving_state_touched(k, rec, 16);
}

/// The all-reduce is a computing unit of one event and one item.
pub proof fn lemma_body_reduce_shape(rec: nat, ev: UnitEvent)
    requires
        ev.args == run_args(rec),
    ensures
        one_item(reduce_contract(wit_codec()), ev),
        computes_in_order(reduce_contract(wit_codec())),
        body_len(entry(ev), ev.args, reduce_contract(wit_codec()), 0, 0) == Some(1int),
{
    lemma_no_pin();
    let k = reduce_contract(wit_codec());
    lemma_reduce_contract(wit_codec());
    lemma_body_counts(rec, Seq::empty());
    lemma_body_counts(rec, seq![0int]);
    lemma_aff_without_words(entry(ev), ev.args, Seq::empty(), param(p_b()));
    lemma_aff_without_words(entry(ev), ev.args, seq![0int], param(p_n()));
    assert(one_item(k, ev)) by {
        reveal(one_item);
        assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).members
            == one_member() by {
            assert(p == 0 || p == 1);
        }
    }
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

/// Both ranks' accumulators in state `i` read as, and decode to, their values.
pub proof fn lemma_body_acc_rows(rec: nat, i: nat, y0: Tensor, y1: Tensor)
    requires
        rec == 1 || rec == 2,
        y0.len() == 1 && y1.len() == 1,
        y0 == sr_vals(i, 10),
        y1 == sr_vals(i, 11),
    ensures
        row_reads(wit_codecs(), wit_mem(i), run_args(rec), tile_view(t_acc(0), wit_codec()), y0),
        row_stores(wit_codecs(), wit_mem(i), run_args(rec), tile_view(t_acc(0), wit_codec()), y0),
        row_reads(wit_codecs(), wit_mem(i), run_args(rec), tile_view(t_acc(1), wit_codec()), y1),
        row_stores(wit_codecs(), wit_mem(i), run_args(rec), tile_view(t_acc(1), wit_codec()), y1),
{
    let c = wit_codec();
    lemma_head_tiles(rec, 0);
    lemma_head_tiles(rec, 1);
    lemma_row_is_tile(0, c);
    lemma_row_is_tile(1, c);
    lemma_body_in(rec, i, t_acc(0), y0);
    lemma_body_in(rec, i, t_acc(1), y1);
}

/// The all-reduce's ports read both ranks' parts at its entry.
pub proof fn lemma_body_reduce_ports(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        ports_read(
            wit_codecs(),
            reduce_contract(wit_codec()),
            wit_unit(rec, 16),
            seq![seq![1real], seq![2real]],
        ),
{
    let (k, c, cx) = (reduce_contract(wit_codec()), wit_codec(), wit_codecs());
    let ev = wit_unit(rec, 16);
    let xs = seq![seq![1real], seq![2real]];
    lemma_body_reduce_vals(rec);
    lemma_reduce_contract(c);
    lemma_witness_unit_ends(rec, 16);
    lemma_witness_unit(rec, 16);
    lemma_row_is_tile(0, c);
    lemma_row_is_tile(1, c);
    lemma_body_acc_rows(rec, op_index(rec, 16, 0), seq![1real], seq![2real]);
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

/// The all-reduce leaves the sum on both ranks at its exit.
pub proof fn lemma_body_reduce_outs(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        outputs_store(
            wit_codecs(),
            reduce_contract(wit_codec()),
            wit_unit(rec, 16),
            Seq::new(reduce_contract(wit_codec()).outputs.len(), |o: int| seq![3real]),
        ),
{
    let (k, c, cx) = (reduce_contract(wit_codec()), wit_codec(), wit_codecs());
    let ev = wit_unit(rec, 16);
    let y = seq![3real];
    lemma_body_reduce_vals(rec);
    lemma_reduce_contract(c);
    lemma_witness_unit_ends(rec, 16);
    lemma_witness_unit(rec, 16);
    lemma_row_is_tile(0, c);
    lemma_row_is_tile(1, c);
    lemma_body_acc_rows(rec, op_index(rec, 16, 0) + 1, y, y);
    let ys = Seq::new(k.outputs.len(), |o: int| y);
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

/// The all-reduce's body value is the exact sum.
pub proof fn lemma_body_reduce_value(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        body_value_is(
            reduce_contract(wit_codec()),
            wit_sem(),
            wit_unit(rec, 16),
            seq![seq![1real], seq![2real]],
            seq![3real],
        ),
{
    let (k, c) = (reduce_contract(wit_codec()), wit_codec());
    let ev = wit_unit(rec, 16);
    lemma_body_reduce_vals(rec);
    lemma_reduce_contract(c);
    lemma_witness_unit(rec, 16);
    lemma_body_reduce_shape(rec, ev);
    lemma_body_add_rel(seq![1real], seq![2real], seq![3real]);
    reveal(body_value_is);
}

/// **The in-place all-reduce meets its contract on the run.**
pub proof fn lemma_meets_reduce(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        meets(reduce_contract(wit_codec()), wit_sem(), wit_unit(rec, 16)),
        no_item_faulted(wit_codecs(), reduce_contract(wit_codec()), wit_unit(rec, 16)),
{
    let (k, c) = (reduce_contract(wit_codec()), wit_codec());
    let ev = wit_unit(rec, 16);
    lemma_body_reduce_touched(rec);
    lemma_reduce_contract(c);
    lemma_head_events(rec, k, ev);
    lemma_witness_unit(rec, 16);
    lemma_body_reduce_shape(rec, ev);
    lemma_body_reduce_ports(rec);
    lemma_body_reduce_value(rec);
    lemma_body_reduce_outs(rec);
    lemma_compute_meets(k, wit_sem(), ev, seq![seq![1real], seq![2real]], seq![3real]);
}

} // verus!
