//! The decode attention's KV window (plan 2, unit 6, port 1) in the source form, and with it
//! `values_src_ok(b1_deployment())`.
//!
//! The window reads members `0..=pos`, member `j` at page `PT[j]`. Two slices cover it, cut by
//! `g = j - pos`:
//! - member `pos` (`g >= 0`) is the step's own KV write (unit 3's output, page `PT[pos]`); the
//!   page-table range, posted by unit 0, keeps that write's footprint inside the page table and the
//!   pool, so units 4 and 5 (writing the query) miss it;
//! - members below `pos` (`-g - 1 >= 0`; only at `pos = 1`, member 0) are the prefix page, entry
//!   fact 9 at the fixed page 0; unit 0 posts `PT[0] == 0` (so the window's member 0 is that page)
//!   and `PT[pos] >= 1` (so unit 3's write misses page 0).
//!
//! At `pos = 0` the whole window is member `pos`, one slice. The cell and target maps are
//! `layout_pages`' `lemma_cover_kv_cur` and `lemma_cover_kv_prefix`.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::run::*;
use crate::chains::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::layout::*;
use crate::model::*;
use crate::order::*;
use crate::plans::*;
use crate::reach_int::*;
use coral_plan_dataflow::reach_values::*;
use crate::terms::*;
use crate::run_with::*;
use crate::values::*;
use crate::views_any::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The window, its slices and its
// two sources
/// The cut: `j - pos`.
pub open spec fn b1_kv_cut() -> Affine {
    aff(lin(0, seq![(1int, dim(1)), (-1int, Var::Param(b1_p_pos()))]), Seq::empty())
}

/// The window with guards `gs`.
pub open spec fn b1_kv_slice(gs: Seq<Affine>) -> MemAssert {
    MemAssert::Stores {
        view: View { guards: gs, ..b1_v_kv_read(0, 2) },
        target: b1_t_window(b1_n_kv()),
    }
}

/// Unit 3's output: the step's own KV member.
pub open spec fn b1_kv_cur_store() -> MemAssert {
    MemAssert::Stores { view: b1_v_kv_write(0, 2), target: b1_t_cur(b1_n_kv()) }
}

/// Entry fact 9: the prefix page.
pub open spec fn b1_kv_pre_store() -> MemAssert {
    MemAssert::Stores { view: b1_v_kv_page(0, 2, PageNo(0)), target: b1_t_prefix(b1_n_kv()) }
}

/// The page-table range, carried from unit 0.
pub open spec fn b1_fa() -> Seq<(MemAssert, IntFactSource)> {
    seq![(b1_pt_in_range(0), IntFactSource::Post(0, 0, 0))]
}

/// Unit 0's three posts, carried.
pub open spec fn b1_fb() -> Seq<(MemAssert, IntFactSource)> {
    seq![
        (b1_pt_in_range(0), IntFactSource::Post(0, 0, 0)),
        (b1_pt_prefix_zero(0), IntFactSource::Post(0, 0, 1)),
        (b1_pt_tail_nonzero(0), IntFactSource::Post(0, 0, 2)),
    ]
}

/// Piece A: unit 3's output, with the range.
pub open spec fn b1_piece_cur() -> ValPiece {
    (ValSrc::Out(3, 0), b1_fa(), b1_kv_cur_store())
}

/// Piece B: entry fact 9, with unit 0's posts.
pub open spec fn b1_piece_pre() -> ValPiece {
    (ValSrc::Entry(9), b1_fb(), b1_kv_pre_store())
}

/// The window port's `Stores`: the window, named by `b1_t_window(kv)`, with no zero guard.
pub proof fn lemma_b1_kv_in()
    ensures
        6 < b1_deployment().plans[2].units.len(),
        1 < contract_of(b1_deployment(), 2, 6).inputs.len(),
        in_stores(b1_deployment(), 2, 6, 1) == b1_kv_slice(Seq::empty()),
        contract_of(b1_deployment(), 2, 6).inputs[1].zero.len() == 0,
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(in_stores);
    lemma_b1_decode_unit_count();
    lemma_b1_decode_unit(6);
    lemma_b1_k_attn();
    lemma_b1_v_kv_read(0, 2);
    let v = b1_v_kv_read(0, 2);
    assert(View { guards: Seq::<Affine>::empty(), ..v } == v);
}

/// Unit 3's output: the step's own KV member.
pub proof fn lemma_b1_kv_out()
    ensures
        0 < contract_of(b1_deployment(), 2, 3).outputs.len(),
        out_stores(b1_deployment(), 2, 3, 0) == b1_kv_cur_store(),
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(out_stores);
    lemma_b1_decode_unit_count();
    lemma_b1_decode_unit(3);
    lemma_b1_k_kv();
}

/// The decode plan has 16 units.
pub proof fn lemma_b1_decode_unit_count()
    ensures
        b1_deployment().plans.len() == 3,
        b1_deployment().plans[2].units.len() == 16,
{
    lemma_b1_deployment();
    assert(b1_deployment().plans[2] == b1_plan_decode());
}

/// Entry fact 9 of the decode plan: the prefix page.
pub proof fn lemma_b1_kv_entry()
    ensures
        9 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[9] == b1_kv_pre_store(),
{
    lemma_b1_decode_plan();
}

/// The window port, its sources, and the page-table unit.
pub proof fn lemma_b1_kv_data()
    ensures
        6 < b1_deployment().plans[2].units.len(),
        b1_deployment().plans[2].units.len() == 16,
        1 < contract_of(b1_deployment(), 2, 6).inputs.len(),
        in_stores(b1_deployment(), 2, 6, 1) == b1_kv_slice(Seq::empty()),
        contract_of(b1_deployment(), 2, 6).inputs[1].zero.len() == 0,
        0 < contract_of(b1_deployment(), 2, 3).outputs.len(),
        out_stores(b1_deployment(), 2, 3, 0) == b1_kv_cur_store(),
        9 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[9] == b1_kv_pre_store(),
        contract_of(b1_deployment(), 2, 0) == b1_k_pt(),
{
    reveal(b1_contract_of);
    lemma_b1_kv_in();
    lemma_b1_kv_out();
    lemma_b1_kv_entry();
    lemma_b1_decode_unit_count();
    lemma_b1_decode_unit(0);
}

/// The cut and its complement at a window point.
pub proof fn lemma_b1_kv_cut(m: Mem, args: Args, pt: Point)
    requires
        pt.len() == 3,
        args.ints.contains_key(b1_p_pos()),
    ensures
        b1_kv_cut().words.len() == 0,
        b1_kv_cut().linear.stride_terms.len() == 0,
        eval_affine(m, args, pt, b1_kv_cut()) == Some(pt[1] - args.ints[b1_p_pos()]),
        eval_affine(m, args, pt, neg1(b1_kv_cut())) == Some(args.ints[b1_p_pos()] - pt[1] - 1),
{
    reveal(neg1);
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_words, 1);
    reveal_with_fuel(sum_strides, 1);
    let g = b1_kv_cut();
    let p = args.ints[b1_p_pos()];
    let gt = g.linear.terms;
    assert(gt.len() == 2);
    assert(gt[0] == (1int, dim(1)));
    assert(gt[1] == (-1int, Var::Param(b1_p_pos())));
    assert(var_val(args, pt, dim(1)) == Some(pt[1]));
    assert(var_val(args, pt, Var::Param(b1_p_pos())) == Some(p));
    assert(sum_terms(args, pt, gt, 0) == Some(0int));
    assert(sum_terms(args, pt, gt, 1) == Some(0 + 1 * pt[1]));
    assert(sum_terms(args, pt, gt, 2) == Some(0 + 1 * pt[1] + -1 * p));
    assert(sum_strides(args, pt, g.linear.stride_terms, 0) == Some(0int));
    assert(eval_linear(args, pt, g.linear) == Some(pt[1] - p));
    assert(sum_words(m, args, pt, g.words, 0) == Some(0int));
    let n = neg1(g);
    let nt = n.linear.terms;
    assert(nt.len() == 2);
    assert(nt[0] == (-1int, dim(1)));
    assert(nt[1] == (1int, Var::Param(b1_p_pos())));
    let (a0, a1) = (nt[0].0, nt[1].0);
    assert(a0 == -1int && a1 == 1int);
    assert(a0 * pt[1] == -1 * pt[1]);
    assert(a1 * p == 1 * p);
    assert(sum_terms(args, pt, nt, 0) == Some(0int));
    assert(sum_terms(args, pt, nt, 1) == Some(0 + a0 * pt[1]));
    assert(sum_terms(args, pt, nt, 2) == Some(0 + a0 * pt[1] + a1 * p));
    assert(n.linear.constant == -1);
    assert(n.linear.stride_terms.len() == 0);
    assert(sum_strides(args, pt, n.linear.stride_terms, 0) == Some(0int));
    assert(eval_linear(args, pt, n.linear) == Some(-1 - pt[1] + p));
    assert(n.words.len() == 0);
    assert(sum_words(m, args, pt, n.words, 0) == Some(0int));
}

/// Every point of the window's box has three coordinates and a member `0 <= j <= pos`.
pub proof fn lemma_b1_kv_box(args: Args, pt: Point)
    requires
        args.ints.contains_key(b1_p_pos()),
        in_box(args, pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds),
    ensures
        pt.len() == 3,
        0 <= pt[1] <= args.ints[b1_p_pos()],
{
    lemma_b1_v_kv_read(0, 2);
    lemma_b1_lin_pos(args, pt, 1);
    let b = b1_v_kv_read(0, 2).bounds;
    assert(b[1] == lin(1, seq![(1int, Var::Param(b1_p_pos()))]));
}

/// A `Stores` that holds holds at each point of its box.
pub proof fn lemma_b1_holds_at(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    v: View,
    t: TargetName,
    env: Env,
    pt: Point,
)
    requires
        holds(cx, m, args, names, MemAssert::Stores { view: v, target: t }, env),
        in_box(args, pt, v.rank, v.bounds),
        guards_hold(m, args, pt, v.guards),
    ensures
        stores_at(cx, m, args, names, v, t, env, pt),
{
    let a = MemAssert::Stores { view: v, target: t };
    match a {
        MemAssert::Stores { view, target } => {
            assert(view == v && target == t);
            assert(in_box(args, pt, view.rank, view.bounds));
            assert(guards_hold(m, args, pt, view.guards));
        },
        _ => {},
    }
}

// ---------------------------------------------------------------- The slices from their sources
/// Guards `gs` evaluate at every window point and keep only members at `pos` or later.
#[verifier::opaque]
pub open spec fn b1_from_pos(args: Args, gs: Seq<Affine>) -> bool {
    forall|m: Mem, pt: Point|
        #![trigger guards_defined(m, args, pt, gs)]
        #![trigger guards_hold(m, args, pt, gs)]
        in_box(args, pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds) ==> guards_defined(
            m,
            args,
            pt,
            gs,
        ) && (guards_hold(m, args, pt, gs) ==> pt[1] >= args.ints[b1_p_pos()])
}

/// Guards `gs` evaluate at every window point and keep only member 0.
#[verifier::opaque]
pub open spec fn b1_below_one(args: Args, gs: Seq<Affine>) -> bool {
    forall|m: Mem, pt: Point|
        #![trigger guards_defined(m, args, pt, gs)]
        #![trigger guards_hold(m, args, pt, gs)]
        in_box(args, pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds) ==> guards_defined(
            m,
            args,
            pt,
            gs,
        ) && (guards_hold(m, args, pt, gs) ==> pt[1] < 1)
}

/// Piece A at one point: the window member at `pos` is the step's own KV member.
pub proof fn lemma_b1_kv_cur_at(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    gs: Seq<Affine>,
    pt: Point,
)
    requires
        args.ints.contains_key(b1_p_pos()),
        b1_from_pos(args, gs),
        holds(cx, m, args, names, b1_kv_cur_store(), env),
        in_box(args, pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds),
        guards_hold(m, args, pt, gs),
    ensures
        stores_at(
            cx,
            m,
            args,
            names,
            View { guards: gs, ..b1_v_kv_read(0, 2) },
            b1_t_window(b1_n_kv()),
            env,
            pt,
        ),
{
    reveal(b1_from_pos);
    lemma_b1_kv_box(args, pt);
    lemma_b1_v_kv_read(0, 2);
    lemma_b1_v_kv_write(0, 2);
    let p = args.ints[b1_p_pos()];
    assert(guards_hold(m, args, pt, gs));
    assert(pt[1] >= p);
    let spt = seq![pt[0], pt[1] - p, pt[2]];
    lemma_cover_kv_cur(cx, m, args, names, env, pt, spt, 0, 2, b1_n_kv());
    let v = b1_v_kv_read(0, 2);
    let w = b1_v_kv_write(0, 2);
    assert(guards_hold(m, args, pt, v.guards));
    assert(guards_hold(m, args, spt, w.guards));
    assert(in_box(args, spt, w.rank, w.bounds));
    lemma_b1_holds_at(cx, m, args, names, w, b1_t_cur(b1_n_kv()), env, spt);
    assert(stores_at(cx, m, args, names, w, b1_t_cur(b1_n_kv()), env, spt));
    let v2 = View { guards: gs, ..v };
    assert(view_scalar(cx, m, args, v2, pt) == view_scalar(cx, m, args, v, pt));
}

/// **Piece A**: the step's own KV member gives the window slice at `pos` and later.
pub proof fn lemma_b1_kv_trans_cur(
    args: Args,
    gs: Seq<Affine>,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        args.ints.contains_key(b1_p_pos()),
        b1_from_pos(args, gs),
    ensures
        trans_ok(args, b1_kv_cur_store(), b1_kv_slice(gs), F, c),
{
    reveal(b1_from_pos);
    reveal(trans_ok);
    let v = b1_v_kv_read(0, 2);
    let v2 = View { guards: gs, ..v };
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, b1_kv_slice(gs), env) || (holds(
            cx,
            m,
            args,
            names,
            b1_kv_cur_store(),
            env,
        ) && facts_live(F, c, m, args) ==> holds(cx, m, args, names, b1_kv_slice(gs), env)) by {
        if holds(cx, m, args, names, b1_kv_cur_store(), env) {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, v2.rank, v2.bounds) implies guards_defined(m, args, pt, v2.guards)
                && (guards_hold(m, args, pt, v2.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                v2,
                b1_t_window(b1_n_kv()),
                env,
                pt,
            )) by {
                assert(in_box(args, pt, v.rank, v.bounds));
                assert(guards_defined(m, args, pt, gs));
                if guards_hold(m, args, pt, gs) {
                    lemma_b1_kv_cur_at(cx, m, args, names, env, gs, pt);
                }
            }
        }
    }
}

/// An integer fact holds the same under every codec, name and value environment.
pub proof fn lemma_b1_int_any(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    f: MemAssert,
)
    requires
        f is AllHold,
        int_fact_holds(m, args, f),
    ensures
        holds(cx, m, args, names, f, env),
{
}

/// Piece B at one point: the window's member 0 is the prefix page, where `PT[0] == 0`.
pub proof fn lemma_b1_kv_pre_at(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    gs: Seq<Affine>,
    pt: Point,
)
    requires
        args.ints.contains_key(b1_p_pos()),
        b1_below_one(args, gs),
        holds(cx, m, args, names, b1_kv_pre_store(), env),
        int_fact_holds(m, args, b1_pt_prefix_zero(0)),
        in_box(args, pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds),
        guards_hold(m, args, pt, gs),
    ensures
        stores_at(
            cx,
            m,
            args,
            names,
            View { guards: gs, ..b1_v_kv_read(0, 2) },
            b1_t_window(b1_n_kv()),
            env,
            pt,
        ),
{
    reveal(b1_below_one);
    lemma_b1_kv_box(args, pt);
    lemma_b1_v_kv_read(0, 2);
    lemma_b1_v_kv_page(0, 2, PageNo(0));
    reveal(b1_pt_prefix_zero);
    lemma_b1_int_any(cx, m, args, names, env, b1_pt_prefix_zero(0));
    assert(guards_hold(m, args, pt, gs));
    assert(pt[1] < 1);
    lemma_cover_kv_prefix(cx, m, args, names, env, pt, 0, 2, b1_n_kv());
    let v = b1_v_kv_read(0, 2);
    let w = b1_v_kv_page(0, 2, PageNo(0));
    assert(guards_hold(m, args, pt, v.guards));
    assert(guards_hold(m, args, pt, w.guards));
    assert(in_box(args, pt, w.rank, w.bounds));
    lemma_b1_holds_at(cx, m, args, names, w, b1_t_prefix(b1_n_kv()), env, pt);
    assert(stores_at(cx, m, args, names, w, b1_t_prefix(b1_n_kv()), env, pt));
    let v2 = View { guards: gs, ..v };
    assert(view_scalar(cx, m, args, v2, pt) == view_scalar(cx, m, args, v, pt));
}

/// **Piece B**: the prefix page gives the window slice at member 0, once unit 0's posts are live.
pub proof fn lemma_b1_kv_trans_pre(args: Args, gs: Seq<Affine>, c: int)
    requires
        args.ints.contains_key(b1_p_pos()),
        b1_below_one(args, gs),
        0 < c,
    ensures
        trans_ok(args, b1_kv_pre_store(), b1_kv_slice(gs), b1_fb(), c),
{
    reveal(b1_below_one);
    reveal(trans_ok);
    reveal(facts_live);
    reveal(fact_live_at);
    let v = b1_v_kv_read(0, 2);
    let v2 = View { guards: gs, ..v };
    let F = b1_fb();
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, b1_kv_slice(gs), env) || (holds(
            cx,
            m,
            args,
            names,
            b1_kv_pre_store(),
            env,
        ) && facts_live(F, c, m, args) ==> holds(cx, m, args, names, b1_kv_slice(gs), env)) by {
        if holds(cx, m, args, names, b1_kv_pre_store(), env) && facts_live(F, c, m, args) {
            assert(fact_live_at(F[1].1, c));
            assert(int_fact_holds(m, args, F[1].0));
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, v2.rank, v2.bounds) implies guards_defined(m, args, pt, v2.guards)
                && (guards_hold(m, args, pt, v2.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                v2,
                b1_t_window(b1_n_kv()),
                env,
                pt,
            )) by {
                assert(in_box(args, pt, v.rank, v.bounds));
                assert(guards_defined(m, args, pt, gs));
                if guards_hold(m, args, pt, gs) {
                    lemma_b1_kv_pre_at(cx, m, args, names, env, gs, pt);
                }
            }
        }
    }
}

/// The slices' guards: the cut keeps member `pos`, its complement member 0 when `pos <= 1`; no
/// guard keeps all (at `pos = 0` that is member `pos`).
pub proof fn lemma_b1_kv_guards(args: Args)
    requires
        args.ints.contains_key(b1_p_pos()),
        0 <= args.ints[b1_p_pos()] <= 1,
    ensures
        b1_from_pos(args, seq![b1_kv_cut()]),
        b1_below_one(args, seq![neg1(b1_kv_cut())]),
        args.ints[b1_p_pos()] == 0 ==> b1_from_pos(args, Seq::<Affine>::empty()),
{
    reveal(b1_below_one);
    reveal(b1_from_pos);
    let p = args.ints[b1_p_pos()];
    assert forall|m: Mem, pt: Point|
        in_box(args, pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds) implies guards_defined(
        m,
        args,
        pt,
        seq![b1_kv_cut()],
    ) && (guards_hold(m, args, pt, seq![b1_kv_cut()]) ==> pt[1] >= p) by {
        lemma_b1_kv_box(args, pt);
        lemma_b1_kv_cut(m, args, pt);
        let gs = seq![b1_kv_cut()];
        assert(gs[0] == b1_kv_cut());
        if guards_hold(m, args, pt, gs) {
            assert(eval_affine(m, args, pt, gs[0]) == Some(pt[1] - p));
        }
    }
    assert forall|m: Mem, pt: Point|
        in_box(args, pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds) implies guards_defined(
        m,
        args,
        pt,
        seq![neg1(b1_kv_cut())],
    ) && (guards_hold(m, args, pt, seq![neg1(b1_kv_cut())]) ==> pt[1] < 1) by {
        lemma_b1_kv_box(args, pt);
        lemma_b1_kv_cut(m, args, pt);
        let gs = seq![neg1(b1_kv_cut())];
        assert(gs[0] == neg1(b1_kv_cut()));
        if guards_hold(m, args, pt, gs) {
            assert(eval_affine(m, args, pt, gs[0]) == Some(p - pt[1] - 1));
        }
    }
    if p == 0 {
        assert forall|m: Mem, pt: Point|
            in_box(
                args,
                pt,
                b1_v_kv_read(0, 2).rank,
                b1_v_kv_read(0, 2).bounds,
            ) implies guards_defined(m, args, pt, Seq::<Affine>::empty()) && (guards_hold(
            m,
            args,
            pt,
            Seq::<Affine>::empty(),
        ) ==> pt[1] >= p) by {
            lemma_b1_kv_box(args, pt);
        }
    }
}

/// The page-table word `PT[pos]` the step's own KV cell reads lies in page-table rank 0's tile.
pub proof fn lemma_b1_kvw_reads(args: Args, pt: Point, x: Addr)
    requires
        b1_args_any(args),
        affine_reads(args, pt, b1_kv_cell(0, b1_pos_lin()).offset).contains(x),
    ensures
        b1_bytes_of(args, b1_b_pt(0)).contains(x),
{
    reveal(b1_args_any);
    let c = b1_kv_cell(0, b1_pos_lin());
    let p = args.ints[b1_p_pos()];
    let wp = b1_pt_word(0, b1_pos_lin());
    lemma_b1_pos_any(args, pt);
    assert(args.base.contains_key(b1_b_pt(0)));
    assert(c.offset.words.len() == 1 && c.offset.words[0] == (16int, wp));
    let k2 = choose|k2: int|
        0 <= k2 < c.offset.words.len() && #[trigger] word_bytes(
            args,
            pt,
            c.offset.words[k2].1,
        ).contains(x);
    assert(k2 == 0);
    assert(word_width(wp.kind) == 4);
    assert(word_addr(args, pt, wp) == Some(addr_plus(args.base[b1_b_pt(0)], 4 * p)));
}

/// The step's own KV cell lies in rank 0's pool, where the range holds.
pub proof fn lemma_b1_kvw_bytes(m: Mem, args: Args, pt: Point, x: Addr)
    requires
        b1_args_any(args),
        int_fact_holds(m, args, b1_pt_in_range(0)),
        pt.len() == 3,
        0 <= pt[2] < 2,
        cell_bytes(m, args, pt, b1_kv_cell(0, b1_pos_lin())).contains(x),
    ensures
        b1_bytes_of(args, b1_b_kv(0)).contains(x),
{
    reveal(b1_args_any);
    let p = args.ints[b1_p_pos()];
    let wp = b1_pt_word(0, b1_pos_lin());
    let wd = b1_pt_word(0, lin(0, seq![(1int, dim(0))]));
    lemma_b1_pos_any(args, pt);
    assert(args.base.contains_key(b1_b_pt(0)));
    assert(args.base.contains_key(b1_b_kv(0)));
    lemma_b1_dim0_any(args, seq![p]);
    assert(word_addr(args, pt, wp) == word_addr(args, seq![p], wd));
    assert(word_value(m, args, pt, wp) == word_value(m, args, seq![p], wd));
    lemma_b1_pt_range_word(m, args, p);
    let page = word_value(m, args, pt, wp)->Some_0;
    lemma_b1_kv_cell_at(m, args, 0, b1_pos_lin(), pt, PageNo(page));
}

/// The step's own KV member reads the page-table word `PT[pos]` and its page in the pool, where the
/// range holds.
pub proof fn lemma_b1_kvw_fp(m: Mem, args: Args, x: Addr)
    requires
        b1_args_any(args),
        int_fact_holds(m, args, b1_pt_in_range(0)),
        footprint(m, args, b1_kv_cur_store()).contains(x),
    ensures
        b1_bytes_of(args, b1_b_pt(0)).contains(x) || b1_bytes_of(args, b1_b_kv(0)).contains(x),
{
    lemma_b1_v_kv_write(0, 2);
    lemma_b1_t_cur(b1_n_kv());
    let v = b1_v_kv_write(0, 2);
    let t = b1_t_cur(b1_n_kv());
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x) || (
        guards_hold(m, args, pt, v.guards) && (cells_reads(args, pt, v.cells).contains(x)
            || target_reads(args, pt, t).contains(x) || cells_bytes(m, args, pt, v.cells).contains(
            x,
        ))));
    assert(!guards_reads(args, pt, v.guards).contains(x));
    assert(!affine_reads(args, pt, t.group).contains(x));
    assert(!affine_reads(args, pt, t.index).contains(x));
    assert(!affine_reads(args, pt, t.element).contains(x));
    assert(!target_reads(args, pt, t).contains(x));
    assert(v.bounds[2] == b1_konst(2));
    lemma_b1_konst_any(args, pt, 2);
    assert(pt.len() == 3 && 0 <= pt[2] < 2);
    let c = b1_kv_cell(0, b1_pos_lin());
    assert(v.cells[0] == c);
    if cells_reads(args, pt, v.cells).contains(x) {
        let k = choose|k: int|
            0 <= k < v.cells.len() && #[trigger] affine_reads(args, pt, v.cells[k].offset).contains(
                x,
            );
        assert(k == 0);
        lemma_b1_kvw_reads(args, pt, x);
    } else {
        let k = choose|k: int|
            0 <= k < v.cells.len() && #[trigger] cell_bytes(m, args, pt, v.cells[k]).contains(x);
        assert(k == 0);
        lemma_b1_kvw_bytes(m, args, pt, x);
    }
}

/// The prefix page reads bytes `0..4` of the pool, in any memory.
pub proof fn lemma_b1_kvp_fp(m: Mem, args: Args, x: Addr)
    requires
        b1_args_any(args),
        footprint(m, args, b1_kv_pre_store()).contains(x),
    ensures
        b1_bytes_of(args, b1_b_kv(0)).contains(x),
        x.device == args.base[b1_b_kv(0)].device,
        args.base[b1_b_kv(0)].offset <= x.offset < args.base[b1_b_kv(0)].offset + 4,
{
    lemma_b1_v_kv_page(0, 2, PageNo(0));
    lemma_b1_t_prefix(b1_n_kv());
    let v = b1_v_kv_page(0, 2, PageNo(0));
    let t = b1_t_prefix(b1_n_kv());
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x) || (
        guards_hold(m, args, pt, v.guards) && (cells_reads(args, pt, v.cells).contains(x)
            || target_reads(args, pt, t).contains(x) || cells_bytes(m, args, pt, v.cells).contains(
            x,
        ))));
    assert(!guards_reads(args, pt, v.guards).contains(x));
    assert(!affine_reads(args, pt, t.group).contains(x));
    assert(!affine_reads(args, pt, t.index).contains(x));
    assert(!affine_reads(args, pt, t.element).contains(x));
    assert(!target_reads(args, pt, t).contains(x));
    assert(v.bounds[2] == b1_konst(2));
    lemma_b1_konst_any(args, pt, 2);
    assert(pt.len() == 3 && 0 <= pt[2] < 2);
    assert(args.base.contains_key(b1_b_kv(0)));
    lemma_b1_kv_page_cell_at(m, args, 0, PageNo(0), pt);
    assert(v.cells[0] == b1_kv_page_cell(0, PageNo(0)));
    assert(!cells_reads(args, pt, v.cells).contains(x));
    let k = choose|k: int|
        0 <= k < v.cells.len() && #[trigger] cell_bytes(m, args, pt, v.cells[k]).contains(x);
    assert(k == 0);
}

/// At a decode step at `pos = 1`, the word `PT[pos]` loads a page `>= 1` at every point.
pub proof fn lemma_b1_kvw_page(m: Mem, args: Args, pt: Point)
    requires
        args.ints.contains_key(b1_p_pos()),
        args.ints[b1_p_pos()] == 1,
        int_fact_holds(m, args, b1_pt_tail_nonzero(0)),
    ensures
        word_value(m, args, pt, b1_pt_word(0, b1_pos_lin())) is Some,
        word_value(m, args, pt, b1_pt_word(0, b1_pos_lin()))->Some_0 >= 1,
{
    lemma_b1_pt_tail_nonzero(no_codecs(), m, args, IMap::empty(), IMap::empty(), 0);
    lemma_b1_pos_word_const(m, args, 0, pt, Seq::<int>::empty());
}

/// The step's own KV write lands at offset 16 or later of the pool, where `PT[pos] >= 1` (a decode
/// step at `pos = 1`).
pub proof fn lemma_b1_kvw_off(m: Mem, args: Args, x: Addr)
    requires
        b1_args_any(args),
        args.ints[b1_p_pos()] == 1,
        int_fact_holds(m, args, b1_pt_tail_nonzero(0)),
        view_write_bytes(m, args, b1_v_kv_write(0, 2)).contains(x),
    ensures
        x.device == args.base[b1_b_kv(0)].device,
        args.base[b1_b_kv(0)].offset + 16 <= x.offset,
{
    hide(cell_bytes);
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
    let wp = b1_pt_word(0, b1_pos_lin());
    lemma_b1_kvw_page(m, args, pt);
    let page = word_value(m, args, pt, wp)->Some_0;
    assert(args.base.contains_key(b1_b_kv(0)));
    reveal(cell_bytes);
    lemma_b1_kv_cell_at(m, args, 0, b1_pos_lin(), pt, PageNo(page));
}

/// `PT[0] == 0` reads only page-table rank 0's word 0.
pub proof fn lemma_b1_post_footprint_prefix_zero(m: Mem, args: Args, x: Addr)
    requires
        b1_args_any(args),
        footprint(m, args, b1_pt_prefix_zero(0)).contains(x),
    ensures
        b1_bytes_of(args, b1_b_pt(0)).contains(x),
{
    reveal(b1_pt_prefix_zero);
    let w = b1_pt_word(0, b1_konst(0));
    let c = aff(b1_konst(0), seq![(-1int, w)]);
    let e = Seq::<int>::empty();
    assert(footprint(m, args, b1_pt_prefix_zero(0)).contains(x));
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, 0, Seq::<Linear>::empty()) && (guards_reads(
            args,
            pt,
            Seq::<Affine>::empty(),
        ).contains(x) || (guards_hold(m, args, pt, Seq::<Affine>::empty()) && affine_reads(
            args,
            pt,
            c,
        ).contains(x)));
    assert(!guards_reads(args, pt, Seq::<Affine>::empty()).contains(x));
    let k = choose|k: int|
        0 <= k < c.words.len() && #[trigger] word_bytes(args, pt, c.words[k].1).contains(x);
    assert(c.words[0] == (-1int, w));
    assert(k == 0);
    assert(eval_linear(args, pt, b1_konst(0)) == Some(0int));
    assert(args.base.contains_key(b1_b_pt(0)));
    assert(word_width(w.kind) == 4);
    assert(word_addr(args, pt, w) == Some(addr_plus(args.base[b1_b_pt(0)], 0)));
}

/// `PT[1 + j] >= 1` reads only page-table rank 0's words.
pub proof fn lemma_b1_post_footprint_tail_nonzero(m: Mem, args: Args, x: Addr)
    requires
        b1_args_any(args),
        footprint(m, args, b1_pt_tail_nonzero(0)).contains(x),
    ensures
        b1_bytes_of(args, b1_b_pt(0)).contains(x),
{
    reveal(b1_args_any);
    lemma_b1_v_pt_tail_nonzero(0);
    let w = b1_pt_word(0, lin(1, seq![(1int, dim(0))]));
    let c = aff(b1_konst(-1), seq![(1int, w)]);
    let bounds = seq![lin(0, seq![(1int, Var::Param(b1_p_pos()))])];
    assert(footprint(m, args, b1_pt_tail_nonzero(0)).contains(x));
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, 1, bounds) && (guards_reads(args, pt, Seq::<Affine>::empty()).contains(x)
            || (guards_hold(m, args, pt, Seq::<Affine>::empty()) && affine_reads(
            args,
            pt,
            c,
        ).contains(x)));
    lemma_b1_tail_index(args, pt);
    assert(bounds[0] == lin(0, seq![(1int, Var::Param(b1_p_pos()))]));
    assert(0 <= pt[0] < 1);
    assert(!guards_reads(args, pt, Seq::<Affine>::empty()).contains(x));
    let k = choose|k: int|
        0 <= k < c.words.len() && #[trigger] word_bytes(args, pt, c.words[k].1).contains(x);
    assert(c.words[0] == (1int, w));
    assert(k == 0);
    assert(args.base.contains_key(b1_b_pt(0)));
    assert(word_width(w.kind) == 4);
    assert(word_addr(args, pt, w) == Some(addr_plus(args.base[b1_b_pt(0)], 4 * (1 + pt[0]))));
}

/// Unit 0's posts read only page-table rank 0's words.
pub proof fn lemma_b1_post_fp(m: Mem, args: Args, g: int, x: Addr)
    requires
        b1_args_any(args),
        0 <= g < 3,
        footprint(m, args, b1_fb()[g].0).contains(x),
    ensures
        b1_bytes_of(args, b1_b_pt(0)).contains(x),
{
    if g == 0 {
        lemma_b1_pt_fp(m, args, x);
    } else if g == 1 {
        lemma_b1_post_footprint_prefix_zero(m, args, x);
    } else {
        lemma_b1_post_footprint_tail_nonzero(m, args, x);
    }
}

// ---------------------------------------------------------------- Quiet sources
/// No event of units 1 to 5 writes what unit 0's posts read, at any memory (`int_quiet`).
pub proof fn lemma_b1_posts_quiet(args: Args, g: int)
    requires
        args_ok(b1_deployment(), 2, args),
        0 <= g < 3,
    ensures
        int_quiet(b1_deployment(), 2, args, 1, 6, b1_fb()[g].0),
{
    reveal(int_quiet);
    let d = b1_deployment();
    let f = b1_fb()[g].0;
    lemma_b1_args_ok_any(2, args);
    lemma_b1_kv_data();
    assert forall|u3: int, j3: int|
        1 <= u3 < 6 && 0 <= j3 < contract_of(
            d,
            2,
            u3,
        ).events.len() implies #[trigger] writes_disjoint_from_fact(
        contract_of(d, 2, u3).events[j3],
        args,
        f,
    ) by {
        lemma_b1_unit_cid(2, u3);
        let c = b1_unit_cid(2, u3);
        assert(c == u3);
        let e = b1_contract_of(c).events[j3];
        assert forall|m1: Mem, m2: Mem| #[trigger]
            ints_hold(e.int_pre, m1, args) implies views_write_bytes(m1, args, e.writes).disjoint(
            #[trigger] footprint(m2, args, f),
        ) by {
            assert forall|x: Addr|
                views_write_bytes(m1, args, e.writes).contains(x) implies !footprint(
                m2,
                args,
                f,
            ).contains(x) by {
                let i = choose|i: int|
                    0 <= i < e.writes.len() && #[trigger] view_write_bytes(
                        m1,
                        args,
                        e.writes[i],
                    ).contains(x);
                lemma_b1_write_in(c, j3, i, m1, args, x);
                lemma_b1_wbuf_ok(c, j3, i);
                if footprint(m2, args, f).contains(x) {
                    lemma_b1_post_fp(m2, args, g, x);
                    assert(b1_bytes_of(args, b1_wbuf(c, j3, i)).disjoint(
                        b1_bytes_of(args, b1_b_pt(0)),
                    ));
                }
            }
        }
    }
}

/// Unit 0's posts, carried to unit 6 with no writer between (`facts_quiet`), for both pieces.
pub proof fn lemma_b1_posts_carried(args: Args)
    requires
        args_ok(b1_deployment(), 2, args),
    ensures
        facts_quiet(b1_deployment(), 2, args, 6, b1_fb()),
        facts_quiet(b1_deployment(), 2, args, 6, b1_fa()),
{
    reveal(facts_quiet);
    reveal(int_quiet_from);
    reveal(b1_pt_in_range);
    reveal(b1_pt_prefix_zero);
    reveal(b1_pt_tail_nonzero);
    let d = b1_deployment();
    lemma_b1_kv_data();
    lemma_b1_k_pt();
    assert forall|k: int| 0 <= k < b1_fb().len() implies #[trigger] int_quiet_from(
        d,
        2,
        args,
        b1_fb()[k].1,
        6,
        b1_fb()[k].0,
    ) by {
        assert(k == 0 || k == 1 || k == 2);
        lemma_b1_posts_quiet(args, k);
    }
    assert forall|k: int| 0 <= k < b1_fa().len() implies #[trigger] int_quiet_from(
        d,
        2,
        args,
        b1_fa()[k].1,
        6,
        b1_fa()[k].0,
    ) by {
        lemma_b1_posts_quiet(args, 0);
        assert(b1_fa()[k] == b1_fb()[0]);
    }
}

/// Units 4 and 5 (the query) write nothing the step's own KV member reads, where the range holds.
pub proof fn lemma_b1_cur_quiet(args: Args)
    requires
        args_ok(b1_deployment(), 2, args),
    ensures
        vals_quiet_given(b1_deployment(), 2, args, 4, 6, b1_kv_cur_store(), b1_fa()),
{
    reveal(b1_wbuf);
    reveal(vals_quiet_given);
    reveal(writes_miss_live);
    reveal(facts_live);
    reveal(fact_live_at);
    let d = b1_deployment();
    let a = b1_kv_cur_store();
    let F = b1_fa();
    lemma_b1_args_ok_any(2, args);
    lemma_b1_kv_data();
    assert forall|u3: int, j3: int|
        4 <= u3 < 6 && 0 <= j3 < contract_of(
            d,
            2,
            u3,
        ).events.len() implies #[trigger] writes_miss_live(
        contract_of(d, 2, u3).events[j3],
        args,
        a,
        F,
        u3,
    ) by {
        lemma_b1_unit_cid(2, u3);
        let c = b1_unit_cid(2, u3);
        let e = b1_contract_of(c).events[j3];
        assert forall|m: Mem| #[trigger]
            ints_hold(e.int_pre, m, args) && facts_live(F, u3, m, args) implies views_write_bytes(
            m,
            args,
            e.writes,
        ).disjoint(footprint(m, args, a)) by {
            assert(fact_live_at(F[0].1, u3));
            assert(int_fact_holds(m, args, F[0].0));
            assert forall|x: Addr|
                views_write_bytes(m, args, e.writes).contains(x) implies !footprint(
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
                lemma_b1_write_in(c, j3, i, m, args, x);
                lemma_b1_wbuf_ok(c, j3, i);
                if footprint(m, args, a).contains(x) {
                    lemma_b1_kvw_fp(m, args, x);
                    assert(b1_bytes_of(args, b1_wbuf(c, j3, i)).disjoint(
                        b1_bytes_of(args, b1_b_pt(0)),
                    ));
                    assert(b1_bytes_of(args, b1_wbuf(c, j3, i)).disjoint(
                        b1_bytes_of(args, b1_b_kv(0)),
                    ));
                }
            }
        }
    }
}

/// One event of units 0 to 5 writes nothing the prefix page reads, at a decode step at `pos = 1`
/// where unit 0's posts are live.
pub proof fn lemma_b1_pre_quiet_one(args: Args, u3: int, j3: int, m: Mem)
    requires
        args_ok(b1_deployment(), 2, args),
        args.ints[b1_p_pos()] == 1,
        0 <= u3 < 6,
        0 <= j3 < contract_of(b1_deployment(), 2, u3).events.len(),
        ints_hold(contract_of(b1_deployment(), 2, u3).events[j3].int_pre, m, args),
        u3 > 0 ==> int_fact_holds(m, args, b1_pt_tail_nonzero(0)),
    ensures
        views_write_bytes(m, args, contract_of(b1_deployment(), 2, u3).events[j3].writes).disjoint(
            footprint(m, args, b1_kv_pre_store()),
        ),
{
    reveal(b1_wbuf);
    reveal(b1_contract_of);
    let d = b1_deployment();
    lemma_b1_args_ok_any(2, args);
    lemma_b1_kv_data();
    lemma_b1_unit_cid(2, u3);
    let c = b1_unit_cid(2, u3);
    let e = b1_contract_of(c).events[j3];
    let a = b1_kv_pre_store();
    assert forall|x: Addr| views_write_bytes(m, args, e.writes).contains(x) implies !footprint(
        m,
        args,
        a,
    ).contains(x) by {
        let i = choose|i: int|
            0 <= i < e.writes.len() && #[trigger] view_write_bytes(m, args, e.writes[i]).contains(
                x,
            );
        if footprint(m, args, a).contains(x) {
            lemma_b1_kvp_fp(m, args, x);
            if u3 == 3 {
                lemma_b1_decode_unit(3);
                lemma_b1_k_kv();
                assert(e.writes[i] == b1_v_kv_write(0, 2));
                lemma_b1_kvw_off(m, args, x);
            } else {
                lemma_b1_write_all(c, j3, i, m, args, x);
                assert(b1_wbuf_all(c, j3, i) != b1_b_kv(0));
                assert(b1_bytes_of(args, b1_wbuf_all(c, j3, i)).disjoint(
                    b1_bytes_of(args, b1_b_kv(0)),
                ));
            }
        }
    }
}

/// No unit before 6 writes the prefix page, at a decode step at `pos = 1` (unit 3's write is at
/// `PT[1] >= 1`).
pub proof fn lemma_b1_pre_quiet(args: Args)
    requires
        args_ok(b1_deployment(), 2, args),
        args.ints[b1_p_pos()] == 1,
    ensures
        vals_quiet_given(b1_deployment(), 2, args, 0, 6, b1_kv_pre_store(), b1_fb()),
{
    reveal(vals_quiet_given);
    reveal(writes_miss_live);
    reveal(facts_live);
    reveal(fact_live_at);
    let d = b1_deployment();
    let a = b1_kv_pre_store();
    let F = b1_fb();
    lemma_b1_kv_data();
    assert forall|u3: int, j3: int|
        0 <= u3 < 6 && 0 <= j3 < contract_of(
            d,
            2,
            u3,
        ).events.len() implies #[trigger] writes_miss_live(
        contract_of(d, 2, u3).events[j3],
        args,
        a,
        F,
        u3,
    ) by {
        let e = contract_of(d, 2, u3).events[j3];
        assert forall|m: Mem| #[trigger]
            ints_hold(e.int_pre, m, args) && facts_live(F, u3, m, args) implies views_write_bytes(
            m,
            args,
            e.writes,
        ).disjoint(footprint(m, args, a)) by {
            if u3 > 0 {
                assert(fact_live_at(F[2].1, u3));
                assert(int_fact_holds(m, args, F[2].0));
            }
            lemma_b1_pre_quiet_one(args, u3, j3, m);
        }
    }
}

// ---------------------------------------------------------------- The window port
/// **The KV window port has its two pieces** (`pos = 1`) **or one** (`pos = 0`), at every admitted
/// argument.
pub proof fn lemma_b1_kv_found(args: Args)
    requires
        args_ok(b1_deployment(), 2, args),
    ensures
        port_found_any(b1_deployment(), 2, args, 6, 1),
{
    reveal(b1_args_any);
    reveal(port_found_any);
    reveal(piece_ok);
    reveal(src_carry);
    reveal(val_src_ok);
    reveal(src_lo);
    reveal(restrict);
    let d = b1_deployment();
    lemma_b1_kv_data();
    lemma_b1_args_ok_any(2, args);
    lemma_b1_kv_guards(args);
    lemma_b1_posts_carried(args);
    lemma_b1_cur_quiet(args);
    let a = in_stores(d, 2, 6, 1);
    let g = b1_kv_cut();
    let pa = b1_piece_cur();
    assert(src_carry(d, 2, args, 6, pa.2, pa.0, pa.1));
    if args.ints[b1_p_pos()] == 1 {
        let pb = b1_piece_pre();
        lemma_b1_pre_quiet(args);
        assert(src_carry(d, 2, args, 6, pb.2, pb.0, pb.1));
        let v = b1_v_kv_read(0, 2);
        lemma_b1_v_kv_read(0, 2);
        assert(restrict(a, g) == b1_kv_slice(seq![g]));
        assert(restrict(a, neg1(g)) == b1_kv_slice(seq![neg1(g)]));
        lemma_b1_kv_trans_cur(args, seq![g], pa.1, 6);
        lemma_b1_kv_trans_pre(args, seq![neg1(g)], 6);
        lemma_b1_kv_cut(arbitrary(), args, seq![0int, 0int, 0int]);
        assert(piece_ok(d, 2, args, 6, restrict(a, g), pa));
        assert(piece_ok(d, 2, args, 6, restrict(a, neg1(g)), pb));
        lemma_whole_part(d, 2, args, 6, restrict(a, neg1(g)), pb);
        lemma_cut_off(d, 2, args, 6, a, (g, pa), (Seq::empty(), seq![pb]));
    } else {
        lemma_b1_kv_trans_cur(args, Seq::<Affine>::empty(), pa.1, 6);
        assert(piece_ok(d, 2, args, 6, a, pa));
        lemma_whole_part(d, 2, args, 6, a, pa);
    }
}

/// **The miniature's value source form, every port**: `values_src_ok(b1_deployment())`.
pub proof fn lemma_b1_values_src_ok()
    ensures
        values_src_ok(b1_deployment()),
{
    reveal(values_src_ok);
    let d = b1_deployment();
    lemma_b1_deployment();
    assert forall|q: nat, args: Args, u: int, p: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= u < d.plans[q as int].units.len() && 0 <= p
            < contract_of(d, q, u).inputs.len() implies #[trigger] port_found_any(
        d,
        q,
        args,
        u,
        p,
    ) by {
        if b1_is_kv_window(q, u, p) {
            lemma_b1_kv_found(args);
        } else {
            lemma_b1_port_found(q, args, u, p);
        }
    }
    assert forall|q: nat, u: int, p: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= p < contract_of(
            d,
            q,
            u,
        ).inputs.len() implies (#[trigger] contract_of(d, q, u).inputs[p]).zero.len() == 0 by {
        if b1_is_kv_window(q, u, p) {
            lemma_b1_kv_data();
        } else {
            lemma_b1_src(q, u, p);
        }
    }
    assert forall|q: nat, args: Args, x: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= x < d.plans[q as int].exit.len() && (
        d.plans[q as int].exit[x] is Stores) implies #[trigger] exit_found_any(d, q, args, x) by {
        lemma_b1_exit_found(q, args, x);
    }
}

/// **`reaching_values_ok` for the miniature**, with no premise: the source form at every port
/// (`lemma_b1_values_src_ok`), producers first (`order::lemma_b1_prod_ok`) and the integer half
/// (`reach_int::lemma_b1_reaching_defs_int_ok`).
pub proof fn lemma_b1_reaching_values_ok()
    ensures
        reaching_values_ok(b1_deployment()),
{
    lemma_b1_values_src_ok();
    lemma_b1_prod_ok();
    lemma_b1_reaching_defs_int_ok();
    lemma_values_sound(b1_deployment());
}

} // verus!
