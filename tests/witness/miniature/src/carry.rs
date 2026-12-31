//! `entry_sourced` for the miniature's two concrete runs: every fact a step needs at its entry
//! arrives with the step (its token, and the load step's weights), is an integer of the load step,
//! or was carried from an earlier step's exit.
//!
//! - **The load step's facts**, the six weights and the table, reach every later step that lists
//!   them: a shared buffer's cells sit at the same bytes under every step's arguments, and the load
//!   key names step 0 in every step.
//! - **The prefix page** of the KV pool, which the prefill writes at `PT[0] = 0`, reaches both
//!   decode steps, which read it as a fixed page. (A decode step's own page-table row is written by
//!   its first unit, after its entry.) The prefill's row is in its private bytes, so it still reads
//!   0 then.
//!
//! - **The prefix's page word**, an integer fact of every entry, reaches every later step from the
//!   load step's exit: it has one address in all records (`prefix_word`).
//!
//! In each case no step in between writes those bytes: every step stores only inside its write
//! permission (`steps`).
#[cfg(verus_keep_ghost)]
use crate::conflicts::*;
#[cfg(verus_keep_ghost)]
use crate::contracts::*;
#[cfg(verus_keep_ghost)]
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::optimized_graph::*;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::ownership::*;
#[cfg(verus_keep_ghost)]
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::prefix_word::*;
#[cfg(verus_keep_ghost)]
use crate::run::*;
#[cfg(verus_keep_ghost)]
use crate::run_with::*;
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use crate::terms::{aff, dim, lin};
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
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The carried facts and the run's
// premise
/// A weight or table buffer: written only by the load step, shared by every step.
pub open spec fn b1_load_buffer(b: BufferId) -> bool {
    b.0 < b1_nbuf() && kind_w_norm() <= b1_kind(b) <= kind_table()
}

/// A load step exit fact: a dense view of a load buffer at the load key (the same assertion at
/// every later entry; only the arguments and names differ).
pub open spec fn b1_load_fact(b: BufferId, len: nat, node: GraphNodeId) -> MemAssert {
    b1_stores(b1_v_vec(b, len), b1_t_load(node))
}

/// The prefill's exit fact for the prefix KV page (rank 0, page `PT_1[pos]`, the current step's
/// key).
pub open spec fn b1_kv_exit() -> MemAssert {
    b1_stores(b1_v_kv_write(0, 2), b1_t_cur(b1_n_kv()))
}

/// The decode's entry fact for the prefix KV page (rank 0, fixed page 0, key `(0, 0)`).
pub open spec fn b1_kv_entry() -> MemAssert {
    b1_stores(b1_v_kv_page(0, 2, PageNo(0)), b1_t_prefix(b1_n_kv()))
}

/// The bytes some step in `lo..=hi` may write.
#[verifier::opaque]
pub open spec fn b1_writes(lo: nat, hi: nat) -> ISet<Addr> {
    ISet::new(|x: Addr| exists|s: nat| lo <= s <= hi && #[trigger] b1_write_perm(s).contains(x))
}

/// The run's premise: from `m0` to `mk`, memory changed only inside the write permissions of steps
/// `lo..=hi`.
pub open spec fn b1_kept(m0: Mem, mk: Mem, lo: nat, hi: nat) -> bool {
    agree_on(m0, mk, b1_writes(lo, hi).complement())
}

// ---------------------------------------------------------------- Bytes the later steps do not
// write
/// A load buffer's stripe lies in the weight-and-table stripes.
proof fn lemma_load_region(b: BufferId, x: Addr)
    requires
        b1_load_buffer(b),
        b1_region(b, 0).contains(x),
    ensures
        b1_in_weights_or_table(x),
{
    reveal(b1_in_weights_or_table);
    assert(b1_kind_bytes() == 4096 && b1_stripe() == 256);
    assert(b1_dev_off(b1_base(b, 0)) == 4096 * b1_kind(b));
    assert(b1_in_kind(x, b1_kind(b), SlotNo(0)));
}

/// A load buffer's stripe is no write of a step `s >= 1`.
proof fn lemma_load_kept(x: Addr, s: nat, b: BufferId)
    requires
        1 <= s <= 3,
        b1_load_buffer(b),
        b1_region(b, 0).contains(x),
    ensures
        !b1_write_perm(s).contains(x),
{
    lemma_b1_write_perm(s, x);
    lemma_load_region(b, x);
    if b1_in_private(x, s) {
        lemma_b1_private_apart(x, s, s);
    }
    if b1_in_kv_page(x, b1_own_page(s)) {
        lemma_b1_kv_page_apart(x, b1_own_page(s));
    }
}

/// KV page 0 is no write of a decode step.
proof fn lemma_page0_kept(x: Addr, s: nat)
    requires
        2 <= s <= 3,
        b1_in_kv_page(x, 0),
    ensures
        !b1_write_perm(s).contains(x),
{
    lemma_b1_write_perm(s, x);
    lemma_b1_kv_page_apart(x, 0);
    assert(!b1_in_kv_page(x, b1_own_page(s)));
    if b1_in_private(x, s) {
        lemma_b1_private_apart(x, s, s);
        assert(!b1_in_kv_page(x, 0));
    }
}

/// The prefill's page-table stripe (slot 1) is no write of a decode step.
proof fn lemma_pt1_kept(x: Addr, s: nat)
    requires
        2 <= s <= 3,
        b1_in_kind(x, kind_pt(), SlotNo(1)),
    ensures
        !b1_write_perm(s).contains(x),
{
    reveal(b1_in_private);
    lemma_b1_write_perm(s, x);
    assert(b1_in_private(x, 1));
    lemma_b1_private_apart(x, 1, 1);
    assert(!b1_in_kv_page(x, b1_own_page(s)));
    if b1_in_private(x, s) {
        lemma_b1_private_apart(x, s, 1);
    }
}

// ---------------------------------------------------------------- Target names
/// A constant index term evaluates to its constant.
pub proof fn lemma_aff_konst(m: Mem, args: Args, pt: Point, c: int)
    ensures
        eval_affine(m, args, pt, aff(b1_konst(c), Seq::empty())) == Some(c),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_words, 1);
}

/// The index term `pos` evaluates to the step's position.
pub proof fn lemma_aff_pos(m: Mem, step: nat, pt: Point)
    ensures
        eval_affine(m, b1_args(step), pt, aff(b1_pos_lin(), Seq::empty())) == Some(b1_pos(step)),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_words, 1);
    lemma_b1_args(step);
    assert(b1_pos_lin().terms[0] == (1int, Var::Param(b1_p_pos())));
}

/// The element term evaluates to `pt[2]`.
pub proof fn lemma_aff_elem(m: Mem, args: Args, pt: Point)
    requires
        pt.len() == 3,
    ensures
        eval_affine(m, args, pt, elem_affine()) == Some(pt[2]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_words, 1);
    assert(elem_affine().linear.terms[0] == (1int, Var::Dim(DimId(2))));
}

/// The load key names step 0's value, element `pt[2]`, under every step's arguments and names.
proof fn lemma_load_ids(m: Mem, k: nat, node: GraphNodeId, pt: Point)
    requires
        k <= 3,
        pt.len() == 3,
    ensures
        target_id(m, b1_args(k), b1_names(k), b1_t_load(node), pt) == Some(
            (ValueId { step: StepId(0), node }, pt[2]),
        ),
{
    lemma_b1_t_load(node);
    lemma_b1_names(k);
    lemma_aff_konst(m, b1_args(k), pt, b1_load_key().group);
    lemma_aff_konst(m, b1_args(k), pt, b1_load_key().index);
    lemma_aff_elem(m, b1_args(k), pt);
}

/// The prefill's current-step key and a decode step's prefix key name the same value of step 1,
/// element `pt[2]`.
proof fn lemma_prefix_ids(m: Mem, k: nat, node: GraphNodeId, pt: Point)
    requires
        2 <= k <= 3,
        pt.len() == 3,
    ensures
        target_id(m, b1_args(1), b1_names(1), b1_t_cur(node), pt) == Some(
            (ValueId { step: StepId(1), node }, pt[2]),
        ),
        target_id(m, b1_args(k), b1_names(k), b1_t_prefix(node), pt) == Some(
            (ValueId { step: StepId(1), node }, pt[2]),
        ),
{
    lemma_b1_t_cur(node);
    lemma_b1_t_prefix(node);
    lemma_b1_names(1);
    lemma_b1_names(k);
    lemma_aff_konst(m, b1_args(1), pt, 0);
    lemma_aff_konst(m, b1_args(k), pt, 0);
    lemma_aff_pos(m, 1, pt);
    lemma_aff_elem(m, b1_args(1), pt);
    lemma_aff_elem(m, b1_args(k), pt);
}

// ---------------------------------------------------------------- The load step's facts
/// A write of a step `s >= 1` is outside a load fact's footprint under the load step's arguments
/// (its cells are in the load buffer's stripe; no index word, no guard, no target word).
proof fn lemma_load_fp_outside(m0: Mem, x: Addr, s: nat, b: BufferId, len: nat, node: GraphNodeId)
    requires
        1 <= s <= 3,
        b1_load_buffer(b),
        len <= 128,
        b1_write_perm(s).contains(x),
    ensures
        !footprint(m0, b1_args(0), b1_load_fact(b, len, node)).contains(x),
{
    let args = b1_args(0);
    let v = b1_v_vec(b, len);
    let t = b1_t_load(node);
    lemma_b1_v_vec_units(b, len);
    lemma_b1_t_load(node);
    lemma_b1_args(0);
    assert(b.0 < b1_nbuf());
    assert(args.base.contains_key(b));
    assert(args.base[b] == b1_base(b, 0));
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies !(guards_reads(
        args,
        pt,
        v.guards,
    ).contains(x) || cells_reads(args, pt, v.cells).contains(x) || target_reads(
        args,
        pt,
        t,
    ).contains(x) || (guards_hold(m0, args, pt, v.guards) && cells_bytes(
        m0,
        args,
        pt,
        v.cells,
    ).contains(x))) by {
        lemma_b1_vec_box(m0, args, b, len, pt);
        lemma_b1_vec_at(m0, args, b, pt);
        lemma_b1_elem_in_stripe(b, 0, pt[2]);
        assert(v.cells[0] == b1_cell(b));
        if cells_bytes(m0, args, pt, v.cells).contains(x) {
            assert(cell_bytes(m0, args, pt, b1_cell(b)).contains(x));
            assert(b1_region(b, 0).contains(x));
            lemma_load_kept(x, s, b);
        }
    }
}

/// One point of step `k`'s view of a load buffer re-attaches to the same point under the load
/// step's: a point there too, the same cell and lane, and the same named value and element.
proof fn lemma_load_select_at(mk: Mem, k: nat, b: BufferId, len: nat, node: GraphNodeId, pt1: Point)
    requires
        1 <= k <= 3,
        b1_load_buffer(b),
        in_box(b1_args(k), pt1, 3, b1_v_vec(b, len).bounds),
    ensures
        point_ok(mk, b1_args(0), b1_v_vec(b, len), pt1),
        cell_addr(mk, b1_args(k), pt1, b1_cell(b)) == cell_addr(mk, b1_args(0), pt1, b1_cell(b)),
        eval_linear(b1_args(k), pt1, b1_konst(0)) == eval_linear(b1_args(0), pt1, b1_konst(0)),
        target_id(mk, b1_args(k), b1_names(k), b1_t_load(node), pt1) == target_id(
            mk,
            b1_args(0),
            b1_names(0),
            b1_t_load(node),
            pt1,
        ),
        target_id(mk, b1_args(0), b1_names(0), b1_t_load(node), pt1) is Some,
{
    reveal_with_fuel(sum_terms, 1);
    lemma_b1_args(0);
    lemma_b1_args(k);
    assert(b1_args(0).base.contains_key(b) && b1_args(k).base.contains_key(b));
    assert(b1_base(b, k) == b1_base(b, 0));
    lemma_b1_vec_box(mk, b1_args(k), b, len, pt1);
    lemma_b1_vec_point(mk, b1_args(0), b, len, pt1);
    lemma_b1_cell_at(mk, b1_args(k), b, pt1);
    lemma_b1_cell_at(mk, b1_args(0), b, pt1);
    lemma_load_ids(mk, 0, node, pt1);
    lemma_load_ids(mk, k, node, pt1);
}

/// **A load fact re-attaches** under step `k`'s arguments and names.
// verus-lint: allow(spinoff-prover-cap): rlimit 838104 -> 105889 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_carry_load_selects(mk: Mem, k: nat, b: BufferId, len: nat, node: GraphNodeId)
    requires
        1 <= k <= 3,
        b1_load_buffer(b),
    ensures
        selects(
            mk,
            b1_args(0),
            b1_names(0),
            b1_v_vec(b, len),
            b1_t_load(node),
            b1_args(k),
            b1_names(k),
            b1_v_vec(b, len),
            b1_t_load(node),
        ),
{
    hide(point_ok);
    hide(cell_addr);
    hide(target_id);
    hide(eval_linear);
    let a0 = b1_args(0);
    let ak = b1_args(k);
    let v = b1_v_vec(b, len);
    let t = b1_t_load(node);
    lemma_b1_v_vec_units(b, len);
    assert forall|pt1: Point| #[trigger] in_box(ak, pt1, v.rank, v.bounds) implies guards_defined(
        mk,
        ak,
        pt1,
        v.guards,
    ) && (guards_hold(mk, ak, pt1, v.guards) ==> exists|pt0: Point| #[trigger]
        point_ok(mk, a0, v, pt0) && (forall|c: int|
            0 <= c < v.cells.len() ==> #[trigger] cell_addr(mk, ak, pt1, v.cells[c]) == cell_addr(
                mk,
                a0,
                pt0,
                v.cells[c],
            )) && eval_linear(ak, pt1, v.lane) == eval_linear(a0, pt0, v.lane) && target_id(
            mk,
            ak,
            b1_names(k),
            t,
            pt1,
        ) == target_id(mk, a0, b1_names(0), t, pt0) && target_id(
            mk,
            a0,
            b1_names(0),
            t,
            pt0,
        ) is Some) by {
        lemma_load_select_at(mk, k, b, len, node, pt1);
        assert(forall|c: int|
            0 <= c < v.cells.len() ==> #[trigger] cell_addr(mk, ak, pt1, v.cells[c]) == cell_addr(
                mk,
                a0,
                pt1,
                v.cells[c],
            ));
        assert(point_ok(mk, a0, v, pt1));
    }
}

/// The deployment's load exit facts are load facts over load buffers (the six weights, then the
/// table) and the prefix's page word, and the prefill's and the decode's entries list them (the
/// prefill: `w_norm` and `w_attn` on rank 0).
pub proof fn lemma_b1_load_facts()
    ensures
        b1_load_exit().len() == 8,
        b1_load_exit()[7] == b1_prefix_zero(),
        b1_load_exit()[0] == b1_load_fact(b1_b_w_norm(0), 2, b1_n_w_norm()) && b1_load_buffer(
            b1_b_w_norm(0),
        ),
        b1_load_exit()[1] == b1_load_fact(b1_b_w_norm(1), 2, b1_n_w_norm()) && b1_load_buffer(
            b1_b_w_norm(1),
        ),
        b1_load_exit()[2] == b1_load_fact(b1_b_w_attn(0), 4, b1_n_w_attn()) && b1_load_buffer(
            b1_b_w_attn(0),
        ),
        b1_load_exit()[3] == b1_load_fact(b1_b_w_mlp(0), 4, b1_n_w_mlp()) && b1_load_buffer(
            b1_b_w_mlp(0),
        ),
        b1_load_exit()[4] == b1_load_fact(b1_b_w_mlp(1), 4, b1_n_w_mlp()) && b1_load_buffer(
            b1_b_w_mlp(1),
        ),
        b1_load_exit()[5] == b1_load_fact(b1_b_w_head(0), 4, b1_n_w_head()) && b1_load_buffer(
            b1_b_w_head(0),
        ),
        b1_load_exit()[6] == b1_load_fact(b1_b_table(1), 2, b1_n_table()) && b1_load_buffer(
            b1_b_table(1),
        ),
        b1_prefill_entry()[1] == b1_load_exit()[0],
        b1_prefill_entry()[2] == b1_load_exit()[2],
        forall|y: int| 0 <= y < 7 ==> #[trigger] b1_decode_entry()[2 + y] == b1_load_exit()[y],
{
    assert(b1_weight_facts().push(b1_table_fact()).push(b1_prefix_zero()) =~= b1_load_exit());
    assert(b1_decode_entry()[8] == b1_table_fact());
    assert forall|y: int| 0 <= y < 7 implies #[trigger] b1_decode_entry()[2 + y]
        == b1_load_exit()[y] by {
        if y < 6 {
            assert(b1_decode_entry()[2 + y] == b1_weight_facts()[y]);
        }
    }
}

/// The deployment's prefix KV facts are this file's: the prefill's first exit fact and the decode's
/// entry fact 9.
pub proof fn lemma_b1_kv_facts()
    ensures
        b1_prefill_exit()[0] == b1_kv_exit(),
        b1_decode_entry().len() == 11,
        b1_decode_entry()[9] == b1_kv_entry(),
{
}

// ---------------------------------------------------------------- The prefix KV page: decode
// writes miss it
/// At one point of the prefix KV fact's box, a decode step's write is not the cell's bytes: 2 bytes
/// of KV page 0 (the prefill's `PT_1[0] = 0`).
proof fn lemma_kv_bytes_outside(m1: Mem, x: Addr, s: nat, pt: Point)
    requires
        2 <= s <= 3,
        b1_pt_row_stored(m1, 0, 1),
        b1_write_perm(s).contains(x),
        in_box(b1_args(1), pt, 3, b1_v_kv_write(0, 2).bounds),
    ensures
        !cells_bytes(m1, b1_args(1), pt, b1_v_kv_write(0, 2).cells).contains(x),
{
    let args = b1_args(1);
    let c = b1_kv_cell(0, b1_pos_lin());
    lemma_b1_v_kv_write_units(0, 2);
    lemma_b1_args(1);
    assert(args.base.contains_key(b1_b_kv(0)));
    lemma_b1_pos_word_value(m1, 0, 1);
    lemma_b1_kv_write_box(m1, args, 0, 2, pt);
    lemma_b1_pos_word_const(m1, args, 0, pt, seq![0int, 0int, 0int]);
    lemma_b1_kv_write_cell(m1, args, 0, pt, PageNo(0));
    if cells_bytes(m1, args, pt, b1_v_kv_write(0, 2).cells).contains(x) {
        assert(cell_bytes(m1, args, pt, c).contains(x));
        assert(b1_in_kv_page(x, 0));
        lemma_page0_kept(x, s);
    }
}

/// At any point, a decode step's write is not the KV cell's index word `PT_1[pos]` (the prefill's
/// page-table stripe).
proof fn lemma_kv_reads_outside(x: Addr, s: nat, pt: Point)
    requires
        2 <= s <= 3,
        b1_write_perm(s).contains(x),
    ensures
        !cells_reads(b1_args(1), pt, b1_v_kv_write(0, 2).cells).contains(x),
{
    reveal_with_fuel(sum_terms, 2);
    let args = b1_args(1);
    let c = b1_kv_cell(0, b1_pos_lin());
    let w = b1_pt_word(0, b1_pos_lin());
    lemma_b1_v_kv_write_units(0, 2);
    lemma_b1_args(1);
    assert(args.base.contains_key(b1_b_pt(0)));
    assert(b1_pos_lin().terms[0] == (1int, Var::Param(b1_p_pos())));
    assert(c.offset.words[0] == (16int, w));
    assert(args.base[b1_b_pt(0)] == b1_base(b1_b_pt(0), 1));
    assert(b1_base(b1_b_pt(0), 1) == Addr {
        device: DeviceId(0),
        offset: (4096 * kind_pt() + 256) as int,
    });
    assert(eval_linear(args, pt, b1_pos_lin()) == Some(0int));
    assert(w.kind == WordKind::U32 && word_width(w.kind) == 4);
    assert(word_addr(args, pt, w) == Some(addr_plus(b1_base(b1_b_pt(0), 1), 4 * 0int)));
    if cells_reads(args, pt, b1_v_kv_write(0, 2).cells).contains(x) {
        assert(affine_reads(args, pt, c.offset).contains(x));
        assert(word_bytes(args, pt, w).contains(x));
        assert(4096 * kind_pt() + 256 <= b1_dev_off(x) < 4096 * kind_pt() + 260 && x.device
            == DeviceId(0));
        assert(b1_in_kind(x, kind_pt(), SlotNo(1)));
        lemma_pt1_kept(x, s);
    }
}

/// At one point of the prefix KV fact's box, a decode step's write is none of the bytes the fact
/// reads (no guard, no target word).
proof fn lemma_kv_point_outside(m1: Mem, x: Addr, s: nat, pt: Point)
    requires
        2 <= s <= 3,
        b1_pt_row_stored(m1, 0, 1),
        b1_write_perm(s).contains(x),
        in_box(b1_args(1), pt, 3, b1_v_kv_write(0, 2).bounds),
    ensures
        !(guards_reads(b1_args(1), pt, b1_v_kv_write(0, 2).guards).contains(x) || cells_reads(
            b1_args(1),
            pt,
            b1_v_kv_write(0, 2).cells,
        ).contains(x) || target_reads(b1_args(1), pt, b1_t_cur(b1_n_kv())).contains(x) || (
        guards_hold(m1, b1_args(1), pt, b1_v_kv_write(0, 2).guards) && cells_bytes(
            m1,
            b1_args(1),
            pt,
            b1_v_kv_write(0, 2).cells,
        ).contains(x))),
{
    lemma_b1_v_kv_write_units(0, 2);
    lemma_b1_t_cur(b1_n_kv());
    lemma_kv_bytes_outside(m1, x, s, pt);
    lemma_kv_reads_outside(x, s, pt);
}

/// A decode step's write is outside the prefix KV fact's footprint under the prefill's arguments.
proof fn lemma_kv_fp_outside(m1: Mem, x: Addr, s: nat)
    requires
        2 <= s <= 3,
        b1_pt_row_stored(m1, 0, 1),
        b1_write_perm(s).contains(x),
    ensures
        !footprint(m1, b1_args(1), b1_kv_exit()).contains(x),
{
    let v = b1_v_kv_write(0, 2);
    lemma_b1_v_kv_write_units(0, 2);
    assert forall|pt: Point| #[trigger] in_box(b1_args(1), pt, v.rank, v.bounds) implies !(
    guards_reads(b1_args(1), pt, v.guards).contains(x) || cells_reads(
        b1_args(1),
        pt,
        v.cells,
    ).contains(x) || target_reads(b1_args(1), pt, b1_t_cur(b1_n_kv())).contains(x) || (guards_hold(
        m1,
        b1_args(1),
        pt,
        v.guards,
    ) && cells_bytes(m1, b1_args(1), pt, v.cells).contains(x))) by {
        lemma_kv_point_outside(m1, x, s, pt);
    }
}

// ---------------------------------------------------------------- The prefix KV page: re-attaching
/// The prefill's page-table row is still stored at a decode step's entry (no decode step writes
/// slot 1).
pub proof fn lemma_b1_pt1_row_kept(m1: Mem, mk: Mem)
    requires
        b1_kept(m1, mk, 2, 3),
        b1_pt_row_stored(m1, 0, 1),
    ensures
        b1_pt_row_stored(mk, 0, 1),
{
    reveal(b1_pt_word_stored);
    reveal(b1_writes);
    assert(b1_pt_word_stored(mk, 0, 1, 0)) by {
        assert forall|j: int| 0 <= j < 4 implies #[trigger] mk.bytes.contains_key(
            addr_plus(addr_plus(b1_base(b1_b_pt(0), 1), 4 * 0int), j),
        ) && mk.bytes[addr_plus(addr_plus(b1_base(b1_b_pt(0), 1), 4 * 0int), j)] == if j == 0 {
            b1_page_byte(b1_pt_page(1, 0))
        } else {
            0u8
        } by {
            let x = addr_plus(addr_plus(b1_base(b1_b_pt(0), 1), 4 * 0int), j);
            assert(m1.bytes.contains_key(x));
            assert(b1_in_kind(x, kind_pt(), SlotNo(1)));
            assert forall|s: nat| 2 <= s <= 3 implies !#[trigger] b1_write_perm(s).contains(x) by {
                lemma_pt1_kept(x, s);
            }
            assert(b1_writes(2, 3).complement().contains(x));
        }
    }
}

/// A box point of the fixed-page view is a point of the prefill's KV write view (the same bounds,
/// no guard).
proof fn lemma_kv_sel_point(mk: Mem, k: nat, pt1: Point)
    requires
        in_box(b1_args(k), pt1, 3, b1_v_kv_page(0, 2, PageNo(0)).bounds),
    ensures
        pt1.len() == 3,
        point_ok(mk, b1_args(1), b1_v_kv_write(0, 2), pt1),
{
    lemma_b1_v_kv_page(0, 2, PageNo(0));
    lemma_b1_v_kv_write(0, 2);
    assert(b1_v_kv_page(0, 2, PageNo(0)).bounds == b1_v_kv_write(0, 2).bounds);
    lemma_b1_kv_write_box(mk, b1_args(k), 0, 2, pt1);
    lemma_b1_kv_write_point(mk, b1_args(1), 0, 2, pt1);
}

/// At a point, the fixed-page cell under step `k` and the prefill's KV write cell are the same
/// bytes: page 0 of the shared pool (the prefill's row word `PT_1[0]` reads 0).
proof fn lemma_kv_sel_cell(mk: Mem, k: nat, pt1: Point)
    requires
        2 <= k <= 3,
        b1_pt_row_stored(mk, 0, 1),
        pt1.len() == 3,
    ensures
        cell_addr(mk, b1_args(k), pt1, b1_kv_page_cell(0, PageNo(0))) == cell_addr(
            mk,
            b1_args(1),
            pt1,
            b1_kv_cell(0, b1_pos_lin()),
        ),
{
    let kv = b1_b_kv(0);
    lemma_b1_args(1);
    lemma_b1_args(k);
    assert(b1_args(1).base.contains_key(kv) && b1_args(k).base.contains_key(kv));
    assert(b1_base(kv, k) == b1_base(kv, 1));
    lemma_b1_kv_page_cell_at(mk, b1_args(k), 0, PageNo(0), pt1);
    lemma_b1_pos_word_value(mk, 0, 1);
    lemma_b1_pos_word_const(mk, b1_args(1), 0, pt1, seq![0int, 0int, 0int]);
    lemma_b1_kv_write_cell(mk, b1_args(1), 0, pt1, PageNo(0));
}

/// The shape conjuncts of `selects` for the prefix KV page: the same codec, cell count and cell
/// widths.
proof fn lemma_kv_sel_shape()
    ensures
        b1_v_kv_page(0, 2, PageNo(0)).codec == b1_v_kv_write(0, 2).codec,
        b1_v_kv_page(0, 2, PageNo(0)).cells.len() == b1_v_kv_write(0, 2).cells.len(),
        forall|c: int|
            0 <= c < b1_v_kv_write(0, 2).cells.len() ==> #[trigger] b1_v_kv_page(
                0,
                2,
                PageNo(0),
            ).cells[c].dtype == b1_v_kv_write(0, 2).cells[c].dtype,
        b1_v_kv_write(0, 2).cells.len() == 1,
        b1_v_kv_page(0, 2, PageNo(0)).rank == 3,
        b1_v_kv_page(0, 2, PageNo(0)).guards.len() == 0,
        b1_v_kv_page(0, 2, PageNo(0)).cells[0] == b1_kv_page_cell(0, PageNo(0)),
        b1_v_kv_write(0, 2).cells[0] == b1_kv_cell(0, b1_pos_lin()),
        b1_v_kv_page(0, 2, PageNo(0)).lane == b1_konst(0),
        b1_v_kv_write(0, 2).lane == b1_konst(0),
{
    lemma_b1_v_kv_page(0, 2, PageNo(0));
    lemma_b1_v_kv_write(0, 2);
    lemma_b1_v_kv_write_units(0, 2);
}

/// The constant lane evaluates alike under any two arguments.
proof fn lemma_konst_lane(a: Args, b: Args, pt: Point)
    ensures
        eval_linear(a, pt, b1_konst(0)) == eval_linear(b, pt, b1_konst(0)),
{
    reveal_with_fuel(sum_terms, 1);
}

/// **The prefix KV page re-attaches**: under decode step `k`'s arguments and names, the fixed-page
/// view reads the prefill's KV write cells and names the prefill's KV value, wherever the prefill's
/// row word `PT_1[0]` reads 0.
// verus-lint: allow(spinoff-prover-cap): rlimit 1896258 -> 203447 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_carry_kv_selects(mk: Mem, k: nat)
    requires
        2 <= k <= 3,
        b1_pt_row_stored(mk, 0, 1),
    ensures
        selects(
            mk,
            b1_args(1),
            b1_names(1),
            b1_v_kv_write(0, 2),
            b1_t_cur(b1_n_kv()),
            b1_args(k),
            b1_names(k),
            b1_v_kv_page(0, 2, PageNo(0)),
            b1_t_prefix(b1_n_kv()),
        ),
{
    hide(point_ok);
    hide(cell_addr);
    hide(target_id);
    hide(eval_linear);
    hide(b1_pt_row_stored);
    let a1 = b1_args(1);
    let ak = b1_args(k);
    let v0 = b1_v_kv_write(0, 2);
    let v1 = b1_v_kv_page(0, 2, PageNo(0));
    let t0 = b1_t_cur(b1_n_kv());
    let t1 = b1_t_prefix(b1_n_kv());
    lemma_kv_sel_shape();
    assert forall|pt1: Point| #[trigger] in_box(ak, pt1, v1.rank, v1.bounds) implies guards_defined(
        mk,
        ak,
        pt1,
        v1.guards,
    ) && (guards_hold(mk, ak, pt1, v1.guards) ==> exists|pt0: Point| #[trigger]
        point_ok(mk, a1, v0, pt0) && (forall|c: int|
            0 <= c < v0.cells.len() ==> #[trigger] cell_addr(mk, ak, pt1, v1.cells[c]) == cell_addr(
                mk,
                a1,
                pt0,
                v0.cells[c],
            )) && eval_linear(ak, pt1, v1.lane) == eval_linear(a1, pt0, v0.lane) && target_id(
            mk,
            ak,
            b1_names(k),
            t1,
            pt1,
        ) == target_id(mk, a1, b1_names(1), t0, pt0) && target_id(
            mk,
            a1,
            b1_names(1),
            t0,
            pt0,
        ) is Some) by {
        lemma_kv_sel_point(mk, k, pt1);
        lemma_kv_sel_cell(mk, k, pt1);
        lemma_konst_lane(ak, a1, pt1);
        lemma_prefix_ids(mk, k, b1_n_kv(), pt1);
        assert(forall|c: int|
            0 <= c < v0.cells.len() ==> #[trigger] cell_addr(mk, ak, pt1, v1.cells[c]) == cell_addr(
                mk,
                a1,
                pt1,
                v0.cells[c],
            ));
        assert(point_ok(mk, a1, v0, pt1));
    }
}

// ---------------------------------------------------------------- What the steps write
/// Every event of a serving step stores only inside the step's write permission.
pub proof fn lemma_w_event_stores(clean: bool, k: int, u: int, e: int)
    requires
        1 <= k < 4,
        0 <= u < b1_run_with(clean).invocations[k].units.len(),
        0 <= e < b1_run_with(clean).invocations[k].units[u].events.len(),
    ensures
        b1_run_with(clean).invocations[k].units[u].events[e].stores.subset_of(
            b1_write_perm(k as nat),
        ),
{
    lemma_b1_run_with(clean);
    let (kk, uu) = (k as nat, u as nat);
    let r = b1_run_with(clean);
    assert(r.invocations[k] == b1_run_record(clean, kk));
    assert(b1_run_record(clean, kk).units[u] == b1_run_unit_event(clean, kk, uu));
    lemma_b1_events_len(kk, uu);
    assert(b1_run_unit_event(clean, kk, uu).events[e] == b1_run_event(clean, kk, uu, e as nat));
    lemma_b1_unit_contract(kk, uu);
    let n = b1_sidx(kk, b1_ev_index(kk, uu, e as nat));
    lemma_b1_img_pt_rows(clean, n >= 17, n >= 34, kk);
    lemma_step_event(
        if kk == 1 {
            b1_prefill_contract(uu).0
        } else {
            b1_decode_contract(uu).0
        },
        e,
        kk,
        b1_mem_at(clean, n),
    );
}

/// Where two images of a run differ, a decode step may write.
proof fn lemma_diff_writable(clean: bool, a2: bool, a3: bool, b2: bool, b3: bool, x: Addr)
    requires
        b1_byte(clean, a2, a3, x) != b1_byte(clean, b2, b3, x),
    ensures
        b1_write_perm(2).contains(x) || b1_write_perm(3).contains(x),
{
    lemma_diff_parts(clean, a2, a3, b2, b3, x);
    let o = b1_dev_off(x) as nat;
    let slot = (o % 4096) / 256;
    assert(slot == 2 || slot == 3);
    lemma_ar_writable(x, slot);
}

/// A decode step may write its AllReduce stripe.
proof fn lemma_ar_writable(x: Addr, s: nat)
    requires
        s == 2 || s == 3,
        b1_in_kind(x, kind_ar(), SlotNo(s)),
    ensures
        b1_write_perm(s).contains(x),
{
    reveal(b1_in_private);
    assert(b1_in_private(x, s));
    lemma_b1_write_perm(s, x);
}

/// Two images of a run differ only in the bytes the decode steps may write.
pub proof fn lemma_b1_img_kept(
    clean: bool,
    a2: bool,
    a3: bool,
    b2: bool,
    b3: bool,
    lo: nat,
    hi: nat,
)
    requires
        lo <= 2,
        3 <= hi,
    ensures
        b1_kept(b1_img(clean, a2, a3), b1_img(clean, b2, b3), lo, hi),
{
    reveal(b1_writes);
    let (m0, m1) = (b1_img(clean, a2, a3), b1_img(clean, b2, b3));
    assert forall|x: Addr| #[trigger] b1_writes(lo, hi).complement().contains(x) implies (
    m0.bytes.contains_key(x) <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x)
        ==> m0.bytes[x] == m1.bytes[x]) by {
        lemma_b1_img(clean, a2, a3, x);
        lemma_b1_img(clean, b2, b3, x);
        if b1_byte(clean, a2, a3, x) != b1_byte(clean, b2, b3, x) {
            lemma_diff_writable(clean, a2, a3, b2, b3, x);
            assert(b1_writes(lo, hi).contains(x));
        }
    }
}

/// The memories around the records: at the load step's and the prefill's exit, and at each later
/// entry.
proof fn lemma_w_exit_entry(clean: bool)
    ensures
        invocation_exit(b1_run_with(clean).invocations[0]) == b1_mem_at(clean, 1),
        invocation_exit(b1_run_with(clean).invocations[1]) == b1_mem_at(clean, 4),
        invocation_entry(b1_run_with(clean).invocations[1]) == b1_mem_at(clean, 1),
        invocation_entry(b1_run_with(clean).invocations[2]) == b1_mem_at(clean, 4),
        invocation_entry(b1_run_with(clean).invocations[3]) == b1_mem_at(clean, 21),
{
    reveal(b1_sidx);
    lemma_b1_run_with(clean);
    let r = b1_run_with(clean);
    assert(r.invocations[0] == b1_run_record(clean, 0) && r.invocations[1] == b1_run_record(
        clean,
        1,
    ));
    assert(r.invocations[2] == b1_run_record(clean, 2) && r.invocations[3] == b1_run_record(
        clean,
        3,
    ));
    assert(b1_run_record(clean, 0).units.last() == b1_run_unit_event(clean, 0, 0));
    assert(b1_run_record(clean, 1).units.last() == b1_run_unit_event(clean, 1, 2));
    assert(b1_run_unit_event(clean, 0, 0).events.last() == b1_run_event(clean, 0, 0, 0));
    assert(b1_run_unit_event(clean, 1, 2).events.last() == b1_run_event(clean, 1, 2, 0));
    assert(b1_run_record(clean, 1).units[0] == b1_run_unit_event(clean, 1, 0));
    assert(b1_run_record(clean, 2).units[0] == b1_run_unit_event(clean, 2, 0));
    assert(b1_run_record(clean, 3).units[0] == b1_run_unit_event(clean, 3, 0));
    assert(b1_run_unit_event(clean, 1, 0).events[0] == b1_run_event(clean, 1, 0, 0));
    assert(b1_run_unit_event(clean, 2, 0).events[0] == b1_run_event(clean, 2, 0, 0));
    assert(b1_run_unit_event(clean, 3, 0).events[0] == b1_run_event(clean, 3, 0, 0));
}

/// Between a run's memories only the decode steps' own bytes change, and the prefill's page-table
/// row is stored.
pub proof fn lemma_b1_run_kept(clean: bool, k: nat)
    requires
        1 <= k <= 3,
    ensures
        b1_kept(
            invocation_exit(b1_run_with(clean).invocations[0]),
            invocation_entry(b1_run_with(clean).invocations[k as int]),
            1,
            3,
        ),
        k >= 2 ==> b1_kept(
            invocation_exit(b1_run_with(clean).invocations[1]),
            invocation_entry(b1_run_with(clean).invocations[k as int]),
            2,
            3,
        ),
        b1_pt_row_stored(invocation_exit(b1_run_with(clean).invocations[1]), 0, 1),
{
    lemma_w_exit_entry(clean);
    let n = if k == 1 {
        1nat
    } else if k == 2 {
        4nat
    } else {
        20nat
    };
    assert(invocation_entry(b1_run_with(clean).invocations[k as int]) == b1_mem_at(clean, n));
    lemma_b1_img_kept(clean, false, false, n >= 17, n >= 34, 1, 3);
    lemma_b1_img_kept(clean, false, false, n >= 17, n >= 34, 2, 3);
    lemma_b1_img_pt_rows(clean, false, false, 1);
}

// ---------------------------------------------------------------- Carried entries of the concrete
// runs
/// Load exit fact `y`: its buffer, element count and node (the six weights, then the table).
#[verifier::opaque]
pub open spec fn b1_load_y(y: nat) -> (BufferId, nat, GraphNodeId) {
    if y == 0 {
        (b1_b_w_norm(0), 2, b1_n_w_norm())
    } else if y == 1 {
        (b1_b_w_norm(1), 2, b1_n_w_norm())
    } else if y == 2 {
        (b1_b_w_attn(0), 4, b1_n_w_attn())
    } else if y == 3 {
        (b1_b_w_mlp(0), 4, b1_n_w_mlp())
    } else if y == 4 {
        (b1_b_w_mlp(1), 4, b1_n_w_mlp())
    } else if y == 5 {
        (b1_b_w_head(0), 4, b1_n_w_head())
    } else {
        (b1_b_table(1), 2, b1_n_table())
    }
}

/// Where load exit fact `y` sits in record `k`'s entry: the prefill reads `w_norm` and `w_attn` on
/// rank 0 (entries 1, 2), a decode step every weight and the table (entries 2 to 8).
pub open spec fn b1_load_slot(k: nat, y: nat, x: nat) -> bool {
    ||| (k == 1 && ((y == 0 && x == 1) || (y == 2 && x == 2)))
    ||| (2 <= k <= 3 && y < 7 && x == 2 + y)
}

/// The plans' entry and exit lists as a concrete run's records see them.
pub proof fn lemma_w_lists(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        exit_of(b1_deployment(), b1_run_with(clean), 0) == b1_load_exit(),
        exit_of(b1_deployment(), b1_run_with(clean), 1) == b1_prefill_exit(),
        entry_of(b1_deployment(), b1_run_with(clean), k as int) == (if k == 0 {
            b1_load_entry()
        } else if k == 1 {
            b1_prefill_entry()
        } else {
            b1_decode_entry()
        }),
        b1_run_with(clean).invocations[k as int].args == b1_args(k),
        b1_run_with(clean).invocations[k as int].names == b1_names(k),
        b1_run_with(clean).invocations[0].args == b1_args(0) && b1_run_with(
            clean,
        ).invocations[0].names == b1_names(0),
        b1_run_with(clean).invocations[1].args == b1_args(1) && b1_run_with(
            clean,
        ).invocations[1].names == b1_names(1),
{
    lemma_b1_run_with(clean);
    lemma_b1_deployment();
    let r = b1_run_with(clean);
    assert(r.invocations[0] == b1_run_record(clean, 0) && r.invocations[1] == b1_run_record(
        clean,
        1,
    ) && r.invocations[k as int] == b1_run_record(clean, k));
}

/// No record between the load step and record `k` stores into a load fact's footprint (records 1
/// and 2 write only their private stripes and own KV pages).
proof fn lemma_w_protected_load(clean: bool, k: nat, b: BufferId, len: nat, node: GraphNodeId)
    requires
        1 <= k <= 3,
        b1_load_buffer(b),
        len <= 128,
    ensures
        protected(
            b1_run_with(clean),
            0,
            k as int,
            footprint(
                invocation_exit(b1_run_with(clean).invocations[0]),
                b1_args(0),
                b1_load_fact(b, len, node),
            ),
        ),
{
    let r = b1_run_with(clean);
    let m0 = invocation_exit(r.invocations[0]);
    assert forall|k2: int, u: int, e: int|
        0 < k2 < k && 0 <= u < r.invocations[k2].units.len() && 0 <= e
            < r.invocations[k2].units[u].events.len() implies #[trigger] r.invocations[k2].units[u].events[e].stores.disjoint(
    footprint(m0, b1_args(0), b1_load_fact(b, len, node))) by {
        lemma_w_event_stores(clean, k2, u, e);
        assert forall|x: Addr|
            r.invocations[k2].units[u].events[e].stores.contains(x) implies !footprint(
            m0,
            b1_args(0),
            b1_load_fact(b, len, node),
        ).contains(x) by {
            lemma_load_fp_outside(m0, x, k2 as nat, b, len, node);
        }
    }
}

/// No record between the prefill and decode record `k` stores into the prefix KV fact's footprint.
proof fn lemma_w_protected_kv(clean: bool, k: nat)
    requires
        2 <= k <= 3,
        b1_pt_row_stored(invocation_exit(b1_run_with(clean).invocations[1]), 0, 1),
    ensures
        protected(
            b1_run_with(clean),
            1,
            k as int,
            footprint(invocation_exit(b1_run_with(clean).invocations[1]), b1_args(1), b1_kv_exit()),
        ),
{
    let r = b1_run_with(clean);
    let m1 = invocation_exit(r.invocations[1]);
    assert forall|k2: int, u: int, e: int|
        1 < k2 < k && 0 <= u < r.invocations[k2].units.len() && 0 <= e
            < r.invocations[k2].units[u].events.len() implies #[trigger] r.invocations[k2].units[u].events[e].stores.disjoint(
    footprint(m1, b1_args(1), b1_kv_exit())) by {
        lemma_w_event_stores(clean, k2, u, e);
        assert forall|x: Addr|
            r.invocations[k2].units[u].events[e].stores.contains(x) implies !footprint(
            m1,
            b1_args(1),
            b1_kv_exit(),
        ).contains(x) by {
            lemma_kv_fp_outside(m1, x, k2 as nat);
        }
    }
}

/// Load exit `y` and entry `x` of record `k` are the same fact, one of the load step's.
proof fn lemma_load_fact_at(clean: bool, k: nat, y: nat, x: nat)
    requires
        b1_load_slot(k, y, x),
    ensures
        ({
            let (b, len, node) = b1_load_y(y);
            &&& b1_load_buffer(b) && 0 < len <= 4
            &&& exit_of(b1_deployment(), b1_run_with(clean), 0)[y as int] == b1_load_fact(
                b,
                len,
                node,
            )
            &&& entry_of(b1_deployment(), b1_run_with(clean), k as int)[x as int] == b1_load_fact(
                b,
                len,
                node,
            )
        }),
{
    reveal(b1_load_y);
    lemma_w_lists(clean, k);
    lemma_b1_load_facts();
    if k == 1 {
        assert(b1_prefill_entry()[x as int] == b1_load_exit()[y as int]);
    } else {
        assert(b1_decode_entry()[2 + y as int] == b1_load_exit()[y as int]);
    }
}

/// **A load fact reaches a later record of a concrete run** (`execution::run::carried`): load exit
/// `y` to entry `x` of record `k`.
pub proof fn lemma_b1_run_carried_load(clean: bool, k: nat, y: nat, x: nat)
    requires
        b1_load_slot(k, y, x),
    ensures
        carried(b1_deployment(), b1_run_with(clean), 0, y as int, k as int, x as int),
{
    let r = b1_run_with(clean);
    let (b, len, node) = b1_load_y(y);
    lemma_load_fact_at(clean, k, y, x);
    lemma_w_args(clean, k);
    lemma_w_protected_load(clean, k, b, len, node);
    lemma_b1_carry_load_selects(invocation_entry(r.invocations[k as int]), k, b, len, node);
}

/// The arguments and names of the load step and of record `k`.
proof fn lemma_w_args(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        b1_run_with(clean).invocations[k as int].args == b1_args(k) && b1_run_with(
            clean,
        ).invocations[k as int].names == b1_names(k),
        b1_run_with(clean).invocations[0].args == b1_args(0) && b1_run_with(
            clean,
        ).invocations[0].names == b1_names(0),
{
    lemma_w_lists(clean, k);
}

/// **The prefix KV page reaches both decode records of a concrete run**
/// (`execution::run::carried`): prefill exit 0 to decode entry 9.
pub proof fn lemma_b1_run_carried_kv(clean: bool, k: nat)
    requires
        2 <= k <= 3,
    ensures
        carried(b1_deployment(), b1_run_with(clean), 1, 0, k as int, 9),
{
    let r = b1_run_with(clean);
    lemma_w_lists(clean, k);
    lemma_b1_kv_facts();
    lemma_b1_run_kept(clean, k);
    lemma_w_protected_kv(clean, k);
    lemma_b1_pt1_row_kept(
        invocation_exit(r.invocations[1]),
        invocation_entry(r.invocations[k as int]),
    );
    lemma_b1_carry_kv_selects(invocation_entry(r.invocations[k as int]), k);
}

// ---------------------------------------------------------------- Every entry fact of a concrete
// run has a source
/// The ingress entries of the plans: the load step's six weights, and each serving step's tokens.
pub open spec fn b1_ingress_slot(k: nat, x: nat) -> bool {
    ||| (k == 0 && x < 6)
    ||| (k == 1 && x == 0)
    ||| (2 <= k <= 3 && x < 2)
}

/// Every ingress entry of a concrete run is an ingress assertion that arrives at its record.
#[verifier::opaque]
pub open spec fn b1_w_ingress_ok(clean: bool) -> bool {
    forall|k: int, x: int|
        #![trigger entry_of(b1_deployment(), b1_run_with(clean), k)[x]]
        0 <= k && 0 <= x && b1_ingress_slot(k as nat, x as nat) ==> is_ingress_assert(
            b1_deployment(),
            entry_of(b1_deployment(), b1_run_with(clean), k)[x],
        ) && arrives(
            b1_deployment(),
            b1_run_with(clean),
            k,
            entry_of(b1_deployment(), b1_run_with(clean), k)[x],
        )
}

/// The nodes of the ingress facts are in the optimized graph: the token is the client's, and the
/// others are weights.
proof fn lemma_ingress_node(n: GraphNodeId)
    requires
        n == b1_n_tok() || n == b1_n_w_norm() || n == b1_n_w_attn() || n == b1_n_w_mlp() || n
            == b1_n_w_head(),
    ensures
        ({
            let g = optimized_graph(b1_deployment());
            &&& g.nodes.contains_key(n) && g.kinds.contains_key(g.nodes[n].op)
            &&& n == b1_n_tok() ==> g.kinds[g.nodes[n].op] is ClientInput
            &&& n != b1_n_tok() ==> g.kinds[g.nodes[n].op] is Weight
        }),
{
    reveal(b1_expand_facts);
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    lemma_b1_deployment();
    lemma_b1_expand_facts();
    lemma_b1_optimized_graph_shape_from_expand();
    let g = optimized_graph(b1_deployment());
    lemma_b1_optimized_graph_at(g, n);
    reveal(b1_optimized_graph_node);
    lemma_b1_optimized_graph_kind(g, b1_optimized_graph_node(n).op);
}

/// A step's token names the step: its key is `(0, pos)`.
proof fn lemma_token_step(m: Mem, k: nat, pt: Point)
    requires
        1 <= k <= 3,
        pt.len() == 3,
    ensures
        target_id(m, b1_args(k), b1_names(k), b1_t_cur(b1_n_tok()), pt) matches Some((id, e))
            && id.step == StepId(k),
{
    lemma_b1_t_cur(b1_n_tok());
    lemma_b1_names(k);
    lemma_aff_konst(m, b1_args(k), pt, 0);
    lemma_aff_pos(m, k, pt);
    lemma_aff_elem(m, b1_args(k), pt);
}

/// A token fact arrives with its step.
proof fn lemma_token_arrives(clean: bool, k: nat, v: View)
    requires
        1 <= k <= 3,
        v.rank == 3,
    ensures
        ({
            let a = MemAssert::Stores { view: v, target: b1_t_cur(b1_n_tok()) };
            is_ingress_assert(b1_deployment(), a) && arrives(
                b1_deployment(),
                b1_run_with(clean),
                k as int,
                a,
            )
        }),
{
    let a = MemAssert::Stores { view: v, target: b1_t_cur(b1_n_tok()) };
    let r = b1_run_with(clean);
    lemma_ingress_node(b1_n_tok());
    lemma_b1_t_cur(b1_n_tok());
    lemma_w_lists(clean, k);
    assert(r.invocations[k as int].steps == seq![StepId(k)]) by {
        lemma_b1_run_with(clean);
        assert(r.invocations[k as int] == b1_run_record(clean, k));
    }
    assert(seq![StepId(k)][0] == StepId(k));
    assert(a->Stores_view == v && a->Stores_target == b1_t_cur(b1_n_tok()));
    assert forall|pt: Point| #[trigger]
        point_ok(
            invocation_entry(r.invocations[k as int]),
            b1_args(k),
            v,
            pt,
        ) implies match target_id(
        invocation_entry(r.invocations[k as int]),
        b1_args(k),
        b1_names(k),
        b1_t_cur(b1_n_tok()),
        pt,
    ) {
        Some((id, e)) => r.invocations[k as int].steps.contains(id.step),
        None => false,
    } by {
        lemma_token_step(invocation_entry(r.invocations[k as int]), k, pt);
    }
}

/// A weight fact arrives with the load step.
proof fn lemma_weight_arrives(clean: bool, v: View, n: GraphNodeId)
    requires
        n == b1_n_w_norm() || n == b1_n_w_attn() || n == b1_n_w_mlp() || n == b1_n_w_head(),
    ensures
        ({
            let a = MemAssert::Stores { view: v, target: b1_t_load(n) };
            is_ingress_assert(b1_deployment(), a) && arrives(
                b1_deployment(),
                b1_run_with(clean),
                0,
                a,
            )
        }),
{
    let a = MemAssert::Stores { view: v, target: b1_t_load(n) };
    lemma_ingress_node(n);
    lemma_b1_t_load(n);
    assert(a->Stores_view == v && a->Stores_target == b1_t_load(n));
}

/// A weight's entry in the load step's list.
proof fn lemma_weight_entry(x: int)
    requires
        0 <= x < 6,
    ensures
        b1_load_entry()[x] == b1_stores(b1_weight_at(x).0, b1_t_load(b1_weight_at(x).1)),
{
    reveal(b1_weight_at);
}

/// A serving step's token entries.
proof fn lemma_token_entry(k: nat, x: nat)
    requires
        k >= 1,
        b1_ingress_slot(k, x),
    ensures
        (if k == 1 {
            b1_prefill_entry()
        } else {
            b1_decode_entry()
        })[x as int] == b1_stores(
            b1_v_tok(
                if k == 1 {
                    0
                } else {
                    x
                },
                2,
            ),
            b1_t_cur(b1_n_tok()),
        ),
{
}

/// A weight arrives with the load step.
proof fn lemma_ingress_weight(clean: bool, x: nat)
    requires
        x < 6,
    ensures
        ({
            let a = entry_of(b1_deployment(), b1_run_with(clean), 0)[x as int];
            is_ingress_assert(b1_deployment(), a) && arrives(
                b1_deployment(),
                b1_run_with(clean),
                0,
                a,
            )
        }),
{
    reveal(b1_weight_at);
    lemma_w_lists(clean, 0);
    lemma_weight_entry(x as int);
    lemma_weight_arrives(clean, b1_weight_at(x as int).0, b1_weight_at(x as int).1);
}

/// A serving step's token entry, in the run's own list.
proof fn lemma_token_fact(clean: bool, k: nat, x: nat)
    requires
        k >= 1,
        b1_ingress_slot(k, x),
    ensures
        entry_of(b1_deployment(), b1_run_with(clean), k as int)[x as int] == b1_stores(
            b1_v_tok(
                if k == 1 {
                    0
                } else {
                    x
                },
                2,
            ),
            b1_t_cur(b1_n_tok()),
        ),
{
    lemma_token_entry(k, x);
    lemma_w_lists(clean, k);
}

/// A serving step's token arrives with it.
proof fn lemma_ingress_token(clean: bool, k: nat, x: nat)
    requires
        k >= 1,
        b1_ingress_slot(k, x),
    ensures
        ({
            let a = entry_of(b1_deployment(), b1_run_with(clean), k as int)[x as int];
            is_ingress_assert(b1_deployment(), a) && arrives(
                b1_deployment(),
                b1_run_with(clean),
                k as int,
                a,
            )
        }),
{
    let e = if k == 1 {
        0
    } else {
        x
    };
    lemma_token_fact(clean, k, x);
    assert(b1_v_tok(e, 2).rank == 3) by {
        lemma_b1_v_vec(b1_b_tok(e), 2);
    }
    lemma_token_arrives(clean, k, b1_v_tok(e, 2));
}

/// Ingress entry `x` of record `k` arrives.
proof fn lemma_ingress_at(clean: bool, k: nat, x: nat)
    requires
        b1_ingress_slot(k, x),
    ensures
        ({
            let a = entry_of(b1_deployment(), b1_run_with(clean), k as int)[x as int];
            is_ingress_assert(b1_deployment(), a) && arrives(
                b1_deployment(),
                b1_run_with(clean),
                k as int,
                a,
            )
        }),
{
    if k == 0 {
        lemma_ingress_weight(clean, x);
    } else {
        lemma_ingress_token(clean, k, x);
    }
}

/// Every ingress entry arrives.
proof fn lemma_b1_ingress_arrives(clean: bool)
    ensures
        b1_w_ingress_ok(clean),
{
    reveal(b1_w_ingress_ok);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    assert forall|k: int, x: int|
        #![trigger entry_of(d, r, k)[x]]
        0 <= k && 0 <= x && b1_ingress_slot(k as nat, x as nat) implies is_ingress_assert(
        d,
        entry_of(d, r, k)[x],
    ) && arrives(d, r, k, entry_of(d, r, k)[x]) by {
        lemma_ingress_at(clean, k as nat, x as nat);
    }
}

/// Weight fact `x` of the load step: its view and its node.
#[verifier::opaque]
pub open spec fn b1_weight_at(x: int) -> (View, GraphNodeId) {
    if x == 0 {
        (b1_v_w_norm(0, 2), b1_n_w_norm())
    } else if x == 1 {
        (b1_v_w_norm(1, 2), b1_n_w_norm())
    } else if x == 2 {
        (b1_v_w_attn(0, 4), b1_n_w_attn())
    } else if x == 3 {
        (b1_v_w_mlp(0, 4), b1_n_w_mlp())
    } else if x == 4 {
        (b1_v_w_mlp(1, 4), b1_n_w_mlp())
    } else {
        (b1_v_w_head(0, 4), b1_n_w_head())
    }
}

/// Where a later record's entry has the prefix's page word.
pub open spec fn b1_prefix_slot(k: nat) -> nat {
    if k == 1 {
        3
    } else {
        10
    }
}

/// No step in between writes the prefix's page word.
proof fn lemma_w_protected_prefix(clean: bool, k: nat)
    requires
        1 <= k <= 3,
    ensures
        protected(
            b1_run_with(clean),
            0,
            k as int,
            footprint(
                invocation_exit(b1_run_with(clean).invocations[0]),
                b1_args(0),
                b1_prefix_zero(),
            ),
        ),
{
    let r = b1_run_with(clean);
    let m0 = invocation_exit(r.invocations[0]);
    let b = b1_b_prefix();
    lemma_prefix_base(0);
    assert(b1_load_buffer(b));
    assert forall|k2: int, u: int, e: int|
        0 < k2 < k && 0 <= u < r.invocations[k2].units.len() && 0 <= e
            < r.invocations[k2].units[u].events.len() implies #[trigger] r.invocations[k2].units[u].events[e].stores.disjoint(
    footprint(m0, b1_args(0), b1_prefix_zero())) by {
        lemma_w_event_stores(clean, k2, u, e);
        assert forall|x: Addr|
            r.invocations[k2].units[u].events[e].stores.contains(x) implies !footprint(
            m0,
            b1_args(0),
            b1_prefix_zero(),
        ).contains(x) by {
            if footprint(m0, b1_args(0), b1_prefix_zero()).contains(x) {
                lemma_prefix_fp(m0, b1_args(0), x);
                assert(b1_region(b, 0).contains(x));
                lemma_load_kept(x, k2 as nat, b);
            }
        }
    }
}

/// **The prefix's page word reaches every later record of a concrete run**
/// (`execution::run::carried`): an integer fact, from load exit 7.
pub proof fn lemma_b1_run_carried_prefix(clean: bool, k: nat)
    requires
        1 <= k <= 3,
    ensures
        exit_of(b1_deployment(), b1_run_with(clean), 0).len() == 8,
        carried(b1_deployment(), b1_run_with(clean), 0, 7, k as int, b1_prefix_slot(k) as int),
{
    lemma_w_lists(clean, k);
    lemma_b1_load_facts();
    crate::run_ingress::lemma_b1_entries();
    lemma_w_protected_prefix(clean, k);
    lemma_prefix_uses();
    lemma_prefix_base(0);
    lemma_prefix_base(k);
    assert(args_agree_for(b1_prefix_zero(), b1_args(0), b1_args(k)));
}

/// A later record's entry is long enough to have that position.
pub proof fn lemma_b1_prefix_in(clean: bool, k: nat)
    requires
        1 <= k <= 3,
    ensures
        b1_prefix_slot(k) < entry_of(b1_deployment(), b1_run_with(clean), k as int).len(),
{
    lemma_w_lists(clean, k);
    crate::run_ingress::lemma_b1_entries();
}

/// The prefix's page word is the one integer fact of a later record's entry.
pub proof fn lemma_b1_int_entries(clean: bool, k: nat, x: int)
    requires
        1 <= k <= 3,
        0 <= x < entry_of(b1_deployment(), b1_run_with(clean), k as int).len(),
    ensures
        entry_of(b1_deployment(), b1_run_with(clean), k as int)[x] is Stores <==> x
            != b1_prefix_slot(k),
{
    lemma_w_lists(clean, k);
    lemma_prefix_uses();
    crate::run_ingress::lemma_b1_entries();
    if k >= 2 && 2 <= x < 8 {
        assert(b1_decode_entry()[2 + (x - 2)] == b1_weight_facts()[x - 2]);
    }
}

/// The prefix's page word of a later record is sourced.
proof fn lemma_w_sourced_prefix(clean: bool, k: nat)
    requires
        1 <= k <= 3,
    ensures
        entry_sourced(b1_deployment(), b1_run_with(clean), k as int, b1_prefix_slot(k) as int),
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_carried_prefix(clean, k);
    coral_theorems::execution::run::emissions_explained::points::lemma_whole_carry(
        d,
        r,
        0,
        7,
        k as int,
        b1_prefix_slot(k) as int,
    );
}

/// One carried entry of a concrete run is sourced.
proof fn lemma_w_sourced_carried(clean: bool, k: nat, x: nat)
    requires
        1 <= k <= 3,
        (k == 1 && (x == 1 || x == 2)) || (k >= 2 && 2 <= x <= 9),
    ensures
        entry_sourced(b1_deployment(), b1_run_with(clean), k as int, x as int),
{
    let d = b1_deployment();
    let r = b1_run_with(clean);
    lemma_w_lists(clean, k);
    lemma_w_lists(clean, 0);
    lemma_w_lists(clean, 1);
    lemma_b1_load_facts();
    lemma_b1_kv_facts();
    if k == 1 {
        let y: nat = if x == 1 {
            0
        } else {
            2
        };
        lemma_b1_run_carried_load(clean, k, y, x);
        assert(0 <= y < exit_of(d, r, 0).len());
        assert(carried(d, r, 0, y as int, k as int, x as int));
        coral_theorems::execution::run::emissions_explained::points::lemma_whole_carry(
            d,
            r,
            0,
            y as int,
            k as int,
            x as int,
        );
    } else if x <= 8 {
        let y = (x - 2) as nat;
        lemma_b1_run_carried_load(clean, k, y, x);
        assert(0 <= y < exit_of(d, r, 0).len());
        assert(carried(d, r, 0, y as int, k as int, x as int));
        coral_theorems::execution::run::emissions_explained::points::lemma_whole_carry(
            d,
            r,
            0,
            y as int,
            k as int,
            x as int,
        );
    } else {
        lemma_b1_run_carried_kv(clean, k);
        assert(0 < exit_of(d, r, 1).len());
        assert(carried(d, r, 1, 0, k as int, 9));
        coral_theorems::execution::run::emissions_explained::points::lemma_whole_carry(
            d,
            r,
            1,
            0,
            k as int,
            9,
        );
    }
}

/// One entry fact of a concrete run is sourced.
proof fn lemma_w_sourced(clean: bool, k: int, x: int)
    requires
        b1_w_ingress_ok(clean),
        0 <= k < 4,
        0 <= x < entry_of(b1_deployment(), b1_run_with(clean), k).len(),
    ensures
        entry_sourced(b1_deployment(), b1_run_with(clean), k, x),
{
    reveal(b1_w_ingress_ok);
    let d = b1_deployment();
    let r = b1_run_with(clean);
    lemma_w_lists(clean, k as nat);
    if b1_ingress_slot(k as nat, x as nat) {
        assert(is_ingress_assert(d, entry_of(d, r, k)[x]) && arrives(
            d,
            r,
            k,
            entry_of(d, r, k)[x],
        ));
    } else if k == 0 {
        assert(entry_of(d, r, 0)[x] == b1_prefix_zero());
        lemma_prefix_uses();
    } else if x == b1_prefix_slot(k as nat) {
        lemma_w_sourced_prefix(clean, k as nat);
    } else {
        lemma_w_sourced_carried(clean, k as nat, x as nat);
    }
}

/// **Every entry fact of a concrete run has a source** (`runtime_ok`'s first clause), with no
/// premise: the ingress entries arrive, the load step's integer entry needs no source
/// (`entry_sourced` at record 0), and every other entry is carried from the load step's or the
/// prefill's exit.
pub proof fn lemma_b1_run_entry_sourced(clean: bool)
    ensures
        forall|k: int, x: int|
            0 <= k < b1_run_with(clean).invocations.len() && 0 <= x < entry_of(
                b1_deployment(),
                b1_run_with(clean),
                k,
            ).len() ==> #[trigger] entry_sourced(b1_deployment(), b1_run_with(clean), k, x),
{
    lemma_b1_run_with(clean);
    lemma_b1_ingress_arrives(clean);
    assert forall|k: int, x: int|
        0 <= k < b1_run_with(clean).invocations.len() && 0 <= x < entry_of(
            b1_deployment(),
            b1_run_with(clean),
            k,
        ).len() implies #[trigger] entry_sourced(b1_deployment(), b1_run_with(clean), k, x) by {
        lemma_w_sourced(clean, k, x);
    }
}

} // verus!
