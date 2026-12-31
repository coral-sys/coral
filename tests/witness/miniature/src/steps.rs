//! The steps: each step's read and write permissions.
//!
//! Steps: 0 load (weights, table), 1 prefill (the shared prefix), 2 and 3 decode (one per request).
//!
//! Step `k` may write its private stripes (layout's non-shared kinds, slot `k`) and its own KV page
//! of each rank's pool (`b1_own_page`: prefill page 0, decode step `k` page `k - 1`); the load step
//! 0 writes the weight and table stripes instead of a page. Every step may read the weights, the
//! table and the prefix KV page (page 0).
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use crate::terms::*;
use crate::layout::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Stripes by kind
/// `x` lies in the stripe of kind `kind`, slot `slot`, on rank 0 or 1.
pub open spec fn b1_in_kind(x: Addr, kind: nat, slot: SlotNo) -> bool {
    &&& if kind == kind_next_host() {
        x.device == b1_host_dev()
    } else {
        x.device.0 < 2
    }
    &&& 4096 * kind + 256 * slot.0 <= b1_dev_off(x) < 4096 * kind + 256 * slot.0 + 256
}

/// `x` lies in a private stripe of step `k`.
#[verifier::opaque]
pub open spec fn b1_in_private(x: Addr, k: nat) -> bool {
    exists|kind: nat|
        kind < b1_kinds() && !b1_shared_kind(kind) && #[trigger] b1_in_kind(x, kind, SlotNo(k))
}

/// `x` lies in KV page `p` of a rank's pool.
pub open spec fn b1_in_kv_page(x: Addr, p: nat) -> bool {
    &&& x.device.0 < 2
    &&& 4096 * 7 + 16 * p <= b1_dev_off(x) < 4096 * 7 + 16 * p + 16
}

/// `x` lies in a weight stripe or the table stripe.
#[verifier::opaque]
pub open spec fn b1_in_weights_or_table(x: Addr) -> bool {
    exists|kind: nat|
        kind_w_norm() <= kind <= kind_table() && #[trigger] b1_in_kind(x, kind, SlotNo(0))
}

// ---------------------------------------------------------------- Permissions
/// The KV page step `k` writes: the prefill step 1 writes the prefix page 0, decode step `k >= 2`
/// page `k - 1`.
pub open spec fn b1_own_page(k: nat) -> nat {
    if k <= 1 {
        0
    } else {
        (k - 1) as nat
    }
}

/// What step `k` writes: its private stripes, plus its own KV page (steps >= 1) or the weight and
/// table stripes (the load step 0).
#[verifier::opaque]
pub open spec fn b1_write_perm(k: nat) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            b1_in_private(x, k) || (k >= 1 && b1_in_kv_page(x, b1_own_page(k))) || (k == 0
                && b1_in_weights_or_table(x)),
    )
}

// What a step may read besides what it may write: the weights, the table and KV page 0, the same
// for every step `k`.
#[verifier::opaque]
pub open spec fn b1_read_perm(k: nat) -> ISet<Addr> {
    ISet::new(|x: Addr| b1_in_weights_or_table(x) || b1_in_kv_page(x, 0))
}

pub proof fn lemma_b1_write_perm(k: nat, x: Addr)
    ensures
        b1_write_perm(k).contains(x) <==> (b1_in_private(x, k) || (k >= 1 && b1_in_kv_page(
            x,
            b1_own_page(k),
        )) || (k == 0 && b1_in_weights_or_table(x))),
{
    reveal(b1_write_perm);
}

pub proof fn lemma_b1_read_perm(k: nat, x: Addr)
    ensures
        b1_read_perm(k).contains(x) <==> (b1_in_weights_or_table(x) || b1_in_kv_page(x, 0)),
{
    reveal(b1_read_perm);
}

/// A private byte of step `k` (`k < b1_slots()`) is in no other step's private stripes, no KV page,
/// and no weight or table stripe.
pub proof fn lemma_b1_private_apart(x: Addr, k: nat, k2: nat)
    requires
        k < b1_slots(),
        k2 < b1_slots(),
        b1_in_private(x, k),
    ensures
        k2 != k ==> !b1_in_private(x, k2),
        forall|p: nat| p < b1_slots() ==> !#[trigger] b1_in_kv_page(x, p),
        !b1_in_weights_or_table(x),
{
    reveal(b1_in_private);
    reveal(b1_in_weights_or_table);
    let kind = choose|kind: nat|
        kind < b1_kinds() && !b1_shared_kind(kind) && #[trigger] b1_in_kind(x, kind, SlotNo(k));
    if k2 != k && b1_in_private(x, k2) {
        let kind2 = choose|kind2: nat|
            kind2 < b1_kinds() && !b1_shared_kind(kind2) && #[trigger] b1_in_kind(
                x,
                kind2,
                SlotNo(k2),
            );
        if kind2 < kind {
            assert(4096 * kind2 + 4096 <= 4096 * kind);
        } else if kind < kind2 {
            assert(4096 * kind + 4096 <= 4096 * kind2);
        }
    }
    if b1_in_weights_or_table(x) {
        let kind3 = choose|kind3: nat|
            kind_w_norm() <= kind3 <= kind_table() && #[trigger] b1_in_kind(x, kind3, SlotNo(0));
        if kind3 < kind {
            assert(4096 * kind3 + 4096 <= 4096 * kind);
        } else if kind < kind3 {
            assert(4096 * kind + 4096 <= 4096 * kind3);
        }
    }
    assert forall|p: nat| p < b1_slots() implies !#[trigger] b1_in_kv_page(x, p) by {
        if kind < kind_kv() {
            assert(4096 * kind + 4096 <= 4096 * 7);
        } else if kind_kv() < kind {
            assert(4096 * 7 + 4096 <= 4096 * kind);
        }
    }
}

/// A byte of a KV page lies in no other KV page, in no weight stripe and not in the table stripe.
pub proof fn lemma_b1_kv_page_apart(x: Addr, p: nat)
    requires
        p < b1_slots(),
        b1_in_kv_page(x, p),
    ensures
        forall|p2: nat| p2 != p ==> !#[trigger] b1_in_kv_page(x, p2),
        !b1_in_weights_or_table(x),
        !b1_in_kind(x, kind_table(), SlotNo(0)),
{
    reveal(b1_in_weights_or_table);
    if b1_in_weights_or_table(x) {
        let kind3 = choose|kind3: nat|
            kind_w_norm() <= kind3 <= kind_table() && #[trigger] b1_in_kind(x, kind3, SlotNo(0));
        assert(4096 * kind3 + 4096 <= 4096 * 7);
    }
}

/// A private buffer's stripe in step `k` is inside step `k`'s write permission.
pub proof fn lemma_b1_private_in_write_perm(b: BufferId, k: nat, x: Addr)
    requires
        b.0 < b1_nbuf(),
        k < b1_slots(),
        !b1_shared_kind(b1_kind(b)),
        b1_region(b, k).contains(x),
    ensures
        b1_write_perm(k).contains(x),
{
    reveal(b1_in_private);
    assert(b1_dev_off(b1_base(b, k)) == 4096 * b1_kind(b) + 256 * k);
    assert(b1_in_kind(x, b1_kind(b), SlotNo(k)));
    lemma_b1_write_perm(k, x);
}

/// A weight or table stripe is inside every step's read permission.
pub proof fn lemma_b1_shared_in_read_perm(b: BufferId, k: nat, x: Addr)
    requires
        b.0 < b1_nbuf(),
        kind_w_norm() <= b1_kind(b) <= kind_table(),
        b1_region(b, k).contains(x),
    ensures
        b1_read_perm(k).contains(x),
{
    reveal(b1_in_weights_or_table);
    assert(b1_dev_off(b1_base(b, k)) == 4096 * b1_kind(b));
    assert(b1_in_kind(x, b1_kind(b), SlotNo(0)));
    lemma_b1_read_perm(k, x);
}

// ---------------------------------------------------------------- The KV write lands in the step's
// own page
/// Under step `k`'s arguments (`1 <= k <= 3`), with the step's page-table row stored, every byte
/// the KV write view may store lies in KV page `b1_own_page(k)`, so in `b1_write_perm(k)`.
pub proof fn lemma_b1_kv_write_in_perm(m: Mem, k: nat, r: nat, len: nat, x: Addr)
    requires
        1 <= k <= 3,
        r < 2,
        len <= 8,
        b1_pt_row_stored(m, r, k),
        view_write_bytes(m, b1_args(k), b1_v_kv_write(r, len)).contains(x),
    ensures
        b1_in_kv_page(x, b1_own_page(k)),
        b1_write_perm(k).contains(x),
{
    let args = b1_args(k);
    let v = b1_v_kv_write(r, len);
    lemma_b1_args(k);
    assert(args.base.contains_key(b1_b_kv(r)) && args.base[b1_b_kv(r)] == b1_base(b1_b_kv(r), k));
    lemma_b1_pos_word_value(m, r, k);
    let page = b1_pt_page(k, b1_pos(k));
    assert(page == b1_own_page(k));
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
    lemma_b1_kv_write_point_coords(m, args, r, len, pt);
    lemma_b1_v_kv_write_units(r, len);
    assert(cell_bytes(m, args, pt, v.write_units[0]).contains(x));
    lemma_b1_kv_write_at(m, args, r, pt);
    let base = b1_base(b1_b_kv(r), k);
    assert(b1_kind(b1_b_kv(r)) == kind_kv() && b1_rank(b1_b_kv(r)) == r);
    assert(b1_dev_off(base) == 4096 * 7 && base.device.0 == r);
    assert(x.device == base.device);
    assert(base.offset + 16 * page + 2 * pt[2] <= x.offset < base.offset + 16 * page + 2 * pt[2]
        + 2);
    lemma_b1_write_perm(k, x);
}

/// A page-table word of step `k` (`j <= 1`) lies in the step's private page-table stripe.
pub proof fn lemma_b1_pt_word_in_perm(k: nat, r: nat, pt: Point, idx: Linear, j: int, x: Addr)
    requires
        k < 4,
        r < 2,
        0 <= j <= 1,
        eval_linear(b1_args(k), pt, idx) == Some(j),
        word_bytes(b1_args(k), pt, b1_pt_word(r, idx)).contains(x),
    ensures
        b1_write_perm(k).contains(x),
{
    lemma_b1_args(k);
    let b = b1_b_pt(r);
    assert(b1_args(k).base.contains_key(b) && b1_args(k).base[b] == b1_base(b, k));
    assert(b1_kind(b) == kind_pt() && b1_rank(b) == r);
    assert(!b1_shared_kind(kind_pt()));
    assert(word_width(WordKind::U32) * j == 4 * j);
    assert(b1_region(b, k).contains(x));
    lemma_b1_private_in_write_perm(b, k, x);
}

/// The KV window's box under a decode step: points `(0, j, e)` with `j <= 1`, `e < 2`.
pub proof fn lemma_b1_kv_read_box(k: nat, pt: Point)
    requires
        2 <= k <= 3,
        in_box(b1_args(k), pt, b1_v_kv_read(0, 2).rank, b1_v_kv_read(0, 2).bounds),
    ensures
        pt.len() == 3 && pt[0] == 0 && 0 <= pt[1] <= 1 && 0 <= pt[2] < 2,
{
    let args = b1_args(k);
    let v = b1_v_kv_read(0, 2);
    lemma_b1_args(k);
    lemma_b1_v_kv_read(0, 2);
    assert(eval_linear(args, pt, b1_konst(1)) == Some(1int));
    assert(eval_linear(args, pt, b1_konst(2)) == Some(2int));
    lemma_b1_lin_pos(args, pt, 1);
    assert(eval_linear(args, pt, v.bounds[0]) is Some);
    assert(eval_linear(args, pt, v.bounds[1]) is Some);
    assert(eval_linear(args, pt, v.bounds[2]) is Some);
}

/// A KV window cell's bytes under a decode step: page `PT[j]` is the prefix page (read permission)
/// or the step's own page (write permission).
pub proof fn lemma_b1_kv_read_cell_perm(m: Mem, k: nat, pt: Point, x: Addr)
    requires
        2 <= k <= 3,
        b1_pt_row_stored(m, 0, k),
        pt.len() == 3 && pt[0] == 0 && 0 <= pt[1] <= 1 && 0 <= pt[2] < 2,
        cell_bytes(m, b1_args(k), pt, b1_kv_cell(0, lin(0, seq![(1int, dim(1))]))).contains(x),
    ensures
        b1_read_perm(k).contains(x) || b1_write_perm(k).contains(x),
{
    let args = b1_args(k);
    let idx = lin(0, seq![(1int, dim(1))]);
    lemma_b1_args(k);
    lemma_b1_dim1(args, pt);
    let j = pt[1];
    lemma_b1_pt_word_value(m, 0, k, pt, idx, j);
    let page = b1_pt_page(k, j);
    lemma_b1_kv_cell_at(m, args, 0, idx, pt, PageNo(page));
    let base = b1_base(b1_b_kv(0), k);
    assert(args.base[b1_b_kv(0)] == base);
    assert(b1_kind(b1_b_kv(0)) == kind_kv() && b1_rank(b1_b_kv(0)) == 0);
    assert(b1_dev_off(base) == 4096 * 7 && base.device.0 == 0);
    lemma_b1_read_perm(k, x);
    lemma_b1_write_perm(k, x);
    if j == 0 {
        assert(b1_in_kv_page(x, 0));
    } else {
        assert(page == b1_own_page(k));
        assert(b1_in_kv_page(x, b1_own_page(k)));
    }
}

/// The KV window's read footprint under decode step `k` (with its page-table row stored): the
/// page-table words (private), the prefix page 0 (read permission) and the step's own page (write
/// permission).
pub proof fn lemma_b1_kv_read_perm(m: Mem, k: nat, x: Addr)
    requires
        2 <= k <= 3,
        b1_pt_row_stored(m, 0, k),
        view_footprint(m, b1_args(k), b1_v_kv_read(0, 2)).contains(x),
    ensures
        b1_read_perm(k).contains(x) || b1_write_perm(k).contains(x),
{
    let args = b1_args(k);
    let v = b1_v_kv_read(0, 2);
    lemma_b1_v_kv_read(0, 2);
    let idx = lin(0, seq![(1int, dim(1))]);
    let c = b1_kv_cell(0, idx);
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
    lemma_b1_kv_read_box(k, pt);
    lemma_b1_dim1(args, pt);
    assert(!guards_reads(args, pt, v.guards).contains(x));
    assert(c.offset.words.len() == 1 && c.offset.words[0] == (16int, b1_pt_word(0, idx)));
    if cells_reads(args, pt, v.cells).contains(x) || cells_reads(args, pt, v.write_units).contains(
        x,
    ) {
        assert(affine_reads(args, pt, c.offset).contains(x));
        assert(word_bytes(args, pt, b1_pt_word(0, idx)).contains(x));
        lemma_b1_pt_word_in_perm(k, 0, pt, idx, pt[1], x);
    } else {
        assert(cell_bytes(m, args, pt, c).contains(x));
        lemma_b1_kv_read_cell_perm(m, k, pt, x);
    }
}

} // verus!
