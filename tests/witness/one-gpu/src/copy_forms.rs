//! **How the plans written by hand cut their copies and lay out their memory**: by words of 4
//! bytes, but the sampled token by its 8; and every buffer is an allocation of its own. One text
//! for the examples whose plans are by hand; `built` has its own.
#[cfg(verus_keep_ghost)]
use {
    super::{copies::*, deploy::*, fits::*, plan_numbers::*, plans::*, run::*, size::*, world::*},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::no_codecs,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    vstd::view::View as _,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Copies
/// The buffers that a copy event reads and writes, and its count, width and format.
pub open spec fn copy_shape(j: nat) -> (nat, nat, int, nat, nat) {
    let u = unit_of(j);
    let to = written_buffer(j);
    if u == 0 {
        (SOURCE as nat, to, slot_size(writes_slot(j)->0) as int / 4, 4, 0)
    } else if u == 1 {
        (SLOT as nat, to, slot_size(writes_slot(j)->0) as int / 4, 4, 0)
    } else {
        (PICKED as nat, to, ROWS as int, 8, 1)
    }
}

/// The host's read of the outbox: its kernel, and the count, width and format of what it reads.
pub open spec fn read_form() -> (nat, int, nat, nat) {
    (3, ROWS as int, 8, 1)
}

/// The copy of the token to the outbox.
pub(crate) proof fn lemma_back_event(j: nat)
    requires
        j < n_events() && unit_of(j) == 4,
    ensures
        copies_as(back_contract().events[0], j),
{
    assert(copy_shape(j) == (PICKED as nat, OUTBOX as nat, ROWS as int, 8nat, 1nat) && copy_bytes(j)
        == 8 * ROWS);
    assert(row_of(j) == DeviceId(1) && peer_of(j) == Some(DeviceId(2)) && sent_of(j).code == code(
        0xc0,
    ));
    let l = bare_launch(
        1,
        1,
        code(0xc0),
        Some(DeviceId(2)),
        copy_slots(PICKED as nat, OUTBOX as nat, 8 * ROWS),
    );
    lemma_copies_as(l, j);
    assert(back_contract().events[0] == copy_of_block(
        l,
        block_view(PICKED as nat, ROWS as int, 8, 1, false),
        block_view(OUTBOX as nat, ROWS as int, 8, 1, true),
    ));
}

// ---------------------------------------------------------------- The row count's bounds
/// A bound on the record's row count holds, whatever the memory.
pub(crate) proof fn lemma_row_bound(a: Args, c: int, k: int, m: Mem)
    requires
        a.ints.contains_key(rows_param()),
        k == 1 && c + a.ints[rows_param()] >= 0 || k == -1 && c - a.ints[rows_param()] >= 0,
    ensures
        holds(no_codecs(), m, a, IMap::empty(), rows_bounded(c, k), IMap::empty()),
{
    let (l, n) = (term(c, k, Var::Param(rows_param())), a.ints[rows_param()]);
    let v = if k == 1 {
        c + n
    } else {
        c - n
    };
    assert forall|pt: Point| #[trigger] in_box(a, pt, 0, Seq::empty()) implies eval_affine(
        m,
        a,
        pt,
        plain(l),
    ) == Some(v) by {
        lemma_row_count(a, pt, c, k, m);
    }
}

/// The two bounds on the row count hold of a record that has a step at least and no more than there
/// is room for, and neither says that two places lie apart.
pub(crate) proof fn lemma_bounds_hold(a: Args, s: Seq<MemAssert>)
    requires
        a.ints.contains_key(rows_param()) && 1 <= a.ints[rows_param()] <= ROWS,
        s == seq![rows_bounded(ROWS as int, -1), rows_bounded(-1, 1)],
    ensures
        forall|m: Mem| #[trigger] ints_hold(s, m, a),
        forall|i: int| 0 <= i < s.len() ==> !((#[trigger] s[i]) is Apart),
{
    assert forall|m: Mem| #[trigger] ints_hold(s, m, a) by {
        lemma_row_bound(a, ROWS as int, -1, m);
        lemma_row_bound(a, -1, 1, m);
        assert(s.len() == 2 && s[0] == rows_bounded(ROWS as int, -1) && s[1] == rows_bounded(
            -1,
            1,
        ));
    }
}

// ---------------------------------------------------------------- Frames
/// Buffer `b` of record `k` is its slot, whole.
pub(crate) proof fn lemma_buffer(k: nat, b: BufferId)
    requires
        k < n_records(),
        b.0 < n_buffers(k),
    ensures
        ({
            let f = one_d().plans[plan_of(k) as int].frame;
            &&& f.buffers.contains_key(b) && f.buffers[b] == (BufferFrame {
                alloc: AllocId(b.0),
                first: 0,
                count: 1,
            })
            &&& f.allocs.contains_key(AllocId(b.0)) && f.allocs[AllocId(b.0)] == alloc_of(
                slot_row(slot_at(k, b.0)).0,
                slot_size(slot_at(k, b.0)) as int,
            )
            &&& buffer_span(run_args(k), f, f.buffers[b]) == Some(
                (0int, slot_size(slot_at(k, b.0)) as int),
            )
            &&& buffer_bytes(run_args(k), f, b) == slot_bytes(slot_at(k, b.0))
            &&& is_slot(slot_at(k, b.0))
        }),
{
    hide(one_d);
    lemma_plan_frame(k);
    let f = one_d().plans[plan_of(k) as int].frame;
    let s = slot_at(k, b.0);
    let a = run_args(k);
    lemma_run_args(k);
    let tiles = f.allocs[AllocId(b.0)].tiles;
    assert(f.allocs[AllocId(b.0)] == alloc_of(slot_row(s).0, slot_size(s) as int));
    assert(tiles[0] == num(slot_size(s) as int));
    lemma_num(run_mem(0), a, Seq::empty(), slot_size(s) as int);
    reveal_with_fuel(tile_offset, 2);
    assert(buffer_bytes(a, f, b) =~= slot_bytes(s));
}

/// **Where buffer `b` of record `k`'s plan lies**: in which allocation, on which row, and from
/// which byte of it on, at any arguments: it is as long as its slot.
pub(crate) proof fn lemma_home(k: nat, b: nat, a: Args)
    requires
        k < n_records() && b < n_buffers(k),
    ensures
        ({
            let (q, s) = (plan_of(k), slot_at(k, b));
            let f = one_d().plans[q as int].frame;
            let x = f.buffers[BufferId(b)];
            &&& f.buffers.contains_key(BufferId(b)) && x.alloc == AllocId(home_no(q, b))
                && f.allocs[x.alloc].device == slot_row(s)
            &&& buffer_span(a, f, x) == Some((home_at(q, b), home_at(q, b) + slot_size(s)))
        }),
{
    hide(one_d);
    lemma_plan_frame(k);
    let f = one_d().plans[plan_of(k) as int].frame;
    let s = slot_at(k, b);
    let tiles = f.allocs[AllocId(b)].tiles;
    assert(f.buffers[BufferId(b)] == (BufferFrame { alloc: AllocId(b), first: 0, count: 1 }));
    assert(f.allocs[AllocId(b)] == alloc_of(slot_row(s).0, slot_size(s) as int));
    assert(tiles[0] == num(slot_size(s) as int));
    lemma_num(run_mem(0), a, Seq::empty(), slot_size(s) as int);
    reveal_with_fuel(tile_offset, 2);
}

/// The plan of record `k` has the buffers and the parameters that its arguments have, and no other.
pub(crate) proof fn lemma_plan_keys(k: nat)
    requires
        k < n_records(),
    ensures
        ({
            let f = one_d().plans[plan_of(k) as int].frame;
            &&& forall|b: BufferId| #[trigger] f.buffers.contains_key(b) <==> b.0 < n_buffers(k)
            &&& forall|x: ParamId| #[trigger]
                f.params.contains_key(x) <==> run_args(k).ints.contains_key(x)
        }),
{
    hide(one_d);
    lemma_plan_frame(k);
    lemma_run_args(k);
}

/// **Every buffer of every record lies in its slot.**
pub(crate) proof fn lemma_frame_right(k: nat)
    requires
        k < n_records(),
    ensures
        frame_right(one_d(), k),
{
    hide(one_d);
    reveal(frame_right);
    let f = one_d().plans[plan_of(k) as int].frame;
    assert forall|b: BufferId|
        #![trigger buffer_bytes(run_args(k), f, b)]
        b.0 < n_buffers(k) implies slot_bytes(slot_at(k, b.0)).subset_of(
        buffer_bytes(run_args(k), f, b),
    ) && buffer_device(f, b) == slot_row(slot_at(k, b.0)) by {
        lemma_buffer(k, b);
        assert(buffer_bytes(run_args(k), f, b) == slot_bytes(slot_at(k, b.0)));
    }
}

} // verus!
