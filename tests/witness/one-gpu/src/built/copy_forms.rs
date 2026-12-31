//! **How the builder's plans cut their copies and lay out their memory**: the load's two copies by
//! bytes, all others by words of 4; and a block is three tiles of one allocation, and the logits
//! and the token two of another. `crate::copy_forms` is this for the plans written by hand.
#[cfg(verus_keep_ghost)]
use {
    super::{copies::*, deploy::*, fits::*, plan_numbers::*, plans::*, run::*, size::*, world::*},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    crate::values,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Copies
/// The buffers that a copy event reads and writes, and its count, width and format.
pub open spec fn copy_shape(j: nat) -> (nat, nat, int, nat, nat) {
    let to = written_buffer(j);
    if j < 2 {
        (
            if j == 0 {
                source_buffer(0)
            } else {
                SLOT as nat
            },
            to,
            16,
            1,
            0,
        )
    } else if unit_of(j) == 0 {
        (source_buffer(record_of(j)), to, BLOCK_WORDS as int, 4, 0)
    } else if unit_of(j) == 1 {
        (SLOT as nat, to, BLOCK_WORDS as int, 4, 0)
    } else {
        (PICKED as nat, to, 2, 4, 0)
    }
}

/// The host's read of the outbox: its kernel, and the count, width and format of what it reads.
pub open spec fn read_form() -> (nat, int, nat, nat) {
    (4, 2, 4, 0)
}

/// The copy of the token to the outbox.
pub(crate) proof fn lemma_back_event(j: nat)
    requires
        j < n_events() && unit_of(j) == 4,
    ensures
        copies_as(back_contract().events[0], j),
{
    // Hidden: 120,567 with it, 156,801 without (dearest of four seeds).
    hide(code);
    assert(copy_shape(j) == (PICKED as nat, OUTBOX as nat, 2int, 4nat, 0nat) && copy_bytes(j) == 8);
    assert(row_of(j) == DeviceId(1) && peer_of(j) == Some(DeviceId(2)) && sent_of(j).code == code(
        0xc0,
    ));
    let l = bare_launch(
        2,
        1,
        code(0xc0),
        Some(DeviceId(2)),
        copy_slots(PICKED as nat, OUTBOX as nat, 8),
    );
    lemma_copies_as(l, j);
    let e = copy_of_block(
        l,
        block_view(PICKED as nat, 2, 4, 0, false),
        block_view(OUTBOX as nat, 2, 4, 0, true),
    );
    assert(back_contract().events[0] == e && stating(e, copy_posts(j)) == e);
}

// ---------------------------------------------------------------- Frames
/// Buffer `b` of frame `f` is slot `s`, whole, on the slot's row.
spec fn buffer_is(a: Args, f: ArgFrame, b: BufferId, s: nat) -> bool {
    buffer_bytes(a, f, b) == slot_bytes(s) && buffer_device(f, b) == slot_row(s)
}

/// A buffer that is an allocation of one tile.
proof fn lemma_one_tile(a: Args, f: ArgFrame, b: BufferId, s: nat, alloc: nat)
    requires
        f.buffers[b] == tiles_of(alloc, 0, 1) && f.allocs[AllocId(alloc)] == alloc_of(
            slot_row(s).0,
            slot_size(s) as int,
        ),
        is_slot(s) && a.base.contains_key(b) && a.base[b] == slot_addr(s),
    ensures
        buffer_is(a, f, b, s),
{
    let tiles = f.allocs[AllocId(alloc)].tiles;
    let n = slot_size(s) as int;
    assert(tiles.len() == 1 && tiles[0] == num(n));
    values::lemma_num(a, Seq::empty(), n);
    reveal_with_fuel(tile_offset, 2);
    assert(buffer_span(a, f, f.buffers[b]) == Some((0int, n)));
    assert(buffer_bytes(a, f, b) =~= slot_bytes(s));
}

/// Where the tiles of an allocation of three begin and end.
proof fn lemma_tiles(a: Args, tiles: Seq<Linear>, x: int, y: int, z: int)
    requires
        tiles == seq![num(x), num(y), num(z)] && 0 <= x && 0 <= y && 0 <= z,
    ensures
        tile_offset(a, tiles, 0) == Some(0int) && tile_offset(a, tiles, 1) == Some(x),
        tile_offset(a, tiles, 2) == Some(x + y) && tile_offset(a, tiles, 3) == Some(x + y + z),
{
    values::lemma_num(a, Seq::empty(), x);
    values::lemma_num(a, Seq::empty(), y);
    values::lemma_num(a, Seq::empty(), z);
    assert(tiles[0] == num(x) && tiles[1] == num(y) && tiles[2] == num(z));
    reveal_with_fuel(tile_offset, 4);
}

/// A block of client values: all three tiles of its allocation.
proof fn lemma_block_tiles(a: Args, f: ArgFrame, b: BufferId, s: nat, alloc: nat)
    requires
        f.buffers[b] == tiles_of(alloc, 0, 3) && f.allocs[AllocId(alloc)] == block_alloc(
            slot_row(s).0,
        ),
        is_slot(s) && slot_size(s) == 768 && a.base.contains_key(b) && a.base[b] == slot_addr(s),
    ensures
        buffer_is(a, f, b, s),
{
    lemma_tiles(a, f.allocs[AllocId(alloc)].tiles, 256, 256, 256);
    assert(buffer_span(a, f, f.buffers[b]) == Some((0int, 768int)));
    assert(buffer_bytes(a, f, b) =~= slot_bytes(s));
}

/// **The logits and the token**: tile 0 and tile 2 of one allocation. A buffer's place is its own,
/// so the gap between them is no one's.
proof fn lemma_shared_tile(a: Args, f: ArgFrame, b: BufferId, s: nat, alloc: nat, first: nat)
    requires
        f.buffers[b] == tiles_of(alloc, first, 1) && f.allocs[AllocId(alloc)] == shared_alloc() && (
        first == 0 || first == 2),
        is_slot(s) && slot_row(s) == DeviceId(1) && slot_size(s) == 8 && a.base.contains_key(b)
            && a.base[b] == slot_addr(s),
    ensures
        buffer_is(a, f, b, s),
{
    lemma_tiles(a, f.allocs[AllocId(alloc)].tiles, 8, 248, 8);
    assert(buffer_span(a, f, f.buffers[b]) == Some(
        if first == 0 {
            (0int, 8int)
        } else {
            (256int, 264int)
        },
    ));
    assert(buffer_bytes(a, f, b) =~= slot_bytes(s));
}

/// The load plan's three buffers.
proof fn lemma_load_buffer(b: BufferId)
    requires
        b.0 < n_buffers(0),
    ensures
        buffer_is(run_args(0), load_memory(), b, slot_at(0, b.0)),
{
    let (a, f) = (run_args(0), load_memory());
    lemma_run_args(0);
    assert(b.0 == 0 || b.0 == 1 || b.0 == 2);
    lemma_one_tile(a, f, b, slot_at(0, b.0), b.0);
}

/// The token plan's seven.
proof fn lemma_token_buffer(k: nat, b: BufferId)
    requires
        0 < k < n_records() && b.0 < n_buffers(k),
    ensures
        buffer_is(run_args(k), token_memory(), b, slot_at(k, b.0)),
{
    let (a, f, s) = (run_args(k), token_memory(), slot_at(k, b.0));
    lemma_run_args(k);
    assert(k == 1 || k == 2);
    if b.0 == TABLE {
        lemma_one_tile(a, f, b, s, 0);
    } else if b.0 == BLOCK || b.0 == SLOT || b.0 == SOURCE {
        lemma_block_tiles(a, f, b, s, b.0);
    } else if b.0 == LOGITS {
        lemma_shared_tile(a, f, b, s, 5, 0);
    } else if b.0 == PICKED {
        lemma_shared_tile(a, f, b, s, 5, 2);
    } else {
        assert(b.0 == OUTBOX);
        lemma_one_tile(a, f, b, s, 4);
    }
}

/// Buffer `b` of a frame `f` lies where the builder puts buffer `b` of plan `q`, `n` bytes long, on
/// `device`.
spec fn lies(a: Args, f: ArgFrame, q: nat, b: nat, device: DeviceId, n: int) -> bool {
    let x = f.buffers[BufferId(b)];
    &&& f.buffers.contains_key(BufferId(b)) && x.alloc == AllocId(home_no(q, b))
        && f.allocs[x.alloc].device == device
    &&& buffer_span(a, f, x) == Some((home_at(q, b), home_at(q, b) + n))
}

/// The load plan's three, each an allocation of one tile.
proof fn lemma_load_home(b: nat, a: Args)
    requires
        b < 3,
    ensures
        lies(
            a,
            load_memory(),
            LOAD_PLAN as nat,
            b,
            slot_row(slot_at(0, b)),
            slot_size(slot_at(0, b)) as int,
        ),
{
    values::lemma_num(a, Seq::empty(), 16);
    reveal_with_fuel(tile_offset, 2);
    assert(load_memory().allocs[AllocId(b)].tiles[0] == num(16));
}

/// The token plan's seven.
proof fn lemma_token_home(k: nat, b: nat, a: Args)
    requires
        0 < k < n_records() && b < 7,
    ensures
        lies(
            a,
            token_memory(),
            TOKEN_PLAN as nat,
            b,
            slot_row(slot_at(k, b)),
            slot_size(slot_at(k, b)) as int,
        ),
{
    let tiles = token_memory().allocs[AllocId(home_no(TOKEN_PLAN as nat, b))].tiles;
    if b == BLOCK || b == SLOT || b == SOURCE {
        lemma_tiles(a, tiles, 256, 256, 256);
    } else if b == LOGITS || b == PICKED {
        lemma_tiles(a, tiles, 8, 248, 8);
    } else {
        let n = slot_size(slot_at(k, b)) as int;
        assert(b == TABLE || b == OUTBOX);
        assert(tiles.len() == 1 && tiles[0] == num(n));
        values::lemma_num(a, Seq::empty(), n);
        reveal_with_fuel(tile_offset, 2);
    }
}

/// The two plans' memories.
proof fn lemma_memories()
    ensures
        one_d().plans[LOAD_PLAN as int].frame == load_memory()
            && one_d().plans[TOKEN_PLAN as int].frame == token_memory(),
{
    lemma_parts();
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
    lemma_memories();
    if k == 0 {
        lemma_load_home(b, a);
        assert(lies(
            a,
            load_memory(),
            LOAD_PLAN as nat,
            b,
            slot_row(slot_at(0, b)),
            slot_size(slot_at(0, b)) as int,
        ));
    } else {
        lemma_token_home(k, b, a);
        assert(lies(
            a,
            token_memory(),
            TOKEN_PLAN as nat,
            b,
            slot_row(slot_at(k, b)),
            slot_size(slot_at(k, b)) as int,
        ));
    }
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
    lemma_parts();
    assert(load_execution_plan().frame == load_memory() && token_execution_plan().frame
        == token_memory());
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
    lemma_parts();
    assert(load_execution_plan().frame == load_memory() && token_execution_plan().frame
        == token_memory());
    let f = one_d().plans[plan_of(k) as int].frame;
    assert forall|b: BufferId| b.0 < n_buffers(k) implies #[trigger] buffer_bytes(run_args(k), f, b)
        == slot_bytes(slot_at(k, b.0)) && buffer_device(f, b) == slot_row(slot_at(k, b.0)) by {
        if k == 0 {
            lemma_load_buffer(b);
        } else {
            lemma_token_buffer(k, b);
        }
    }
    reveal(frame_right);
}

} // verus!
