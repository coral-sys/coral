//! **What an event finds in memory and what it says it leaves there**, for this deployment. The
//! lookup reads the output that the record's block names, so it decides by the block
//! (`decides_by`). A fill and an upload say of their copy that both ends are one, and the upload
//! says what the block's last two words may be; the sampler says which token it left
//! (`leaves_there`). The proofs about any run of the
//! example (`plans`, `rules`, `checked`, `conditions`) read these names and no more.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_plugin::plugin::backend::{copy_sent, staged_mem, DevRange},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::host::holds_at,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    coral_spec::execution::run::past_run::*,
    super::host::{lemma_range, range_of},
    super::like::*,
    super::plans::*,
    super::ran::lemma_is_slot,
    super::rules::lemma_op_done,
    super::run::*,
    super::world::*,
};
#[cfg(verus_keep_ghost)]
pub use super::fits::lemma_decider_meets;
use vstd::prelude::*;

verus! {

/// Memory `m` has record `k`'s block in slot `s`.
pub open spec fn block_there(m: Mem, s: nat, k: nat) -> bool {
    forall|o: nat|
        o < 48 ==> (#[trigger] m.bytes.contains_key(addr_plus(slot_addr(s), o as int)))
            && m.bytes[addr_plus(slot_addr(s), o as int)] == block_byte(k, o)
}

/// Memory `m` has record `k`'s token on the GPU.
pub open spec fn token_there(m: Mem, k: nat) -> bool {
    forall|o: nat|
        o < 8 ==> (#[trigger] m.bytes.contains_key(addr_plus(slot_addr(18), o as int)))
            && m.bytes[addr_plus(slot_addr(18), o as int)] == token_byte(k, o)
}

/// Event `j` decides by words of memory which bytes it reads: the lookup, unit 2, by the last two
/// of the record's block.
pub open spec fn decides(j: nat) -> bool {
    unit_of(j) == 2
}

/// **What event `j` decides by is in memory `m`**: the record's block on the GPU. No other event
/// than the lookup decides by a word of memory.
pub open spec fn decides_by(j: nat, m: Mem) -> bool {
    decides(j) ==> block_there(m, 17, record_of(j))
}

/// **What event `j` says of the bytes it leaves is in memory `m`**: a record's block at both ends
/// of its fill, unit 0, and of its upload, unit 1, and the token that its sampler, unit 3, stored.
/// No other event says anything.
pub open spec fn leaves_there(j: nat, m: Mem) -> bool {
    let k = record_of(j);
    &&& k > 0 && unit_of(j) == 0 ==> block_there(m, name_slot(k), k) && block_there(
        m,
        staging_of(k),
        k,
    )
    &&& k > 0 && unit_of(j) == 1 ==> block_there(m, staging_of(k), k) && block_there(m, 17, k)
    &&& k > 0 && unit_of(j) == 3 ==> token_there(m, k)
}

/// Record `k`'s block is in slot `s` before event `i`, where the bytes of that slot are the
/// block's.
proof fn lemma_block_there(i: nat, s: nat, k: nat)
    requires
        is_slot(s) && slot_size(s) == 48,
        forall|o: nat| o < 48 ==> #[trigger] held_byte(i, s, o) == block_byte(k, o),
    ensures
        block_there(run_mem(i), s, k),
{
    let m = run_mem(i);
    assert forall|o: nat| o < 48 implies (#[trigger] m.bytes.contains_key(
        addr_plus(slot_addr(s), o as int),
    )) && m.bytes[addr_plus(slot_addr(s), o as int)] == block_byte(k, o) by {
        lemma_slot_byte(i, s, o);
        assert(held_byte(i, s, o) == block_byte(k, o));
    }
}

/// **The run's memory has what each event decides by, and what it says it leaves.**
pub proof fn lemma_run_decides(j: nat)
    requires
        j < n_events(),
    ensures
        decides_by(j, run_mem(j)),
        leaves_there(j, run_mem(j + 1)),
{
    let k = record_of(j);
    if unit_of(j) == 2 {
        lemma_block_there(j, 17, k);
    }
    if k > 0 && unit_of(j) == 0 {
        lemma_block_there(j + 1, name_slot(k), k);
        lemma_block_there(j + 1, staging_of(k), k);
    }
    if k > 0 && unit_of(j) == 1 {
        lemma_block_there(j + 1, staging_of(k), k);
        lemma_block_there(j + 1, 17, k);
    }
    if k > 0 && unit_of(j) == 3 {
        let m = run_mem(j + 1);
        assert forall|o: nat| o < 8 implies (#[trigger] m.bytes.contains_key(
            addr_plus(slot_addr(18), o as int),
        )) && m.bytes[addr_plus(slot_addr(18), o as int)] == token_byte(k, o) by {
            lemma_slot_byte(j + 1, 18, o);
            assert(held_byte(j + 1, 18, o) == token_byte(k, o));
        }
    }
}

/// A memory that agrees with the run's on what the event before `j` stored has what `j` decides by:
/// that event is the record's upload.
proof fn lemma_decides_from(j: nat, m: Mem)
    requires
        0 < j < n_events() && decides(j),
        forall|x: Addr| #[trigger]
            stores_of((j - 1) as nat).contains(x) && run_mem(j).bytes.contains_key(x)
                ==> m.bytes.contains_key(x) && m.bytes[x] == run_mem(j).bytes[x],
    ensures
        decides_by(j, m),
{
    lemma_run_decides(j);
    let at = run_mem(j);
    assert forall|o: nat| o < 48 implies (#[trigger] m.bytes.contains_key(
        addr_plus(slot_addr(17), o as int),
    )) && m.bytes[addr_plus(slot_addr(17), o as int)] == block_byte(record_of(j), o) by {
        let x = addr_plus(slot_addr(17), o as int);
        lemma_slot_byte(j, 17, o);
        assert(at.bytes.contains_key(addr_plus(slot_addr(17), o as int)));
        assert(stores_of((j - 1) as nat).contains(x));
    }
}

/// One direct edge between two ops of a trace orders them.
proof fn lemma_edge_orders(d: Deployment, f: Fences, t: DeviceTrace, i: int, i2: int)
    requires
        0 <= i < t.ops.len() && 0 <= i2 < t.ops.len(),
        hb_edge(d, f, t.ops[i], t.ops[i2]),
    ensures
        hb(d, f, t, i, i2),
{
    let path = seq![i, i2];
    assert(path.len() >= 2 && path[0] == i && path.last() == i2);
    assert(forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len());
    assert(forall|k: int|
        #![trigger path[k]]
        0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
}

/// The op of an event that decides by a word of memory comes after the op before it: the plan has
/// an edge between the two, and they meet.
proof fn lemma_writer_before(d: Deployment, r: Run, i: int)
    requires
        runs_on(d) && run_like(r),
        0 <= i < n_events() && i < r.trace.ops.len() && decides(i as nat),
    ensures
        i > 0 && hb(d, run_fences(r), r.trace, i - 1, i),
{
    let (j, u) = (i as nat, (i - 1) as nat);
    assert(waits_for_last(d, j));
    lemma_op_event(j);
    lemma_op_event(u);
    lemma_event_in(d, r, j);
    lemma_event_in(d, r, u);
    assert(hb_edge(d, run_fences(r), r.trace.ops[i - 1], r.trace.ops[i]));
    lemma_edge_orders(d, run_fences(r), r.trace, i - 1, i);
}

/// **On its own past, too, an event finds what it decides by**: the op before it stored that, and
/// the plan orders the two. The past holds the stores of the ops that come before by the plan or by
/// a wait, not all that the trace ran first.
pub proof fn lemma_decides_in_past(d: Deployment, r: Run, i: int)
    requires
        runs_on(d) && run_like(r),
        0 <= i < r.trace.ops.len(),
    ensures
        decides_by(i as nat, past_mem(d, r, i)),
{
    let j = i as nat;
    lemma_op_done(i);
    if decides(j) {
        lemma_writer_before(d, r, i);
        let u = (j - 1) as nat;
        lemma_op_event(u);
        let (m, a) = (past_mem(d, r, i), r.trace.ops[i - 1]);
        assert(m == apply(past_mem_of_ops_below(d, r, i, i - 1), a.event));
        assert forall|x: Addr| #[trigger]
            stores_of(u).contains(x) && run_mem(j).bytes.contains_key(
                x,
            ) implies m.bytes.contains_key(x) && m.bytes[x] == run_mem(j).bytes[x] by {
            assert(a.event.stores.contains(x) && a.event.m1 == run_mem(j));
        }
        lemma_decides_from(j, m);
    }
}

/// The call of a token record's upload names its staging slot and the slot that it writes.
proof fn lemma_upload_ranges(j: nat, code: Seq<u8>, slot: DevRange, dst: DevRange)
    requires
        j < n_events() && is_upload_at(j) && record_of(j) > 0,
        part_sent(j) == seq![copy_sent(code, seq![(slot, dst)])],
        slot.len() == dst.len(),
    ensures
        slot == range_of(staging_of(record_of(j))) && dst == range_of(17),
{
    let (a, b) = (sent_of(j), copy_sent(code, seq![(slot, dst)]));
    assert(part_sent(j)[0] == a && part_sent(j)[0] == b);
    assert(writes_slot(j) == Some(17nat) && copies_from(j) == staging_of(record_of(j)));
    reveal(copy_sent);
    assert(a.words[0] == b.words[0] && a.words[1] == b.words[1] && a.words[2] == b.words[2]);
    lemma_is_slot(slot, staging_of(record_of(j)));
    lemma_is_slot(dst, 17);
}

/// **What an upload says it leaves is there** at every memory that has the staged bytes at both
/// ends of the copy: those bytes are the record's block. `ends`: the staging slot and the slot that
/// it writes. `ms`: the memory before the copy and the one after it.
// verus-lint: allow(bytes): the bytes staged in the slot
pub proof fn lemma_leaves(
    j: nat,
    code: Seq<u8>,
    ends: (DevRange, DevRange),
    bytes: Seq<u8>,
    ms: (Mem, Mem),
)
    requires
        j < n_events() && is_upload_at(j),
        part_sent(j) == seq![copy_sent(code, seq![ends])],
        ends.0.len() == ends.1.len(),
        staged_of(j) == Some(staged_mem(ends.1, bytes)),
        holds_at(ms.0, ends.0@, bytes) && holds_at(ms.1, ends.1@, bytes),
        same_outside(ms.0, ms.1, ends.1.addrs()),
    ensures
        leaves_there(j, ms.1),
{
    let k = record_of(j);
    if k > 0 {
        let (from, to) = ends;
        let (m0, m1) = ms;
        lemma_upload_ranges(j, code, from, to);
        lemma_range(staging_of(k));
        lemma_range(17);
        assert(writes_slot(j) == Some(17nat));
        reveal(holds_at);
        assert(from.device() == from@.device() && from.base() == from@.base() && to.device()
            == to@.device() && to.base() == to@.base());
        assert forall|o: nat| o < 48 implies (#[trigger] m1.bytes.contains_key(
            addr_plus(slot_addr(17), o as int),
        )) && m1.bytes[addr_plus(slot_addr(17), o as int)] == block_byte(k, o) && bytes[o as int]
            == block_byte(k, o) by {
            let x = addr_plus(slot_addr(17), o as int);
            lemma_slot_byte(j + 1, 17, o);
            lemma_run_mem(j + 1, x);
            assert(to.addrs().contains(x));
            assert(staged_of(j)->Some_0.bytes[x] == run_byte(j + 1, x));
            assert(held_byte(j + 1, 17, o) == block_byte(k, o));
            assert(x == Addr { device: to.device(), offset: to.base() + o as int });
        }
        assert forall|o: nat| o < 48 implies (#[trigger] m1.bytes.contains_key(
            addr_plus(slot_addr(staging_of(k)), o as int),
        )) && m1.bytes[addr_plus(slot_addr(staging_of(k)), o as int)] == block_byte(k, o) by {
            let y = addr_plus(slot_addr(staging_of(k)), o as int);
            assert(m1.bytes.contains_key(addr_plus(slot_addr(17), o as int)));
            assert(y == Addr { device: from.device(), offset: from.base() + o as int });
            assert(m0.bytes[y] == bytes[o as int]);
            assert(to.addrs().complement().contains(y));
        }
    }
}

} // verus!
