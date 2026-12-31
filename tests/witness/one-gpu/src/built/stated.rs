//! **What an event of the builder's plans says it leaves in memory**: a fill and an upload of a
//! record's block say that its two ends hold the same words. No event decides by a word of memory.
//! Which bytes they are is `run`'s to say, and nothing here reads it.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_plugin::plugin::backend::{copy_sent, staged_mem, DevRange},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::host::holds_at,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    coral_spec::execution::run::past_run::*,
    super::like::*,
    super::plans::*,
    super::run::*,
    super::size::*,
    super::world::*,
};
#[cfg(verus_keep_ghost)]
pub use crate::stated::{decides, decides_by, lemma_decider_meets};
use vstd::prelude::*;

verus! {

/// Memory `m` has byte `o` of the slots `s` and `t`, and it is the same.
pub open spec fn byte_same(m: Mem, s: nat, t: nat, o: nat) -> bool {
    let (x, y) = (addr_plus(slot_addr(s), o as int), addr_plus(slot_addr(t), o as int));
    m.bytes.contains_key(x) && m.bytes.contains_key(y) && m.bytes[x] == m.bytes[y]
}

/// The slots `s` and `t` hold the same block, byte by byte.
pub open spec fn ends_same(m: Mem, s: nat, t: nat) -> bool {
    forall|o: nat| o < 4 * BLOCK_WORDS ==> #[trigger] byte_same(m, s, t, o)
}

/// **What event `j` says of the bytes it leaves is in memory `m`**: a record's fill, unit 0, that
/// inbox and slot are the same, and its upload, unit 1, that slot and block are.
pub open spec fn leaves_there(j: nat, m: Mem) -> bool {
    let k = record_of(j);
    &&& k > 0 && unit_of(j) == 0 ==> ends_same(m, name_slot(k), 33)
    &&& k > 0 && unit_of(j) == 1 ==> ends_same(m, 33, 17)
}

/// Two slots that hold the same bytes before event `i` are the same in the run's memory.
proof fn lemma_ends_same(i: nat, s: nat, t: nat)
    requires
        is_slot(s) && is_slot(t) && slot_size(s) == 4 * BLOCK_WORDS && slot_size(t) == 4
            * BLOCK_WORDS,
        forall|o: nat| o < 4 * BLOCK_WORDS ==> #[trigger] held_byte(i, s, o) == held_byte(i, t, o),
    ensures
        ends_same(run_mem(i), s, t),
{
    assert forall|o: nat| o < 4 * BLOCK_WORDS implies #[trigger] byte_same(run_mem(i), s, t, o) by {
        lemma_slot_byte(i, s, o);
        lemma_slot_byte(i, t, o);
        assert(held_byte(i, s, o) == held_byte(i, t, o));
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
    if k > 0 && unit_of(j) == 0 {
        assert(j == 2 || j == 8);
        lemma_ends_same(j + 1, name_slot(k), 33);
    }
    if k > 0 && unit_of(j) == 1 {
        assert(j == 3 || j == 9);
        lemma_ends_same(j + 1, 33, 17);
    }
}

/// On its own past, too, an event finds what it decides by, which is nothing.
pub proof fn lemma_decides_in_past(d: Deployment, r: Run, i: int)
    requires
        runs_on(d) && run_like(r),
        0 <= i < r.trace.ops.len(),
    ensures
        decides_by(i as nat, past_mem(d, r, i)),
{
}

/// The call of a token record's upload names its staging slot and the slot of its block.
proof fn lemma_upload_ends(j: nat, code: Seq<u8>, ends: (DevRange, DevRange))
    requires
        j < n_events() && is_upload_at(j) && record_of(j) > 0,
        part_sent(j) == seq![copy_sent(code, seq![ends])],
        ends.0.len() == ends.1.len(),
    ensures
        ends.0.addr() == slot_addr(33) && ends.1.addr() == slot_addr(17) && ends.0.len() == 4
            * BLOCK_WORDS && ends.1.len() == 4 * BLOCK_WORDS,
{
    assert(j == 3 || j == 9);
    let (a, b) = (sent_of(j), copy_sent(code, seq![ends]));
    assert(part_sent(j)[0] == a && seq![b][0] == b);
    assert(writes_slot(j) == Some(17nat) && copies_from(j) == 33);
    reveal(copy_sent);
    assert(a.words[0] == b.words[0] && a.words[1] == b.words[1] && a.words[2] == b.words[2]);
    assert(seq![ends][0] == ends);
}

/// **What an upload says it leaves is there** at every memory that has the staged bytes at both
/// ends of the copy. `ends`: the staging slot and the slot that it writes. `ms`: the memory before
/// the copy and the one after it.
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
    if record_of(j) > 0 {
        let (from, to) = (ends.0@, ends.1@);
        let (m0, m1) = ms;
        lemma_upload_ends(j, code, ends);
        reveal(holds_at);
        assert forall|o: nat| o < 4 * BLOCK_WORDS implies #[trigger] byte_same(m1, 33, 17, o) by {
            let (x, y) = (addr_plus(slot_addr(33), o as int), addr_plus(slot_addr(17), o as int));
            assert(x == Addr { device: from.device(), offset: from.base() + o as int });
            assert(y == Addr { device: to.device(), offset: to.base() + o as int });
            assert(m0.bytes[Addr { device: from.device(), offset: from.base() + o as int }]
                == bytes[o as int]);
            assert(m1.bytes[Addr { device: to.device(), offset: to.base() + o as int }]
                == bytes[o as int]);
            // The staging slot is the host's and the block the GPU's, so the copy left the slot as
            // it was.
            assert(x.device != y.device);
            assert(ends.1.addrs().complement().contains(x));
        }
    }
}

} // verus!
