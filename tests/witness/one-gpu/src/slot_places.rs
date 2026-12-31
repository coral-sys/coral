//! **Where a run's slots lie**: slot `k` starts at byte `256 k` of its row, and none is longer than
//! that. One text for each example whose memory is laid out so. An example with longer slots, or
//! with events that read a part of one, says in a file of its own where each begins (`slot_first`),
//! whose a byte is (`slot_of`) and which bytes an event reads (`reads_byte`).
#[cfg(verus_keep_ghost)]
use {
    super::run::*, coral_spec::execution::memory::*,
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse,
};
use vstd::prelude::*;

verus! {

/// Slot `k`'s first byte in its row.
pub open spec fn slot_first(k: nat) -> int {
    256 * k as int
}

/// Its address.
pub open spec fn slot_addr(k: nat) -> Addr {
    Addr { device: slot_row(k), offset: slot_first(k) }
}

/// The one slot that may have the byte at `x`.
pub open spec fn slot_of(x: Addr) -> nat {
    (x.offset / 256) as nat
}

/// Event `j`, if it reads slot `k`, reads its byte `o`: these examples' events read whole slots.
pub open spec fn reads_byte(j: nat, k: nat, o: nat) -> bool {
    true
}

/// A byte of slot `k` is in no other one.
pub proof fn lemma_slot_of(x: Addr, k: nat)
    requires
        is_slot(k) && x.device == slot_row(k),
        slot_first(k) <= x.offset < slot_first(k) + slot_size(k),
    ensures
        slot_of(x) == k,
{
    lemma_fundamental_div_mod_converse(x.offset, 256, k as int, x.offset - slot_first(k));
}

} // verus!
