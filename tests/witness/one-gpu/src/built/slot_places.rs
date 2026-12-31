//! **Where the slots of this run lie** (`places`), and which bytes of one an event reads:
//! `crate::slot_places` for memory in which a slot is as long as a block of 768 bytes, and for
//! kernels that read the parts of a block that hold their values.
#[cfg(verus_keep_ghost)]
use {super::places::*, super::run::*, super::size::*, coral_spec::execution::memory::*};
use vstd::prelude::*;

verus! {

/// Slot `k`'s first byte in its row.
pub open spec fn slot_first(k: nat) -> int {
    if k == 16 {
        ON_GPU.0 as int
    } else if k == 17 {
        ON_GPU.1 as int
    } else if k == 19 {
        ON_GPU.2 as int
    } else if k == 18 {
        ON_GPU.3 as int
    } else if k == 32 {
        STAGED.0 as int
    } else if k == 33 {
        STAGED.1 as int
    } else if k == 34 {
        OUTBOXES.0 as int
    } else if k == 35 {
        OUTBOXES.1 as int
    } else if k == 36 {
        AS_MADE.0 as int
    } else if k == 37 {
        AS_MADE.1 as int
    } else if k == 38 {
        NAMES.0 as int
    } else if k == 39 {
        NAMES.1 as int
    } else {
        NAMES.2 as int
    }
}

/// Its address.
pub open spec fn slot_addr(k: nat) -> Addr {
    Addr { device: slot_row(k), offset: slot_first(k) }
}

/// `x` is among the bytes of slot `k`, if there is one.
pub open spec fn among(x: Addr, k: nat) -> bool {
    x.device == slot_row(k) && slot_first(k) <= x.offset < slot_first(k) + slot_size(k)
}

/// The one slot that may have the byte at `x`; 41, which is none, if none has it.
pub open spec fn slot_of(x: Addr) -> nat {
    if among(x, 16) {
        16
    } else if among(x, 17) {
        17
    } else if among(x, 18) {
        18
    } else if among(x, 19) {
        19
    } else if among(x, 32) {
        32
    } else if among(x, 33) {
        33
    } else if among(x, 34) {
        34
    } else if among(x, 35) {
        35
    } else if among(x, 36) {
        36
    } else if among(x, 37) {
        37
    } else if among(x, 38) {
        38
    } else if among(x, 39) {
        39
    } else if among(x, 40) {
        40
    } else {
        41
    }
}

/// Event `j`, if it reads slot `k`, reads its byte `o`: the lookup the block's token alone, the
/// sampler its settings and position, any other event all.
pub open spec fn reads_byte(j: nat, k: nat, o: nat) -> bool {
    if k != 17 {
        true
    } else if unit_of(j) == 2 {
        TOKEN_AT <= o < TOKEN_AT + 4
    } else {
        SETTINGS_AT <= o < SETTINGS_AT + 28 || POSITION_AT <= o < POSITION_AT + 8
    }
}

/// A byte of slot `k` is in no other one.
pub proof fn lemma_slot_of(x: Addr, k: nat)
    requires
        is_slot(k) && x.device == slot_row(k),
        slot_first(k) <= x.offset < slot_first(k) + slot_size(k),
    ensures
        slot_of(x) == k,
{
}

} // verus!
