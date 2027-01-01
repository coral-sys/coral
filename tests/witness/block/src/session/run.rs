//! **The run that the session reaches**: four records, ten events, one after another. One request
//! with the prompt `[1]` gets one block of two places.
//!
//! | Event | Record, unit | Row | What it does |
//! |---|---|---|---|
//! | 0, 1 | 0: 0, 1 | host 0, GPU 1 | the weight's source to its slot; the slot to W |
//! | 2, 3 | 1: 0, 1 | host 0, GPU 1 | the prompt's inbox to its slot; the slot to P |
//! | 4 / 7 | 2, 3: 0 | GPU 1 | a round: the block before (record 3 alone), the prompt and the weight to the block |
//! | 5 / 8 | 2, 3: 1 | GPU 1 | the block to the outbox |
//! | 6 / 9 | 2, 3: 2 | host 2 | the outbox |
//!
//! The weight is `[1, 0, 0, 0, 2, 0]`. The first round leaves `[2, 1]`: place 1 is filled while
//! place 0 still holds the mask (2). The second leaves `[0, 1]`, and the request ends.
//!
//! **Where the memory is.** Slot `k` starts at byte `256 k` of its row: 16 to 18 on the GPU (W, P,
//! B); 32 and 35 the staging slots of the prompt and of the weight; 33 and 34 the two outboxes,
//! which take turns; 36 and 37 the sources as made when the session opened, which no record uses;
//! and after them the names (`name_slot`): 38 the source of record 0, 39 the inbox of record 1.
//! What a client and the checkpoint gave is there from the start: the memory before event 0 is
//! written by hand. A round has no fill, so it has no source and no name. A slot here is what a
//! value takes; P and B are parts of 256 bytes, of which the request uses 4 and 8.
//!
//! Every byte that an event writes is 7 at first, which is no id, so a missing write shows.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::kernel_contract::*, coral_spec::model::eval::*,
    coral_spec::model::graph::*, coral_spec::execution::memory::*, coral_spec::execution::run::*,
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse,
};
#[cfg(verus_keep_ghost)]
pub use super::mem::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Events
/// How many events the run has.
pub open spec fn n_events() -> nat {
    10
}

/// Event `j`'s record.
pub open spec fn record_of(j: nat) -> nat {
    if j < 4 {
        j / 2
    } else if j < 7 {
        2
    } else {
        3
    }
}

/// The first event of record `k`.
pub open spec fn first_event(k: nat) -> nat {
    if k < 3 {
        2 * k
    } else {
        7
    }
}

/// How many units record `k` has, each of one event.
pub open spec fn n_units(k: nat) -> nat {
    if k < 2 {
        2
    } else {
        3
    }
}

/// Event `j`'s unit.
pub open spec fn unit_of(j: nat) -> nat {
    (j - first_event(record_of(j))) as nat
}

/// The event of unit `u` of record `k`.
pub open spec fn event_at(k: nat, u: nat) -> nat {
    first_event(k) + u
}

/// How many records there are.
pub open spec fn n_records() -> nat {
    4
}

/// The last record's number.
pub open spec fn last_record() -> nat {
    (n_records() - 1) as nat
}

/// Event `j` is a fill: a host copies its record's source to the staging slot. It is unit 0 of its
/// record, and unit 1 is the upload of that slot.
pub open spec fn is_fill_at(j: nat) -> bool {
    j == 0 || j == 2
}

/// Event `j` is an upload.
pub open spec fn is_upload_at(j: nat) -> bool {
    j == 1 || j == 3
}

/// Event `j` is the reading host's read of its record's outbox.
pub open spec fn is_read_at(j: nat) -> bool {
    j == 6 || j == 9
}

/// How many host reads there are.
pub open spec fn n_reads() -> nat {
    2
}

/// The record of read `q`.
pub open spec fn read_record(q: int) -> nat {
    (q + 2) as nat
}

/// Record `k`'s read.
pub open spec fn read_event(k: nat) -> nat {
    event_at(k, 2)
}

/// Record `k` hands a value to the host: it copies it to an outbox and the host reads that.
pub open spec fn has_read(k: nat) -> bool {
    2 <= k < n_records()
}

/// The unit that copies it.
pub open spec fn back_unit() -> nat {
    1
}

/// The outbox's buffer in the record's plan.
pub open spec fn outbox_buffer() -> nat {
    3
}

/// The first bytes of the two outboxes.
pub const OUTBOXES: (u64, u64) = (8448, 8704);

/// The outbox that record `k`, a round, does not have.
pub open spec fn other_outbox(k: nat) -> nat {
    outbox_of((5 - k) as nat)
}

/// A read is read `q` of the list, for one `q`.
pub proof fn lemma_read_at(j: nat) -> (q: int)
    requires
        j < n_events() && is_read_at(j),
    ensures
        0 <= q < n_reads() && read_record(q) == record_of(j) && read_event(record_of(j)) == j,
{
    record_of(j) - 2
}

/// The read of the list is one.
pub proof fn lemma_read_event(q: int)
    requires
        0 <= q < n_reads(),
    ensures
        ({
            let (k, j) = (read_record(q), read_event(read_record(q)));
            k < n_records() && j < n_events() && record_of(j) == k && is_read_at(j) && event_at(
                k,
                unit_of(j),
            ) == j
        }),
{
}

/// How many plans there are.
pub open spec fn n_plans() -> nat {
    3
}

/// The plan of record `k`: 0 brings a request's prompt, 1 runs a round, 2 loads.
pub open spec fn plan_of(k: nat) -> nat {
    if k == 0 {
        2
    } else if k == 1 {
        0
    } else {
        1
    }
}

/// The row that event `j` runs on: the host that fills (0), the GPU (1), or the host that reads
/// (2).
pub open spec fn row_of(j: nat) -> DeviceId {
    if is_fill_at(j) {
        DeviceId(0)
    } else if is_read_at(j) {
        DeviceId(2)
    } else {
        DeviceId(1)
    }
}

/// Event `j` as a record names it.
pub open spec fn ref_of(j: nat) -> EventRef {
    EventRef { step: record_of(j), unit: unit_of(j), local: 0 }
}

/// An event's number, and its record and unit.
pub proof fn lemma_event_at(j: nat)
    requires
        j < n_events(),
    ensures
        record_of(j) < n_records(),
        unit_of(j) < n_units(record_of(j)),
        event_at(record_of(j), unit_of(j)) == j,
{
}

/// And back.
pub proof fn lemma_unit_at(k: nat, u: nat)
    requires
        k < n_records(),
        u < n_units(k),
    ensures
        event_at(k, u) < n_events(),
        record_of(event_at(k, u)) == k,
        unit_of(event_at(k, u)) == u,
{
}

// ---------------------------------------------------------------- Memory
/// The slots of the run.
pub open spec fn is_slot(k: nat) -> bool {
    16 <= k < 19 || 32 <= k < 40
}

/// The slot of the name that record `k`'s fill reads: the weight's source, or the prompt's inbox.
/// The host's names go on after the last piece of memory made at open. A round has no fill.
pub open spec fn name_slot(k: nat) -> nat {
    38 + k
}

/// The slot that round `k` hands its block to the host in. The two take turns.
pub open spec fn outbox_of(k: nat) -> nat {
    if k == 3 {
        34
    } else {
        33
    }
}

/// Slot `k`'s row.
pub open spec fn slot_row(k: nat) -> DeviceId {
    if k < 32 {
        DeviceId(1)
    } else if k == 33 || k == 34 {
        DeviceId(2)
    } else {
        DeviceId(0)
    }
}

/// Its bytes: 24 for the weight, 8 for a block, 4 for the prompt.
pub open spec fn slot_size(k: nat) -> nat {
    if k == 16 || k == 35 || k == 36 || k == 38 {
        24
    } else if k == 18 || k == 33 || k == 34 {
        8
    } else {
        4
    }
}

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

/// Event `j`, if it reads slot `k`, reads its byte `o`: an event reads whole slots.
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

/// The slot that event `j` writes. `None`: it writes nothing.
pub open spec fn writes_slot(j: nat) -> Option<nat> {
    if j == 0 {
        Some(35)
    } else if j == 1 {
        Some(16)
    } else if j == 2 {
        Some(32)
    } else if j == 3 {
        Some(17)
    } else if unit_of(j) == 0 {
        Some(18)
    } else if unit_of(j) == 1 {
        Some(outbox_of(record_of(j)))
    } else {
        None
    }
}

/// Event `j` reads slot `k`. An upload reads what the host staged for it, which is no load of the
/// device. The second round alone reads the block.
pub open spec fn reads_slot(j: nat, k: nat) -> bool {
    if is_fill_at(j) {
        k == name_slot(record_of(j))
    } else if is_upload_at(j) {
        false
    } else if unit_of(j) == 0 {
        k == 16 || k == 17 || k == 18 && j == 7
    } else if unit_of(j) == 1 {
        k == 18
    } else {
        k == outbox_of(record_of(j))
    }
}

/// Byte `o` of the weight, six numbers in the checkpoint's format (`f32`): 1, 0, 0, 0, 2, 0.
pub open spec fn weight_byte(o: nat) -> u8 {
    if o == 2 {
        0x80
    } else if o == 3 {
        0x3F
    } else if o == 19 {
        0x40
    } else {
        0
    }
}

/// Byte `o` of the prompt, one word: 1.
pub open spec fn prompt_byte(o: nat) -> u8 {
    if o == 0 {
        1
    } else {
        0
    }
}

/// Byte `o` of the block that round `k` leaves, two words: 2 (the mask) and 1, then 0 and 1.
pub open spec fn block_byte(k: nat, o: nat) -> u8 {
    if o == 4 {
        1
    } else if k == 2 && o == 0 {
        2
    } else {
        0
    }
}

/// Byte `o` of slot `k` before event `i`.
pub open spec fn held_byte(i: nat, k: nat, o: nat) -> u8 {
    if k == 38 || k == 36 || k == 35 && i > 0 || k == 16 && i > 1 {
        weight_byte(o)
    } else if k == 39 || k == 37 || k == 32 && i > 2 || k == 17 && i > 3 {
        prompt_byte(o)
    } else if k == 18 && i > 7 || k == 34 && i > 8 {
        block_byte(3, o)
    } else if k == 18 && i > 4 || k == 33 && i > 5 {
        block_byte(2, o)
    } else {
        7
    }
}

} // verus!
