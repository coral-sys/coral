//! **The run**: three records, fourteen events, one after another. Record 0 loads the table;
//! records 1 and 2 are the two steps of one request with the prompt `[1]`. Step 1 takes the
//! prompt's token and gives token 0; step 2 takes that token, which the host read and fed back, and
//! gives token 1.
//!
//! | Event | Record, unit | Row | Reads, writes |
//! |---|---|---|---|
//! | 0, 1 | 0: 0, 1 | host 0, GPU 1 | the table's source to its slot; the slot to the GPU |
//! | 2, 3 / 8, 9 | 1, 2: 0, 1 | host 0, GPU 1 | the record's inbox to its slot; the slot to the GPU's block |
//! | 4, 5 / 10, 11 | 1, 2: 2, 3 | GPU 1 | table and block to the logits; logits and block to the token. The GPU replays the two as one graph |
//! | 6 / 12 | 1, 2: 4 | GPU 1 | the token to the outbox |
//! | 7 / 13 | 1, 2: 5 | host 2 | the outbox |
//!
//! **Where the memory is.** Slot `k` starts at byte `256 k` of its row: 16 to 19 on the GPU (table,
//! block, token, logits); 32 and 33 the staging slots of 16 and 40 bytes; 34 and 35 the two
//! outboxes, which take turns; 36 and 37 the source and the inbox as made when the session opened,
//! which no record uses; and after them the names (`name_slot`): 38 the source of record 0, 39 and
//! 40 the inboxes of records 1 and 2.
//!
//! Every byte that an event writes is 7 at first, so a missing write shows.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::kernel_contract::*, coral_spec::model::eval::*,
    coral_spec::model::graph::*, coral_spec::execution::memory::*, coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
pub use super::{mem::*, slot_places::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Events
/// How many events the run has.
pub open spec fn n_events() -> nat {
    14
}

/// Event `j`'s record. A run with one record more numbers its events the same way (`draft/run.rs`).
pub open spec fn record_of(j: nat) -> nat {
    if j < 2 {
        0
    } else if j < 8 {
        1
    } else if j < 14 {
        2
    } else {
        3
    }
}

/// The first event of record `k`.
pub open spec fn first_event(k: nat) -> nat {
    if k == 0 {
        0
    } else if k == 1 {
        2
    } else if k == 2 {
        8
    } else {
        14
    }
}

/// How many units record `k` has, each of one event.
pub open spec fn n_units(k: nat) -> nat {
    if k == 0 {
        2
    } else {
        6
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
    3
}

/// How many steps there are, with the load's.
pub open spec fn n_steps() -> nat {
    3
}

/// How many steps token record `k` runs.
pub open spec fn n_rows(k: nat) -> nat {
    1
}

/// The step of row `i` of record `k`.
pub open spec fn step_at(k: nat, i: nat) -> nat {
    k + i
}

/// The step of record `k`: its number.
pub open spec fn steps_of(k: nat) -> Seq<StepId> {
    seq![StepId(k)]
}

/// The record that runs step `s`.
pub open spec fn step_record(s: nat) -> nat {
    s
}

/// A step's row in its record.
pub open spec fn step_row(s: nat) -> nat {
    0
}

/// The client of step `s`: there is one.
pub open spec fn step_request(s: nat) -> nat {
    0
}

/// The step that step `s` goes on from. `None`: it takes the prompt in.
pub open spec fn step_before(s: nat) -> Option<nat> {
    if s <= 1 {
        None
    } else {
        Some((s - 1) as nat)
    }
}

/// How many batched requests record `k` has, each of one client.
pub open spec fn n_batch(k: nat) -> nat {
    1
}

/// The steps of the client of batched request `r`, up to and with record `k`'s.
pub open spec fn chain_of(k: nat, r: nat) -> Seq<StepId> {
    if k == 1 {
        seq![StepId(1)]
    } else {
        seq![StepId(1), StepId(2)]
    }
}

/// The last record's number.
pub open spec fn last_record() -> nat {
    (n_records() - 1) as nat
}

/// Event `j` is a fill: a host copies its record's source to the staging slot. It is unit 0 of its
/// record, and unit 1 is the upload of that slot.
pub open spec fn is_fill_at(j: nat) -> bool {
    unit_of(j) == 0
}

/// Event `j` is an upload.
pub open spec fn is_upload_at(j: nat) -> bool {
    unit_of(j) == 1
}

/// Event `j` is the reading host's read of its record's outbox.
pub open spec fn is_read_at(j: nat) -> bool {
    unit_of(j) == 5
}

/// How many host reads there are.
pub open spec fn n_reads() -> nat {
    2
}

/// The record of read `q`.
pub open spec fn read_record(q: int) -> nat {
    (q + 1) as nat
}

/// Record `k`'s read.
pub open spec fn read_event(k: nat) -> nat {
    event_at(k, 5)
}

/// Record `k` hands a value to the host: it copies it to an outbox and the host reads that.
pub open spec fn has_read(k: nat) -> bool {
    1 <= k < n_records()
}

/// The unit that copies it.
pub open spec fn back_unit() -> nat {
    4
}

/// The outbox's buffer in the record's plan.
pub open spec fn outbox_buffer() -> nat {
    5
}

/// The first bytes of the two outboxes.
pub const OUTBOXES: (u64, u64) = (8704, 8960);

/// The outbox that record `k` does not have.
pub open spec fn other_outbox(k: nat) -> nat {
    outbox_of((3 - k) as nat)
}

/// A read is read `q` of the list, for one `q`.
pub proof fn lemma_read_at(j: nat) -> (q: int)
    requires
        j < n_events() && is_read_at(j),
    ensures
        0 <= q < n_reads() && read_record(q) == record_of(j) && read_event(record_of(j)) == j,
{
    record_of(j) - 1
}

/// Read `q`'s record and event are in range, and the event is a read.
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
    2
}

/// The plan of record `k`: 0 loads, 1 runs a token.
pub open spec fn plan_of(k: nat) -> nat {
    if k == 0 {
        0
    } else {
        1
    }
}

/// The row that event `j` runs on: the host that fills (0), the GPU (1), or the host that reads
/// (2).
pub open spec fn row_of(j: nat) -> DeviceId {
    if unit_of(j) == 0 {
        DeviceId(0)
    } else if unit_of(j) == 5 {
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

/// And from a record and one of its units to the event's number.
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
    16 <= k < 20 || 32 <= k < 41
}

/// The slot of the name that record `k`'s fill reads: the table's source, or the record's inbox.
/// The host's names go on after the last piece of memory made at open.
pub open spec fn name_slot(k: nat) -> nat {
    38 + k
}

/// The slot that record `k` hands its token to the host in. A slot that came back goes to the end
/// of the list of free ones, so the two take turns.
pub open spec fn outbox_of(k: nat) -> nat {
    if k == 2 {
        35
    } else {
        34
    }
}

/// Slot `k`'s row.
pub open spec fn slot_row(k: nat) -> DeviceId {
    if k < 32 {
        DeviceId(1)
    } else if k == 34 || k == 35 {
        DeviceId(2)
    } else {
        DeviceId(0)
    }
}

/// Its bytes: 16 for a table, 40 for a block of client values, 8 for a token or its logits.
pub open spec fn slot_size(k: nat) -> nat {
    if k == 16 || k == 32 || k == 36 || k == 38 {
        16
    } else if k == 18 || k == 19 || k == 34 || k == 35 {
        8
    } else {
        40
    }
}

/// The slot that event `j` writes. `None`: it writes nothing.
pub open spec fn writes_slot(j: nat) -> Option<nat> {
    if j == 0 {
        Some(32)
    } else if j == 1 {
        Some(16)
    } else if unit_of(j) == 0 {
        Some(33)
    } else if unit_of(j) == 1 {
        Some(17)
    } else if unit_of(j) == 2 {
        Some(19)
    } else if unit_of(j) == 3 {
        Some(18)
    } else if unit_of(j) == 4 {
        Some(outbox_of(record_of(j)))
    } else {
        None
    }
}

/// Event `j` reads slot `k`. An upload reads what the host staged for it, which is no load of the
/// device.
pub open spec fn reads_slot(j: nat, k: nat) -> bool {
    if unit_of(j) == 0 {
        k == name_slot(record_of(j))
    } else if unit_of(j) == 1 {
        false
    } else if unit_of(j) == 2 {
        k == 16 || k == 17
    } else if unit_of(j) == 3 {
        k == 19 || k == 17
    } else if unit_of(j) == 4 {
        k == 18
    } else {
        k == outbox_of(record_of(j))
    }
}

/// Byte `o` of the table: the four words 0, 1, 1, 0.
pub open spec fn table_byte(o: nat) -> u8 {
    if o == 4 || o == 8 {
        1
    } else {
        0
    }
}

/// Byte `o` of record `k`'s block: the position (8 bytes), the token (4), the settings (28, all 0).
/// Record 1 has position 0 and token 1, record 2 position 1 and token 0.
pub open spec fn block_byte(k: nat, o: nat) -> u8 {
    if k == 1 && o == 8 || k == 2 && o == 0 {
        1
    } else {
        0
    }
}

/// Byte `o` of the logits that record `k` gives, two words: the table's row of the token that the
/// record takes in, `[1, 0]`, then `[0, 1]`.
pub open spec fn logits_byte(k: nat, o: nat) -> u8 {
    if k == 1 && o == 0 || k == 2 && o == 4 {
        1
    } else {
        0
    }
}

/// Byte `o` of the token that record `k` gives: 0, then 1.
pub open spec fn token_byte(k: nat, o: nat) -> u8 {
    if k == 2 && o == 0 {
        1
    } else {
        0
    }
}

/// Byte `o` of slot `k` before event `i`.
pub open spec fn held_byte(i: nat, k: nat, o: nat) -> u8 {
    if k == 38 || k == 36 {
        table_byte(o)
    } else if k == 39 || k == 37 {
        block_byte(1, o)
    } else if k == 40 {
        block_byte(2, o)
    } else if k == 32 && i > 0 || k == 16 && i > 1 {
        table_byte(o)
    } else if k == 33 && i > 8 || k == 17 && i > 9 {
        block_byte(2, o)
    } else if k == 33 && i > 2 || k == 17 && i > 3 {
        block_byte(1, o)
    } else if k == 19 && i > 10 {
        logits_byte(2, o)
    } else if k == 19 && i > 4 {
        logits_byte(1, o)
    } else if k == 18 && i > 11 || k == 35 && i > 12 {
        token_byte(2, o)
    } else if k == 18 && i > 5 || k == 34 && i > 6 {
        token_byte(1, o)
    } else {
        7
    }
}

// ---------------------------------------------------------------- What each event did
} // verus!
