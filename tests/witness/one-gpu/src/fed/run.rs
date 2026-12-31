//! **The run that feeds**: three records, fourteen events. Record 0 loads the table; records 1 and
//! 2 are two steps of one request with the prompt `[0]`. Step 1 takes the prompt's token and gives
//! token 1. Step 2 takes that token on the GPU, where record 1 left it, and gives token 0. What the
//! host put in record 2's block in the token's place is a filler, `0x7fff_ffff`, which is no token
//! of the vocabulary.
//!
//! The events have the numbers, records, units and rows of the token example (`crate::run`), and
//! stand in the order in which they were submitted: a run in which none overlaps another. The slots
//! are those of a session that lets two records be on their way at once: a staging slot and an
//! outbox for each, and a third outbox. This run does not say that a session ever has two on their
//! way.
//!
//! | Slots, of 256 bytes | What |
//! |---|---|
//! | 16 to 19, on the GPU | the table, the kept token, a record's block, the logits |
//! | 32; 33 and 34, on the host that fills | the table's staging slot; those of records 1 and 2 |
//! | 35, 36, 37, on the host that reads | the outboxes: of record 1, of record 2, and one that stays free |
//! | 38, 39 | the source and the inbox as made when the session opened, which no record uses |
//! | 40, 41, 42 | the names (`name_slot`): the source of record 0 and the inboxes of records 1 and 2 |
//!
//! Every byte that an event writes is 7 at first, so a missing write shows.
#[cfg(verus_keep_ghost)]
pub use super::{mem::*, slot_places::*};
#[cfg(verus_keep_ghost)]
pub use crate::run::{
    back_unit, event_at, first_event, has_read, is_fill_at, is_read_at, is_upload_at, last_record,
    lemma_event_at, lemma_read_at, lemma_read_event, lemma_unit_at, n_events, n_plans, n_reads,
    n_records, n_units, outbox_buffer, plan_of, read_event, read_record, record_of, ref_of, row_of,
    step_record, steps_of, table_byte, unit_of,
};
#[cfg(verus_keep_ghost)]
use {coral_spec::execution::memory::*, coral_spec::execution::run::*, super::places::*};
use vstd::prelude::*;

verus! {

/// The slots of the run.
pub open spec fn is_slot(k: nat) -> bool {
    16 <= k < 20 || 32 <= k < 43
}

/// The staging slot that record `k` is filled into.
pub open spec fn staging_of(k: nat) -> nat {
    32 + k
}

/// The slot of the name that record `k`'s fill reads: the table's source, or the record's inbox.
pub open spec fn name_slot(k: nat) -> nat {
    40 + k
}

/// The slot that record `k` hands its token to the host in.
pub open spec fn outbox_of(k: nat) -> nat {
    34 + k
}

/// Slot `k`'s row.
pub open spec fn slot_row(k: nat) -> DeviceId {
    if k < 32 {
        DeviceId(1)
    } else if 35 <= k < 38 {
        DeviceId(2)
    } else {
        DeviceId(0)
    }
}

/// Its bytes: 16 for a table, 8 for a token or its logits, 48 for a record's block.
pub open spec fn slot_size(k: nat) -> nat {
    if k == 16 || k == 32 || k == 38 || k == 40 {
        16
    } else if k == 17 || k == 19 || 35 <= k < 38 {
        8
    } else {
        48
    }
}

/// **The slots are where the test sees a real session put them** (`places`).
pub proof fn lemma_places()
    ensures
        slot_addr(16).offset == ON_GPU.0 && slot_addr(17).offset == ON_GPU.1 && slot_addr(18).offset
            == ON_GPU.2 && slot_addr(19).offset == ON_GPU.3,
        slot_addr(staging_of(0)).offset == STAGED.0 && slot_addr(staging_of(1)).offset == STAGED.1
            && slot_addr(staging_of(2)).offset == STAGED.2,
        slot_addr(outbox_of(1)).offset == OUTBOXES.0 && slot_addr(outbox_of(2)).offset == OUTBOXES.1
            && slot_addr(37).offset == OUTBOXES.2,
        slot_addr(name_slot(0)).offset == NAMES.0 && slot_addr(name_slot(1)).offset == NAMES.1
            && slot_addr(name_slot(2)).offset == NAMES.2,
{
}

/// The slot that event `j` writes. `None`: it writes nothing.
pub open spec fn writes_slot(j: nat) -> Option<nat> {
    if unit_of(j) == 0 {
        Some(staging_of(record_of(j)))
    } else if j == 1 {
        Some(16)
    } else if unit_of(j) == 1 {
        Some(18)
    } else if unit_of(j) == 2 {
        Some(19)
    } else if unit_of(j) == 3 {
        Some(17)
    } else if unit_of(j) == 4 {
        Some(outbox_of(record_of(j)))
    } else {
        None
    }
}

/// Event `j` reads slot `k`. An upload reads what the host staged for it, which is no load of the
/// device. The lookup of record 2 reads the token that record 1 left in slot 17.
pub open spec fn reads_slot(j: nat, k: nat) -> bool {
    if unit_of(j) == 0 {
        k == name_slot(record_of(j))
    } else if unit_of(j) == 1 {
        false
    } else if unit_of(j) == 2 {
        k == 16 || k == 18 || k == 17 && record_of(j) == 2
    } else if unit_of(j) == 3 {
        k == 19 || k == 18
    } else if unit_of(j) == 4 {
        k == 17
    } else {
        k == outbox_of(record_of(j))
    }
}

/// Byte `o` of record `k`'s block: the position (8 bytes), the token (4), the settings (28, all 0),
/// whether the row takes its word on the GPU (4), and which kept output it takes (4, all 0). Record
/// 1 has position 0 and token 0, and takes no token on the GPU. Record 2 has position 1 and the
/// filler, and takes the one kept output.
pub open spec fn block_byte(k: nat, o: nat) -> u8 {
    if k == 2 && (o == 0 || o == 40) {
        1
    } else if k == 2 && 8 <= o < 11 {
        0xff
    } else if k == 2 && o == 11 {
        0x7f
    } else {
        0
    }
}

/// Byte `o` of the logits that record `k` gives, two words: the table's row of the word that the
/// record computes on, `[0, 1]`, then `[1, 0]`.
pub open spec fn logits_byte(k: nat, o: nat) -> u8 {
    if k == 1 && o == 4 || k == 2 && o == 0 {
        1
    } else {
        0
    }
}

/// Byte `o` of the token that record `k` gives: 1, then 0.
pub open spec fn token_byte(k: nat, o: nat) -> u8 {
    if k == 1 && o == 0 {
        1
    } else {
        0
    }
}

/// Byte `o` of slot `k` before event `i`.
pub open spec fn held_byte(i: nat, k: nat, o: nat) -> u8 {
    if k == 38 || k == 40 || k == 32 && i > 0 || k == 16 && i > 1 {
        table_byte(o)
    } else if k == 39 || k == 41 || k == 33 && i > 2 || k == 18 && 3 < i <= 9 {
        block_byte(1, o)
    } else if k == 42 || k == 34 && i > 8 || k == 18 && i > 9 {
        block_byte(2, o)
    } else if k == 19 && i > 10 {
        logits_byte(2, o)
    } else if k == 19 && i > 4 {
        logits_byte(1, o)
    } else if k == 17 && i > 11 || k == 36 && i > 12 {
        token_byte(2, o)
    } else if k == 17 && i > 5 || k == 35 && i > 6 {
        token_byte(1, o)
    } else {
        7
    }
}

} // verus!
