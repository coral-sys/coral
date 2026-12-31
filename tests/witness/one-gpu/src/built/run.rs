//! **The run**: the token example's (`crate::run`), three records and fourteen events, on the
//! builder's plans. Record 0 loads the table; records 1 and 2 are the two steps of one request with
//! the prompt `[1]`. Step 1 gives token 0, and step 2, which takes it, token 1.
//!
//! The events have the numbers, records, units and rows of that run, and the slots its numbers and
//! rows. They have other lengths and other places (`slot_places`): a block has 768 bytes, a part of
//! 256 for the token, the settings and the position each; and the table's and the logits' numbers
//! are `f32`.
//!
//! Every byte that an event writes is 7 at first, so a missing write shows.
#[cfg(verus_keep_ghost)]
pub use super::{mem::*, slot_places::*};
#[cfg(verus_keep_ghost)]
use super::{plan_numbers::*, size::*};
#[cfg(verus_keep_ghost)]
pub use crate::run::{
    back_unit, chain_of, event_at, first_event, has_read, is_fill_at, is_read_at, is_slot,
    is_upload_at, last_record, lemma_event_at, lemma_read_at, lemma_read_event, lemma_unit_at,
    n_batch, n_events, n_plans, n_reads, n_records, n_rows, n_steps, n_units, name_slot,
    other_outbox, outbox_of, read_event, read_record, reads_slot, record_of, ref_of, row_of,
    slot_row, step_at, step_before, step_record, step_request, step_row, steps_of, token_byte,
    unit_of, writes_slot,
};
pub use super::places::OUTBOXES;
use vstd::prelude::*;

verus! {

/// The buffer from which the reading host takes a record's token.
pub open spec fn outbox_buffer() -> nat {
    OUTBOX as nat
}

/// The plan that record `k` runs.
pub open spec fn plan_of(k: nat) -> nat {
    if k == 0 {
        LOAD_PLAN as nat
    } else {
        TOKEN_PLAN as nat
    }
}

/// Slot `k`'s bytes: 16 for a table, 768 for a block of client values, 8 for a token or its logits.
pub open spec fn slot_size(k: nat) -> nat {
    if k == 16 || k == 32 || k == 36 || k == 38 {
        16
    } else if k == 18 || k == 19 || k == 34 || k == 35 {
        8
    } else {
        768
    }
}

/// Byte `o` of 1 as an `f32` stands at byte `at`: 0, 0, 0x80, 0x3f.
pub open spec fn one_at(at: nat, o: nat) -> u8 {
    if o == at + 2 {
        0x80
    } else if o == at + 3 {
        0x3f
    } else {
        0
    }
}

/// Byte `o` of the table: the four numbers 0, 1, 1, 0.
pub open spec fn table_byte(o: nat) -> u8 {
    if o < 8 {
        one_at(4, o)
    } else {
        one_at(8, o)
    }
}

/// Byte `o` of record `k`'s block: the token, the settings, all 0, and the position. Record 1 has
/// token 1 and position 0, record 2 token 0 and position 1.
pub open spec fn block_byte(k: nat, o: nat) -> u8 {
    if k == 1 && o == TOKEN_AT || k == 2 && o == POSITION_AT {
        1
    } else {
        0
    }
}

/// Byte `o` of the logits that record `k` gives: the table's row of the token that the record takes
/// in, `[1, 0]`, then `[0, 1]`.
pub open spec fn logits_byte(k: nat, o: nat) -> u8 {
    if k == 1 {
        one_at(0, o)
    } else {
        one_at(4, o)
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

} // verus!
