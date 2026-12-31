//! **The run with a rejected draft token**: four records, twenty events, one after another. Record
//! 0 loads the table. Records 1 to 3 run two steps each, for two clients. A has the prompt `[1]`
//! and asks for three words, B has `[0]` and asks for two:
//!
//! | Step | Record, row | Client | Token in | Position | Token out | |
//! |---|---|---|---|---|---|---|
//! | 1 | 1, 0 | A | 1, the prompt | 0 | 0 | |
//! | 2 | 1, 1 | B | 0, the prompt | 0 | 1 | |
//! | 3 | 2, 0 | A | 0 | 1 | 1 | |
//! | 4 | 2, 1 | A | 0, the draft token | 2 | 1 | step 3 gave 1, so the draft token does not match: rejected |
//! | 5 | 3, 0 | A | 1 | 2 | 0 | after step 3, at the position of the refused step |
//! | 6 | 3, 1 | B | 1 | 1 | 0 | after step 2 |
//!
//! A reads 0, 1, 0 and B reads 1, 0. Each record has as many steps as the deployment has room for,
//! so every byte of a block, of the tokens and of an outbox is some step's.
//!
//! The events have the units and rows of the token example (`crate::run`), six a record after the
//! load's two. Its slots are the same ones too, but the block has 80 bytes and a token slot or a
//! logits slot 16. No launch is given the number of steps.
//!
//! Every byte that an event writes is 7 at first, so a missing write shows.
#[cfg(verus_keep_ghost)]
pub use super::{mem::*, slot_places::*};
#[cfg(verus_keep_ghost)]
pub use crate::draft::rows_two::*;
#[cfg(verus_keep_ghost)]
pub use crate::run::{
    back_unit, event_at, first_event, is_fill_at, is_read_at, is_upload_at, n_plans, n_units,
    name_slot, outbox_buffer, outbox_of, plan_of, read_event, read_record, reads_slot, record_of,
    ref_of, row_of, slot_row, table_byte, unit_of, writes_slot,
};
#[cfg(verus_keep_ghost)]
use {
    super::records::run_emission,
    super::world::{back_key, chain_at, row_key},
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::Names,
    coral_spec::execution::run::Emission,
    crate::world::load_key,
};
pub use crate::run::OUTBOXES;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Events
/// How many events the run has.
pub open spec fn n_events() -> nat {
    20
}

/// How many records there are.
pub open spec fn n_records() -> nat {
    4
}

/// The last record's number.
pub open spec fn last_record() -> nat {
    (n_records() - 1) as nat
}

/// How many host reads there are.
pub open spec fn n_reads() -> nat {
    3
}

/// Record `k` hands a value to the host: it copies it to an outbox and the host reads that.
pub open spec fn has_read(k: nat) -> bool {
    1 <= k < n_records()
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

// ---------------------------------------------------------------- Steps
/// How many steps there are, the load's among them.
pub open spec fn n_steps() -> nat {
    7
}

/// The client of step `s`: 0 is A, 1 is B.
pub open spec fn step_request(s: nat) -> nat {
    if s == 2 || s == 6 {
        1
    } else {
        0
    }
}

/// The step that step `s` goes on from. `None`: it takes the prompt in. Step 5 goes on from step 3,
/// and not from the refused step 4.
pub open spec fn step_before(s: nat) -> Option<nat> {
    if s == 3 {
        Some(1)
    } else if s == 4 || s == 5 {
        Some(3)
    } else if s == 6 {
        Some(2)
    } else {
        None
    }
}

/// How many batched requests record `k` has, each of one client: A and B, or A alone with its draft
/// token.
pub open spec fn n_batch(k: nat) -> nat {
    if k == 2 {
        1
    } else {
        2
    }
}

/// The steps of the client of batched request `r`, up to and with record `k`'s.
pub open spec fn chain_of(k: nat, r: nat) -> Seq<StepId> {
    if r == 1 {
        if k == 1 {
            seq![StepId(2)]
        } else {
            seq![StepId(2), StepId(6)]
        }
    } else if k == 1 {
        seq![StepId(1)]
    } else if k == 2 {
        seq![StepId(1), StepId(3), StepId(4)]
    } else {
        seq![StepId(1), StepId(3), StepId(5)]
    }
}

// ---------------------------------------------------------------- What the steps take and give
/// Step `s` takes the token 1 in, and not the token 0. Step 4 takes the draft token 0 where step 3
/// gave 1, so the draft token does not match.
pub open spec fn takes_one(s: nat) -> bool {
    s == 1 || s == 5 || s == 6
}

/// Record `k`'s names: the load; the step of each row; the step before it, where there is one; and
/// the chain of each batched request (`chain_of`).
pub open spec fn run_names(k: nat) -> Names {
    let load = IMap::empty().insert(load_key(), StepId(0));
    if k == 0 {
        load
    } else if k == 1 {
        load.insert(row_key(0), StepId(1)).insert(row_key(1), StepId(2)).insert(
            chain_at(0, 0),
            StepId(1),
        ).insert(chain_at(1, 0), StepId(2))
    } else if k == 2 {
        load.insert(row_key(0), StepId(3)).insert(row_key(1), StepId(4)).insert(
            back_key(0),
            StepId(1),
        ).insert(back_key(1), StepId(3)).insert(chain_at(0, 0), StepId(1)).insert(
            chain_at(0, 1),
            StepId(3),
        ).insert(chain_at(0, 2), StepId(4))
    } else {
        load.insert(row_key(0), StepId(5)).insert(row_key(1), StepId(6)).insert(
            back_key(0),
            StepId(3),
        ).insert(back_key(1), StepId(2)).insert(chain_at(0, 0), StepId(1)).insert(
            chain_at(0, 1),
            StepId(3),
        ).insert(chain_at(0, 2), StepId(5)).insert(chain_at(1, 0), StepId(2)).insert(
            chain_at(1, 1),
            StepId(6),
        )
    }
}

/// The outputs that the session wrote down, step by step, the refused one's among them.
pub open spec fn run_emitted() -> Seq<Emission> {
    seq![
        run_emission(1),
        run_emission(2),
        run_emission(3),
        run_emission(4),
        run_emission(5),
        run_emission(6),
    ]
}

/// The words of each chunk that client `q` reads: one word each time. Step 4's word is in none.
pub open spec fn run_chunks(q: nat) -> Seq<Seq<int>> {
    if q == 0 {
        seq![seq![0int], seq![1int], seq![0int]]
    } else {
        seq![seq![1int], seq![0int]]
    }
}

// ---------------------------------------------------------------- Memory
/// The slots of the run.
pub open spec fn is_slot(k: nat) -> bool {
    16 <= k < 20 || 32 <= k < 42
}

/// The outbox that record `k` does not have.
pub open spec fn other_outbox(k: nat) -> nat {
    if k == 2 {
        34
    } else {
        35
    }
}

/// Its bytes: 16 for a table, two tokens or the logits of two rows, 80 for a block of two rows.
pub open spec fn slot_size(k: nat) -> nat {
    if k == 17 || k == 33 || k == 37 || 39 <= k < 42 {
        80
    } else {
        16
    }
}

/// Byte `o` of record `k`'s block: two positions (8 bytes each), two tokens (4 each), the settings
/// of two rows (28 each, all 0 but B's seed, 1 at byte 68: `world::settings_of`). The positions are
/// 0 and 0, then 1 and 2, then 2 and 1; the tokens 1 and 0, then 0 and 0, then 1 and 1.
pub open spec fn block_byte(k: nat, o: nat) -> u8 {
    if k == 1 && (o == 16 || o == 68) || k == 2 && o == 0 || k == 3 && (o == 8 || o == 16 || o == 20
        || o == 68) {
        1
    } else if k == 2 && o == 8 || k == 3 && o == 0 {
        2
    } else {
        0
    }
}

/// Byte `o` of the logits that record `k` gives, two words a row: the table's row of the token 1 is
/// `[1, 0]`, that of the token 0 is `[0, 1]`.
pub open spec fn logits_byte(k: nat, o: nat) -> u8 {
    if k == 1 && (o == 0 || o == 12) || k == 2 && (o == 4 || o == 12) || k == 3 && (o == 0 || o
        == 8) {
        1
    } else {
        0
    }
}

/// Byte `o` of the tokens that record `k` gives, 8 bytes a row: 0 and 1, then 1 and 1, then 0
/// and 0.
pub open spec fn token_byte(k: nat, o: nat) -> u8 {
    if k == 1 && o == 8 || k == 2 && (o == 0 || o == 8) {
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
    } else if k == 41 {
        block_byte(3, o)
    } else if k == 32 && i > 0 || k == 16 && i > 1 {
        table_byte(o)
    } else if k == 33 && i > 14 || k == 17 && i > 15 {
        block_byte(3, o)
    } else if k == 33 && i > 8 || k == 17 && i > 9 {
        block_byte(2, o)
    } else if k == 33 && i > 2 || k == 17 && i > 3 {
        block_byte(1, o)
    } else if k == 19 && i > 16 {
        logits_byte(3, o)
    } else if k == 19 && i > 10 {
        logits_byte(2, o)
    } else if k == 19 && i > 4 {
        logits_byte(1, o)
    } else if k == 18 && i > 17 || k == 34 && i > 18 {
        token_byte(3, o)
    } else if k == 18 && i > 11 || k == 35 && i > 12 {
        token_byte(2, o)
    } else if k == 18 && i > 5 || k == 34 && i > 6 {
        token_byte(1, o)
    } else {
        7
    }
}

} // verus!
