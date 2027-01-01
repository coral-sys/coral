//! **The words of the tables of values and of groups in the block** (`aux_of`): what the writer
//! writes for each batch token. What they say is `aux_say`. With the window writer's words where
//! the reads start they are the block's words of the tables (`placed_words::aux_in`), which every
//! memory that holds the block has, table by table (`placed_words::lemma_placed_table`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::{record_aux_inputs::AuxWords, record_writer::AuxiliaryInputWritePlan};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, words_of};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// The `n` words from byte `at` on, where the writer writes them (`there`).
// verus-lint: allow(bytes): the block's bytes, which a writer fills
// verus-lint: allow(no-new-open-spec): `words_of` of a table that a plan may lack
pub open spec fn column_there(b: Seq<u8>, there: bool, at: usize, n: int) -> Option<Seq<int>> {
    if there {
        Some(words_of(b, column_at(at, WordKindData::I32, n)))
    } else {
        None
    }
}

/// **The words of the tables that `w` writes in the block `b`**, `w.tokens` words each. The words
/// where the reads start are the window writer's (`written::lows`), not these.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn aux_of(b: Seq<u8>, w: AuxiliaryInputWritePlan) -> AuxWords {
    let (n, v, g) = (w.tokens as int, w.values, w.groups);
    AuxWords {
        has: column_there(b, v is Some, v->0.has_at, n),
        unit: column_there(b, v is Some, v->0.unit_at, n),
        at: column_there(b, v is Some && v->0.at_at is Some, v->0.at_at->0, n),
        high: column_there(b, g is Some, g->0.high_at, n),
        req: column_there(b, g is Some, g->0.req_at, n),
        pos: column_there(b, g is Some, g->0.pos_at, n),
        near: None,
        whole: None,
    }
}

} // verus!
