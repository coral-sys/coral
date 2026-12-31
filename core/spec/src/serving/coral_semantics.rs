//! Coral specialization of `crate::serving::response_semantics::ServingSemantics` for a fixed
//! `Reference` and `ClaimRule`.
//!
//! Kept separate from `crate::serving::response_semantics` so the generic serving specification
//! depends only on `vstd`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "specs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::model::explanation::{OutputExplanation, Reference, SeededRequest, explains_output};
#[cfg(verus_keep_ghost)]
use crate::serving::aux_inputs::aux_inputs_fit;
#[cfg(verus_keep_ghost)]
use crate::execution::session::ClaimRule;
#[cfg(verus_keep_ghost)]
use crate::serving::session::{ClientOutput, ItemV};
#[cfg(verus_keep_ghost)]
use crate::serving::request::{ChunkV, ReqInput};
#[cfg(verus_keep_ghost)]
use crate::serving::response_semantics::{Event, Response, ServingSemantics};
#[cfg(verus_keep_ghost)]
use crate::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// Maps one Coral client stream item to a generic serving `Event`.
#[verifier::opaque]
pub open spec fn item_to_event(item: ItemV) -> Event<ChunkV> {
    match item {
        ItemV::Chunk(c) => Event::Chunk(c),
        ItemV::End { done } => Event::End { done },
    }
}

/// Maps a sequence of Coral client stream items pointwise to generic serving events,
/// preserving length, chunk contents, and completion flag.
#[verifier::opaque]
pub open spec fn events_of(items: Seq<ItemV>) -> Seq<Event<ChunkV>> {
    Seq::new(items.len(), |i: int| item_to_event(items[i]))
}

/// Fixed Coral interpretation of the generic serving specification for the reference `m`, whose
/// rewritten graph explains the outputs (`explains_output`), and decode rule `rule`.
#[verifier::opaque]
pub open spec fn coral_semantics(m: Reference, rule: ClaimRule) -> ServingSemantics<
    ReqInput,
    TensorDataV,
    ChunkV,
> {
    ServingSemantics {
        admits: |q: ReqInput| (rule.admits)(q) && aux_inputs_fit(rule.links, q),
        valid: |v: TensorDataV| rule.valid.contains(v),
        seed: |q: ReqInput| (rule.seed)(q),
        explains: |q: ReqInput, z: u64, y: Seq<TensorDataV>, i: nat|
            exists|x: OutputExplanation| #[trigger]
                explains_output(m, rule, SeededRequest { input: q, seed: z }, y, i, x),
        cut: |q: ReqInput, r: Response<ChunkV>, y: Seq<TensorDataV>|
            (rule.cut)(q, ClientOutput { chunks: r.chunks, done: r.done }, y),
        output_tokens: |v: TensorDataV| TensorDataV::words(v),
        chunk_tokens: |c: ChunkV| TensorDataV::words(c.data),
    }
}

} // verus!
