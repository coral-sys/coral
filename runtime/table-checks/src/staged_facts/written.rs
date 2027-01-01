//! **A block that is right as it is written.** The record check reads back every word of a finished
//! block. Here the same conclusions follow, once and by proof, from what a writer promises of its
//! words, so a step reads nothing back.
//!
//! What a writer promises is stated over the writer's plan (`PlanBlockWriter`), which verified
//! startup showed to have the plan's places (`for_plan`), and over the same batch and pages that
//! the conclusions speak of. So there is no second description of a batched request that could be
//! wrong: the words that a writer writes into a store's tables (`cells_of`) say what `words_say`
//! asks, and the check's conclusion is that meaning of the same words of the block.
//!
//! `lemma_placed_word` carries a word to memory: a word of a placed table, by its bytes in the
//! block, is the word in every memory that holds the block's part. The placement lemmas of each
//! kind of table rest on it (`placed_words`).
#[cfg(verus_keep_ghost)]
use super::{
    page_words::{lemma_word_of_bytes, table_word},
    record_check::{block_in, part_in_memory, parts_inside, InboxPart},
    record_writer::{lies_in, placed},
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{step_of, word_of, Column};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    addr_plus, decode_word, read_bytes, word_width, Args, BufferId, Mem,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

pub mod apart_laws;
pub mod beside;
pub mod beside_laws;
pub mod block;
pub mod block_lists;
pub mod aux_inputs;
pub mod cell_laws;
pub mod cells;
pub mod const_laws;
pub mod count_laws;
pub mod feed;
pub mod feed_laws;
pub mod guarded;
#[cfg(test)]
mod in_place_tests;
pub mod laws;
#[cfg(test)]
mod laws_tests;
pub mod leaf;
pub mod leaf_laws;
pub mod leaf_rest;
pub mod list_laws;
pub mod lows;
#[cfg(test)]
mod lows_tests;
pub mod many;
pub mod many_laws;
#[cfg(test)]
mod many_tests;
pub mod own_laws;
pub mod pairs_laws;
pub mod part_laws;
pub mod pick_laws;
pub mod picks;
pub mod placed_words;
pub mod plan;
pub mod place_laws;
pub mod plan_laws;
pub mod rows_give;
pub mod state_laws;
pub mod start_laws;
pub mod states;
pub mod uploads;
pub mod recurrent_store_laws;
#[cfg(test)]
mod way_tests;
pub mod ways;
pub mod word_laws;
pub mod window_laws;

verus! {

/// **A word that a table has in the block is the table's word in every memory that holds the
/// block.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_placed_word(
    m: Mem,
    args: Args,
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    at: TableAt,
    c: Column,
    i: int,
)
    requires
        block_in(m, args, parts, b),
        parts_inside(parts, b.len() as int),
        placed(parts, at, c.kind, c.n as int, c.at as int),
        c.step == step_of(c.kind),
        0 <= i < c.n,
    ensures
        table_word(m, args, at, c.kind, i) == Some(word_of(b, c, i)),
{
    reveal(step_of);
    reveal(placed);
    reveal(block_in);
    reveal(parts_inside);
    reveal(word_of);
    let (kind, from, n) = (c.kind, c.at as int, c.n as int);
    let w = word_width(kind.den()) as int;
    assert(c.first(i) == from + i * w);
    let j = choose|j: int| 0 <= j < parts.len() && #[trigger] lies_in(parts[j], at, kind, n, from);
    let p = parts[j];
    assert(part_in_memory(m, args, p, b));
    lemma_mul_is_commutative(w, at.at + i);
    lemma_mul_is_distributive_add_other_way(w, at.at as int, i);
    lemma_mul_is_distributive_add_other_way(w, i, 1);
    lemma_mul_basics(w);
    lemma_mul_nonnegative(i, w);
    lemma_mul_nonnegative(at.at as int, w);
    lemma_mul_inequality(i + 1, n, w);
    lemma_word_of_bytes(m, args, coral_plan_ir::ids::BufferIx(at.buf), kind, at.at + i);
    lemma_part_bytes((m, args), p, b, w * (at.at + i), w);
}

/// **The `w` bytes at byte `o` of a part's buffer are the block's**, in a memory that holds the
/// part.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_part_bytes(ma: (Mem, Args), p: InboxPart, b: Seq<u8>, o: int, w: int)
    requires
        part_in_memory(ma.0, ma.1, p, b),
        0 <= o && 0 <= w && p.start + o + w <= p.end <= b.len(),
    ensures
        ma.1.base.contains_key(BufferId(p.buffer.0 as nat)),
        read_bytes(ma.0, addr_plus(ma.1.base[BufferId(p.buffer.0 as nat)], o), w as nat) == Some(
            b.subrange(p.start + o, p.start + o + w),
        ),
{
    reveal(part_in_memory);
    let base = ma.1.base[BufferId(p.buffer.0 as nat)];
    let (a, word) = (addr_plus(base, o), b.subrange(p.start + o, p.start + o + w));
    assert forall|k: int| 0 <= k < w implies #[trigger] ma.0.bytes.contains_key(addr_plus(a, k))
        && ma.0.bytes[addr_plus(a, k)] == word[k] by {
        let x = p.start + o + k;
        assert(b[x] == word[k]);
        assert(addr_plus(a, k) == addr_plus(base, x - p.start));
    }
    assert(Seq::new(w as nat, |k: int| ma.0.bytes[addr_plus(a, k)]) =~= word);
}

} // verus!
