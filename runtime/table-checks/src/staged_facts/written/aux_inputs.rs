//! **The tables of values and of groups, right as they are written** (`aux_inputs_written`): the
//! words of the block for every batch token that the plan has room for, live or not, are what the
//! session said of it. `lemma_aux_inputs_written` gives `aux_inputs_match` from it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::{
    kept_block::aux_inputs::{aux_input_word, AuxiliaryInputColumn},
    page_words::table_word,
    record_aux_inputs::{
        aux_inputs_match, of_kind, starts_said, AuxiliaryInputTables, TokenAuxiliaryInput,
    },
    record_check::{block_in, parts_inside, InboxPart},
    record_writer::{aux_inputs_for, placed, AuxiliaryInputWritePlan},
};
#[cfg(verus_keep_ghost)]
use super::{lemma_placed_word, word_at};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// The `n` words from byte `at` on are column `w` of the batch tokens `rows`, and 0 after the last
/// one.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn column_written(
    b: Seq<u8>,
    at: int,
    n: int,
    tokens: Seq<TokenAuxiliaryInput>,
    w: AuxiliaryInputColumn,
) -> bool {
    forall|t: int|
        0 <= t < n ==> #[trigger] word_at(b, at, WordKindData::I32, t) == aux_input_word(
            tokens,
            w,
            t,
        )
}

/// **Every batch token that the plan has room for has its words.** `rows`: what the session said of
/// the live ones.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn aux_inputs_written(
    b: Seq<u8>,
    w: AuxiliaryInputWritePlan,
    tokens: Seq<TokenAuxiliaryInput>,
) -> bool {
    let n = w.tokens as int;
    &&& w.values matches Some(v) ==> {
        &&& column_written(b, v.has_at as int, n, tokens, AuxiliaryInputColumn::Has)
            && column_written(b, v.unit_at as int, n, tokens, AuxiliaryInputColumn::Unit)
        &&& v.at_at matches Some(at) ==> column_written(
            b,
            at as int,
            n,
            tokens,
            AuxiliaryInputColumn::ValueIndex,
        )
    }
    &&& w.groups matches Some(g) ==> {
        &&& column_written(b, g.high_at as int, n, tokens, AuxiliaryInputColumn::High)
            && column_written(b, g.req_at as int, n, tokens, AuxiliaryInputColumn::Req)
        &&& column_written(b, g.pos_at as int, n, tokens, AuxiliaryInputColumn::Pos)
    }
}

/// A column that is written is the table that lies there, in every memory that holds the block. The
/// statement uses the column's own function of a batch token, which is also how `aux_inputs_match`
/// states a table.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_column(
    ma: (Mem, Args),
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    x: (TableAt, int, int),
    tokens: Seq<TokenAuxiliaryInput>,
    w: AuxiliaryInputColumn,
)
    requires
        block_in(ma.0, ma.1, parts, b) && parts_inside(parts, b.len() as int),
        placed(parts, x.0, WordKindData::I32, x.2, x.1) && column_written(b, x.1, x.2, tokens, w),
    ensures
        forall|t: int|
            0 <= t < x.2 ==> #[trigger] table_word(ma.0, ma.1, x.0, WordKindData::I32, t) == Some(
                if t < tokens.len() {
                    w.of(tokens[t])
                } else {
                    0int
                },
            ),
{
    reveal(column_written);
    assert forall|t: int| 0 <= t < x.2 implies #[trigger] table_word(
        ma.0,
        ma.1,
        x.0,
        WordKindData::I32,
        t,
    ) == Some(
        if t < tokens.len() {
            w.of(tokens[t])
        } else {
            0int
        },
    ) by {
        lemma_placed_word(ma.0, ma.1, parts, b, (x.0, WordKindData::I32, x.2), x.1, t);
        assert(word_at(b, x.1, WordKindData::I32, t) == aux_input_word(tokens, w, t));
    }
}

/// **A block in which the tables of values and of groups are written has them**, in every memory
/// that holds it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_aux_inputs_written(
    ma: (Mem, Args),
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    w: AuxiliaryInputWritePlan,
    f: AuxiliaryInputTables,
    tokens: Seq<TokenAuxiliaryInput>,
)
    requires
        block_in(ma.0, ma.1, parts, b) && parts_inside(parts, b.len() as int),
        aux_inputs_for(Some(w), Some(f), parts),
        aux_inputs_written(b, w, tokens) && tokens.len() <= f.tokens && (f.values matches Some(v)
            ==> of_kind(tokens, v.kind)),
        f.groups matches Some(g) ==> starts_said(ma.0, ma.1, g, f.tokens as int, tokens),
    ensures
        aux_inputs_match(ma.0, ma.1, f, tokens),
{
    reveal(aux_inputs_match);
    reveal(aux_inputs_written);
    let n = f.tokens as int;
    if let Some(v) = f.values {
        let a = w.values->0;
        lemma_column(ma, parts, b, (v.has, a.has_at as int, n), tokens, AuxiliaryInputColumn::Has);
        lemma_column(
            ma,
            parts,
            b,
            (v.unit, a.unit_at as int, n),
            tokens,
            AuxiliaryInputColumn::Unit,
        );
        if let Some(x) = v.at {
            lemma_column(
                ma,
                parts,
                b,
                (x, a.at_at->0 as int, n),
                tokens,
                AuxiliaryInputColumn::ValueIndex,
            );
        }
    }
    if let Some(g) = f.groups {
        let a = w.groups->0;
        lemma_column(
            ma,
            parts,
            b,
            (g.high, a.high_at as int, n),
            tokens,
            AuxiliaryInputColumn::High,
        );
        lemma_column(ma, parts, b, (g.req, a.req_at as int, n), tokens, AuxiliaryInputColumn::Req);
        lemma_column(ma, parts, b, (g.pos, a.pos_at as int, n), tokens, AuxiliaryInputColumn::Pos);
    }
}

} // verus!
