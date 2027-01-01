//! **What one column for a whole input says of the block** (`whole`): the input's one row holds the
//! value of the record's one token, and there is no other row that would have to be empty.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::{
    block::{room_in, says, BlockColumn, ColumnContent},
    leaf::{first_of, steps_of},
    rows::BatchSource,
    tables::{fills_part, whole_in},
    tables_written::{all_room, tables_match_batch, lemma_one_says},
    whole::{whole_is, whole_room},
};
#[cfg(verus_keep_ghost)]
use super::super::{
    record_writer::LeafWriteSpec,
    written::{
        leaf::{items_used, leaf_word},
        leaf_rest::{ends_inside, leaf_empty, leaf_rest},
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, word_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use vstd::prelude::*;

verus! {

/// The column of input `x` holds the whole input, and the record is one batched request with one
/// token.
proof fn lemma_whole_says<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    s: LeafWriteSpec,
    x: int,
    batch: &R,
)
    requires
        whole_in(ts, s, x) && tables_match_batch(b, ts, batch, ts.len() as int) && all_room(
            ts,
            batch,
            ts.len() as int,
        ) && 0 <= x <= usize::MAX,
    ensures
        whole_is(b, column_at(s.span_start, s.kind, s.elem_count as int), batch, x),
        whole_room(
            column_at(s.span_start, s.kind, s.elem_count as int),
            batch,
            x,
            s.elem_count as int,
        ),
{
    reveal(whole_in);
    lemma_one_says(
        b,
        ts,
        batch,
        BlockColumn {
            at: column_at(s.span_start, s.kind, s.elem_count as int),
            what: ColumnContent::Whole(x as usize, s.elem_count),
        },
    );
    reveal(says);
    reveal(room_in);
}

/// The record has exactly one batched request.
pub(super) proof fn lemma_whole_one<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    s: LeafWriteSpec,
    x: int,
    batch: &R,
)
    requires
        whole_in(ts, s, x) && tables_match_batch(b, ts, batch, ts.len() as int) && all_room(
            ts,
            batch,
            ts.len() as int,
        ) && 0 <= x <= usize::MAX,
    ensures
        batch.batch().requests@.len() == 1,
{
    lemma_whole_says(b, ts, s, x, batch);
    reveal(whole_room);
}

/// The input's row for its token `at.1` of batched request `at.0` holds each element of that
/// token's value. As the record has one token, both are 0 and it is the input's first row.
pub(super) proof fn lemma_whole_item<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: (LeafWriteSpec, int),
    batch: &R,
    at: (int, int),
)
    requires
        whole_in(ts, w.0, w.1) && tables_match_batch(b, ts, batch, ts.len() as int) && all_room(
            ts,
            batch,
            ts.len() as int,
        ) && 0 <= w.1 <= usize::MAX,
        w.0.elem_stride == word_width(w.0.kind.den()),
        0 <= at.0 < batch.batch().requests@.len() && 0 <= at.1 < steps_of(
            batch.batch(),
            w.0.picked_only,
            at.0,
        ).1,
    ensures
        ({
            let (s, k) = (w.0, first_of(batch.batch(), w.0.picked_only, at.0) + at.1);
            &&& s.span_start + k * s.row_stride + s.elem_count * s.elem_stride <= s.span_end
            &&& forall|j: int|
                0 <= j < s.elem_count ==> #[trigger] leaf_word(b, s, k, j) == batch.leaf_at(
                    w.1,
                    at.0,
                    steps_of(batch.batch(), s.picked_only, at.0).0 + at.1,
                    j,
                )
        }),
{
    let (s, x) = w;
    let c = column_at(s.span_start, s.kind, s.elem_count as int);
    lemma_whole_says(b, ts, s, x, batch);
    reveal(whole_in);
    reveal(whole_room);
    assert forall|j: int| 0 <= j < s.elem_count implies #[trigger] leaf_word(b, s, 0, j)
        == batch.leaf_at(x, 0, 0, j) by {
        assert(word_of(b, c, j) == batch.leaf_at(x, 0, 0, j));
        reveal(word_of);
        reveal(leaf_word);
    }
}

/// The input has no other row, so there is none that would have to be empty.
pub(super) proof fn lemma_whole_rest<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    s: LeafWriteSpec,
    x: int,
    batch: &R,
)
    requires
        whole_in(ts, s, x) && tables_match_batch(b, ts, batch, ts.len() as int) && all_room(
            ts,
            batch,
            ts.len() as int,
        ) && 0 <= x <= usize::MAX,
        items_used(s, batch.batch()) == first_of(
            batch.batch(),
            s.picked_only,
            batch.batch().requests@.len() as int,
        ),
        first_of(batch.batch(), s.picked_only, batch.batch().requests@.len() as int) >= first_of(
            batch.batch(),
            s.picked_only,
            0,
        ) + steps_of(batch.batch(), s.picked_only, 0).1,
    ensures
        leaf_rest(b, s, batch.batch()),
{
    lemma_whole_says(b, ts, s, x, batch);
    reveal(whole_in);
    reveal(whole_room);
    reveal(leaf_rest);
    assert forall|r: int|
        items_used(s, batch.batch()) <= r && ends_inside(s, r) implies #[trigger] leaf_empty(
        b,
        s,
        r,
    ) by {
        assert(1 <= r);
        vstd::arithmetic::mul::lemma_mul_inequality(1, r, s.row_stride as int);
        vstd::arithmetic::mul::lemma_mul_basics(s.row_stride as int);
        assert(fills_part(s, 1));
        assert(false);
    }
}

} // verus!
