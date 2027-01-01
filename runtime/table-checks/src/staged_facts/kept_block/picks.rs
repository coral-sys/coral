//! **The pick table**: the token index of each output, one after the other, and 0 after the last.
//! The writer gives `picks_match` of the column's words (`record_picks`), the one statement of
//! what the table holds.
use super::rows::BatchSource;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before},
    record_picks::{
        output_count_before, lemma_emitting, pick_entry, picks_match, picks_of_request, picks_rest,
    },
    written::cells::lemma_starts_rise,
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_input_tables::column::Column;
use coral_plan_input_tables::table::{clear, rise};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, lemma_words_of, only, word_of, words_of},
    table::{empty_from, run_put},
};
use vstd::prelude::*;

verus! {

/// The batched requests before `s` keep their entries when only words from the first of `s` on are
/// written.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_picks_stay(old: Seq<u8>, new: Seq<u8>, c: Column, batch: Batch, s: int)
    requires
        0 <= s <= batch.requests@.len() && output_count_before(batch, batch.requests@.len() as int)
            <= c.n,
        forall|k: int|
            0 <= k < output_count_before(batch, s) ==> #[trigger] word_of(new, c, k) == word_of(
                old,
                c,
                k,
            ),
        forall|r: int| 0 <= r < s ==> #[trigger] picks_of_request(words_of(old, c), batch, r),
    ensures
        forall|r: int| 0 <= r < s ==> #[trigger] picks_of_request(words_of(new, c), batch, r),
{
    let (wo, wn) = (words_of(old, c), words_of(new, c));
    lemma_words_of(old, c);
    lemma_words_of(new, c);
    lemma_emitting(batch, s, batch.requests@.len() as int);
    assert forall|r: int| 0 <= r < s implies #[trigger] picks_of_request(wn, batch, r) by {
        assert(picks_of_request(wo, batch, r));
        reveal(picks_of_request);
        lemma_emitting(batch, r, s);
        assert forall|j: int|
            0 <= j < batch.requests@[r].emit_count() implies #[trigger] pick_entry(
            wn,
            batch,
            r,
            j,
        ) by {
            assert(pick_entry(wo, batch, r, j));
            let k = output_count_before(batch, r) + j;
            assert(word_of(new, c, k) == word_of(old, c, k));
        }
    }
}

/// **The picks of all batched requests.** The last record had `was` outputs.
pub(super) fn write_picks<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    source: &R,
    was: usize,
) -> (outputs: usize)
    requires
        source.wf() && was <= c.n && c.wf(old(b)@.len() as int) && !(c.kind is U8),
        output_count_before(source.batch(), source.batch().requests@.len() as int) <= c.n,
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
        forall|s: int|
            0 <= s < source.batch().requests@.len()
                ==> #[trigger] source.batch().requests@[s].outputs_inside(),
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        picks_match(words_of(final(b)@, *c), source.batch()),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        outputs == output_count_before(source.batch(), source.batch().requests@.len() as int),
{
    let n = source.request_count();
    let ghost batch = source.batch();
    let (mut at, mut total): (usize, usize) = (0, 0);
    let mut s: usize = 0;
    proof {
        lemma_only_same(b@, *c);
        lemma_starts_rise(batch, 0, n as int);
    }
    while s < n
        invariant
            source.wf() && batch == source.batch() && n == batch.requests@.len() && s <= n,
            at == output_count_before(batch, s as int) && output_count_before(batch, n as int)
                <= c.n,
            total == tokens_before(batch, s as int) && tokens_before(batch, n as int) <= i32::MAX,
            forall|s: int| 0 <= s < n ==> #[trigger] batch.requests@[s].outputs_inside(),
            c.wf(b@.len() as int) && !(c.kind is U8) && b@.len() == old(b)@.len() && only(
                old(b)@,
                b@,
                *c,
            ),
            forall|r: int| 0 <= r < s ==> #[trigger] picks_of_request(words_of(b@, *c), batch, r),
            forall|k: int|
                at <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - s,
    {
        let ghost mid = b@;
        proof {
            lemma_next_tokens(batch, s as int);
            lemma_starts_rise(batch, 0, s as int);
            lemma_starts_rise(batch, s + 1, n as int);
            lemma_emitting(batch, s as int, n as int);
            assert(batch.requests@[s as int].outputs_inside());
        }
        let (first, many) = source.outputs(s);
        rise(b, c, at, many, (total + first) as i64);
        proof {
            reveal(run_put);
            lemma_only_next(old(b)@, mid, b@, *c);
            lemma_picks_stay(mid, b@, *c, batch, s as int);
            assert(picks_of_request(words_of(b@, *c), batch, s as int)) by {
                reveal(picks_of_request);
                lemma_words_of(b@, *c);
                assert forall|j: int|
                    0 <= j < batch.requests@[s as int].emit_count() implies #[trigger] pick_entry(
                    words_of(b@, *c),
                    batch,
                    s as int,
                    j,
                ) by {
                    assert(word_of(b@, *c, at + j) == total + first + (at + j - at));
                }
            }
        }
        at += many;
        total += source.steps(s).1;
        s += 1;
    }
    let ghost mid = b@;
    proof {
        lemma_emitting(batch, 0, n as int);
        assert(empty_from(
            mid,
            *c,
            if was < at {
                at as int
            } else {
                was as int
            },
            0,
        )) by {
            reveal(empty_from);
        }
    }
    clear(
        b,
        c,
        at,
        if was < at {
            at
        } else {
            was
        },
        0,
    );
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        lemma_picks_stay(mid, b@, *c, batch, n as int);
        reveal(picks_match);
        reveal(picks_rest);
        reveal(empty_from);
        lemma_words_of(b@, *c);
    }
    at
}

} // verus!
