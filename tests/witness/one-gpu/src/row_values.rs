//! **What the bytes of a record's block and of its token say**: the position, the token and the
//! settings that each step takes in, and the token that it gives, where the plan says. All of them
//! are words, so this is one text for the examples whose words are the leaves', whatever their
//! formats are. `cell_values` has the table and the logits.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::*, super::formats::formats_are, super::rows::*, super::run::*, super::size::*,
    super::unit_runs::*, super::world::*, coral_spec::model::eval::*,
};
use vstd::prelude::*;

verus! {

/// Number `e` of `t`, as a byte: every number of the run is below 256.
pub(crate) open spec fn number_of(t: Tensor, e: int) -> u8 {
    t[e].floor() as u8
}

/// The position of step `i` of record `k` is where the plan says.
pub(crate) proof fn lemma_position_numbers(cx: CodecEnv, k: nat, b: u64, i: int)
    requires
        formats_are(cx) && 0 < k < n_records() && 0 <= i < n_rows(k),
    ensures
        row_numbers(cx, position_place(b), i, block_of(k), leaves(k, 1)[i]),
{
    let (p, t) = (position_place(b), leaves(k, 1)[i]);
    let vs = seq![number_of(t, 0)];
    assert(small_at(block_of(k), POSITION_AT + 8 * i, 8, vs[0]));
    assert(t.len() == 1 && t[0] == vs[0] as real);
    lemma_times(p.stride as int, 8, i);
    assert forall|e: int| 0 <= e < vs.len() implies small_at(
        block_of(k),
        row_first(p, i) + p.width * e,
        p.width as int,
        #[trigger] vs[e],
    ) && t[e] == vs[e] as real by {
        lemma_times(p.width as int, 8, e);
        assert(e == 0);
    }
    lemma_row_length(p, 8, 1, 8);
    lemma_small_row(cx, p, i, block_of(k), vs, t);
}

/// And its token.
pub(crate) proof fn lemma_word_numbers(cx: CodecEnv, k: nat, b: u64, i: int)
    requires
        formats_are(cx) && 0 < k < n_records() && 0 <= i < n_rows(k),
    ensures
        row_numbers(cx, token_place(b), i, block_of(k), leaves(k, 0)[i]),
{
    let (p, t) = (token_place(b), leaves(k, 0)[i]);
    let vs = seq![number_of(t, 0)];
    assert(small_at(block_of(k), TOKEN_AT + 4 * i, 4, vs[0]));
    assert(t.len() == 1 && t[0] == vs[0] as real);
    lemma_times(p.stride as int, 4, i);
    assert forall|e: int| 0 <= e < vs.len() implies small_at(
        block_of(k),
        row_first(p, i) + p.width * e,
        p.width as int,
        #[trigger] vs[e],
    ) && t[e] == vs[e] as real by {
        lemma_times(p.width as int, 4, e);
        assert(e == 0);
    }
    lemma_row_length(p, 4, 1, 4);
    lemma_small_row(cx, p, i, block_of(k), vs, t);
}

/// And its seven settings.
pub(crate) proof fn lemma_settings_numbers(cx: CodecEnv, k: nat, b: u64, i: int)
    requires
        formats_are(cx) && 0 < k < n_records() && 0 <= i < n_rows(k),
    ensures
        row_numbers(cx, settings_place(b), i, block_of(k), leaves(k, 2)[i]),
{
    let (p, t) = (settings_place(b), leaves(k, 2)[i]);
    let vs = Seq::new(7, |e: int| number_of(t, e));
    lemma_times(p.stride as int, 28, i);
    lemma_row_length(p, 4, 7, 28);
    assert forall|e: int| 0 <= e < vs.len() implies small_at(
        block_of(k),
        row_first(p, i) + p.width * e,
        4,
        #[trigger] vs[e],
    ) && t[e] == vs[e] as real by {
        lemma_times(p.width as int, 4, e);
        assert(e == 0 || e == 1 || e == 2 || e == 3 || e == 4 || e == 5 || e == 6);
        assert(small_at(block_of(k), SETTINGS_AT + 28 * i + 4 * e, 4, vs[e]));
    }
    lemma_small_row(cx, p, i, block_of(k), vs, t);
}

/// The token of step `i`.
pub(crate) proof fn lemma_token_numbers(cx: CodecEnv, k: nat, b: u64, i: int)
    requires
        formats_are(cx) && 0 < k < n_records() && 0 <= i < n_rows(k),
    ensures
        row_numbers(
            cx,
            picked_place(b),
            i,
            Seq::new((8 * ROWS) as nat, |o: int| token_byte(k, o as nat)),
            token_rows(k)[i],
        ),
{
    let s = Seq::new((8 * ROWS) as nat, |o: int| token_byte(k, o as nat));
    let (p, t) = (picked_place(b), token_rows(k)[i]);
    let vs = seq![number_of(t, 0)];
    assert(small_at(s, 8 * i, 8, vs[0]));
    assert(t.len() == 1 && t[0] == vs[0] as real);
    lemma_times(p.stride as int, 8, i);
    assert forall|e: int| 0 <= e < vs.len() implies small_at(
        s,
        row_first(p, i) + p.width * e,
        p.width as int,
        #[trigger] vs[e],
    ) && t[e] == vs[e] as real by {
        lemma_times(p.width as int, 8, e);
        assert(e == 0);
    }
    lemma_row_length(p, 8, 1, 8);
    lemma_small_row(cx, p, i, s, vs, t);
}

} // verus!
