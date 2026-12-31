//! **What the bytes of the table and of the logits say** in the plans written by hand: their
//! numbers are words of 4 bytes. `built` has them as `f32`.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::*, super::formats::formats_are, super::rows::*, super::run::*, super::size::*,
    super::unit_runs::*, super::world::*, coral_spec::model::eval::*, super::row_values::number_of,
    vstd::arithmetic::mul::lemma_mul_basics,
};
use vstd::prelude::*;

verus! {

/// The table's numbers are where the plan says, for each item.
pub(crate) proof fn lemma_table_numbers(cx: CodecEnv, b: u64, i: int)
    requires
        formats_are(cx),
    ensures
        row_numbers(
            cx,
            table_place(b),
            i,
            Seq::new(16, |o: int| table_byte(o as nat)),
            table_numbers(),
        ),
{
    let (p, s, vs) = (
        table_place(b),
        Seq::new(16, |o: int| table_byte(o as nat)),
        seq![0u8, 1u8, 1u8, 0u8],
    );
    assert(row_first(p, i) == 0) by {
        lemma_mul_basics(i);
    }
    assert forall|e: int| 0 <= e < vs.len() implies small_at(
        s,
        row_first(p, i) + p.width * e,
        4,
        #[trigger] vs[e],
    ) && table_numbers()[e] == vs[e] as real by {
        assert(e == 0 || e == 1 || e == 2 || e == 3);
    }
    lemma_small_row(cx, p, i, s, vs, table_numbers());
}

/// The two logits of step `i`.
pub(crate) proof fn lemma_logits_numbers(cx: CodecEnv, k: nat, b: u64, i: int)
    requires
        formats_are(cx) && 0 < k < n_records() && 0 <= i < n_rows(k),
    ensures
        row_numbers(
            cx,
            logits_place(b),
            i,
            Seq::new((8 * ROWS) as nat, |o: int| logits_byte(k, o as nat)),
            logits_rows(k)[i],
        ),
{
    let s = Seq::new((8 * ROWS) as nat, |o: int| logits_byte(k, o as nat));
    let (p, t) = (logits_place(b), logits_rows(k)[i]);
    let vs = seq![number_of(t, 0), number_of(t, 1)];
    lemma_times(p.stride as int, 8, i);
    lemma_row_length(p, 4, 2, 8);
    assert(small_at(s, 8 * i, 4, vs[0]) && small_at(s, 8 * i + 4, 4, vs[1]));
    assert forall|e: int| 0 <= e < vs.len() implies small_at(
        s,
        row_first(p, i) + p.width * e,
        4,
        #[trigger] vs[e],
    ) && t[e] == vs[e] as real by {
        lemma_times(p.width as int, 4, e);
        assert(e == 0 || e == 1);
    }
    lemma_small_row(cx, p, i, s, vs, t);
}

} // verus!
