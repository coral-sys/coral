//! **What the bytes of the table and of the logits say** in the builder's plan: their numbers are
//! `f32`, and each is 0 or 1 here.
#[cfg(verus_keep_ghost)]
use {
    super::data::ValuePlace,
    super::deploy::*,
    super::formats::formats_are,
    super::numbers::lemma_f32_of,
    super::rows::*,
    super::run::*,
    super::size::*,
    super::unit_runs::*,
    super::world::*,
    coral_spec::model::eval::*,
    crate::fits::lemma_number_in,
    vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_commutative},
};
use vstd::prelude::*;

verus! {

/// The four bytes at `o` are 1 or 0 as an `f32`.
// verus-lint: allow(bytes): the host's bytes, as the inbox holds them
spec fn cell_at(b: Seq<u8>, o: int, one: bool) -> bool {
    &&& b[o] == 0 && b[o + 1] == 0
    &&& if one {
        b[o + 2] == 0x80 && b[o + 3] == 0x3f
    } else {
        b[o + 2] == 0 && b[o + 3] == 0
    }
}

/// The number that they are.
spec fn cell_number(one: bool) -> real {
    if one {
        1real
    } else {
        0real
    }
}

/// A row of such cells is the row of their numbers.
proof fn lemma_cell_row(cx: CodecEnv, p: ValuePlace, i: int, b: Seq<u8>, ones: Seq<bool>, t: Tensor)
    requires
        formats_are(cx) && p.codec == 0 && p.width == 4,
        ones.len() == p.count && t.len() == p.count,
        0 <= row_first(p, i) && row_first(p, i) + p.width * p.count <= b.len(),
        forall|e: int|
            0 <= e < ones.len() ==> cell_at(b, row_first(p, i) + p.width * e, #[trigger] ones[e])
                && t[e] == cell_number(ones[e]),
    ensures
        row_numbers(cx, p, i, b, t),
{
    let (o, w) = (row_first(p, i), p.width as int);
    assert forall|e: int| #![trigger t[e]] 0 <= e < p.count implies (cx.decode)(
        CodecId(p.codec as nat),
        0,
        seq![b.subrange(o + w * e, o + w * e + w)],
    ) == Scalar::Finite(t[e]) by {
        let (at, one) = (o + w * e, ones[e]);
        assert(cell_at(b, at, one));
        lemma_number_in(e, w, p.count as int);
        lemma_mul_is_commutative(w, p.count as int);
        let c = b.subrange(at, at + w);
        let four = if one {
            seq![0u8, 0, 0x80, 0x3f]
        } else {
            seq![0u8, 0, 0, 0]
        };
        assert(c =~= four);
        lemma_f32_of(Seq::empty(), c, one);
    }
}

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
    let (p, s, ones) = (
        table_place(b),
        Seq::new(16, |o: int| table_byte(o as nat)),
        seq![false, true, true, false],
    );
    assert(row_first(p, i) == 0) by {
        lemma_mul_basics(i);
    }
    lemma_row_length(p, 4, 4, 16);
    assert forall|e: int| 0 <= e < ones.len() implies cell_at(
        s,
        row_first(p, i) + p.width * e,
        #[trigger] ones[e],
    ) && table_numbers()[e] == cell_number(ones[e]) by {
        lemma_times(p.width as int, 4, e);
        assert(e == 0 || e == 1 || e == 2 || e == 3);
    }
    lemma_cell_row(cx, p, i, s, ones, table_numbers());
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
    let (p, t, ones) = (logits_place(b), logits_rows(k)[i], seq![k == 1, k != 1]);
    lemma_times(p.stride as int, 8, i);
    lemma_row_length(p, 4, 2, 8);
    assert(t.len() == 2 && t[0] == cell_number(k == 1) && t[1] == cell_number(k != 1));
    assert forall|e: int| 0 <= e < ones.len() implies cell_at(
        s,
        row_first(p, i) + p.width * e,
        #[trigger] ones[e],
    ) && t[e] == cell_number(ones[e]) by {
        lemma_times(p.width as int, 4, e);
        assert(e == 0 || e == 1);
    }
    lemma_cell_row(cx, p, i, s, ones, t);
}

} // verus!
