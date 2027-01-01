//! **A table of 64-bit numbers that lies as pairs of 32-bit words, the low word first**
//! (`low_words`). A chip has no integers of 64 bits, so such a table comes as an array of i32 whose
//! last length is twice the contract's: number `i` of a row lies in the elements `2i` and `2i + 1`.
//! The number is the low word's where the high word is 0 and the low one is not negative; any other
//! pair is no number here. Both halves of the proof speak of this one definition: the port's check
//! says that it is what the contract reads, and the look-up's note that its rows are what the
//! program takes.
//!
//! The program takes the rows of the array first, whole pairs, and then the low word of each pair
//! (`low_of`). It never looks at a high word: where one is not 0 the contract has no number in its
//! table, and then the operator has no value that anyone is owed. What the program has there all
//! the same is the low word (`takes_low_words`): an integer, by which a list over all rows of a
//! step stays in order.
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{indices::*, lookup::*, norm::rows_of, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_digits;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::Lookup;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_associative, lemma_mul_is_distributive_add};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The numbers of such a table
/// Where word `k` of the number at `i` lies: 0 is the low one, 1 the high one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn word_at(i: HloIndex, k: int) -> HloIndex {
    i.update(i.len() - 1, 2 * i.last() + k)
}

/// The number of two words: the low one's where the high one is 0 and it is not negative.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn number_of_words(low: HloNum, high: HloNum) -> HloNum {
    if high == HloNum::Int(0) && low is Int && low->Int_0 >= 0 {
        low
    } else {
        HloNum::Unknown
    }
}

/// **The numbers that the pairs of `x` are**, half as many along the last dimension.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn low_words(x: HloMeaning) -> HloMeaning {
    |w: RunStart|
        {
            let (v, last) = (x(w), x(w).ty.shape.len() - 1);
            HloValue {
                ty: Ty {
                    element: v.ty.element,
                    shape: v.ty.shape.update(last, (v.ty.shape[last] / 2) as u64),
                },
                at: |c: int, i: HloIndex|
                    number_of_words((v.at)(c, word_at(i, 0)), (v.at)(c, word_at(i, 1))),
            }
        }
}

/// A table of two dimensions: element `[n, q]` is the pair at `[n, 2q]` and `[n, 2q + 1]`.
pub(crate) proof fn lemma_low_cell(x: HloMeaning, w: RunStart, c: int, n: int, q: int)
    ensures
        cell(low_words(x)(w), c, n, q) == number_of_words(
            cell(x(w), c, n, 2 * q),
            cell(x(w), c, n, 2 * q + 1),
        ),
{
    assert(word_at(seq![n, q], 0) =~= seq![n, 2 * q]);
    assert(word_at(seq![n, q], 1) =~= seq![n, 2 * q + 1]);
}

/// Its type.
pub(crate) proof fn lemma_low_typed(x: HloMeaning, e: Element, rows: u64, width: u64, twice: u64)
    requires
        typed_as(x, Ty { element: e, shape: seq![rows, twice] }) && twice == 2 * width,
    ensures
        typed_as(low_words(x), Ty { element: e, shape: seq![rows, width] }),
{
    reveal(typed_as);
    assert forall|w: RunStart|
        (#[trigger] low_words(x)(w)).ty == (Ty { element: e, shape: seq![rows, width] }) by {
        assert(x(w).ty == (Ty { element: e, shape: seq![rows, twice] }));
        assert(low_words(x)(w).ty.shape =~= seq![rows, width]);
    }
}

// ---------------------------------------------------------------- The low word of each pair
/// The low words of rows of `length` pairs: as pairs, the first of each, as rows.
pub(crate) open spec fn low_of(x: HloMeaning, e: Element, rows: u64, length: u64) -> HloMeaning {
    let pairs = means::reshape(x, Ty { element: e, shape: seq![rows, length, 2u64] });
    let low = means::slice(
        sliced_from(3, 2, 0),
        pairs,
        Ty { element: e, shape: seq![rows, length, 1u64] },
    );
    means::reshape(low, Ty { element: e, shape: seq![rows, length] })
}

/// The place of the first of `n` at `[i, e]`, and back where there is one.
proof fn lemma_first_of(rows: u64, length: u64, n: u64, i: int, e: int)
    requires
        0 <= i < rows && 0 <= e < length,
    ensures
        flat(seq![rows, length, n], seq![i, e, 0]) == (i * length + e) * n,
        unflat(seq![rows, length, 1u64], i * length + e) == seq![i, e, 0],
{
    let (s, one) = (seq![rows, length, n], seq![rows, length, 1u64]);
    lemma_two(rows, length, i, e);
    assert(s.drop_last() =~= seq![rows, length]);
    assert(one.drop_last() =~= seq![rows, length]);
    assert(seq![i, e, 0].drop_last() =~= seq![i, e]);
    let k = i * length + e;
    assert(k / 1 == k && k % 1 == 0);
    assert(unflat(one, k) =~= seq![i, e, 0]);
}

/// **Element `e` of row `i` is the element at `2e` of that row of pairs.**
proof fn lemma_low_of(
    x: HloMeaning,
    (e, rows, length, twice): (Element, u64, u64, u64),
    (w, c): (RunStart, int),
    (i, k): (int, int),
)
    requires
        typed_as(x, Ty { element: e, shape: seq![rows, twice] }),
        !float_format(e) && twice == 2 * length,
        0 <= i < rows && 0 <= k < length,
    ensures
        cell(low_of(x, e, rows, length)(w), c, i, k) == cell(x(w), c, i, 2 * k),
{
    let pairs = means::reshape(x, Ty { element: e, shape: seq![rows, length, 2u64] });
    let from = sliced_from(3, 2, 0);
    let low = means::slice(from, pairs, Ty { element: e, shape: seq![rows, length, 1u64] });
    let at = seq![i, k, 0];
    lemma_two(rows, length, i, k);
    lemma_two(rows, twice, i, 2 * k);
    lemma_first_of(rows, length, 2, i, k);
    assert((i * length + k) * 2 == i * twice + 2 * k) by {
        lemma_mul_is_associative(i, length as int, 2);
    }
    assert(x(w).ty.shape == seq![rows, twice]) by {
        reveal(typed_as);
    }
    assert((low(w).at)(c, at) == (pairs(w).at)(c, at)) by {
        assert(Seq::new(at.len(), |d: int| at[d] + from[d]) =~= at);
    }
}

// ---------------------------------------------------------------- The look-up
/// The values of a look-up in such a table, in their order.
pub ghost struct LowValues {
    /// The rows of numbers.
    pub numbers: HloMeaning,
    /// The table, in words.
    pub table: HloMeaning,
    /// The rows that the numbers name, in words.
    pub found: HloMeaning,
}

/// The place of the low word of number `q` of place `p`.
proof fn lemma_low_place(places: u64, width: u64, p: int, q: int)
    requires
        0 <= p < places && 0 <= q < width,
    ensures
        0 <= p * width + q < places * width,
        p * (2 * width) + 2 * q == 2 * (p * width + q),
{
    lemma_digits(p as nat, places as nat, q as nat, width as nat);
    lemma_mul_is_associative(p, width as int, 2);
}

/// Of a table whose numbers are all known, each low word is the number.
proof fn lemma_low_looked_up(
    v: LowValues,
    s: LookupSizes,
    (twice, length): (u64, u64),
    of: (RunStart, int, int),
)
    requires
        looks_up(v.found, v.numbers, v.table, LookupSizes { width: twice, ..s }),
        typed_as(v.table, Ty { element: Element::I32, shape: seq![s.entries, twice] }),
        typed_as(v.found, Ty { element: Element::I32, shape: seq![s.rows, (2 * length) as u64] }),
        twice == 2 * s.width && length == s.places * s.width && 2 * length <= u64::MAX,
        0 <= of.1 < of.0.chips && 0 <= of.2 < s.rows,
        is_flat(low_words(v.table)(of.0), of.1),
    ensures
        looks_up_at(
            (v.numbers, low_words(v.table), low_of(v.found, Element::I32, s.rows, length)),
            s,
            of,
        ),
{
    let (w, c, i) = of;
    let (words, out) = (low_words(v.table), low_of(v.found, Element::I32, s.rows, length));
    reveal(looks_up_at);
    lemma_low_typed(v.table, Element::I32, s.entries, s.width, twice);
    assert(words(w).ty == (Ty { element: Element::I32, shape: seq![s.entries, s.width] }) && (
    v.table)(w).ty.element is I32 && (v.found)(w).ty.element is I32) by {
        reveal(typed_as);
    }
    assert forall|p: int, q: int|
        #![trigger cell(out(w), c, i, p * s.width + q), cell((v.numbers)(w), c, i, p)]
        0 <= p < s.places && 0 <= q < s.width && cell((v.numbers)(w), c, i, p) is Int implies cell(
        out(w),
        c,
        i,
        p * s.width + q,
    ) == entry_or_zero(words(w), c, s.entries as int, cell((v.numbers)(w), c, i, p)->Int_0, q) by {
        let n = cell((v.numbers)(w), c, i, p)->Int_0;
        lemma_low_place(s.places, s.width, p, q);
        lemma_low_of(
            v.found,
            (Element::I32, s.rows, length, (2 * length) as u64),
            (w, c),
            (i, p * s.width + q),
        );
        assert(cell((v.found)(w), c, i, p * twice + 2 * q) == entry_or_zero(
            (v.table)(w),
            c,
            s.entries as int,
            n,
            2 * q,
        )) by {
            reveal(looks_up);
            let wide = LookupSizes { width: twice, ..s };
            assert(0 <= 2 * q < wide.width);
        }
        if 0 <= n < s.entries {
            lemma_two(s.entries, s.width, n, q);
            lemma_low_cell(v.table, w, c, n, q);
            assert(is_known(
                Element::I32,
                (words(w).at)(c, unflat(words(w).ty.shape, n * s.width + q)),
            )) by {
                reveal(is_flat);
            }
        }
    }
}

/// **The low words of the rows that the numbers name are `coral/lookup` in the table of the
/// numbers** that its pairs of words are: of a table that has a number everywhere, which is all
/// that the operator is asked of.
pub(crate) proof fn lemma_lookup_in_words(
    v: LowValues,
    s: LookupSizes,
    (twice, length): (u64, u64),
    to: Ty,
)
    requires
        looks_up(v.found, v.numbers, v.table, LookupSizes { width: twice, ..s }),
        typed_as(v.numbers, to) && to.shape == seq![s.rows, s.places] && !float_format(to.element),
        typed_as(v.table, Ty { element: Element::I32, shape: seq![s.entries, twice] }),
        typed_as(v.found, Ty { element: Element::I32, shape: seq![s.rows, (2 * length) as u64] }),
        twice == 2 * s.width && length == s.places * s.width && 2 * length <= u64::MAX,
    ensures
        lowers::<Lookup>(
            seq![s.places as nat, s.entries as nat, s.width as nat],
            s.rows as int,
            seq![OperandMeaning::Rows(v.numbers), OperandMeaning::Flat(low_words(v.table))],
            low_of(v.found, Element::I32, s.rows, length),
        ),
{
    reveal(tensors_at);
    let (words, out) = (low_words(v.table), low_of(v.found, Element::I32, s.rows, length));
    let xs = seq![OperandMeaning::Rows(v.numbers), OperandMeaning::Flat(words)];
    let ws = seq![s.places as nat, s.entries as nat, s.width as nat];
    let of_table = Ty { element: Element::I32, shape: seq![s.entries, s.width] };
    reveal(lowers);
    lemma_low_typed(v.table, Element::I32, s.entries, s.width, twice);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < s.rows implies #[trigger] lowers_at::<Lookup>(
        ws,
        xs,
        out,
        w,
        c,
        i,
    ) by {
        if all_known(xs, w, c, i) {
            assert(is_flat(words(w), c)) by {
                reveal(all_known);
                reveal(tensor_of);
                assert(tensor_of(xs[1], w, c, i) is Some);
            }
            lemma_low_looked_up(v, s, (twice, length), (w, c, i));
            assert((v.numbers)(w).ty == to && words(w).ty == of_table) by {
                reveal(typed_as);
            }
            assert(out(w).ty.shape == rows_of(s.rows, s.places, s.width));
            lemma_lookup_at(ws, s, (v.numbers, words, out), (to, of_table), (w, c, i));
        } else {
            reveal(lowers_at);
        }
    }
}

/// **Each number of `out` is the low word of the pair that the numbers name, whatever the table
/// has**: for every row whose number names one of the table's, and if another row of the table has
/// no number, or this one. So it is an integer wherever the array has one.
#[verifier::opaque]
pub open spec fn takes_low_words(
    out: HloMeaning,
    numbers: HloMeaning,
    table: HloMeaning,
    s: LookupSizes,
) -> bool {
    forall|w: RunStart, c: int, i: int, p: int, q: int|
        #![trigger cell(out(w), c, i, p * s.width + q), cell(numbers(w), c, i, p)]
        0 <= c < w.chips && 0 <= i < s.rows && 0 <= p < s.places && 0 <= q < s.width && cell(
            numbers(w),
            c,
            i,
            p,
        ) is Int && 0 <= cell(numbers(w), c, i, p)->Int_0 < s.entries ==> cell(
            out(w),
            c,
            i,
            p * s.width + q,
        ) == cell(table(w), c, cell(numbers(w), c, i, p)->Int_0, 2 * q)
}

/// The text takes them so.
pub(crate) proof fn lemma_takes_low_words(v: LowValues, s: LookupSizes, (twice, length): (u64, u64))
    requires
        looks_up(v.found, v.numbers, v.table, LookupSizes { width: twice, ..s }),
        typed_as(v.found, Ty { element: Element::I32, shape: seq![s.rows, (2 * length) as u64] }),
        twice == 2 * s.width && length == s.places * s.width && 2 * length <= u64::MAX,
    ensures
        takes_low_words(low_of(v.found, Element::I32, s.rows, length), v.numbers, v.table, s),
{
    let out = low_of(v.found, Element::I32, s.rows, length);
    reveal(takes_low_words);
    assert forall|w: RunStart, c: int, i: int, p: int, q: int|
        #![trigger cell(out(w), c, i, p * s.width + q), cell((v.numbers)(w), c, i, p)]
        0 <= c < w.chips && 0 <= i < s.rows && 0 <= p < s.places && 0 <= q < s.width && cell(
            (v.numbers)(w),
            c,
            i,
            p,
        ) is Int && 0 <= cell((v.numbers)(w), c, i, p)->Int_0 < s.entries implies cell(
        out(w),
        c,
        i,
        p * s.width + q,
    ) == cell((v.table)(w), c, cell((v.numbers)(w), c, i, p)->Int_0, 2 * q) by {
        let n = cell((v.numbers)(w), c, i, p)->Int_0;
        lemma_low_place(s.places, s.width, p, q);
        lemma_low_of(
            v.found,
            (Element::I32, s.rows, length, (2 * length) as u64),
            (w, c),
            (i, p * s.width + q),
        );
        assert((v.found)(w).ty.element is I32) by {
            reveal(typed_as);
        }
        assert(cell((v.found)(w), c, i, p * twice + 2 * q) == entry_or_zero(
            (v.table)(w),
            c,
            s.entries as int,
            n,
            2 * q,
        )) by {
            reveal(looks_up);
            let wide = LookupSizes { width: twice, ..s };
            assert(0 <= 2 * q < wide.width);
        }
    }
}

// ---------------------------------------------------------------- Examples
/// The number of a pair, and what is none: 255; the same with a high word of 1; a high word of -1;
/// a low word below 0. And the order: the other way round 7 would be 0 with a high word of 7.
proof fn pairs_and_their_neighbours()
    ensures
        ({
            let n = |low: int, high: int| number_of_words(HloNum::Int(low), HloNum::Int(high));
            &&& n(255, 0) == HloNum::Int(255) && n(0, 0) == HloNum::Int(0)
            &&& n(255, 1) is Unknown && n(255, -1) is Unknown && n(-1, 0) is Unknown
            &&& n(0, 7) is Unknown
        }),
{
}

} // verus!
