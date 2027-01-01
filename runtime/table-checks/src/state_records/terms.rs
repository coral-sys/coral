//! **The value of a term of a few words**, each word with its factor: lemmas over the terms alone,
//! in a module of their own so that their context holds nothing of the tables.
use super::*;

verus! {

/// The value of a term: a number and the difference of two words.
pub(super) proof fn lemma_two_words_term(
    m: Mem,
    args: Args,
    b: int,
    c: int,
    w: (Word, Word),
    x: (int, int),
)
    requires
        word_value(m, args, row_at(b), w.0) == Some(x.0) && word_value(m, args, row_at(b), w.1)
            == Some(x.1),
    ensures
        eval_affine(
            m,
            args,
            row_at(b),
            Affine { linear: number(c), words: seq![(1int, w.0), (-1int, w.1)] },
        ) == Some(c + x.0 - x.1),
{
    let ws = seq![(1int, w.0), (-1int, w.1)];
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 3);
    assert(ws.len() == 2 && ws[0] == (1int, w.0) && ws[1] == (-1int, w.1));
}

/// The value of a term: a number and three words, each with its factor.
pub(super) proof fn lemma_three_words_term(
    m: Mem,
    args: Args,
    b: int,
    c: int,
    by: (int, int, int),
    w: (Word, Word, Word),
    x: (int, int, int),
)
    requires
        word_value(m, args, row_at(b), w.0) == Some(x.0) && word_value(m, args, row_at(b), w.1)
            == Some(x.1) && word_value(m, args, row_at(b), w.2) == Some(x.2),
    ensures
        eval_affine(
            m,
            args,
            row_at(b),
            Affine { linear: number(c), words: seq![(by.0, w.0), (by.1, w.1), (by.2, w.2)] },
        ) == Some(c + by.0 * x.0 + by.1 * x.1 + by.2 * x.2),
{
    let ws = seq![(by.0, w.0), (by.1, w.1), (by.2, w.2)];
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 4);
    assert(ws.len() == 3 && ws[0] == (by.0, w.0) && ws[1] == (by.1, w.1) && ws[2] == (by.2, w.2));
}

/// The value of a term: a number and one word, `by` times.
pub(super) proof fn lemma_one_word_term(
    m: Mem,
    args: Args,
    b: int,
    c: int,
    by: int,
    w: Word,
    x: int,
)
    requires
        word_value(m, args, row_at(b), w) == Some(x),
    ensures
        eval_affine(m, args, row_at(b), Affine { linear: number(c), words: seq![(by, w)] }) == Some(
            c + by * x,
        ),
{
    let ws = seq![(by, w)];
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 2);
    assert(ws.len() == 1 && ws[0] == (by, w));
}

} // verus!
