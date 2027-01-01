//! **Which entries of its text a row of DeepSeek-V4 reads**: the best of the scores of all its
//! parts (`chosen`), as `coral/choice-by-scores` says it. The rows are shared out: a chip has the
//! scores of whole texts, but only for its own rows, and cuts those alone
//! (`ModuleBuilder::front`). Then every chip gets the choice of all rows. How the scores come to
//! the chip that has the row is in [`super::lists`].
//!
//! **The choice stands as one truth an entry**, in the text's own order, 32 in a word: so no entry
//! can be taken twice, and a reader opens the words of the pages that it reads ([`opened`]). No
//! list of names is made.
use crate::builder::{same_shape, ModuleBuilder};
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::proofs::{choice_at_home::*, fronts::lines::*, truth_words::*};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::lengths;
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::lemma_fundamental_div_mod, mul::lemma_mul_is_commutative};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
mod tests;

verus! {

/// How many truths a word has, which is how many entries a page has.
const WORD: u64 = 32;

/// How the entries of a text are chosen from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Taken {
    /// How many a row takes at the most.
    pub most: u64,
    /// Into how many parts a text is cut, one for each chip: page `k` is of part `k mod parts`.
    pub parts: u64,
}

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "choice-by-scores", why })
}

/// **The best entries of each row**, `[rows of all chips, pages of a text]` in u32: bit `i` of word
/// `p` says that entry `i` of page `p` is taken, and all chips have the same. `score` are the
/// scores of the chip's own rows, `[own rows, places of all parts]` in f32, the parts one behind
/// the other, and `seen` says which of them there are.
///
/// Those with the highest scores are taken, `take.most` or all that there are; of equal scores the
/// lower part's, and in a part the lower entry. A score that is no number goes before all others,
/// so that its row reads what is no number and is none.
///
/// # Errors
/// Parts that are no whole pages of 32, or that are not the chips.
pub(crate) fn chosen(b: &mut ModuleBuilder, score: Val, seen: Val, take: Taken) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let shape = old(b).type_of(score).shape;
            let (own, places, parts) = (shape[0], shape[1], take.parts);
            let pages = (places as int / 32 / parts as int) as u64;
            old(b).wf() ==> (r matches Ok(v) ==> {
                &&& parts == old(b).on() && pages * parts * 32 == places
                &&& parts > 1 ==> final(b).has_as(
                    v,
                    long_of(Element::U32, (own * parts) as u64, (pages * parts) as u64),
                    rows_by_page(
                        words_by(
                            cut_at_home(
                                (old(b).m(score), old(b).m(seen)),
                                (own, places),
                                take.most as int,
                            ),
                            own,
                            (places / 32) as u64,
                        ),
                        (own, pages),
                        parts,
                    ),
                )
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(score) || !b.knows(seen) {
        return refuse("a value that the module does not have");
    }
    let shape = slice_to_vec(b.shape(score));
    if shape.len() != 2 || !same_shape(b.shape(seen), &shape)
        || !matches!(
        b.element(score),
        Element::F32
    ) {
        return refuse("not a score in f32 and a truth for each row and place");
    }
    if take.most == 0 || take.most > i32::MAX as u64 {
        return refuse("no entry to take, or more than an i32 counts");
    }
    let ghost (was, right) = (*b, b.wf());
    let ghost (own, places) = (shape[0], shape[1]);
    proof {
        assert(right ==> b.type_of(score).shape =~= seq![own, places]);
        assert(shape@ =~= seq![own, places] && [shape[0]]@ =~= seq![own]);
    }
    let bits = b.bits_as(score, Element::U32)?;
    let key = b.rank_key(score, bits, true)?;
    let one = b.constant(Number::Int(1), Element::I32, &shape)?;
    let most = b.constant(Number::Int(take.most as i64), Element::I32, &[shape[0]])?;
    let on = b.front(key, 32, seen, one, most)?;
    assert(right ==> b.m(on) == cut_at_home(
        (was.m(score), was.m(seen)),
        (own, places),
        take.most as int,
    ));
    laid_by_page(b, on, take.parts)
}

/// The truths of the chip's own rows, `[own rows, places of all parts]`, as words in the text's
/// order, those of all rows on every chip: page `k` of part `d` is page `k * parts + d`.
fn laid_by_page(b: &mut ModuleBuilder, on: Val, parts: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let shape = old(b).type_of(on).shape;
            let (own, places) = (shape[0], shape[1]);
            let pages = (places as int / 32 / parts as int) as u64;
            old(b).wf() && old(b).has(on) && old(b).type_of(on).element is Bool ==> (r matches Ok(v)
                ==> {
                &&& shape.len() == 2 && parts == old(b).on() && pages * parts * 32 == places
                &&& parts > 1 ==> final(b).has_as(
                    v,
                    long_of(Element::U32, (own * parts) as u64, (pages * parts) as u64),
                    rows_by_page(
                        words_by(old(b).m(on), own, (places / 32) as u64),
                        (own, pages),
                        parts,
                    ),
                )
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost right = b.has(on) && b.type_of(on).element is Bool;
    let words = in_words(b, on)?;
    let shape = slice_to_vec(b.shape(words));
    if shape.len() != 2 || parts == 0 || parts != b.chips() || !shape[1].is_multiple_of(parts) {
        return refuse("parts that are no whole pages of 32 entries, or not the chips");
    }
    let (own, all) = (shape[0], shape[1]);
    proof {
        let (pages, n) = ((all / parts) as u64, parts as int);
        lemma_fundamental_div_mod(all as int, n);
        lemma_mul_is_commutative(n, pages as int);
        assert(all == pages * parts);
        assert(shape@ =~= seq![own, all] && [own, all]@ =~= seq![own, all]);
        assert([own, parts, pages]@ =~= seq![own, parts, pages]);
        assert([0usize, 2usize, 1usize]@ =~= seq![0usize, 2usize, 1usize]);
        assert(lengths(seq![own, parts, pages], seq![0usize, 2usize, 1usize]) =~= seq![
            own,
            pages,
            parts,
        ]);
        assert(seq![own, parts, pages].len() != seq![own, all].len());
        assert(seq![own, all].update(0, (own * parts) as u64) =~= seq![(own * parts) as u64, all]);
    }
    let words = b.reshape(words, &[own, parts, all / parts])?;
    let words = b.transpose(words, &[0, 2, 1])?;
    let words = b.reshape(words, &[own, all])?;
    b.all_gather(words, Cut { axis: 0, parts })
}

/// Truths `[rows, places]`, 32 in a word, the first of them the lowest bit.
fn in_words(b: &mut ModuleBuilder, on: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let shape = old(b).type_of(on).shape;
            let (rows, pages) = (shape[0], (shape[1] / 32) as u64);
            old(b).wf() && old(b).has(on) && old(b).type_of(on).element is Bool ==> (r matches Ok(v)
                ==> {
                &&& shape.len() == 2 && shape[1] == pages * 32
                &&& final(b).has_as(
                    v,
                    long_of(Element::U32, rows, pages),
                    words_by(old(b).m(on), rows, pages),
                )
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(on));
    if shape.len() != 2 || !shape[1].is_multiple_of(WORD) {
        return refuse("no whole pages of 32 entries");
    }
    let each = [shape[0], shape[1] / WORD, WORD];
    proof {
        let (rows, pages) = (shape[0], (shape[1] / 32) as u64);
        assert(shape[1] == pages * 32);
        assert(b.wf() && b.has(on) ==> b.type_of(on).shape =~= seq![rows, (pages * 32) as u64]);
        assert(each@ =~= seq![rows, pages, 32u64] && [2usize]@ =~= seq![2usize]);
        assert(each@.len() != seq![rows, (pages * 32) as u64].len());
        lemma_two_left(rows, pages, 32);
    }
    let on = b.reshape(on, &each)?;
    let worth = bit_of_each(b, &each)?;
    let nothing = b.constant(Number::Int(0), Element::U32, &each)?;
    let worth = b.select(on, worth, nothing)?;
    b.reduce(Fold::Add, worth, &[2])
}

/// `2^i` at place `i` of the last of three dimensions, which is 32 long.
fn bit_of_each(b: &mut ModuleBuilder, shape: &[u64]) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && shape@ == seq![shape@[0], shape@[1], 32u64] ==> (r matches Ok(v)
            ==> final(b).has_as(
            v,
            deep_of(Element::U32, shape@[0], shape@[1], 32),
            bits_by(shape@[0], shape@[1]),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        assert([WORD]@ =~= seq![32u64] && [2usize]@ =~= seq![2usize]);
    }
    let highest = b.constant(Number::Int(0x8000_0000), Element::U32, &[WORD])?;
    let last = b.constant(Number::Int(WORD as i64 - 1), Element::U32, &[WORD])?;
    let place = b.iota(Element::U32, &[WORD], 0)?;
    let down = b.binary(BinaryOperation::Subtract, last, place)?;
    let bit = b.binary(BinaryOperation::ShiftRightLogical, highest, down)?;
    b.broadcast(bit, shape, &[2])
}

/// The truths of `words`, `[rows, pages]` in u32, one for each entry: `[rows, pages * 32]`. A
/// reader gives the words of the pages that it reads.
///
/// # Errors
/// Words that are no such rows.
pub fn opened(b: &mut ModuleBuilder, words: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let shape = old(b).type_of(words).shape;
            let (rows, pages) = (shape[0], shape[1]);
            old(b).wf() ==> (r matches Ok(v) ==> {
                &&& old(b).has(words) && pages * 32 <= u64::MAX
                &&& old(b).type_of(words) == (Ty {
                    element: Element::U32,
                    shape: seq![rows, pages],
                })
                &&& final(b).has_as(
                    v,
                    (Ty { element: Element::Bool, shape: seq![rows, (pages * 32) as u64] }),
                    opened_by(old(b).m(words), rows, pages),
                )
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(words) {
        return refuse("a value that the module does not have");
    }
    let shape = slice_to_vec(b.shape(words));
    if shape.len() != 2 || !matches!(b.element(words), Element::U32) {
        return refuse("no rows of words");
    }
    let (rows, pages) = (shape[0], shape[1]);
    let entries = match pages.checked_mul(WORD) {
        Some(entries) => entries,
        None => return refuse("more entries than there are numbers"),
    };
    let each = [rows, pages, WORD];
    proof {
        assert(b.wf() ==> b.type_of(words).shape =~= seq![rows, pages]);
        assert(each@ =~= seq![rows, pages, 32u64] && [0usize, 1usize]@ =~= seq![0usize, 1usize]);
        assert([rows, entries]@ =~= seq![rows, (pages * 32) as u64]);
        assert(each@.len() != seq![rows, entries].len());
    }
    let words = b.broadcast(words, &each, &[0, 1])?;
    let bit = bit_of_each(b, &each)?;
    let its = b.binary(BinaryOperation::And, words, bit)?;
    let nothing = b.constant(Number::Int(0), Element::U32, &each)?;
    let on = b.compare(Order::Ne, its, nothing)?;
    b.reshape(on, &[rows, entries])
}

} // verus!
