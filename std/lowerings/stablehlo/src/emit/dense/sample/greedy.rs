//! `coral/sample` where every request asks for temperature 0: the first of a row's largest logits.
//!
//! The weights, the cuts and the random numbers fall away, and no chip needs a whole row. Each
//! finds the largest logit of its own words, and one candidate a chip crosses.
use super::{first_of_largest, given, is, not_finite, refuse, with, MOST_TOKENS};
#[cfg(verus_keep_ghost)]
use crate::builder::pressed::all_between;
use crate::builder::ModuleBuilder;
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    chosen::{is_chosen, is_chosen_unread, lemma_first_is_chosen},
    elements::{lemma_converted, lemma_same},
    greedy::*,
    greedy_parts::*,
    norm::lemma_one_line_left,
    rows::typed_as,
    shared_rows::{between_on, one_for_all, lemma_first_given, lemma_given_between},
};
use crate::why::EmitError;
use vstd::prelude::*;

verus! {

/// The token of each row, `[rows, 1]`, from this chip's part of the logits:
/// `[rows, vocab / parts]`, cut by words into `parts`. One part is the whole row. -2: a logit is
/// not finite.
///
/// Of equal logits the lowest word is taken, on whatever chips they stand.
///
/// **Whatever comes in, the token is from -2 to below the vocabulary**; and of a row of numbers it
/// is the first of the largest logits, over all parts.
///
/// # Errors
/// Logits of another form.
pub(crate) fn token(b: &mut ModuleBuilder, logits: Val, parts: u64, vocab: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(logits);
            let (rows, own) = (of.shape[0], of.shape[1]);
            let (out, x) = (final(b).m(v), old(b).m(logits));
            &&& old(b).has(logits) && float_format(of.element) && of.shape.len() == 2
            &&& parts > 0 && own * parts == vocab && 1 <= vocab <= i32::MAX
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I64,
                shape: seq![rows, 1],
            })
            &&& all_between(out, -2, vocab - 1)
            &&& parts == 1 ==> first_of_rows(out, x, rows, vocab)
            &&& parts > 1 && old(b).on() == parts ==> first_of_parts(out, x, (parts, rows, own))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(logits) || b.shape(logits).len() != 2 {
        return refuse("sample", "no part of a row of logits");
    }
    let element = b.element(logits);
    match element {
        Element::Bf16 | Element::F32 => {},
        _ => return refuse("sample", "no part of a row of logits"),
    }
    let (rows, own) = (b.shape(logits)[0], b.shape(logits)[1]);
    if own == 0 || parts == 0 || vocab > MOST_TOKENS || vocab / parts != own
        || !vocab.is_multiple_of(parts) {
        return refuse("sample", "no part of a row of logits");
    }
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(vocab as int, parts as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(own as int, parts as int);
        vstd::arithmetic::mul::lemma_mul_ordering(own as int, parts as int);
    }
    let ghost given_ty = b.type_of(logits);
    let ghost x = b.m(logits);
    let wide = b.convert(logits, Element::F32)?;
    let ghost (m_wide, wide_ty) = (b.m(wide), b.type_of(wide));
    let bits = b.bits_as(wide, Element::U32)?;
    let broken = not_finite(b, bits)?;
    let (word, largest) = first_of_largest(b, wide)?;
    let ghost (m_word, m_broken, m_largest) = (b.m(word), b.m(broken), b.m(largest));
    proof {
        if old(b).wf() {
            assert(given_ty.shape =~= seq![rows, own]);
            b.lemma_typed_as(wide);
            old(b).lemma_typed_as(logits);
            lemma_one_line_left(rows, own);
            if element is F32 {
                lemma_same(x, given_ty);
            } else {
                lemma_converted(x, wide_ty);
            }
            assert(m_broken == none_by(m_wide, rows, own));
            lemma_tells_none(m_wide, rows, own);
        }
    }
    if parts == 1 {
        let r = given(b, word, broken, (rows, vocab))?;
        proof {
            if old(b).wf() {
                vstd::arithmetic::mul::lemma_mul_basics(own as int);
                assert(given_ty.shape =~= seq![given_ty.shape[0], vocab]);
                let at = lemma_which_lines(b.m(r), m_word, m_broken, rows, vocab);
                lemma_token_of_rows(b.m(r), x, (m_wide, m_word, m_broken), given_ty, vocab, at);
            }
        }
        return Ok(r);
    }
    let found = on_all_chips(b, (word, largest, broken), element, (parts, rows, own))?;
    let ghost (m_lowest, m_some) = (b.m(found.0), b.m(found.1));
    let r = given(b, found.0, found.1, (rows, vocab))?;
    proof {
        if old(b).wf() && old(b).on() == parts {
            let size = (parts, rows, own);
            let v = lemma_which_finds(m_wide, (m_lowest, m_some), element, size);
            assert((parts * own) as u64 == vocab);
            let at = lemma_which_lines(b.m(r), m_lowest, m_some, rows, vocab);
            assert(b.m(r) == given_lines(
                lowest_word(v, given_ty.element, size),
                some_broken(v.broken, rows, parts),
                at,
                rows,
                (parts * own) as u64,
            ));
            lemma_token_of_parts(b.m(r), x, (m_wide, v), given_ty, size, at);
        }
    }
    Ok(r)
}

/// [`token`], and the first chip's for all, as with every choice.
///
/// # Errors
/// Logits of another form.
pub(crate) fn for_all(b: &mut ModuleBuilder, logits: Val, parts: u64, vocab: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && 0 < old(b).on() <= i32::MAX ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(logits);
            let (rows, own) = (of.shape[0], of.shape[1]);
            let (out, x) = (final(b).m(v), old(b).m(logits));
            &&& old(b).has(logits) && float_format(of.element) && of.shape.len() == 2
            &&& parts > 0 && own * parts == vocab
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I64,
                shape: seq![rows, 1],
            })
            &&& between_on(out, old(b).on() as int, -2, vocab - 1)
            &&& one_for_all(out, old(b).on() as int)
            &&& parts == 1 && old(b).on() == 1 ==> first_of_rows_on(out, x, 1, rows, vocab)
            &&& parts > 1 && old(b).on() == parts ==> first_of_parts(out, x, (parts, rows, own))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let own = token(b, logits, parts, vocab)?;
    let ghost (m_own, own_ty) = (b.m(own), b.type_of(own));
    proof {
        if old(b).wf() {
            b.lemma_typed_as(own);
        }
    }
    let r = b.given_by_the_first_chip(own)?;
    proof {
        if old(b).wf() && 0 < old(b).on() <= i32::MAX {
            let (chips, of) = (old(b).on() as int, old(b).type_of(logits));
            let (rows, n) = (of.shape[0], of.shape[1]);
            lemma_first_given(b.m(r), m_own, own_ty, chips);
            lemma_given_between(b.m(r), m_own, chips, -2, vocab - 1);
            vstd::arithmetic::mul::lemma_mul_is_commutative(n as int, parts as int);
            if parts == 1 && chips == 1 {
                lemma_given_rows(b.m(r), m_own, old(b).m(logits), rows, vocab);
            }
            if parts > 1 && chips == parts {
                lemma_given_parts_first(b.m(r), m_own, old(b).m(logits), (parts, rows, n));
            }
        }
    }
    let chips = b.chips();
    if chips == parts && chips <= i32::MAX as u64 {
        let note = LoweringNote::Chosen {
            words: vec![vocab],
            rows: b.shape(r)[0],
            part: logits,
            read: None,
            value: r,
            least: -2,
            most: vocab as i64 - 1,
        };
        proof {
            let of = old(b).type_of(logits);
            let (x, size) = (old(b).m(logits), (parts, of.shape[0], of.shape[1]));
            assert(of.shape =~= seq![size.1, size.2]);
            vstd::arithmetic::mul::lemma_mul_basics(size.2 as int);
            if parts == 1 {
                old(b).lemma_typed_as(logits);
                assert forall|w: RunStart| (#[trigger] x(w)).ty.shape == seq![size.1, vocab] by {
                    reveal(typed_as);
                }
                lemma_whole_rows_are_parts(b.m(r), x, size.1, vocab);
            }
            b.lemma_typed_as(r);
            assert forall|more: (HloMeaning, HloMeaning)| #[trigger]
                is_chosen(b.m(r), x, more, size) by {
                lemma_first_is_chosen(b.m(r), x, more, size);
            }
            assert(is_chosen_unread(b.m(r), x, size)) by {
                reveal(is_chosen_unread);
            }
            reveal(LoweringNote::holds);
        }
        b.note(note);
    }
    Ok(r)
}

/// The lowest word of each row among the chips that have its largest logit, `[rows]` in i32, and
/// whether some chip has a logit that is no number. `found`: each chip's word in its own part, its
/// largest logit and its mark.
fn on_all_chips(
    b: &mut ModuleBuilder,
    found: (Val, Val, Val),
    element: Element,
    size: (u64, u64, u64),
) -> (r: Result<(Val, Val), EmitError>)
    requires
        size.0 > 1 && size.0 * size.2 <= MOST_TOKENS,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(found.0) && old(b).type_of(found.0) == (Ty {
            element: Element::I32,
            shape: seq![size.1],
        }) ==> (r matches Ok(v) ==> final(b).has(v.0) && final(b).type_of(v.0) == (Ty {
            element: Element::I32,
            shape: seq![size.1],
        })),
        old(b).wf() && old(b).on() == size.0 ==> (r matches Ok(v) ==> forall|x: HloMeaning|
            #![trigger finds_first(old(b).m(found.0), x)]
            old(b).has(found.0) && old(b).has(found.1) && old(b).has(found.2) && old(b).type_of(
                found.0,
            ) == (Ty { element: Element::I32, shape: seq![size.1] }) && old(b).type_of(found.1) == (
            Ty { element: Element::F32, shape: seq![size.1] }) && old(b).type_of(found.2) == (Ty {
                element: Element::Bool,
                shape: seq![size.1],
            }) && float_format(element) && finds_first(old(b).m(found.0), x) && has_largest(
                old(b).m(found.1),
                x,
            ) && tells_none(old(b).m(found.2), x) ==> exists|c: ChipFinds| #[trigger]
                finds(c, x, element, size.1) && final(b).m(v.0) == lowest_word(c, element, size)
                    && final(b).m(v.1) == some_broken(c.broken, size.1, size.0)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (word, largest, broken) = found;
    let (parts, rows, own) = size;
    // The word's number in the whole row.
    let part = b.part_index(parts)?;
    let before = with(b, BinaryOperation::Multiply, part, own as i64)?;
    let nowhere: [usize; 0] = [];
    let before = b.broadcast(before, &[rows], &nowhere)?;
    let in_row = b.binary(BinaryOperation::Add, word, before)?;

    let said = b.convert(largest, element)?;
    let ghost (m_said, said_ty) = (b.m(said), b.type_of(said));
    let all_largest = of_all(b, said, rows, parts)?;
    let words = of_all(b, in_row, rows, parts)?;
    let some = some_is_broken(b, broken, rows, parts)?;
    let lowest = lowest_of(b, all_largest, words, size)?;
    proof {
        assert([rows]@ =~= seq![rows]);
        assert(nowhere@ =~= Seq::<usize>::empty());
        if old(b).wf() && old(b).on() == parts && old(b).has(found.0) && old(b).has(found.1) && old(
            b,
        ).has(found.2) && old(b).type_of(found.1) == (Ty {
            element: Element::F32,
            shape: seq![rows],
        }) && old(b).type_of(found.0) == (Ty { element: Element::I32, shape: seq![rows] }) && old(
            b,
        ).type_of(found.2) == (Ty { element: Element::Bool, shape: seq![rows] }) && float_format(
            element,
        ) {
            vstd::arithmetic::div_mod::lemma_div_by_self(parts as int);
            old(b).lemma_typed_as(word);
            old(b).lemma_typed_as(largest);
            old(b).lemma_typed_as(broken);
            b.lemma_typed_as(said);
            if element is F32 {
                lemma_same(old(b).m(largest), old(b).type_of(largest));
            } else {
                lemma_converted(old(b).m(largest), said_ty);
            }
            let c = ChipFinds {
                word: old(b).m(word),
                largest: old(b).m(largest),
                said: m_said,
                broken: old(b).m(broken),
            };
            assert(b.m(lowest) == lowest_word(c, element, size));
            assert(b.m(some) == some_broken(c.broken, rows, parts));
            assert forall|x: HloMeaning|
                #![trigger finds_first(old(b).m(found.0), x)]
                old(b).type_of(found.0) == (Ty { element: Element::I32, shape: seq![rows] }) && old(
                    b,
                ).type_of(found.2) == (Ty { element: Element::Bool, shape: seq![rows] })
                    && finds_first(old(b).m(found.0), x) && has_largest(old(b).m(found.1), x)
                    && tells_none(old(b).m(found.2), x) implies exists|c: ChipFinds| #[trigger]
                finds(c, x, element, size.1) && b.m(lowest) == lowest_word(c, element, size) && b.m(
                    some,
                ) == some_broken(c.broken, size.1, size.0) by {
                assert(finds(c, x, element, rows));
            }
        }
    }
    Ok((lowest, some))
}

/// Whether some chip has a logit that is no number, `[rows]`: `broken` is each chip's mark.
fn some_is_broken(b: &mut ModuleBuilder, broken: Val, rows: u64, parts: u64) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        parts > 1,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(broken) && old(b).type_of(broken) == (Ty {
            element: Element::Bool,
            shape: seq![rows],
        }) ==> (r matches Ok(v) ==> final(b).has(v) && final(b).m(v) == some_broken(
            old(b).m(broken),
            rows,
            parts,
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let marks = b.convert(broken, Element::I32)?;
    let marks = of_all(b, marks, rows, parts)?;
    let marks = b.reduce(Fold::Maximum, marks, &[1])?;
    let some = is(b, marks, Order::Eq, 1)?;
    proof {
        assert([1usize]@ =~= seq![1usize]);
        lemma_one_line_left(rows, parts);
    }
    Ok(some)
}

/// The lowest of the `words` whose chips have the row's largest logit, `[rows]` in i32: `largest`
/// and `words` have what each chip found, `[rows, parts]`.
fn lowest_of(b: &mut ModuleBuilder, largest: Val, words: Val, size: (u64, u64, u64)) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        size.0 * size.2 <= MOST_TOKENS,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has(v) && final(b).type_of(v) == (Ty {
            element: Element::I32,
            shape: seq![size.1],
        })),
        old(b).wf() && old(b).has(largest) && old(b).has(words) && old(b).type_of(largest).shape
            == seq![size.1, size.0] ==> (r matches Ok(v) ==> final(b).m(v) == lowest_by(
            old(b).m(largest),
            old(b).m(words),
            old(b).type_of(largest).element,
            size,
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (parts, rows, own) = size;
    let most = b.reduce(Fold::Maximum, largest, &[1])?;
    let most = b.broadcast(most, &[rows, parts], &[0])?;
    let is_largest = b.compare(Order::Eq, largest, most)?;
    let behind = b.constant(Number::Int((parts * own) as i64), Element::I32, &[rows, parts])?;
    let kept = b.select(is_largest, words, behind)?;
    let lowest = b.reduce(Fold::Minimum, kept, &[1])?;
    proof {
        assert([1usize]@ =~= seq![1usize] && [0usize]@ =~= seq![0usize]);
        assert([rows, parts]@ =~= seq![rows, parts]);
        lemma_one_line_left(rows, parts);
    }
    Ok(lowest)
}

/// `x`, `[rows]`, of all chips beside each other: `[rows, parts]`.
fn of_all(b: &mut ModuleBuilder, x: Val, rows: u64, parts: u64) -> (r: Result<Val, EmitError>)
    requires
        parts > 1,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x).shape == seq![rows] ==> (r matches Ok(v)
            ==> {
            let e = old(b).type_of(x).element;
            final(b).has_as(
                v,
                Ty { element: e, shape: seq![rows, parts] },
                beside(old(b).m(x), e, rows, parts),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let one = b.reshape(x, &[rows, 1])?;
    let r = b.all_gather(one, Cut { axis: 1, parts })?;
    proof {
        assert([rows, 1]@ =~= seq![rows, 1]);
        assert(seq![rows].len() != seq![rows, 1u64].len());
        assert(seq![rows, 1u64].update(1, parts) =~= seq![rows, parts]);
        assert(1 * parts == parts);
    }
    Ok(r)
}

} // verus!
