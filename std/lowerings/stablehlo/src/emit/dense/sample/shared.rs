//! A choice whose rows the chips share. A token's choice costs more memory than a layer does. Where
//! each chip has a part of every row's logits, an exchange gives it the whole logits of a part of
//! the rows instead, and it chooses for those alone.
use super::super::super::OperatorInput;
use super::{refuse, sample};
use crate::builder::ModuleBuilder;
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
use crate::ir::Val;
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    chosen::{lemma_shared_is_chosen, lemma_shared_is_drawn},
    drawn::draws,
    rows::{lowers, OperandMeaning},
    shared_rows::*,
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::Sample;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// `coral/sample` for `rows` items, `[rows, 1]`, the same on every chip. `part` is what each chip
/// has of the logits, `[rows, vocab / chips]`: put side by side in the chips' order they are the
/// rows. `more` are the settings and the position, whole on every chip, `[rows, ..]`.
///
/// Chip `c` chooses for the rows from `c * rows / chips` on, `rows / chips` of them. The tokens are
/// put together and the first chip's go to all, as with every choice.
///
/// **Each token is from -2 to below the vocabulary, whatever comes in**, and where the operator has
/// one value for the row, in greedy decoding, it is that (`chosen_of_parts`). A drawn token is one
/// that the operator accepts (`drawn_of_parts`).
///
/// # Errors
/// The chips do not divide the rows, or the inputs do not fit the words.
pub(crate) fn by_shared_rows(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    part: Val,
    more: [Val; 2],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (chips, n) = (old(b).on(), old(b).type_of(part).shape[1]);
            &&& old(b).has(part) && old(b).has(more@[0]) && old(b).has(more@[1])
            &&& words@[0] == n * chips
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I64,
                shape: seq![rows, 1],
            })
            &&& between_on(final(b).m(v), chips as int, -2, words@[0] - 1)
            &&& chosen_of_parts(
                final(b).m(v),
                old(b).m(part),
                (old(b).m(more@[0]), old(b).m(more@[1])),
                (chips, rows, n),
            )
            &&& drawn_of_parts(
                final(b).m(v),
                old(b).m(part),
                (old(b).m(more@[0]), old(b).m(more@[1])),
                (chips, rows, n),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let parts = b.chips();
    if words.len() != 1 || parts == 0 || parts > i32::MAX as u64 || !rows.is_multiple_of(parts) {
        return refuse("sample", "rows that the chips do not divide");
    }
    let own = rows / parts;
    if !b.knows(more[0]) || !b.knows(more[1]) {
        return refuse("sample", "settings or positions that are no values of the module");
    }
    if !b.knows(part) || b.shape(part).len() != 2 || b.shape(part)[0] != rows {
        return refuse("sample", "parts of the logits that are no rows");
    }
    let n = b.shape(part)[1];
    if n == 0 || n > words[0] || words[0] / parts != n || !words[0].is_multiple_of(parts) {
        return refuse("sample", "parts of the logits that do not add up to the vocabulary");
    }
    let ghost was = *b;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rows as int, parts as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(words@[0] as int, parts as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(parts as int, n as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(parts as int, own as int);
        assert(rows == parts * own && rows == own * parts && n * parts == words@[0]);
        assert(was.wf() ==> was.type_of(part).shape =~= seq![rows, n]);
    }
    let tokens = own_tokens(b, words, part, more, (rows, parts, own))?;
    let ghost v = shared_values(was, part, more, (rows, parts, own), b.m(tokens));
    let ghost to = Ty { element: Element::I64, shape: seq![rows, 1] };
    let all = b.all_gather(tokens, Cut { axis: 0, parts })?;
    let ghost m_all = b.m(all);
    proof {
        if old(b).wf() {
            // What stands here is of this one call: no later value of the builder is in it.
            assert(seq![own, 1u64][0] == own && seq![own, 1u64].update(0, rows) =~= to.shape);
            if parts == 1 {
                // One chip gathers nothing: its own rows are all of them.
                vstd::arithmetic::mul::lemma_mul_basics(own as int);
                assert(own == rows && seq![own, 1u64] =~= to.shape);
            }
            assert(b.type_of(all) == to && m_all == gathered_rows(v.tokens, to, parts));
            b.lemma_typed_as(all);
        }
    }
    let r = b.given_by_the_first_chip(all)?;
    proof {
        if old(b).wf() {
            b.lemma_typed_as(r);
            lemma_first_given(b.m(r), m_all, to, parts as int);
            assert(v.right(b.m(r)));
            v.lemma_between(b.m(r));
            v.lemma_chosen(b.m(r));
            v.lemma_drawn(b.m(r));
            let more = (was.m(more@[0]), was.m(more@[1]));
            assert(rows as int % parts as int == 0);
            lemma_shared_is_chosen(b.m(r), was.m(part), more, (parts, rows, n));
            lemma_shared_is_drawn(b.m(r), was.m(part), more, (parts, rows, n));
            reveal(LoweringNote::holds);
        }
    }
    b.note(
        LoweringNote::Chosen {
            words: slice_to_vec(words),
            rows,
            part,
            read: Some((more[0], more[1])),
            value: r,
            least: -2,
            most: words[0] as i64 - 1,
        },
    );
    Ok(r)
}

/// The values of a shared choice: `size` are all rows, the chips and the rows of one.
spec fn shared_values(
    b: ModuleBuilder,
    part: Val,
    more: [Val; 2],
    size: (u64, u64, u64),
    tokens: HloMeaning,
) -> SharedValues {
    SharedValues {
        chips: size.1,
        rows: size.0,
        own: size.2,
        n: b.type_of(part).shape[1],
        of: b.type_of(part).element,
        at: b.type_of(more@[1]).element,
        part: b.m(part),
        settings: b.m(more@[0]),
        position: b.m(more@[1]),
        tokens,
    }
}

/// The tokens that a chip chooses for its own rows, `[own, 1]`: the exchange gives it their whole
/// logits. `size` are all rows, the chips and the rows of one.
fn own_tokens(
    b: &mut ModuleBuilder,
    words: &[u64],
    part: Val,
    more: [Val; 2],
    size: (u64, u64, u64),
) -> (r: Result<Val, EmitError>)
    requires
        size.1 > 0 && words@.len() == 1,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let of = old(b).type_of(part);
            &&& old(b).wf() && size.1 == old(b).on() && size.0 == size.1 * size.2
            &&& size.1 <= i32::MAX && 0 < of.shape[1]
            &&& old(b).has(part) && old(b).has(more@[0]) && old(b).has(more@[1])
            &&& of.shape == seq![size.0, of.shape[1]] && of.shape[1] * size.1 == words@[0]
        }) ==> (r matches Ok(v) ==> {
            let s = shared_values(*old(b), part, more, size, final(b).m(v));
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I64,
                shape: seq![size.2, 1],
            })
            &&& words@[0] <= i32::MAX && float_format(s.of) && !float_format(s.at)
            &&& old(b).type_of(more@[0]) == (Ty { element: Element::U32, shape: seq![size.0, 7] })
            &&& old(b).type_of(more@[1]).shape == seq![size.0, 1]
            &&& s.chose()
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let parts = size.1;
    let ghost was = *b;
    let logits = b.all_to_all(part, Cut { axis: 1, parts }, 0)?;
    let ghost m_logits = b.m(logits);
    let settings = own_rows(b, more[0], size)?;
    let ghost m_settings = b.m(settings);
    let position = own_rows(b, more[1], size)?;
    let ghost m_position = b.m(position);
    let mine = [
        OperatorInput::Rows(logits),
        OperatorInput::Rows(settings),
        OperatorInput::Rows(position),
    ];
    let tokens = sample(b, words, size.2, &mine)?;
    proof {
        let of = was.type_of(part);
        if was.wf() && size.1 == was.on() && size.0 == size.1 * size.2 && size.1 <= i32::MAX && 0
            < of.shape[1] && was.has(part) && was.has(more@[0]) && was.has(more@[1]) && of.shape
            == seq![size.0, of.shape[1]] && of.shape[1] * size.1 == words@[0] {
            let (rows, own, n) = (size.0, size.2, of.shape[1]);
            vstd::arithmetic::mul::lemma_mul_is_commutative(parts as int, own as int);
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(own as int, parts as int);
            let s = shared_values(was, part, more, size, b.m(tokens));
            assert(seq![rows, n].update(0, own).update(1, words@[0]) =~= seq![own, words@[0]]);
            if parts == 1 {
                vstd::arithmetic::mul::lemma_mul_basics(own as int);
                vstd::arithmetic::mul::lemma_mul_basics(n as int);
                assert(of.shape =~= seq![own, words@[0]]);
            }
            let (ts, tp) = (was.type_of(more@[0]).shape, was.type_of(more@[1]).shape);
            assert(seq![own, ts[1]][1] == ts[1] && seq![own, 7u64][1] == 7);
            assert(seq![own, tp[1]][1] == tp[1] && seq![own, 1u64][1] == 1);
            assert(m_logits == s.logits());
            assert(m_settings == s.run(s.settings, Element::U32, 7));
            assert(m_position == s.run(s.position, s.at, 1));
            was.lemma_typed_as(part);
            was.lemma_typed_as(more@[0]);
            was.lemma_typed_as(more@[1]);
            b.lemma_typed_as(tokens);
            assert(s.n * s.chips == words@[0]);
            assert(lowers::<Sample>(
                seq![words@[0] as nat],
                own as int,
                seq![
                    OperandMeaning::Rows(s.logits()),
                    OperandMeaning::Rows(s.run(s.settings, Element::U32, 7)),
                    OperandMeaning::Rows(s.run(s.position, s.at, 1)),
                ],
                s.tokens,
            ));
            assert(draws((own, words@[0]), s.given(), s.tokens));
            assert(s.chose());
        }
    }
    Ok(tokens)
}

/// The chip's own rows of `x`, which it has whole: `size` are all rows, the parts and the rows of a
/// part.
///
/// # Errors
/// Another shape.
pub(crate) fn own_rows(b: &mut ModuleBuilder, x: Val, size: (u64, u64, u64)) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        size.1 > 0,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && size.1 == old(b).on() ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(x);
            let length = of.shape[1];
            &&& old(b).has(x) && of.shape == seq![size.0, length]
            &&& final(b).has_as(
                v,
                Ty { element: of.element, shape: seq![size.2, length] },
                run_of(
                    old(b).m(x),
                    Ty { element: of.element, shape: seq![size.1, size.2, length] },
                    Ty { element: of.element, shape: seq![size.2, length] },
                ),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, parts, own) = size;
    if !b.knows(x) || b.shape(x).len() != 2 {
        return refuse("sample", "a value that is no rows, of which a chip takes its own");
    }
    let (all, length) = (b.shape(x)[0], b.shape(x)[1]);
    if all != rows {
        return refuse("sample", "a value of other rows, of which a chip takes its own");
    }
    let runs = b.reshape(x, &[parts, own, length])?;
    let chip = b.part_index(parts)?;
    let mine = b.take_rows(runs, chip)?;
    proof {
        if old(b).wf() && parts == old(b).on() {
            let of = old(b).type_of(x);
            assert(of.shape =~= seq![rows, length]);
            assert([parts, own, length]@ =~= seq![parts, own, length]);
            assert(seq![rows, length].len() != seq![parts, own, length].len());
            vstd::arithmetic::div_mod::lemma_div_by_self(parts as int);
            assert(Seq::<u64>::empty() + seq![parts, own, length].skip(1) =~= seq![own, length]);
        }
    }
    Ok(mine)
}

} // verus!
