//! **DeepSeek-V4's router**: which experts a row takes, and with which weights. An expert's score
//! is the root of the softplus of its logit. The choice ranks by the score and a bias, one for each
//! expert; the weights are of the scores alone.
use super::{choice::largest, refuse};
use crate::builder::ModuleBuilder;
use crate::checked::note::LoweringNote;
use crate::emit::dense::{exact_enough, flat_value, format, in_format, row_value};
#[cfg(verus_keep_ghost)]
use crate::emit::meanings;
use crate::emit::OperatorInput;
use crate::ir::{is_float, BinaryOperation, Element, Fold, Number, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    experts::{by_score::*, choice::*, score::*, score_shares::*},
    given_bits::lemma_integers_given,
    norm::lemma_one_line_left,
    rows::*,
};
use crate::proofs::experts::weights::WeightSizes;
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::routed::RoutedWeights;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The root of the softplus of each number of `x`. `ln(1 + exp(x))` is written as
/// `max(x, 0) + ln(1 + exp(-|x|))`, as JAX does: that exponential is at most 1, whatever `x` is.
fn scores(b: &mut ModuleBuilder, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && float_format(old(b).type_of(x).element) ==> (r matches Ok(v)
            ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(x)
            &&& is_score(final(b).m(v), old(b).m(x))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(x));
    let element = b.element(x);
    let none = b.constant(Number::Int(0), element, &shape)?;
    let over = b.binary(BinaryOperation::Maximum, x, none)?;
    let minus = b.unary(UnaryOperation::Negate, x)?;
    let away = b.binary(BinaryOperation::Minimum, x, minus)?;
    let power = b.unary(UnaryOperation::Exponential, away)?;
    let part = b.unary(UnaryOperation::LogPlusOne, power)?;
    let sum = b.binary(BinaryOperation::Add, over, part)?;
    let r = b.unary(UnaryOperation::Sqrt, sum);
    proof {
        if r is Ok && old(b).wf() && old(b).has(x) && float_format(old(b).type_of(x).element) {
            let to = old(b).type_of(x);
            assert(b.m(r->Ok_0) == scored(old(b).m(x), to));
            lemma_scored(old(b).m(x), to);
        }
    }
    r
}

/// What the experts are ranked by: each row's scores and the bias, in f32.
fn ranking(b: &mut ModuleBuilder, (logits, bias): (Val, Val), (rows, experts): (u64, u64)) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(logits) && old(b).has(bias) && is_logits(
            old(b).type_of(logits),
            rows,
            experts,
        ) && float_format(old(b).type_of(bias).element) && old(b).type_of(bias).shape == seq![
            experts,
        ] ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::F32,
                shape: seq![rows, experts],
            })
            &&& is_ranking(final(b).m(v), old(b).m(logits), old(b).m(bias))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let x = exact_enough(b, logits)?;
    let ghost m_x = b.m(x);
    let own = scores(b, x)?;
    let ghost m_own = b.m(own);
    let by = exact_enough(b, bias)?;
    let ghost m_by = b.m(by);
    let (shape, along): ([u64; 2], [usize; 1]) = ([rows, experts], [1]);
    let each = b.broadcast(by, &shape, &along)?;
    let made = b.binary(BinaryOperation::Add, own, each)?;
    proof {
        if was.wf() && was.has(logits) && was.has(bias) && is_logits(
            was.type_of(logits),
            rows,
            experts,
        ) && float_format(was.type_of(bias).element) && was.type_of(bias).shape == seq![experts] {
            was.lemma_typed_as(logits);
            was.lemma_typed_as(bias);
            assert(shape@ =~= seq![rows, experts] && along@ =~= seq![1usize]);
            let to = Ty { element: Element::F32, shape: seq![rows, experts] };
            assert(b.m(made) == with_bias(m_own, m_by, to));
            lemma_ranking(
                (was.m(logits), was.m(bias)),
                (m_x, m_own, m_by),
                (rows, experts),
                (was.type_of(logits).element, was.type_of(bias).element),
            );
        }
    }
    Ok(made)
}

/// `coral/routed-choice`: the numbers of the `chosen` experts with the largest score and bias
/// together, `[rows, chosen]` in i32, the best first, and of two that are equal the one with the
/// lower number. It is the exact choice but for what f32 rounds, and the operator has a slack for
/// that.
///
/// **A row with a logit that is no number takes that expert** ([`super::choice::choice`]): its
/// score is none, so its share is none, and no token comes of the row.
///
/// # Errors
/// Inputs that do not fit the words.
pub(crate) fn routed_choice(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (experts, chosen) = (words@[0], words@[1]);
            let (logits, bias) = (inputs@[0].val(), inputs@[1].val());
            &&& words@ == seq![experts, chosen] && 1 <= chosen <= experts <= i32::MAX
            &&& inputs@ == seq![OperatorInput::Rows(logits), OperatorInput::Flat(bias)]
            &&& old(b).has(logits) && is_logits(old(b).type_of(logits), rows, experts)
            &&& old(b).has(bias) && is_bias(old(b).type_of(bias), experts)
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I32,
                shape: seq![rows, chosen],
            })
            &&& takes_experts(final(b).m(v), experts as nat, chosen as nat)
            &&& ranks_by_score(
                final(b).m(v),
                old(b).m(logits),
                old(b).m(bias),
                (rows, experts, chosen),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "routed-choice";
    if words.len() != 2 || inputs.len() != 2 {
        return refuse(AT, "another number of words or inputs");
    }
    let (experts, chosen) = (words[0], words[1]);
    if chosen == 0 || chosen > experts || experts > i32::MAX as u64 {
        return refuse(AT, "it takes no expert, or more than there are");
    }
    let logits = row_value(b, AT, inputs[0], rows, experts)?;
    let shape: [u64; 1] = [experts];
    let bias = flat_value(b, AT, inputs[1], &shape)?;
    if !is_float(b.element(logits)) || !is_float(b.element(bias)) {
        return refuse(AT, "logits or a bias that are no floats");
    }
    let ghost was = *b;
    proof {
        assert(shape@ =~= seq![experts]);
    }
    let by = ranking(b, (logits, bias), (rows, experts))?;
    let ghost ranked = *b;
    let made = largest(b, (rows, experts, chosen), by)?;
    proof {
        assert(words@ =~= seq![experts, chosen]);
        assert(inputs@ =~= seq![OperatorInput::Rows(logits), OperatorInput::Flat(bias)]);
        if was.wf() {
            ranked.lemma_typed_as(by);
            assert(is_ranking(ranked.m(by), was.m(logits), was.m(bias)));
            reveal(ranks_by_score);
        }
    }
    Ok(made)
}

/// **The first chip's choice by the score, on every chip**, with the note of it.
///
/// # Errors
/// Those of [`routed_choice`].
pub(crate) fn routed_choice_for_all(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> final(b).has(v),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    if b.chips() == 0 {
        return refuse("routed-choice", "a mesh of no chips");
    }
    let ghost was = *b;
    let own = routed_choice(b, words, rows, inputs)?;
    let logits = match inputs[0] {
        OperatorInput::Rows(v) | OperatorInput::Flat(v) => v,
    };
    let bias = match inputs[1] {
        OperatorInput::Rows(v) | OperatorInput::Flat(v) => v,
    };
    let ghost laid = *b;
    let value = b.given_by_the_first_chip(own)?;
    proof {
        reveal(LoweringNote::holds);
        let chips = was.on() as int;
        let (experts, chosen) = (words@[0], words@[1]);
        laid.lemma_typed_as(own);
        lemma_integers_given(b.m(value), laid.m(own), laid.type_of(own), chips);
        lemma_ranked_for_all(
            (b.m(value), laid.m(own)),
            (was.m(logits), was.m(bias)),
            (chips, rows),
            (experts, chosen),
        );
    }
    b.note(
        LoweringNote::Experts {
            words: slice_to_vec(words),
            rows,
            logits,
            bias: Some(bias),
            by_owner: false,
            value,
        },
    );
    Ok(value)
}

/// `coral/routed-weights`: the score of each chosen expert, `[rows, chosen]`, over the sum of the
/// row's scores, times the factor. Each score is above 0 as long as `exp(-|x|)` is no 0 in f32, for
/// a logit above -87; a row whose chosen experts are all below that has no weights and gives no
/// token.
///
/// # Errors
/// Inputs that do not fit the words.
pub(crate) fn routed_weights(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[1]]
            &&& float_format(final(b).type_of(v).element)
            &&& lowers::<RoutedWeights>(
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "routed-weights";
    if words.len() != 5 || inputs.len() != 2 {
        return refuse(AT, "another number of words or inputs");
    }
    let (experts, chosen) = (words[0], words[1]);
    if chosen == 0 || chosen > experts {
        return refuse(AT, "it weighs no expert, or more than there are");
    }
    if words[2] > i64::MAX as u64 || words[3] == 0 {
        return refuse(AT, "the factor is too large, or no fraction");
    }
    let factor = (words[2] as i64, words[3]);
    let stored = format(AT, words[4])?;
    let given = row_value(b, AT, inputs[0], rows, experts)?;
    let ids = row_value(b, AT, inputs[1], rows, chosen)?;
    let ghost was = *b;
    let near = near_names(b, AT, ids, experts)?;
    let ghost m_near = b.m(near);
    let ghost s = WeightSizes { rows, experts, chosen, normalized: true, factor };
    let logits = exact_enough(b, given)?;
    let ghost m_logits = b.m(logits);
    let taken = b.take_along(logits, near)?;
    let own = scores(b, taken)?;
    let ghost m_own = b.m(own);
    let shares = shares_of_scores(b, own, factor, Ghost(s))?;
    let ghost m_shares = b.m(shares);
    let made = in_format(b, shares, stored)?;
    proof {
        if was.wf() {
            let ws = attr_words(words@);
            was.lemma_typed_as(given);
            was.lemma_typed_as(ids);
            b.lemma_typed_as(logits);
            b.lemma_typed_as(near);
            b.lemma_typed_as(own);
            b.lemma_typed_as(made);
            assert(ws =~= routed_words(s, ws.last()));
            lemma_routed_weights(
                ws,
                s,
                (was.m(given), was.m(ids)),
                (m_logits, m_near, m_own, b.m(made)),
                (was.type_of(given).element, was.type_of(ids).element, stored),
            );
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(was.m(given)),
                OperandMeaning::Rows(was.m(ids)),
            ]);
        }
    }
    Ok(made)
}

/// The experts' numbers as i32, as a gather wants them: those of a choice are, those of the
/// checkpoint's own table come in 64 bits.
pub(super) fn near_names(b: &mut ModuleBuilder, at: &'static str, ids: Val, experts: u64) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(ids) ==> (r matches Ok(v) ==> {
            let t = old(b).type_of(ids);
            &&& experts <= i32::MAX && (t.element is I32 || t.element is I64)
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I32,
                shape: t.shape,
            })
            &&& are_near(final(b).m(v), old(b).m(ids))
        }),
{
    broadcast use ModuleBuilder::lemma_keeps_itself;

    if experts > i32::MAX as u64 {
        return refuse(at, "more experts than an i32 counts");
    }
    proof {
        lemma_near(b.m(ids), b.type_of(ids).shape);
    }
    match b.element(ids) {
        Element::I32 => Ok(ids),
        Element::I64 => b.convert(ids, Element::I32),
        _ => refuse(at, "the experts' numbers are no i32 and no i64"),
    }
}

/// The calls of [`routed_weights`] behind the scores: each over its row's sum, times the factor.
fn shares_of_scores(
    b: &mut ModuleBuilder,
    own: Val,
    factor: (i64, u64),
    s: Ghost<WeightSizes>,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(own) && old(b).type_of(own) == s@.each(s@.chosen) && s@.factor
            == factor ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            s@.each(s@.chosen),
            shares_by_score(s@, old(b).m(own)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let some = slice_to_vec(b.shape(own));
    let (along, each): ([usize; 1], [usize; 1]) = ([1], [0]);
    proof {
        lemma_one_line_left(s@.rows, s@.chosen);
        assert(along@ =~= seq![1usize] && each@ =~= seq![0usize]);
    }
    let whole = b.reduce(Fold::Add, own, &along)?;
    let whole = b.broadcast(whole, &some, &each)?;
    let shares = b.binary(BinaryOperation::Divide, own, whole)?;
    let factor = b.constant(Number::Ratio(factor.0, factor.1), Element::F32, &some)?;
    b.binary(BinaryOperation::Multiply, shares, factor)
}

} // verus!
