//! Lookup, products, norms, rotary position, gated activations, sums, slices, and the choice of a
//! token.
//!
//! What an operator computes is `exact` of the same id in `coral/std/ops/dense`. Its words count
//! one item's elements; here all of a step's items are done at once, so where an operator has
//! `places` rows an item, the items' rows stand one behind the other. Norms, activations and rotary
//! position are computed in f32 and rounded once, to the format that the words name.
use super::{have_all, NormInput, OperatorInput};
use super::experts::{choice::weights, routed::routed_weights};
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::checked::note::is_rows;
use crate::proofs::operators::{known_operator, ProvedOperator};
use crate::builder::{count, same_shape, ModuleBuilder};
#[cfg(verus_keep_ghost)]
use super::{all_had, meanings};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{is_float, BinaryOperation, Element, Number, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::volume;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::{
        lemma_before_rounding, lemma_converted, lemma_converted_no_integer, lemma_same, no_integer,
        same_numbers,
    },
    gated::{is_sigmoid, lemma_written_out, written_out},
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

use super::rounding::{rounded, RoundedPart};

mod arithmetic;
mod block_rows;
mod cut_gate;
mod gate;
mod gelu;
mod hyper;
mod joins;
mod low_words;
mod moves;
mod one_group;
mod own_run;
mod part_rows;
mod picture;
mod plus_one;
mod rms_scale;
mod rotate;
mod rotate_pairs;
mod sample;
mod scale;
mod scaled;
mod unrotate_pairs;
#[cfg(test)]
pub(crate) mod tests;
mod turn;

pub(crate) use joins::{parts_in_order, sum_over_chips};
pub(crate) use low_words::lookup_in_words;
pub(crate) use moves::{feed_word, within, word_or_picture};
pub(crate) use own_run::own_run;
pub(crate) use part_rows::{from_the_part, lookup_in_part};
pub(crate) use scaled::scaled_weight;
pub(crate) use sample::{by_shared_rows, greedy::for_all as greedy_for_all, own_rows};

/// [`super::operator`] for the operators of this family.
///
/// # Errors
/// Inputs that do not fit the words.
pub fn operator(
    b: &mut ModuleBuilder,
    norms: NormInput,
    id: &str,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Option<Val>, EmitError> {
    let made = match (known_operator(id), id) {
        (Some(ProvedOperator::Sample), _) => sample::sample(b, words, rows, inputs),
        (
            Some(
                ProvedOperator::Attention
                | ProvedOperator::AttentionScaled
                | ProvedOperator::ExpertsAndProduct
                | ProvedOperator::ConvShift
                | ProvedOperator::ConvStep
                | ProvedOperator::ExpertChoice
                | ProvedOperator::RoutedChoice
                | ProvedOperator::ExpertProduct
                | ProvedOperator::ExpertSum
                | ProvedOperator::FeedToken
                | ProvedOperator::GatedDelta
                | ProvedOperator::GatedDeltaRead
                | ProvedOperator::LookupRows
                | ProvedOperator::BlockScores
                | ProvedOperator::EntriesOfPart
                | ProvedOperator::ChoiceByScores,
            ),
            _,
        ) => return Ok(None),
        (Some(of), _) => proved(b, norms, of, words, rows, inputs),
        (None, "coral/rotate-pairs") => rotate_pairs::rotate_pairs(b, words, rows, inputs),
        (None, "coral/turn-cos") => turn::turn_cos(b, words, rows, inputs),
        (None, "coral/turn-sin") => turn::turn_sin(b, words, rows, inputs),
        // The operators of a picture's encoder. None has a proof, and none writes a note, so the
        // proved check refuses a unit that has one. That their texts compute what the contract says
        // is believed (`xla-program-contract`); tests by numbers stand beside them.
        (None, "coral/attention-rows") => super::together::attend_rows(b, words, rows, inputs),
        (None, _) => return picture::operator(b, id, words, rows, inputs),
    };
    made.map(Some)
}

verus! {

/// The operator by the function that writes it, with what each of them promises alike.
pub(super) fn by_its_operator(
    b: &mut ModuleBuilder,
    norms: NormInput,
    of: ProvedOperator,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && is_rows(final(b).type_of(v), rows)
            &&& of.lowers(
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
            &&& of.moves_elements(
                attr_words(words@),
                rows as int,
                inputs@.map_values(|x: OperatorInput| old(b).m(x.val())),
                final(b).m(v),
            )
        }),
{
    broadcast use ModuleBuilder::lemma_keeps_itself;

    let ghost xs = inputs@.map_values(|x: OperatorInput| old(b).m(x.val()));
    let r = match of {
        ProvedOperator::Add => arithmetic::add(b, norms, words, rows, inputs),
        ProvedOperator::Concat => moves::concat(b, words, rows, inputs),
        ProvedOperator::ExpertWeights => weights(b, words, rows, inputs),
        ProvedOperator::GatedSigmoid => gate::gated_sigmoid(b, words, rows, inputs),
        ProvedOperator::GatedGelu => gelu::gated_gelu_tanh(b, words, rows, inputs),
        ProvedOperator::GatedSilu => arithmetic::gated_silu(b, words, rows, inputs),
        ProvedOperator::Lookup => moves::lookup(b, words, rows, inputs),
        ProvedOperator::LookupBack => block_rows::lookup_back(b, words, rows, inputs),
        ProvedOperator::LookupInBlock => block_rows::lookup_in_block(b, words, rows, inputs),
        ProvedOperator::Matmul => arithmetic::matmul(b, words, rows, inputs),
        ProvedOperator::RepeatSlice => moves::repeat_slice(b, words, rows, inputs),
        ProvedOperator::RmsNorm => arithmetic::rms_norm(b, norms, words, rows, inputs),
        ProvedOperator::RmsNormPlusOne => {
            plus_one::rms_norm_plus_one(b, norms, words, rows, inputs)
        },
        ProvedOperator::Rotate => rotate::rotate(b, words, rows, inputs),
        ProvedOperator::RoutedWeights => routed_weights(b, words, rows, inputs),
        ProvedOperator::RotatePairs => rotate_pairs::rotate_pairs(b, words, rows, inputs),
        ProvedOperator::HyperIn => hyper::hyper_in(b, words, rows, inputs),
        ProvedOperator::HyperLast => hyper::hyper_last(b, words, rows, inputs),
        ProvedOperator::HyperOut => hyper::hyper_out(b, words, rows, inputs),
        ProvedOperator::HyperWeights => hyper::hyper_weights(b, words, rows, inputs),
        ProvedOperator::Scale => scale::scale(b, words, rows, inputs),
        ProvedOperator::Slice => moves::slice(b, words, rows, inputs),
        ProvedOperator::CutGatedSilu => cut_gate::cut_gated_silu(b, words, rows, inputs),
        ProvedOperator::GroupedMatmul => one_group::grouped_matmul(b, words, rows, inputs),
        ProvedOperator::RmsScale => rms_scale::rms_scale(b, words, rows, inputs),
        ProvedOperator::UnrotatePairs => unrotate_pairs::unrotate_pairs(b, words, rows, inputs),
        ProvedOperator::QuantMx => rounded(b, RoundedPart::Numbers, words, rows, inputs),
        ProvedOperator::MxCodes => rounded(b, RoundedPart::Codes, words, rows, inputs),
        ProvedOperator::MxScales => rounded(b, RoundedPart::Scales, words, rows, inputs),
        ProvedOperator::Attention
        | ProvedOperator::AttentionScaled
        | ProvedOperator::ExpertsAndProduct
        | ProvedOperator::ConvShift
        | ProvedOperator::ConvStep
        | ProvedOperator::ExpertChoice
        | ProvedOperator::RoutedChoice
        | ProvedOperator::ExpertProduct
        | ProvedOperator::ExpertSum
        | ProvedOperator::FeedToken
        | ProvedOperator::GatedDelta
        | ProvedOperator::GatedDeltaRead
        | ProvedOperator::LookupRows
        | ProvedOperator::BlockScores
        | ProvedOperator::EntriesOfPart
        | ProvedOperator::ChoiceByScores
        | ProvedOperator::Sample => {
            return refuse("operator", "an operator that is written by a function of its own");
        },
        ProvedOperator::BlockEntry
        | ProvedOperator::AttendBlocks
        | ProvedOperator::AttendTakenBlocks => {
            return refuse("operator", "an operator that is written by a function of its own");
        },
    };
    proof {
        if inputs@.len() == 1 {
            assert(xs =~= seq![old(b).m(inputs@[0].val())]);
        }
    }
    r
}

/// **An operator whose lowering is proved, with its note**: the value is the operator with these
/// words of these inputs.
pub(crate) fn proved(
    b: &mut ModuleBuilder,
    norms: NormInput,
    of: ProvedOperator,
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
    if !have_all(b, inputs) {
        return refuse("operator", "the module has no such value");
    }
    let ghost was = *b;
    let made = by_its_operator(b, norms, of, words, rows, inputs);
    let value = match made {
        Ok(value) => value,
        Err(why) => return Err(why),
    };
    let note = LoweringNote::Made {
        of,
        words: slice_to_vec(words),
        rows,
        operands: slice_to_vec(inputs),
        alike: false,
        value,
    };
    proof {
        reveal(LoweringNote::holds);
        reveal(all_had);
        let (now, xs) = (b.values(), inputs@.map_values(|x: OperatorInput| was.m(x.val())));
        assert forall|a: int| 0 <= a < inputs@.len() implies now.has((#[trigger] inputs@[a]).val())
            && now.operand(inputs@[a]) == inputs@[a].meaning(was) && (now.m)(inputs@[a].val())
            == xs[a] by {
            b.lemma_keeps(was, inputs@[a].val());
        }
        assert(inputs@.map_values(|x: OperatorInput| now.operand(x)) =~= meanings(was, inputs@));
        assert(inputs@.map_values(|x: OperatorInput| (now.m)(x.val())) =~= xs);
    }
    b.note(note);
    Ok(value)
}

fn refuse<T>(at: &'static str, why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at, why })
}

/// The product of sizes that words give.
fn times(at: &'static str, sizes: &[u64]) -> (r: Result<u64, EmitError>)
    ensures
        r matches Ok(n) ==> n == volume(sizes@),
{
    match count(sizes) {
        Some(n) => Ok(n),
        None => refuse(at, "more elements than a 64-bit number counts"),
    }
}

/// `x`, which has to be one row of `length` an item.
pub(super) fn row_value(
    b: &ModuleBuilder,
    at: &'static str,
    x: OperatorInput,
    rows: u64,
    length: u64,
) -> (r: Result<Val, EmitError>)
    ensures
        r matches Ok(v) ==> x == OperatorInput::Rows(v) && b.has(v) && b.type_of(v).shape == seq![
            rows,
            length,
        ],
{
    if let OperatorInput::Rows(v) = x {
        let shape = b.shape(v);
        if b.knows(v) && shape.len() == 2 && shape[0] == rows && shape[1] == length {
            proof {
                assert(shape@ =~= seq![rows, length]);
            }
            return Ok(v);
        }
    }
    refuse(at, "an input is not a row of the words' length for each item")
}

/// `x`, which has to be one array of this shape for all items.
pub(super) fn flat_value(
    b: &ModuleBuilder,
    at: &'static str,
    x: OperatorInput,
    shape: &[u64],
) -> (r: Result<Val, EmitError>)
    ensures
        r matches Ok(v) ==> x == OperatorInput::Flat(v) && b.has(v) && b.type_of(v).shape == shape@,
{
    if let OperatorInput::Flat(v) = x {
        if b.knows(v) && same_shape(b.shape(v), shape) {
            return Ok(v);
        }
    }
    refuse(at, "a weight or table is not one array of the words' shape for all items")
}

/// `x` in a float format: the same numbers, over the reals. **Where the format is another, `x` has
/// in its turn the number of the result** wherever that is known, if `x` has no integer.
pub(super) fn turned(b: &mut ModuleBuilder, x: Val, element: Element) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& old(b).has(x) && float_format(element)
            &&& final(b).has(v) && same_numbers(final(b).m(v), old(b).m(x))
            &&& final(b).type_of(v) == (Ty { element, shape: old(b).type_of(x).shape })
            &&& old(b).type_of(x).element != element ==> no_integer(final(b).m(v)) && (no_integer(
                old(b).m(x),
            ) ==> same_numbers(old(b).m(x), final(b).m(v)))
        }),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_itself};

    if !is_float(element) {
        return refuse("format", "no float format");
    }
    let r = b.convert(x, element);
    proof {
        if r is Ok && old(b).wf() {
            let to = Ty { element, shape: old(b).type_of(x).shape };
            if old(b).type_of(x).element == element {
                old(b).lemma_typed_as(x);
                lemma_same(old(b).m(x), old(b).type_of(x));
            } else {
                lemma_converted_no_integer(old(b).m(x), to);
                if no_integer(old(b).m(x)) {
                    lemma_before_rounding(old(b).m(x), to);
                }
            }
            lemma_converted(old(b).m(x), to);
        }
    }
    r
}

/// `x` in a float format: the same numbers, over the reals.
pub(super) fn in_format(b: &mut ModuleBuilder, x: Val, element: Element) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& old(b).has(x) && float_format(element)
            &&& final(b).has(v) && same_numbers(final(b).m(v), old(b).m(x))
            &&& final(b).type_of(v) == (Ty { element, shape: old(b).type_of(x).shape })
        }),
{
    turned(b, x, element)
}

/// `x` in f32, where it is computed on.
pub(super) fn exact_enough(b: &mut ModuleBuilder, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& old(b).has(x)
            &&& final(b).has(v) && same_numbers(final(b).m(v), old(b).m(x))
            &&& final(b).type_of(v) == (Ty {
                element: Element::F32,
                shape: old(b).type_of(x).shape,
            })
        }),
{
    in_format(b, x, Element::F32)
}

/// `x`, the rows that a norm is given, in f32: the sum that they were rounded from, where the
/// target asks for it and a note says which it is ([`NormInput`]).
fn norm_input(b: &mut ModuleBuilder, norms: NormInput, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& old(b).has(x)
            &&& final(b).has(v) && same_numbers(final(b).m(v), old(b).m(x))
            &&& final(b).type_of(v) == (Ty {
                element: Element::F32,
                shape: old(b).type_of(x).shape,
            })
        }),
{
    broadcast use ModuleBuilder::lemma_keeps_itself;

    if let NormInput::BeforeRounding = norms {
        if let Some(sum) = b.sum_before_rounding(x) {
            return Ok(sum);
        }
    }
    exact_enough(b, x)
}

/// `1 / (1 + exp(-x))`, written out as JAX does. The operation `stablehlo.logistic` says the same,
/// but on a TPU v5e it is up to 369 x 2^-24 off, whatever the value, which is several times the
/// value where that is near 0. The formula is off by at most 20 x 2^-24, and near 0 by 1.5e-5 of
/// the value.
pub(super) fn sigmoid(b: &mut ModuleBuilder, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && float_format(old(b).type_of(x).element) ==> (r matches Ok(v)
            ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(x)
            &&& is_sigmoid(final(b).m(v), old(b).m(x))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(x));
    let element = b.element(x);
    let one = b.constant(Number::Int(1), element, &shape)?;
    let minus = b.unary(UnaryOperation::Negate, x)?;
    let power = b.unary(UnaryOperation::Exponential, minus)?;
    let below = b.binary(BinaryOperation::Add, one, power)?;
    let r = b.binary(BinaryOperation::Divide, one, below);
    proof {
        if r is Ok && old(b).wf() && old(b).has(x) && float_format(old(b).type_of(x).element) {
            let to = old(b).type_of(x);
            assert(b.m(r->Ok_0) == written_out(old(b).m(x), to));
            lemma_written_out(old(b).m(x), to);
        }
    }
    r
}

/// The format word of f32.
const WORD_F32: u64 = 1;

/// The number format that a format word names.
pub(crate) fn format(at: &'static str, word: u64) -> (r: Result<Element, EmitError>)
    ensures
        r matches Ok(e) ==> float_format(e),
{
    if word == 0 {
        Ok(Element::Bf16)
    } else if word == WORD_F32 {
        Ok(Element::F32)
    } else {
        refuse(at, "no such number format")
    }
}

} // verus!
