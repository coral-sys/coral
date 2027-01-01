//! The norm without a weight.
use super::super::{NormInput, OperatorInput};
#[cfg(verus_keep_ghost)]
use super::super::meanings;
use super::arithmetic::rms_norm;
use super::refuse;
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{Element, Number, Val};
#[cfg(verus_keep_ghost)]
use crate::proofs::{rms_scale::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{rms_scale::RmsScale, shaped::ShapedOp};
use vstd::prelude::*;

verus! {

/// `coral/rms-scale`, words rows, width, epsilon as numerator and denominator, format: each number
/// over the root of epsilon and the mean of its own row's squares. An item has `words[0]` rows of
/// `words[1]` numbers. It is `coral/rms-norm`, whose words are the same, with a weight of ones.
pub fn rms_scale(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![
                rows,
                (words@[0] * words@[1]) as u64,
            ]
            &&& lowers::<ShapedOp<RmsScale>>(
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

    if words.len() != 5 || inputs.len() != 1 {
        return refuse("rms-scale", "not five words and one input");
    }
    let OperatorInput::Rows(x) = inputs[0] else {
        return refuse("rms-scale", "an input that is no row for each item");
    };
    if !b.knows(x) {
        return refuse("rms-scale", "the module has no such value");
    }
    if words[1] == 0 || words[2] == 0 || words[3] == 0 {
        return refuse("rms-scale", "no width that a mean is taken over, or no epsilon above 0");
    }
    let ghost was = *b;
    let ones = b.constant(Number::Int(1), Element::F32, &[words[1]])?;
    let ghost mid = *b;
    let with = [inputs[0], OperatorInput::Flat(ones)];
    let made = rms_norm(b, NormInput::AsStored, words, rows, &with)?;
    proof {
        if was.wf() {
            let to = Ty { element: Element::F32, shape: seq![words@[1]] };
            assert([words@[1]]@ =~= seq![words@[1]]);
            assert(meanings(mid, with@) =~= seq![
                OperandMeaning::Rows(was.m(x)),
                OperandMeaning::Flat(crate::proofs::rms_scale::ones(to)),
            ]);
            lemma_rms_scale(attr_words(words@), rows as int, was.m(x), to, b.m(made));
            assert(meanings(was, inputs@) =~= seq![OperandMeaning::Rows(was.m(x))]);
        }
    }
    Ok(made)
}

} // verus!
