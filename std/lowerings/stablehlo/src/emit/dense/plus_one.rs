//! The norm whose weight is stored as its distance from 1.
use super::super::{have_all, NormInput, OperatorInput};
#[cfg(verus_keep_ghost)]
use super::super::{all_had, meanings};
use super::arithmetic::rms_norm;
use super::{exact_enough, flat_value, refuse};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{BinaryOperation, Element, Number, Val};
#[cfg(verus_keep_ghost)]
use crate::proofs::{plus_one::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::norm_plus_one::RmsNormPlusOne;
use vstd::prelude::*;

verus! {

/// `coral/rms-norm-plus-one`, the words of `coral/rms-norm`: that operator with `1 + w` in f32 as
/// the weight, for the stored `w`.
pub fn rms_norm_plus_one(
    b: &mut ModuleBuilder,
    norms: NormInput,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![
                rows,
                (words@[0] * words@[1]) as u64,
            ]
            &&& lowers::<RmsNormPlusOne>(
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

    if words.len() != 5 || inputs.len() != 2 {
        return refuse("rms-norm-plus-one", "not five words and two inputs");
    }
    if !have_all(b, inputs) {
        return refuse("rms-norm-plus-one", "the module has no such value");
    }
    let width = words[1];
    let ghost was = *b;
    let stored = flat_value(b, "rms-norm-plus-one", inputs[1], &[width])?;
    let same = exact_enough(b, stored)?;
    let ghost m_same = b.m(same);
    let one = b.constant(Number::Int(1), Element::F32, &[width])?;
    let applied = b.binary(BinaryOperation::Add, one, same)?;
    let ghost mid = *b;
    let given = [inputs[0], OperatorInput::Flat(applied)];
    let made = rms_norm(b, norms, words, rows, &given)?;
    proof {
        if was.wf() {
            let to = Ty { element: Element::F32, shape: seq![width] };
            let x = inputs@[0].meaning(was);
            assert([width]@ =~= seq![width]);
            assert(was.has(inputs@[0].val())) by {
                reveal(all_had);
            }
            assert(mid.m(applied) == one_more(m_same, to));
            assert(meanings(mid, given@) =~= seq![x, OperandMeaning::Flat(one_more(m_same, to))]);
            was.lemma_typed_as(stored);
            lemma_plus_one(
                attr_words(words@),
                rows as int,
                x,
                (was.m(stored), was.type_of(stored)),
                m_same,
                to,
                b.m(made),
            );
            assert(meanings(was, inputs@) =~= seq![x, OperandMeaning::Flat(was.m(stored))]);
        }
    }
    Ok(made)
}

} // verus!
