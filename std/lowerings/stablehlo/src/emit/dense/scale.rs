//! A row times one number of the model.
use super::super::OperatorInput;
#[cfg(verus_keep_ghost)]
use super::super::meanings;
use super::{exact_enough, format, in_format, refuse, row_value};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{BinaryOperation, Element, Number, Val};
#[cfg(verus_keep_ghost)]
use crate::proofs::{rows::*, scale::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::scale::Scale;
use vstd::prelude::*;

verus! {

/// `coral/scale`, words length, numerator, denominator, format: each number times the quotient. The
/// quotient is rounded to f32 first, which keeps one that a model has already rounded to its own
/// format as it is.
pub fn scale(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[0]]
            &&& lowers::<Scale>(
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

    if words.len() != 4 || inputs.len() != 1 {
        return refuse("scale", "not four words and one input");
    }
    let (length, over, under, stored) = (words[0], words[1], words[2], words[3]);
    if over == 0 || over > i64::MAX as u64 || under == 0 {
        return refuse("scale", "no positive quotient of whole numbers that are kept");
    }
    let over = over as i64;
    let ghost was = *b;
    let given = row_value(b, "scale", inputs[0], rows, length)?;
    let x = exact_enough(b, given)?;
    let ghost m_same = b.m(x);
    let by = b.constant(Number::Ratio(over, under), Element::F32, &[rows, length])?;
    let result = b.binary(BinaryOperation::Multiply, x, by)?;
    let element = format("scale", stored)?;
    let made = in_format(b, result, element)?;
    proof {
        if was.wf() {
            was.lemma_typed_as(given);
            b.lemma_typed_as(made);
            assert([rows, length]@ =~= seq![rows, length]);
            let to = Ty { element: Element::F32, shape: seq![rows, length] };
            lemma_scale(
                attr_words(words@),
                (was.m(given), m_same, b.m(made)),
                (over, under),
                to,
                (was.type_of(given), b.type_of(made)),
            );
            assert(meanings(was, inputs@) =~= seq![OperandMeaning::Rows(was.m(given))]);
        }
    }
    Ok(made)
}

} // verus!
