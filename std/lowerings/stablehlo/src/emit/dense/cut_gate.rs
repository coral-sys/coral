//! The gated activation whose gate and second input are cut at a limit first.
use super::super::OperatorInput;
#[cfg(verus_keep_ghost)]
use super::super::meanings;
use super::arithmetic::gated_silu;
use super::{exact_enough, refuse, row_value};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{BinaryOperation, Element, Number, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::proofs::{cut_gate::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{cut_gated_silu::CutGatedSilu, shaped::ShapedOp};
use vstd::prelude::*;

verus! {

/// `coral/cut-gated-silu`, words length, the limit as numerator and denominator, format:
/// `silu(gate) up`, where a gate above the limit counts as the limit, and a second input beyond it
/// on either side as the limit on that side. Both are cut in f32, before the product.
pub fn cut_gated_silu(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[0]]
            &&& lowers::<ShapedOp<CutGatedSilu>>(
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

    if words.len() != 4 || inputs.len() != 2 {
        return refuse("cut-gated-silu", "not four words and two inputs");
    }
    let (length, over, under, stored) = (words[0], words[1], words[2], words[3]);
    if over == 0 || over > i64::MAX as u64 || under == 0 {
        return refuse("cut-gated-silu", "no positive limit of whole numbers that are kept");
    }
    let over = over as i64;
    let ghost was = *b;
    let given_gate = row_value(b, "cut-gated-silu", inputs[0], rows, length)?;
    let given_up = row_value(b, "cut-gated-silu", inputs[1], rows, length)?;
    let gate = exact_enough(b, given_gate)?;
    let up = exact_enough(b, given_up)?;
    let ghost (m_gate, m_up) = (b.m(gate), b.m(up));
    let limit = b.constant(Number::Ratio(over, under), Element::F32, &[rows, length])?;
    let below = b.unary(UnaryOperation::Negate, limit)?;
    let gate = b.binary(BinaryOperation::Minimum, gate, limit)?;
    let up = b.binary(BinaryOperation::Minimum, up, limit)?;
    let up = b.binary(BinaryOperation::Maximum, up, below)?;
    let ghost mid = *b;
    let (own, cut) = ([length, stored], [OperatorInput::Rows(gate), OperatorInput::Rows(up)]);
    let made = gated_silu(b, &own, rows, &cut)?;
    proof {
        if was.wf() {
            let to = Ty { element: Element::F32, shape: seq![rows, length] };
            let all = attr_words(words@);
            assert([rows, length]@ =~= seq![rows, length]);
            was.lemma_typed_as(given_gate);
            was.lemma_typed_as(given_up);
            let (g, u) = (
                CutInput { given: was.m(given_gate), ty: was.type_of(given_gate), same: m_gate },
                CutInput { given: was.m(given_up), ty: was.type_of(given_up), same: m_up },
            );
            let limit = (over, under);
            assert(attr_words(own@) =~= seq![all[0], all[3]]);
            assert(meanings(mid, cut@) =~= seq![
                OperandMeaning::Rows(cut_above(m_gate, limit, to)),
                OperandMeaning::Rows(cut_both(m_up, limit, to)),
            ]);
            lemma_cut_gated_silu(all, rows as int, (g, u), limit, to, b.m(made));
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(g.given),
                OperandMeaning::Rows(u.given),
            ]);
        }
    }
    Ok(made)
}

} // verus!
