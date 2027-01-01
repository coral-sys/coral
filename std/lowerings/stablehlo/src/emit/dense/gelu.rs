//! The gate by the `tanh` form of GELU.
use super::super::OperatorInput;
#[cfg(verus_keep_ghost)]
use super::super::meanings;
use super::{exact_enough, format, in_format, refuse, row_value};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
use crate::ir::{BinaryOperation, Number, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::proofs::{gelu::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::gated::GatedGeluTanh;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// `x / (1 + exp(-2 z))`, where `z = sqrt(2 / pi) (x + 0.044715 x^3)`.
fn gelu(b: &mut ModuleBuilder, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && float_format(old(b).type_of(x).element) ==> (r matches Ok(v)
            ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(x)
            &&& is_gelu(final(b).m(v), old(b).m(x))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(x));
    let element = b.element(x);
    let square = b.binary(BinaryOperation::Multiply, x, x)?;
    let cube = b.binary(BinaryOperation::Multiply, square, x)?;
    let part = b.constant(Number::Ratio(44_715, 1_000_000), element, &shape)?;
    let part = b.binary(BinaryOperation::Multiply, cube, part)?;
    let inner = b.binary(BinaryOperation::Add, x, part)?;
    let two_roots = b.constant(Number::TwiceRootOfTwoOverPi, element, &shape)?;
    let twice = b.binary(BinaryOperation::Multiply, inner, two_roots)?;
    let ghost m_twice = b.m(twice);
    let minus = b.unary(UnaryOperation::Negate, twice)?;
    let power = b.unary(UnaryOperation::Exponential, minus)?;
    let one = b.constant(Number::Int(1), element, &shape)?;
    let below = b.binary(BinaryOperation::Add, one, power)?;
    let r = b.binary(BinaryOperation::Divide, x, below);
    proof {
        if r is Ok && old(b).wf() && old(b).has(x) && float_format(old(b).type_of(x).element) {
            let to = old(b).type_of(x);
            assert(m_twice == written_inner(old(b).m(x), to));
            assert(b.m(r->Ok_0) == written_gelu(old(b).m(x), to));
            lemma_written_gelu(old(b).m(x), to);
        }
    }
    r
}

/// `coral/gated-gelu-tanh`, words length, format: `gate / (1 + exp(-2 z)) * up`, where
/// `z = sqrt(2 / pi) (gate + 0.044715 gate^3)`.
///
/// That is `gate / 2 * (1 + tanh z) * up` over the reals. Written so, a gate below about -3 loses
/// its digits on every machine, since `tanh z` is next to -1 there. Here each step keeps them.
/// Where the exponential passes f32's largest number the gate is 0, and at a gate of minus infinity
/// the result is no number, as it is by the other form.
pub fn gated_gelu_tanh(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[0]]
            &&& lowers::<GatedGeluTanh>(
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

    if words.len() != 2 || inputs.len() != 2 {
        return refuse("gated-gelu-tanh", "not two words and two inputs");
    }
    let (length, stored) = (words[0], words[1]);
    let ghost was = *b;
    let given_gate = row_value(b, "gated-gelu-tanh", inputs[0], rows, length)?;
    let given_up = row_value(b, "gated-gelu-tanh", inputs[1], rows, length)?;
    let gate = exact_enough(b, given_gate)?;
    let up = exact_enough(b, given_up)?;
    let ghost (m_gate, m_up) = (b.m(gate), b.m(up));
    let active = gelu(b, gate)?;
    let ghost m_active = b.m(active);
    let result = b.binary(BinaryOperation::Multiply, active, up)?;
    let element = format("gated-gelu-tanh", stored)?;
    let made = in_format(b, result, element)?;
    proof {
        if was.wf() {
            let (g, u) = (given_gate, given_up);
            was.lemma_typed_as(g);
            was.lemma_typed_as(u);
            b.lemma_typed_as(made);
            let v = GeluValues {
                given: (was.m(g), was.m(u)),
                gate: m_gate,
                up: m_up,
                active: m_active,
                out: b.m(made),
            };
            lemma_gated_gelu(
                attr_words(words@),
                v,
                Ty { element: Element::F32, shape: seq![rows, length] },
                (was.type_of(g), was.type_of(u), b.type_of(made)),
            );
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(was.m(g)),
                OperandMeaning::Rows(was.m(u)),
            ]);
        }
    }
    Ok(made)
}

} // verus!
