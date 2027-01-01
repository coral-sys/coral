//! The sigmoid gate.
use super::super::OperatorInput;
#[cfg(verus_keep_ghost)]
use super::super::meanings;
use super::{exact_enough, format, in_format, refuse, row_value, sigmoid, times};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::ir::{BinaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::proofs::{gated::*, moves::copies_shape, norm::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::gate::GatedSigmoid;
use vstd::prelude::*;

verus! {

/// `coral/gated-sigmoid`, words gates, each, format: `each` values behind each other for each gate,
/// every value times `1 / (1 + exp(-gate))`.
pub fn gated_sigmoid(
    b: &mut ModuleBuilder,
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
            &&& lowers::<GatedSigmoid>(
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

    if words.len() != 3 || inputs.len() != 2 {
        return refuse("gated-sigmoid", "not three words and two inputs");
    }
    let (gates, each, stored) = (words[0], words[1], words[2]);
    let ghost was = *b;
    let all = times("gated-sigmoid", &[gates, each])?;
    let given_gate = row_value(b, "gated-sigmoid", inputs[0], rows, gates)?;
    let given_values = row_value(b, "gated-sigmoid", inputs[1], rows, all)?;
    let gate = exact_enough(b, given_gate)?;
    let ghost m_gate = b.m(gate);
    let open = sigmoid(b, gate)?;
    let ghost m_open = b.m(open);
    let open = b.broadcast(open, &[rows, gates, each], &[0, 1])?;
    let open = b.reshape(open, &[rows, all])?;
    let ghost m_wide = b.m(open);
    let values = exact_enough(b, given_values)?;
    let ghost m_values = b.m(values);
    let result = b.binary(BinaryOperation::Multiply, open, values)?;
    let element = format("gated-sigmoid", stored)?;
    let made = in_format(b, result, element)?;
    proof {
        lemma_sizes(gates, each);
        if was.wf() {
            let (g, u) = (given_gate, given_values);
            was.lemma_typed_as(g);
            was.lemma_typed_as(u);
            b.lemma_typed_as(made);
            assert([rows, all]@ =~= rows_of(rows, gates, each));
            assert([rows, gates, each]@ =~= copies_shape(rows, gates, each));
            assert([0usize, 1usize]@ =~= seq![0usize, 1usize]);
            let z = GateSizes { rows, gates, each };
            let v = GateValues {
                given: (was.m(g), was.m(u)),
                gate: m_gate,
                values: m_values,
                open: m_open,
                out: b.m(made),
            };
            assert(m_wide == for_each_value(m_open, z));
            lemma_gated_sigmoid(
                attr_words(words@),
                v,
                z,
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
