//! A product by groups of which a chip has one.
use super::super::OperatorInput;
#[cfg(verus_keep_ghost)]
use super::super::meanings;
use super::arithmetic::matmul;
use super::refuse;
use crate::builder::ModuleBuilder;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::proofs::{one_group::lemma_one_group, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::GroupedMatmul;
use vstd::prelude::*;

verus! {

/// `coral/grouped-matmul`, words groups, out, in, format, of one group: `coral/matmul` with the
/// same words, whose first counts places there. Of several groups it is refused.
pub fn grouped_matmul(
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
            &&& lowers::<ShapedOp<GroupedMatmul>>(
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
        }),
{
    broadcast use ModuleBuilder::lemma_keeps_itself;

    if words.len() != 4 || words[0] != 1 {
        return refuse("grouped-matmul", "not four words, or not one group");
    }
    let made = matmul(b, words, rows, inputs)?;
    proof {
        if old(b).wf() {
            lemma_one_group(attr_words(words@), rows as int, meanings(*old(b), inputs@), b.m(made));
        }
    }
    Ok(made)
}

} // verus!
