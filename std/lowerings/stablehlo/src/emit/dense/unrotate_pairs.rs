//! Rotary position taken back, in the form that pairs neighbours.
use super::super::OperatorInput;
#[cfg(verus_keep_ghost)]
use super::super::meanings;
use super::rotate_pairs::rotate_pairs;
use super::{exact_enough, refuse};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::ir::{UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::proofs::{moves::as_rows, rows::*, unrotate_pairs::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::UnrotatePairs;
use vstd::prelude::*;

verus! {

/// `coral/unrotate-pairs`, words heads, dim, format: numbers `2 i` and `2 i + 1` of a head are
/// turned back by angle `i` of the row. It is `coral/rotate-pairs` at one place, with each sine
/// negated.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub fn unrotate_pairs(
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
            &&& lowers::<ShapedOp<UnrotatePairs>>(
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

    if words.len() != 3 || inputs.len() != 3 {
        return refuse("unrotate-pairs", "not three words and three inputs");
    }
    if words[1] % 2 != 0 {
        return refuse("unrotate-pairs", "a head without pairs");
    }
    let (OperatorInput::Rows(x), OperatorInput::Rows(cos), OperatorInput::Rows(sin)) = (
        inputs[0],
        inputs[1],
        inputs[2],
    ) else {
        return refuse("unrotate-pairs", "an input that is no row for each item");
    };
    if !b.knows(x) || !b.knows(cos) || !b.knows(sin) {
        return refuse("unrotate-pairs", "the module has no such value");
    }
    let ghost was = *b;
    let same = exact_enough(b, sin)?;
    let ghost m_same = b.m(same);
    let back = b.unary(UnaryOperation::Negate, same)?;
    let ghost mid = *b;
    let own = [1, words[0], words[1], words[2]];
    let turned = [inputs[0], inputs[1], OperatorInput::Rows(back)];
    let made = rotate_pairs(b, &own, rows, &turned)?;
    proof {
        if was.wf() {
            let all = attr_words(words@);
            let to = Ty { element: Element::F32, shape: was.type_of(sin).shape };
            was.lemma_typed_as(sin);
            assert(attr_words(own@) =~= seq![1, all[0], all[1], all[2]]);
            assert(1 * (words@[0] * words@[1]) == words@[0] * words@[1]);
            assert(meanings(mid, turned@) =~= as_rows(
                seq![was.m(x), was.m(cos), turned_back(m_same, to)],
            ));
            lemma_unrotated(
                all,
                rows as int,
                (was.m(x), was.m(cos), was.m(sin)),
                (was.type_of(sin), to),
                m_same,
                b.m(made),
            );
            assert(meanings(was, inputs@) =~= as_rows(seq![was.m(x), was.m(cos), was.m(sin)]));
        }
    }
    Ok(made)
}

} // verus!
