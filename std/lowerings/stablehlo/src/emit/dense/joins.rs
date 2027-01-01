//! Operators over the parts that the chips have, one part a chip.
use super::super::OperatorInput;
use super::{format, in_format, refuse, row_value};
use crate::builder::ModuleBuilder;
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::Val;
use crate::layout::Cut;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{joins::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::Add;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// `coral/add`, words length, count, format, of as many rows as there are chips, where chip `p` has
/// row `p`: the parts `x` are added over the chips in the format that the words name, as vLLM adds
/// them: bf16 crosses the chips, half the bytes of f32, and each addition rounds. Without the
/// barrier the compiler adds what follows on the pieces of the sum and gathers behind it.
pub(crate) fn sum_over_chips(b: &mut ModuleBuilder, words: &[u64], rows: u64, x: Val) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[0]]
            &&& joins::<Add>(
                attr_words(words@),
                old(b).on() as int,
                rows as int,
                old(b).m(x),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if words.len() != 3 {
        return refuse("add", "not three words");
    }
    let (length, terms, stored) = (words[0], words[1], words[2]);
    b.has_right_books();
    let chips = b.chips();
    if terms != chips {
        return refuse("add", "another number of parts than there are chips");
    }
    let ghost was = *b;
    let element = format("add", stored)?;
    let x = row_value(b, "add", OperatorInput::Rows(x), rows, length)?;
    let same = in_format(b, x, element)?;
    let ghost m_same = b.m(same);
    let sum = b.all_reduce(same, chips)?;
    let ghost m_sum = b.m(sum);
    let made = b.barrier(sum)?;
    let note = LoweringNote::Joined {
        of: ProvedOperator::Add,
        words: slice_to_vec(words),
        rows,
        parts: x,
        value: made,
    };
    proof {
        if was.wf() {
            was.lemma_typed_as(x);
            b.lemma_typed_as(sum);
            b.lemma_typed_as(made);
            let to = Ty { element, shape: seq![rows, length] };
            lemma_barrier(m_sum, to);
            lemma_sum_over_chips(
                attr_words(words@),
                chips as int,
                SummedValues { x: was.m(x), same: m_same, sum: m_sum, out: b.m(made) },
                was.type_of(x),
                to,
                to,
            );
            reveal(LoweringNote::holds);
        }
    }
    b.note(note);
    Ok(made)
}

/// Every word but the first is `own`.
fn all_of_width(words: &[u64], own: u64) -> (r: bool)
    ensures
        r ==> forall|j: int| 1 <= j < words@.len() ==> #[trigger] words@[j] == own,
{
    let mut k: usize = 1;
    while k < words.len()
        invariant
            1 <= k,
            forall|j: int| 1 <= j < k && j < words@.len() ==> #[trigger] words@[j] == own,
        decreases words@.len() - k,
    {
        if words[k] != own {
            return false;
        }
        k += 1;
    }
    true
}

/// `coral/concat` of one place, words 1 and then one width a chip, all the same, where chip `p` has
/// row `p`: the parts `x` one behind the other. It moves numbers as they are, so it takes the bits
/// of numbers as well.
pub(crate) fn parts_in_order(b: &mut ModuleBuilder, words: &[u64], rows: u64, x: Val) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let own = old(b).type_of(x).shape[1];
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: old(b).type_of(x).element,
                shape: seq![rows, (own * old(b).on()) as u64],
            })
            &&& in_order(final(b).m(v), old(b).m(x), old(b).on() as int, own as int)
            &&& concats(
                attr_words(words@),
                old(b).on() as int,
                rows as int,
                old(b).m(x),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let chips = b.chips();
    if words.len() < 2 || words.len() as u64 - 1 != chips || words[0] != 1 {
        return refuse("concat", "not one place and one width a chip");
    }
    let own = words[1];
    if !all_of_width(words, own) {
        return refuse("concat", "parts of more than one width");
    }
    let ghost was = *b;
    let x = row_value(b, "concat", OperatorInput::Rows(x), rows, own)?;
    let made = b.all_gather(x, Cut { axis: 1, parts: chips })?;
    let note = LoweringNote::Joined {
        of: ProvedOperator::Concat,
        words: slice_to_vec(words),
        rows,
        parts: x,
        value: made,
    };
    proof {
        if was.wf() {
            let (given, to) = (was.type_of(x), b.type_of(made));
            assert(1 * own == own * 1);
            assert(to.shape =~= seq![rows, (own * chips) as u64]);
            was.lemma_typed_as(x);
            b.lemma_typed_as(made);
            lemma_gathered(b.m(made), was.m(x), chips, given, to);
            lemma_concats(
                attr_words(words@),
                chips as int,
                rows as int,
                (was.m(x), b.m(made)),
                given,
                to,
            );
            let ws = attr_words(words@);
            assert(forall|p: int| 0 < p < ws.len() ==> #[trigger] ws[p] == ws[1]) by {
                assert forall|p: int| 0 < p < ws.len() implies #[trigger] ws[p] == ws[1] by {
                    assert(words@[p] == own);
                }
            }
            reveal(LoweringNote::holds);
        }
    }
    b.note(note);
    Ok(made)
}

} // verus!
