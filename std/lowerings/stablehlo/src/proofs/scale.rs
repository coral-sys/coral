//! `coral/scale`: a row times the fraction of the operator's words is its value.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, gated::lemma_given, rows::*};
#[cfg(verus_keep_ghost)]
use coral_op_dense::scale::{scale_exact, Scale};
use vstd::prelude::*;

verus! {

/// `same` has the numbers of what is given, `x`, and `out` those of it times the fraction.
pub(crate) open spec fn times_fraction(
    (x, same, out): (HloMeaning, HloMeaning, HloMeaning),
    (over, under): (i64, u64),
    to: Ty,
) -> bool {
    let by = means::constant(Number::Ratio(over, under), to);
    same_numbers(same, x) && same_numbers(
        out,
        means::binary(BinaryOperation::Multiply, same, by, to),
    )
}

/// **Each element times the fraction is the operator's value**: `types` are those of what is given
/// and of the result.
pub(crate) proof fn lemma_scale(
    words: Seq<nat>,
    v: (HloMeaning, HloMeaning, HloMeaning),
    by: (i64, u64),
    to: Ty,
    types: (Ty, Ty),
)
    requires
        words.len() == 4 && words[1] == by.0 && words[2] == by.1 && by.1 > 0,
        float_format(to.element) && float_format(types.1.element),
        to.shape.len() == 2 && to.shape[1] == words[0],
        typed_as(v.0, types.0) && types.0.shape == to.shape,
        typed_as(v.2, types.1) && types.1.shape == to.shape,
        times_fraction(v, by, to),
    ensures
        lowers::<Scale>(words, to.shape[0] as int, seq![OperandMeaning::Rows(v.0)], v.2),
{
    reveal(tensors_at);
    let xs = seq![OperandMeaning::Rows(v.0)];
    let (x, same, out) = v;
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < to.shape[0] implies #[trigger] lowers_at::<Scale>(
        words,
        xs,
        out,
        w,
        c,
        i,
    ) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && scale_exact(words, ins) is Some {
            let want = scale_exact(words, ins)->0;
            assert(x(w).ty.shape == to.shape && out(w).ty == types.1) by {
                reveal(typed_as);
            }
            lemma_given(xs, 0, x, same, w, c, i);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell(out(w), c, i, e)
                == HloNum::Real(want[e]) by {
                assert(cell(same(w), c, i, e) == HloNum::Real(ins[0][0][e]));
                assert(by.0 as real == words[1] as real && by.1 as real == words[2] as real);
                reveal(number);
                reveal(two);
                reveal(two_reals);
                reveal(same_numbers);
            }
            lemma_row_is(out(w), c, i, want);
        }
    }
}

} // verus!
