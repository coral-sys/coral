//! `coral/rms-norm-plus-one`: `coral/rms-norm` of the stored weight and 1, which the lowering adds
//! first.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    norm::RmsNorm,
    norm_plus_one::{plus_one, RmsNormPlusOne},
};
use vstd::prelude::*;

verus! {

/// 1 and each number of `x`.
pub(crate) open spec fn one_more(x: HloMeaning, to: Ty) -> HloMeaning {
    means::binary(BinaryOperation::Add, means::constant(Number::Int(1), to), x, to)
}

/// The weight that the lowering makes is the operator's.
proof fn lemma_applied(weight: HloMeaning, same: HloMeaning, to: Ty, w: RunStart, c: int)
    requires
        w.exact,
        float_format(to.element),
        weight(w).ty.shape == to.shape,
        same_numbers(same, weight),
        is_flat(weight(w), c),
    ensures
        is_flat(one_more(same, to)(w), c),
        flat_of(one_more(same, to)(w), c) == plus_one(flat_of(weight(w), c)),
{
    let (v, x) = (one_more(same, to)(w), weight(w));
    reveal(is_flat);
    reveal(flat_of);
    assert forall|k: int| 0 <= k < volume(to.shape) implies #[trigger] (v.at)(
        c,
        unflat(to.shape, k),
    ) == HloNum::Real(1real + real_of((x.at)(c, unflat(to.shape, k)))) by {
        assert(is_known(x.ty.element, (x.at)(c, unflat(to.shape, k))));
        assert(1i64 as real == 1real);
        reveal(same_numbers);
        reveal(number);
        reveal(two);
        reveal(two_reals);
    }
    assert(flat_of(v, c) =~= plus_one(flat_of(x, c)));
}

/// **`rms-norm` with that weight is the operator's value.**
pub(crate) proof fn lemma_plus_one(
    words: Seq<nat>,
    rows: int,
    x: OperandMeaning,
    weight: (HloMeaning, Ty),
    same: HloMeaning,
    to: Ty,
    out: HloMeaning,
)
    requires
        float_format(to.element),
        typed_as(weight.0, weight.1) && weight.1.shape == to.shape,
        same_numbers(same, weight.0),
        lowers::<RmsNorm>(words, rows, seq![x, OperandMeaning::Flat(one_more(same, to))], out),
    ensures
        lowers::<RmsNormPlusOne>(words, rows, seq![x, OperandMeaning::Flat(weight.0)], out),
{
    reveal(tensors_at);
    let given = seq![x, OperandMeaning::Flat(weight.0)];
    let applied = seq![x, OperandMeaning::Flat(one_more(same, to))];
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<RmsNormPlusOne>(
        words,
        given,
        out,
        w,
        c,
        i,
    ) by {
        assert(lowers_at::<RmsNorm>(words, applied, out, w, c, i));
        reveal(lowers_at);
        if all_known(given, w, c, i) {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensors_at(given[0], w, c, i) is Some && tensors_at(given[1], w, c, i) is Some);
            assert(weight.0(w).ty.shape == to.shape) by {
                reveal(typed_as);
            }
            lemma_applied(weight.0, same, to, w, c);
            assert forall|a: int| 0 <= a < applied.len() implies (#[trigger] tensors_at(
                applied[a],
                w,
                c,
                i,
            )) is Some by {
                assert(a == 0 || a == 1);
            }
            let ins = tensors_of(given, w, c, i);
            assert(tensors_of(applied, w, c, i) =~= seq![ins[0], seq![plus_one(ins[1][0])]]);
        }
    }
}

} // verus!
