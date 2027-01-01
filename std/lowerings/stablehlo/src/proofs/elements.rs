//! **Element by element**: facts of single operations that every operator's proof starts from. Each
//! takes one of the builder's equations, so none of them opens the meaning of a whole program.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// **`y` is the numbers of `x` as floats**, over the exact reals, wherever `x` is known: the same
/// value in another float format, or integers taken to one.
#[verifier::opaque]
pub open spec fn same_numbers(y: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && is_known(x(w).ty.element, (x(w).at)(c, i)) ==> (#[trigger] (y(w).at)(c, i))
            == HloNum::Real(real_of((x(w).at)(c, i)))
}

/// A value of floats has its own numbers.
pub proof fn lemma_same(x: HloMeaning, to: Ty)
    requires
        typed_as(x, to),
        float_format(to.element),
    ensures
        same_numbers(x, x),
{
    reveal(typed_as);
    reveal(same_numbers);
}

/// The numbers of a value that was converted to a float format are its own.
pub proof fn lemma_converted(x: HloMeaning, to: Ty)
    requires
        float_format(to.element),
    ensures
        same_numbers(means::convert(x, to), x),
{
    reveal(converted);
    reveal(same_numbers);
}

/// The value has an integer nowhere. One of a float format is not known to: what a program is given
/// may be anything.
#[verifier::opaque]
pub(crate) open spec fn no_integer(x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex| !((#[trigger] (x(w).at)(c, i)) is Int)
}

/// What was converted to a float format has no integer.
pub(crate) proof fn lemma_converted_no_integer(x: HloMeaning, to: Ty)
    requires
        float_format(to.element),
    ensures
        no_integer(means::convert(x, to)),
{
    reveal(converted);
    reveal(no_integer);
}

/// A sum of floats has none if one of its terms has none.
pub(crate) proof fn lemma_added_no_integer(x: HloMeaning, y: HloMeaning, to: Ty)
    requires
        float_format(to.element),
        no_integer(y),
    ensures
        no_integer(means::binary(BinaryOperation::Add, x, y, to)),
{
    reveal(two);
    reveal(two_reals);
    reveal(no_integer);
    let sum = means::binary(BinaryOperation::Add, x, y, to);
    assert forall|w: RunStart, c: int, i: HloIndex| !((#[trigger] (sum(w).at)(c, i)) is Int) by {
        assert(!((y(w).at)(c, i) is Int));
    }
}

/// **Wherever a rounded value is known, the value before its rounding is the same number**: a
/// rounding makes nothing known that was not.
pub(crate) proof fn lemma_before_rounding(x: HloMeaning, to: Ty)
    requires
        float_format(to.element),
        no_integer(x),
    ensures
        same_numbers(x, means::convert(x, to)),
{
    reveal(converted);
    reveal(same_numbers);
    reveal(no_integer);
    let rounded = means::convert(x, to);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.exact && is_known(rounded(w).ty.element, (rounded(w).at)(c, i)) implies (#[trigger] (x(
        w,
    ).at)(c, i)) == HloNum::Real(real_of((rounded(w).at)(c, i))) by {
        assert(!((x(w).at)(c, i) is Int));
    }
}

/// A row of floats whose elements are those of `t` is `t`.
pub proof fn lemma_row_is(v: HloValue, c: int, i: int, t: Tensor)
    requires
        float_format(v.ty.element) && v.ty.shape.len() == 2,
        v.ty.shape[1] == t.len(),
        forall|e: int| 0 <= e < t.len() ==> #[trigger] cell(v, c, i, e) == HloNum::Real(t[e]),
    ensures
        is_row(v, c, i),
        row_of(v, c, i) == t,
{
    reveal(is_row);
    reveal(row_of);
    assert(row_of(v, c, i) =~= t);
}

} // verus!
