//! **Operations on single elements go along** ([`crate::meaning::lines_say`]): where all that is
//! said of the operands' elements is what they are, the same is true of an integer that an
//! operation makes of them. An operation says nothing where nothing is said of what it reads.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Order, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{lines_say::*, num::*, ops::*, RunStart};
use vstd::prelude::*;

verus! {

/// An operation on one element.
pub(crate) proof fn lemma_one_follows(op: UnaryOperation, e: Element, x: HloNum, y: HloNum)
    requires
        follows_at(x, y) && !float_format(e),
    ensures
        follows_at(one(op, e, x), one(op, e, y)),
{
    reveal(one);
}

/// An operation on two.
pub(crate) proof fn lemma_two_follow(
    op: BinaryOperation,
    e: Element,
    (x, p): (HloNum, HloNum),
    (y, q): (HloNum, HloNum),
)
    requires
        follows_at(x, y) && follows_at(p, q) && !float_format(e),
    ensures
        follows_at(two(op, e, x, p), two(op, e, y, q)),
{
    reveal(two);
    reveal(two_integers);
}

/// A comparison.
pub(crate) proof fn lemma_compared_follows(
    order: Order,
    (x, p): (HloNum, HloNum),
    (y, q): (HloNum, HloNum),
)
    requires
        follows_at(x, y) && follows_at(p, q),
    ensures
        follows_at(compared(order, x, p), compared(order, y, q)),
{
    reveal(compared);
}

/// The same number in another type.
pub(crate) proof fn lemma_converted_follows(e: Element, x: HloNum, y: HloNum)
    requires
        follows_at(x, y) && !float_format(e),
    ensures
        follows_at(converted(x, e), converted(y, e)),
{
    reveal(converted);
}

/// The same bits in another type.
pub(crate) proof fn lemma_rebitten_follows(
    decode: spec_fn(Element, int) -> HloNum,
    (from, to): (Element, Element),
    x: HloNum,
    y: HloNum,
)
    requires
        follows_at(x, y) && !float_format(to),
    ensures
        follows_at(rebitten(decode, x, from, to), rebitten(decode, y, from, to)),
{
    reveal(rebitten);
}

/// A fold.
pub(crate) proof fn lemma_folded_follows(
    f: Fold,
    e: Element,
    g: spec_fn(int) -> HloNum,
    h: spec_fn(int) -> HloNum,
    n: int,
)
    requires
        !float_format(e),
        forall|k: int| 0 <= k < n ==> follows_at(#[trigger] g(k), h(k)),
    ensures
        follows_at(folded(f, e, g, n), folded(f, e, h, n)),
    decreases n,
{
    if n <= 0 {
        reveal(neutral);
    } else if n > 1 {
        lemma_folded_follows(f, e, g, h, n - 1);
        assert(follows_at(g(n - 1), h(n - 1)));
        lemma_two_follow(
            repeated(f),
            e,
            (folded(f, e, g, n - 1), g(n - 1)),
            (folded(f, e, h, n - 1), h(n - 1)),
        );
    } else {
        assert(follows_at(g(0), h(0)));
    }
}

// ---------------------------------------------------------------- A whole value
/// Two runs that differ in what they have of their own and in what is said of the pinned kernels
/// alone, in the reading that says nothing of floats. Only a call reads the kernels.
pub(crate) open spec fn but_for_own(w: RunStart, v: RunStart) -> bool {
    v == (RunStart { own: v.own, kernels: v.kernels, ..w }) && !w.exact
}

/// One element of it.
pub(crate) proof fn lemma_at(x: HloValue, y: HloValue, c: int, i: HloIndex)
    requires
        follows(x, y),
    ensures
        x.ty == y.ty && follows_at((x.at)(c, i), (y.at)(c, i)),
{
    reveal(follows);
}

/// The types are one.
pub(crate) proof fn lemma_one_type(x: HloValue, y: HloValue)
    requires
        follows(x, y),
    ensures
        x.ty == y.ty,
{
    reveal(follows);
}

/// **A value follows if its integers do**: of floats nothing is said.
pub(crate) proof fn lemma_made_follows(
    (w, v): (RunStart, RunStart),
    to: Ty,
    f: spec_fn(int, HloIndex) -> HloNum,
    g: spec_fn(int, HloIndex) -> HloNum,
)
    requires
        but_for_own(w, v),
        !float_format(to.element) ==> forall|c: int, i: HloIndex|
            follows_at(#[trigger] f(c, i), g(c, i)),
    ensures
        follows(made(w, to, f), made(v, to, g)),
{
    let (x, y) = (made(w, to, f), made(v, to, g));
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (x.at)(c, i), (y.at)(c, i)) by {
        if !float_format(to.element) {
            assert(follows_at(f(c, i), g(c, i)));
        }
    }
    reveal(follows);
}

/// What a line reads follows too, whatever it picks.
pub(crate) proof fn lemma_read_follows(
    x: HloValue,
    y: HloValue,
    pick: spec_fn(int, HloIndex) -> int,
)
    requires
        follows(x, y),
    ensures
        follows(read_as(x, pick), y),
{
    let z = read_as(x, pick);
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (z.at)(c, i), (y.at)(c, i)) by {
        lemma_at(x, y, c, i);
    }
    lemma_one_type(x, y);
    reveal(follows);
}

} // verus!
