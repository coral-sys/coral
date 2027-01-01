//! **What a clamp of an integer that is not known says, and what not** (`meaning::ops::clamp`): it
//! lies between the bounds. That two of them are one integer it does not say, of two clamps of one
//! operand as little as of two chips. A sampler's token is such an integer, and a chip owes nobody
//! that it draws alike twice.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{cases::as_they_are, rows::cell};
use vstd::prelude::*;

verus! {

/// One integer for one item.
spec fn token_type() -> Ty {
    Ty { element: Element::I32, shape: seq![1, 1] }
}

/// An integer of which nothing is known, as the token of a row that is not finite.
spec fn unknown_token() -> HloMeaning {
    |w: RunStart| HloValue { ty: token_type(), at: |c: int, i: HloIndex| HloNum::Unknown }
}

/// It from -2 to 9, by clamp `at`.
spec fn ranged(at: int) -> HloMeaning {
    means::clamp(at, (-2, 9), unknown_token(), token_type())
}

/// A run whose clamps were given the number of the clamp and of the chip together.
spec fn some_run() -> RunStart {
    RunStart {
        chips: 2,
        inputs: Seq::empty(),
        exact: true,
        decode: |e: Element, n: int| HloNum::Unknown,
        kernels: arbitrary(),
        own: RunsOwn { integers: |at: int, c: int, i: HloIndex| at + c, ..as_they_are() },
    }
}

/// What chip `c` has of clamp `at`.
proof fn lemma_token(at: int, c: int)
    requires
        0 <= at + c <= 9,
    ensures
        cell(ranged(at)(some_run()), c, 0, 0) == HloNum::Int(at + c),
{
    reveal(pressed);
}

/// **Two clamps of one operand may give two integers.**
proof fn two_clamps_may_differ()
    ensures
        exists|w: RunStart| #[trigger] is_own(w.own) && ranged(0)(w) != ranged(1)(w),
{
    let w = some_run();
    super::lemma_as_they_are();
    lemma_token(0, 0);
    lemma_token(1, 0);
    assert(is_own(w.own) && ranged(0)(w) != ranged(1)(w));
}

/// **So may two chips.** The first chip's is given to all behind it, and only then have they one.
proof fn two_chips_may_differ()
    ensures
        exists|w: RunStart| #[trigger]
            is_own(w.own) && cell(ranged(0)(w), 0, 0, 0) != cell(ranged(0)(w), 1, 0, 0),
{
    let w = some_run();
    super::lemma_as_they_are();
    lemma_token(0, 0);
    lemma_token(0, 1);
    assert(is_own(w.own) && cell(ranged(0)(w), 0, 0, 0) != cell(ranged(0)(w), 1, 0, 0));
}

} // verus!
