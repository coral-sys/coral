//! **A copy that travels as floats is no copy** (`proofs::moves::moved`): bits taken as numbers and
//! given back as bits. Read over the exact numbers it is the same row, so `moves` alone would not
//! see it. A chip may change the bits of a float, and the reading that says nothing of floats
//! refuses it.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{moves::*, outputs::*, rows::*};
use vstd::prelude::*;

verus! {

/// One number an item, for one item.
spec fn one_of(element: Element) -> Ty {
    Ty { element, shape: seq![1, 1] }
}

/// A row that is the integer 5.
spec fn five() -> HloMeaning {
    means::constant(Number::Int(5), one_of(Element::U16))
}

/// A row, read as floats and given back as the bits of these.
spec fn as_floats_and_back(x: HloMeaning) -> HloMeaning {
    means::bits_as(means::bits_as(x, one_of(Element::Bf16)), one_of(Element::U16))
}

/// The one number of a row of one: the whole slice.
spec fn whole_run() -> Origin {
    run_from(1, 0, 1)
}

/// **The row itself is that slice of it.**
proof fn a_row_is_its_own_whole_slice(x: HloMeaning)
    ensures
        moved(x, seq![x], 1, 1, whole_run()),
{
    reveal(moved);
    reveal(moved_on);
}

/// **The one that travelled as floats is refused.**
proof fn a_copy_as_floats_is_refused()
    ensures
        !moved(as_floats_and_back(five()), seq![five()], 1, 1, whole_run()),
{
    let (x, out) = (five(), as_floats_and_back(five()));
    let w = RunStart {
        chips: 1,
        inputs: Seq::empty(),
        exact: false,
        decode: |e: Element, n: int| HloNum::Unknown,
        kernels: arbitrary(),
        own: arbitrary(),
    };
    reveal(number);
    reveal(rebitten);
    assert(cell(x(w), 0, 0, 0) == HloNum::Int(5));
    assert(cell(out(w), 0, 0, 0) == HloNum::Unknown);
    if moved(out, seq![x], 1, 1, whole_run()) {
        reveal(moved);
        reveal(moved_on);
        assert(moved_on(out, seq![x], 0, 1, 1, whole_run()));
        assert(whole_run()(0) == (0int, 0int));
        assert(cell(out(w), 0, 0, 0) == cell(seq![x][0](w), 0, 0, 0));
        assert(false);
    }
}

/// **And of numbers alone it is the operator's value**: where the row holds the bits of a number,
/// so does what travelled.
proof fn a_copy_as_floats_has_the_numbers(x: HloMeaning, w: RunStart, c: int, i: int, r: real)
    requires
        w.exact,
        x(w).ty == one_of(Element::U16),
        has_row(x(w), c, i, Element::Bf16, seq![r]),
    ensures
        has_row(as_floats_and_back(x)(w), c, i, Element::Bf16, seq![r]),
{
    reveal(has_row);
    reveal(rebitten);
    assert(is_number(cell(x(w), c, i, 0), Element::U16, Element::Bf16, r));
}

} // verus!
