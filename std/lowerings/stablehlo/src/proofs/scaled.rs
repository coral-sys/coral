//! **A weight of codes and scales is the value of their products** (`scaled_by`): number `[n, k]`
//! is code `[n, k]` times the scale of its block, by exact numbers. A program need not have that
//! value: it may multiply the scale into the rows, or into a block's part of a sum. What a port of
//! the contract reads is said by this value, and so is what a product over such a weight owes.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
use vstd::prelude::*;

verus! {

/// The exact product of two numbers; nothing is said where one is none.
// verus-lint: allow(no-new-open-spec): the words of a value that a statement names
pub open spec fn times_exactly(x: HloNum, y: HloNum) -> HloNum {
    match (x, y) {
        (HloNum::Real(a), HloNum::Real(b)) => HloNum::Real(a * b),
        _ => HloNum::Unknown,
    }
}

/// The place of the scale of code `i`: the block of `rows` rows and `columns` columns that it is
/// in.
// verus-lint: allow(no-new-open-spec): the words of a value that a statement names
pub open spec fn block_of(i: HloIndex, rows: u64, columns: u64) -> HloIndex {
    seq![i[0] / rows as int, i[1] / columns as int]
}

/// **The codes, each times the scale of its block**, in one run: `codes` has the shape of the
/// weight, and `scales` a number for each block, the last ones cut where the weight ends.
// verus-lint: allow(no-new-open-spec): the words of a value that a statement names
pub open spec fn scaled(
    w: RunStart,
    codes: HloValue,
    scales: HloValue,
    rows: u64,
    columns: u64,
) -> HloValue {
    made(
        w,
        Ty { element: Element::F32, shape: codes.ty.shape },
        |c: int, i: HloIndex|
            times_exactly((codes.at)(c, i), (scales.at)(c, block_of(i, rows, columns))),
    )
}

/// The same as a function of the run.
// verus-lint: allow(no-new-open-spec): the words of a value that a statement names
pub open spec fn scaled_by(
    codes: HloMeaning,
    scales: HloMeaning,
    rows: u64,
    columns: u64,
) -> HloMeaning {
    |w: RunStart| scaled(w, codes(w), scales(w), rows, columns)
}

/// **Its number at a place**: the product, in a run of exact numbers where both are numbers.
pub(crate) proof fn lemma_scaled_at(
    w: RunStart,
    (codes, scales): (HloMeaning, HloMeaning),
    (rows, columns): (u64, u64),
    (c, i): (int, HloIndex),
    (a, b): (real, real),
)
    requires
        w.exact && (codes(w).at)(c, i) == HloNum::Real(a),
        (scales(w).at)(c, block_of(i, rows, columns)) == HloNum::Real(b),
    ensures
        (scaled_by(codes, scales, rows, columns)(w).at)(c, i) == HloNum::Real(a * b),
        scaled_by(codes, scales, rows, columns)(w).ty == (Ty {
            element: Element::F32,
            shape: codes(w).ty.shape,
        }),
{
}

/// **Value `x` has the numbers of the weight**: a float of the weight's shape, and where a code and
/// its scale are numbers, their exact product. How a program made it is not said; `x` may be of a
/// smaller type, for how a number is rounded is never claimed.
#[verifier::opaque]
pub open spec fn is_scaled(
    x: HloMeaning,
    (codes, scales): (HloMeaning, HloMeaning),
    (rows, columns): (u64, u64),
    shape: Seq<u64>,
) -> bool {
    forall|w: RunStart|
        w.exact ==> {
            let (v, all) = (#[trigger] x(w), scaled_by(codes, scales, rows, columns)(w));
            &&& float_format(v.ty.element) && v.ty.shape == shape
            &&& forall|c: int, i: HloIndex|
                inside(shape, i) && (all.at)(c, i) is Real ==> #[trigger] (v.at)(c, i) == (all.at)(
                    c,
                    i,
                )
        }
}

} // verus!
