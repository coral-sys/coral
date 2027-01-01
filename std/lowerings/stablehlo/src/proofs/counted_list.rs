//! **How many of a row's truths hold** (`counted_up`), one number of f32 a row: what
//! [`crate::emit::lists`] makes of the places of a part that have an entry, and what
//! `coral/entries-of-part` gives for it.
//!
//! The count is asked in an exact run alone, and where each of the row's truths is known
//! (`lemma_counted_row`).
#[cfg(verus_keep_ghost)]
use super::{
    fronts::sums::lemma_folded_ints, greedy::lemma_row_folded, rows::*,
    rows_stand::lemma_those_before, store::*,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Fold, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// Of the row's places the first `m` are true, and no other.
pub(crate) open spec fn first_are_true(
    seen: HloValue,
    (c, t): (int, int),
    (places, m): (int, int),
) -> bool {
    &&& 0 <= m <= places
    &&& forall|j: int| 0 <= j < places ==> #[trigger] cell(seen, c, t, j) == truth(j < m)
}

/// 1 where the truth holds, else 0.
pub(crate) open spec fn ones_of(seen: HloMeaning, (rows, places): (u64, u64)) -> HloMeaning {
    let t = Ty { element: Element::I32, shape: seq![rows, places] };
    means::select(seen, means::constant(Number::Int(1), t), means::constant(Number::Int(0), t), t)
}

/// How many truths of each row hold, `[rows, 1]` in f32.
// verus-lint: allow(no-new-open-spec): what a text counts, which the promise of a public function names
pub open(crate) spec fn counted_up(seen: HloMeaning, (rows, places): (u64, u64)) -> HloMeaning {
    means::reshape(
        means::convert(
            means::reduce(
                Fold::Add,
                seq![1usize],
                ones_of(seen, (rows, places)),
                Ty { element: Element::I32, shape: seq![rows] },
            ),
            Ty { element: Element::F32, shape: seq![rows] },
        ),
        Ty { element: Element::F32, shape: seq![rows, 1] },
    )
}

/// **The count of one row** is the number of its first places that are true, if no other is.
pub(crate) proof fn lemma_counted_row(
    seen: HloMeaning,
    (rows, places): (u64, u64),
    (w, c, t): (RunStart, int, int),
    m: int,
)
    requires
        w.exact && 0 <= t < rows && places <= i32::MAX,
        first_are_true(seen(w), (c, t), (places as int, m)),
    ensures
        cell(counted_up(seen, (rows, places))(w), c, t, 0) == HloNum::Real(m as real),
{
    let holds = |j: int| j < m;
    let (ones, one, line) = (
        ones_of(seen, (rows, places)),
        |j: int| 1int,
        Ty { element: Element::I32, shape: seq![rows] },
    );
    let g = |j: int| cell(ones(w), c, t, j);
    assert forall|j: int| 0 <= j < places implies #[trigger] g(j) == HloNum::Int(
        if holds(j) {
            one(j)
        } else {
            0
        },
    ) by {
        assert(cell(seen(w), c, t, j) == truth(j < m));
        reveal(select);
        reveal(number);
    }
    lemma_those_before(holds, m, places as int);
    lemma_folded_ints(Element::I32, g, holds, one, places as int);
    assert(ones(w).ty.shape == seq![rows, places]) by {
        reveal(select);
    }
    lemma_row_folded(Fold::Add, ones, line, (rows, places), w, (c, t));
    // Row `t` of a line is place 0 of row `t` of a square with one column.
    lemma_flat_one(rows, t);
    lemma_flat_more(seq![rows], seq![t], 1, 0);
    lemma_mul_basics(t);
    assert(seq![rows].push(1u64) =~= seq![rows, 1u64] && seq![t].push(0int) =~= seq![t, 0int]);
    super::block_places::lemma_one_length(rows, t);
    reveal(converted);
}

} // verus!
