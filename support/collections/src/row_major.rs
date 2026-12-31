//! **Row-major index laws.** A table of `rows` rows of `width` items each, stored flat, keeps item
//! `(r, c)` at `r * width + c`. These lemmas state the two facts a flat table needs: a row lies
//! inside the table, and two distinct cells never share an index. [`crate::grid`] and
//! [`crate::parts`] use them, and so do other crates that keep flat tables. The proofs use vstd's
//! multiplication lemmas, so this crate needs no nonlinear arithmetic of its own.
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// **Row `r` of a table lies inside it**: its last item ends at or before `rows * width`.
pub proof fn lemma_row_inside(r: int, rows: int, width: int)
    requires
        0 <= r < rows,
        0 <= width,
    ensures
        0 <= r * width,
        r * width + width <= rows * width,
{
    lemma_mul_nonnegative(r, width);
    lemma_next_row(r, rows, width);
}

/// Row `r + 1` starts at or before row `s` when `r < s`: `r * width + width <= s * width`.
proof fn lemma_next_row(r: int, s: int, width: int)
    requires
        r < s,
        0 <= width,
    ensures
        r * width + width <= s * width,
{
    lemma_mul_inequality(r + 1, s, width);
    lemma_mul_is_distributive_add_other_way(width, r, 1);
}

/// **Distinct cells have distinct flat indices**: equal indices with both columns inside the row
/// mean the same cell.
pub proof fn lemma_cell_unique(r1: int, c1: int, r2: int, c2: int, width: int)
    requires
        0 <= r1,
        0 <= r2,
        0 <= c1 < width,
        0 <= c2 < width,
        r1 * width + c1 == r2 * width + c2,
    ensures
        r1 == r2,
        c1 == c2,
{
    if r1 < r2 {
        lemma_next_row(r1, r2, width);
    } else if r2 < r1 {
        lemma_next_row(r2, r1, width);
    }
}

} // verus!
