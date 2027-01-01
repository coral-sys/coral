//! **Rows in pages, and their bytes.** A pool has pages of `rows` rows each, so row `rows * p + i`
//! of the pool is row `i` of page `p`, and a part of a row begins some bytes into it. Which page
//! and row a place has is said by `lemma_row_digits` and `lemma_page_entry` of
//! [`index`](crate::index); here it is said that a place has no second page and row, and that two
//! elements of one part of a row share no byte.
#[cfg(verus_keep_ghost)]
use crate::index::lemma_page_entry;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
    lemma_mul_nonnegative, lemma_mul_strict_inequality_converse, lemma_mul_strictly_positive,
    lemma_mul_upper_bound,
};
use vstd::prelude::*;

verus! {

/// The product of two numbers above 0 is above 0, and at most the product of their bounds.
pub proof fn lemma_product_up_to(a: int, b: int, x: int, y: int)
    requires
        0 < a <= x && 0 < b <= y,
    ensures
        0 < a * b <= x * y,
{
    lemma_mul_strictly_positive(a, b);
    lemma_mul_upper_bound(a, x, b, y);
}

/// A multiple of `k` with one more `k` is no more than any greater multiple.
pub proof fn lemma_next_multiple(k: int, a: int, b: int)
    requires
        0 <= k && a < b,
    ensures
        k * a + k <= k * b,
{
    lemma_mul_inequality(a + 1, b, k);
    lemma_mul_is_commutative(a + 1, k);
    lemma_mul_is_commutative(b, k);
    lemma_mul_is_distributive_add(k, a, 1);
}

/// A row below `rows * pages` lies in one of the pages.
pub proof fn lemma_page_of_pool(rows: int, pages: int, p: int, i: int)
    requires
        0 < rows && 0 <= i,
        rows * p + i < rows * pages,
    ensures
        p < pages,
{
    lemma_mul_is_commutative(rows, p);
    lemma_mul_is_commutative(rows, pages);
    lemma_mul_strict_inequality_converse(p, pages, rows);
}

/// A row of the pool is one row of one page.
pub proof fn lemma_one_place(rows: int, p: int, i: int, q: int, k: int)
    requires
        0 <= i < rows && 0 <= k < rows,
        rows * p + i == rows * q + k,
    ensures
        p == q && i == k,
{
    lemma_page_entry(rows, 0, rows * p + i, p, i);
    lemma_page_entry(rows, 0, rows * p + i, q, k);
}

// ---------------------------------------------------------------- Bytes
/// Element `e` of a part of `n` elements of `w` bytes, `at` bytes into the row, lies in the part.
pub proof fn lemma_in_part(at: int, w: int, n: int, e: int)
    requires
        0 <= w && 0 <= e < n,
    ensures
        at <= at + w * e && at + w * e + w <= at + w * n,
{
    lemma_mul_nonnegative(w, e);
    lemma_next_multiple(w, e, n);
}

/// Two elements of one part share no byte.
pub proof fn lemma_elements_apart(at: int, w: int, e: int, f: int)
    requires
        0 <= w && e < f,
    ensures
        at + w * e + w <= at + w * f,
{
    lemma_next_multiple(w, e, f);
}

} // verus!
