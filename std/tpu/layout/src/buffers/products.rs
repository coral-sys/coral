//! **Products of whole numbers**, as the proofs of the other modules need them. Each follows from
//! lemmas that vstd proves.
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    lemma_mul_nonzero, lemma_mul_strictly_positive,
};
use vstd::prelude::*;

verus! {

/// The order of two factors does not matter.
pub(crate) proof fn lemma_turned(a: int, b: int)
    ensures
        a * b == b * a,
{
    lemma_mul_is_commutative(a, b);
}

/// A product with 0 is 0.
pub(crate) proof fn lemma_nothing(a: int, b: int)
    requires
        a == 0 || b == 0,
    ensures
        a * b == 0,
{
    lemma_mul_nonzero(a, b);
}

/// Equal factors give equal products.
pub(crate) proof fn lemma_equal_times(a: int, b: int, c: int)
    requires
        a == b,
    ensures
        a * c == b * c,
        c * a == c * b,
{
}

/// A product with a larger factor is no smaller.
pub(crate) proof fn lemma_grows(a: int, b: int, c: int)
    requires
        a <= b,
        0 <= c,
    ensures
        a * c <= b * c,
        c * a <= c * b,
{
    lemma_mul_inequality(a, b, c);
    lemma_turned(a, c);
    lemma_turned(b, c);
}

/// The product of numbers that are not negative, and how large it is at least.
pub(crate) proof fn lemma_signs(a: int, b: int)
    requires
        0 <= a,
        0 <= b,
    ensures
        0 <= a * b,
        0 < a && 0 < b ==> 0 < a * b,
        0 < a ==> b <= a * b,
        0 < b ==> a <= a * b,
{
    lemma_mul_nonnegative(a, b);
    lemma_mul_strictly_positive(a, b);
    if 0 < a {
        lemma_grows(1, a, b);
    }
    if 0 < b {
        lemma_grows(1, b, a);
    }
}

/// The other factor of a positive product is positive.
pub(crate) proof fn lemma_factor(a: int, b: int)
    requires
        0 < a * b,
        0 < a,
    ensures
        0 < b,
{
    if b <= 0 {
        lemma_grows(b, 0, a);
    }
}

/// A product with a sum is the sum of the products.
pub(crate) proof fn lemma_times_sum(a: int, b: int, c: int)
    ensures
        a * (b + c) == a * b + a * c,
        (b + c) * a == b * a + c * a,
{
    lemma_mul_is_distributive_add(a, b, c);
    lemma_mul_is_distributive_add_other_way(a, b, c);
}

/// Three factors in another order.
pub(crate) proof fn lemma_reorder(a: int, b: int, c: int)
    ensures
        a * (b * c) == (a * b) * c,
        a * (b * c) == b * (a * c),
        a * c == c * a,
{
    lemma_mul_is_associative(a, b, c);
    lemma_mul_is_associative(b, a, c);
    lemma_turned(a, b);
    lemma_turned(a, c);
}

/// **A number in two digits**, `q` with `n` values and `r` with `m`: it is below `n * m` exactly if
/// `q` is below `n`.
pub(crate) proof fn lemma_digit_below(q: int, n: int, r: int, m: int)
    requires
        0 <= r < m,
    ensures
        q * m == m * q,
        n * m == m * n,
        0 <= q < n ==> 0 <= q * m && q * m + m <= n * m,
        0 <= q * m + r < n * m ==> 0 <= q < n,
{
    lemma_turned(q, m);
    lemma_turned(n, m);
    if 0 <= q < n {
        lemma_signs(q, m);
        lemma_grows(q + 1, n, m);
        lemma_times_sum(m, q, 1);
    }
    if q < 0 {
        lemma_grows(q, -1, m);
    }
    if n <= q {
        lemma_grows(n, q, m);
    }
}

} // verus!
