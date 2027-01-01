//! Small facts of products of real numbers, each from those that `support/math` has: the lemmas of
//! the rounding name the numbers, and these say what becomes of them.
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::*,
    vector::{lemma_quotient_multiple, lemma_quotient_times},
};
use vstd::prelude::*;

verus! {

/// Equal factors have equal products, on either side.
pub(crate) proof fn lemma_same_factor(a: real, b: real, u: real)
    requires
        a == b,
    ensures
        a * u == b * u && u * a == u * b,
{
}

/// A positive factor keeps an order.
pub(crate) proof fn lemma_in_order(a: real, b: real, u: real)
    requires
        u > 0real,
    ensures
        a < b ==> a * u < b * u,
        a <= b ==> a * u <= b * u,
{
    if a < b {
        lemma_real_mul_pos(u, b - a);
        lemma_real_distrib(u, a, b - a);
        assert(a + (b - a) == b);
        lemma_real_mul_comm(u, a);
        lemma_real_mul_comm(u, b);
    }
}

/// A positive factor in front keeps an order.
pub(crate) proof fn lemma_in_order_behind(u: real, a: real, b: real)
    requires
        u > 0real && a <= b,
    ensures
        u * a <= u * b,
{
    lemma_in_order(a, b, u);
    lemma_real_mul_comm(u, a);
    lemma_real_mul_comm(u, b);
}

/// Two factors, one after the other, are their product.
pub(crate) proof fn lemma_one_after_another(z: real, x: real, a: real, b: real, both: real)
    requires
        z == x * a && both == a * b,
    ensures
        z * b == x * both,
{
    lemma_same_factor(z, x * a, b);
    lemma_real_mul_assoc(x, a, b);
    lemma_same_factor(both, a * b, x);
}

/// A factor of the first of two comes in front of both.
pub(crate) proof fn lemma_comes_in_front(z: real, x: real, a: real, b: real, both: real)
    requires
        z == x * a && both == x * b,
    ensures
        z * b == a * both,
{
    lemma_one_after_another(z, x, a, b, a * b);
    lemma_real_mul_left_comm(a, x, b);
    lemma_same_factor(both, x * b, a);
}

/// A minus goes through a product.
pub(crate) proof fn lemma_minus_through(a: real, b: real)
    ensures
        a * (-1real * b) == -(a * b),
{
    lemma_real_distrib(a, b, -b);
    lemma_same_factor(b + (-b), 0real, a);
    lemma_same_factor(-1real * b, -b, a);
    assert(a * 0real == 0real);
}

/// And through a quotient.
pub(crate) proof fn lemma_minus_over(a: real, d: real)
    requires
        d > 0real,
    ensures
        a / d == -((-a) / d),
{
    let v = (-a) / d;
    lemma_quotient_times(-a, d);
    lemma_minus_through(d, v);
    lemma_same_factor(-1real * v, -v, d);
    lemma_real_mul_comm(d, v);
    lemma_real_mul_comm(d, -v);
    assert((-v) * d == a);
    lemma_quotient_multiple(-v, d);
}

} // verus!
