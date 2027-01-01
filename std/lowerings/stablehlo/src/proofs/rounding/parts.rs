//! **A number divided by some of a few fixed powers of two gets where dividing by two again and
//! again gets**: just below a bound, and no further. Each power may be at most one more than the
//! sum of those behind it.
#[cfg(verus_keep_ghost)]
use coral_math::{field::pow2_real, index::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::rounding::reals::*;
#[cfg(verus_keep_ghost)]
use coral_op_quant::scale::lemma_pow2_real_next;
use vstd::prelude::*;

verus! {

/// `2^(a + b)` is `2^a` times `2^b`.
pub(crate) proof fn lemma_twos(a: int, b: int)
    ensures
        pow2_real(a + b) == pow2_real(a) * pow2_real(b),
        pow2_real(a) > 0real,
    decreases
            if b >= 0 {
                b
            } else {
                -b
            },
{
    let (x, y) = (pow2_real(a), pow2_real(b));
    lemma_pow2_real_next(a);
    if b > 0 {
        let z = pow2_real(b - 1);
        lemma_twos(a, b - 1);
        lemma_pow2_real_next(b - 1);
        lemma_pow2_real_next(a + b - 1);
        lemma_real_mul_left_comm(2real, x, z);
    } else if b < 0 {
        let z = pow2_real(b + 1);
        lemma_twos(a, b + 1);
        lemma_pow2_real_next(b);
        lemma_pow2_real_next(a + b);
        lemma_real_mul_left_comm(x, 2real, y);
    } else {
        vstd::arithmetic::power2::lemma2_to64();
        assert(pow2_real(0) == 1real);
        lemma_same_factor(pow2_real(0), 1real, x);
        assert(x * 1real == x);
    }
}

/// A larger power is no smaller number.
pub(crate) proof fn lemma_twos_grow(a: int, b: int)
    requires
        a <= b,
    ensures
        0real < pow2_real(a) <= pow2_real(b),
    decreases b - a,
{
    lemma_pow2_real_next(a);
    if a < b {
        lemma_twos_grow(a + 1, b);
    }
}

/// Two numbers stand to each other as their products with a positive one do.
pub(crate) proof fn lemma_order_kept(x: real, y: real, k: real)
    requires
        k > 0real,
    ensures
        x < y <==> x * k < y * k,
        x <= y <==> x * k <= y * k,
{
    if x < y {
        lemma_in_order(x, y, k);
    } else if y < x {
        lemma_in_order(y, x, k);
    }
}

/// `x` is past the bound: over it, or, where the bound itself is past, at least it.
pub(crate) open spec fn passes(x: real, bound: real, itself: bool) -> bool {
    x > bound || itself && x == bound
}

/// **On the way down**: `y` is `x` divided by `2^d`. It does not pass `bound` times `2^rest`, where
/// `rest` is the sum of the powers that are left; and if it was divided at all it passes half the
/// bound, so it was not divided too often.
pub(crate) open spec fn on_the_way(
    x: real,
    (bound, itself): (real, bool),
    rest: nat,
    (y, d): (real, nat),
) -> bool {
    &&& bound > 0real && y >= 0real && x == y * pow2_real(d as int)
    &&& !passes(y, bound * pow2_real(rest as int), itself)
    &&& d > 0 ==> passes(y, bound * pow2_real(-1), itself)
}

/// `x` stands at the beginning.
pub(crate) proof fn lemma_begins_down(x: real, (bound, itself): (real, bool), rest: nat)
    requires
        bound > 0real && x >= 0real,
        !passes(x, bound * pow2_real(rest as int), itself),
    ensures
        on_the_way(x, (bound, itself), rest, (x, 0)),
{
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(0) == 1real);
    lemma_same_factor(pow2_real(0), 1real, x);
    assert(x * 1real == x);
}

/// The step with a number that passes: divided, and further down.
proof fn lemma_divided(
    x: real,
    (bound, itself): (real, bool),
    (p, rest): (nat, nat),
    (y, d): (real, nat),
)
    requires
        on_the_way(x, (bound, itself), p + rest, (y, d)),
        p <= rest + 1,
        passes(y, bound * pow2_real(rest as int), itself),
    ensures
        on_the_way(x, (bound, itself), rest, (y * pow2_real(-p), d + p)),
{
    let (k, r) = (pow2_real(-p), rest as int);
    let z = y * k;
    // The number.
    lemma_twos(-p, (d + p) as int);
    let up = pow2_real((d + p) as int);
    assert(-p + (d + p) == d);
    lemma_one_after_another(z, y, k, up, k * up);
    // Below.
    let most = bound * pow2_real((p + rest) as int);
    lemma_twos((p + rest) as int, -p);
    lemma_one_after_another(most, bound, pow2_real((p + rest) as int), k, pow2_real(r));
    lemma_twos(-p, 0);
    lemma_order_kept(y, most, k);
    // And above half.
    let past = bound * pow2_real(r);
    lemma_twos(r, -p);
    lemma_one_after_another(past, bound, pow2_real(r), k, pow2_real(r - p));
    lemma_order_kept(past, y, k);
    lemma_twos_grow(-1, r - p);
    lemma_in_order_behind(bound, pow2_real(-1), pow2_real(r - p));
    lemma_real_mul_nonneg(y, k);
}

/// **One power**: the number is divided by `2^p` if it passes the bound times the powers behind,
/// and is on the way either way.
pub(crate) proof fn lemma_one_part(
    x: real,
    (bound, itself): (real, bool),
    (p, rest): (nat, nat),
    (y, d): (real, nat),
)
    requires
        on_the_way(x, (bound, itself), p + rest, (y, d)),
        p <= rest + 1,
    ensures
        passes(y, bound * pow2_real(rest as int), itself) ==> on_the_way(
            x,
            (bound, itself),
            rest,
            (y * pow2_real(-p), d + p),
        ),
        !passes(y, bound * pow2_real(rest as int), itself) ==> on_the_way(
            x,
            (bound, itself),
            rest,
            (y, d),
        ),
{
    if passes(y, bound * pow2_real(rest as int), itself) {
        lemma_divided(x, (bound, itself), (p, rest), (y, d));
    }
}

} // verus!
