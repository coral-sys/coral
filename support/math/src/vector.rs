//! **Row functions over the real functions**: the SiLU activation, softmax, the frequencies of
//! rotary position embedding with the rule that stretches them for long contexts, and the rotation
//! by its angles.
#[cfg(verus_keep_ghost)]
use crate::norm::mean_square;
#[cfg(verus_keep_ghost)]
use crate::real::{power, root};
#[cfg(verus_keep_ghost)]
use crate::sum::{lemma_sum_range_nonneg, lemma_sum_range_pos, sum};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp, pi};
use vstd::prelude::*;

verus! {

/// **The sigmoid-weighted linear unit** at `x`.
pub open spec fn silu(x: real) -> real {
    x / (1real + exp(-x))
}

/// `sum_j exp(z[j])`, softmax's denominator.
pub open spec fn softmax_den(z: Seq<real>) -> real {
    sum(Seq::new(z.len(), |j: int| exp(z[j])))
}

/// **Softmax**: entry `i` is `exp(z[i]) / sum_j exp(z[j])`. Total: an empty row has no entry to
/// divide.
pub open spec fn softmax(z: Seq<real>) -> Seq<real> {
    Seq::new(z.len(), |i: int| exp(z[i]) / softmax_den(z))
}

/// Softmax's denominator is positive for a non-empty row (the exponential is positive,
/// `coral-real-axioms`' `axiom_exp_pos`).
pub proof fn lemma_softmax_den_pos(z: Seq<real>)
    requires
        z.len() >= 1,
    ensures
        softmax_den(z) > 0real,
{
    let t = Seq::new(z.len(), |j: int| exp(z[j]));
    let f = |j: int| t[j];
    assert forall|j: int| 0 <= j < z.len() implies #[trigger] f(j) >= 0real by {
        axiom_exp_pos(z[j]);
    }
    axiom_exp_pos(z[0]);
    lemma_sum_range_pos(f, 0, z.len() as int, 0);
}

/// **The rotation of rotary position embedding**, by the angles whose cosines are `c` and sines
/// `s`. Element `i` of the first half is paired with the element half a row further on (the
/// half-split form).
pub open spec fn turned(x: Seq<real>, c: Seq<real>, s: Seq<real>) -> Seq<real> {
    let half = x.len() / 2;
    Seq::new(
        x.len(),
        |i: int|
            x[i] * c[i] + (if i < half {
                -x[i + half]
            } else {
                x[i - half]
            }) * s[i],
    )
}

/// How the frequencies of a model are stretched for a context longer than its original training
/// context.
pub ghost struct Stretch {
    /// The slow frequencies are divided by this.
    pub factor: real,
    /// Frequencies with fewer turns than this over the original context are slow.
    pub low: real,
    /// Frequencies with more turns than this over the original context are left alone.
    pub high: real,
    /// The original context, in positions.
    pub original: real,
}

/// The `i`-th of `half` frequencies before stretching: `theta^(-i / half)`, as a power of the
/// `half`-th root of `theta`. `None` where that root does not exist or is zero.
pub open spec fn frequency(theta: real, half: nat, i: nat) -> Option<real> {
    match root(half, theta) {
        Some(r) => if r > 0real {
            Some(1real / power(r, i))
        } else {
            None
        },
        None => None,
    }
}

/// The turns frequency `f` makes over the original context: `original f / (2 pi)`.
pub open spec fn turns(f: real, s: Stretch) -> real {
    s.original * f / (2real * pi())
}

/// Frequency `f` stretched: divided when slow, unchanged when fast, and blended between the two in
/// between, by its turns over the original context.
pub open spec fn stretched(f: real, s: Stretch) -> real {
    let blend = (turns(f, s) - s.low) / (s.high - s.low);
    if turns(f, s) < s.low {
        f / s.factor
    } else if turns(f, s) > s.high {
        f
    } else {
        (1real - blend) * (f / s.factor) + blend * f
    }
}

/// The mean of the squares of a row is not negative.
pub proof fn lemma_mean_square_nonneg(x: Seq<real>)
    requires
        x.len() >= 1,
    ensures
        mean_square(x) >= 0real,
{
    let q = Seq::new(x.len(), |i: int| x[i] * x[i]);
    let f = |j: int| q[j];
    assert forall|j: int| 0 <= j < x.len() implies #[trigger] f(j) >= 0real by {
        let a = x[j];
        assert(a * a >= 0real) by (nonlinear_arith);
    }
    lemma_sum_range_nonneg(f, 0, x.len() as int);
    let (s, n) = (sum(q), x.len() as real);
    assert(s / n >= 0real) by (nonlinear_arith)
        requires
            s >= 0real,
            n >= 1real,
    ;
}

/// A quotient by a positive number is zero exactly when the dividend is.
pub proof fn lemma_quotient_zero(a: real, d: real)
    requires
        d > 0real,
    ensures
        a / d == 0real <==> a == 0real,
{
    assert(a / d == 0real <==> a == 0real) by (nonlinear_arith)
        requires
            d > 0real,
    ;
}

/// A quotient of positive numbers is positive.
pub proof fn lemma_quotient_pos(a: real, d: real)
    requires
        a > 0real,
        d > 0real,
    ensures
        a / d > 0real,
{
    assert(a / d > 0real) by (nonlinear_arith)
        requires
            a > 0real,
            d > 0real,
    ;
}

/// A multiple divided by its factor is the other factor: `(a d) / d == a` for `d > 0`.
pub proof fn lemma_quotient_multiple(a: real, d: real)
    requires
        d > 0real,
    ensures
        (a * d) / d == a,
{
    assert((a * d) / d == a) by (nonlinear_arith)
        requires
            d > 0real,
    ;
}

/// A quotient times its divisor is the dividend: `(a / d) d == a` for `d` not 0.
pub proof fn lemma_quotient_times(a: real, d: real)
    requires
        d != 0real,
    ensures
        (a / d) * d == a,
{
    assert((a / d) * d == a) by (nonlinear_arith)
        requires
            d != 0real,
    ;
}

/// Dividing by at least 1 keeps a bound on the magnitude: `|a| <= b` and `d >= 1` give
/// `|a / d| <= b`.
pub proof fn lemma_quotient_bound(a: real, d: real, b: real)
    requires
        -b <= a <= b,
        d >= 1real,
    ensures
        -b <= a / d <= b,
{
    assert(-b <= a / d <= b) by (nonlinear_arith)
        requires
            -b <= a <= b,
            d >= 1real,
    ;
}

/// The quotient of a non-negative number by a positive one is not negative, is positive when the
/// dividend is, and is at most 1 when the dividend is at most the divisor.
pub proof fn lemma_quotient_sign(a: real, d: real)
    requires
        a >= 0real,
        d > 0real,
    ensures
        a / d >= 0real,
        a > 0real ==> a / d > 0real,
        a <= d ==> a / d <= 1real,
{
    assert(a / d >= 0real && (a > 0real ==> a / d > 0real) && (a <= d ==> a / d <= 1real))
        by (nonlinear_arith)
        requires
            a >= 0real,
            d > 0real,
    ;
}

/// A fraction of naturals is not negative.
pub proof fn lemma_fraction_nonneg(a: nat, b: nat)
    requires
        b >= 1,
    ensures
        a as real / b as real >= 0real,
{
    let (x, y) = (a as real, b as real);
    assert(x / y >= 0real) by (nonlinear_arith)
        requires
            x >= 0real,
            y >= 1real,
    ;
}

} // verus!
