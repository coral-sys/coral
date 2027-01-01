//! **Roots**, as the reals define them: the `n`-th root of `x` is the one non-negative number whose
//! `n`-th power is `x`. It is `None` where there is no such number (a negative `x`), so a meaning
//! that uses it says where it is undefined and needs no fact about roots. Callers use `lemma_root`,
//! never the definition.
//!
//! The softplus of `x` is defined here too: the `r` with `exp(r) = 1 + exp(x)`.
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_square_root, exp, is_square_root};
use vstd::prelude::*;

verus! {

/// `r` to the power `n`.
pub open spec fn power(r: real, n: nat) -> real
    decreases n,
{
    if n == 0 {
        1real
    } else {
        power(r, (n - 1) as nat) * r
    }
}

/// `r` is the non-negative `n`-th root of `x`.
pub open spec fn is_root(r: real, n: nat, x: real) -> bool {
    r >= 0real && power(r, n) == x
}

/// **The `n`-th root of `x`**, `None` where `x` has none and for `n == 0`.
pub closed spec fn root(n: nat, x: real) -> Option<real> {
    if n >= 1 && exists|r: real| is_root(r, n, x) {
        Some(choose|r: real| is_root(r, n, x))
    } else {
        None
    }
}

/// **The softplus**: the number whose exponential is `1 + exp(x)`. `exp` is the real exponential
/// (trust assumption `real-functions`), so there is exactly one.
// verus-lint: allow(no-new-open-spec): a real function by its defining equation
pub open spec fn softplus(x: real) -> real {
    choose|r: real| #[trigger] exp(r) == 1real + exp(x)
}

/// Powers grow with their base.
proof fn lemma_power_grows(a: real, b: real, n: nat)
    requires
        0real <= a < b,
        n >= 1,
    ensures
        0real <= power(a, n) < power(b, n),
    decreases n,
{
    let (p, q) = (power(a, (n - 1) as nat), power(b, (n - 1) as nat));
    if n == 1 {
        assert(p == 1real && q == 1real);
    } else {
        lemma_power_grows(a, b, (n - 1) as nat);
        assert(0real <= p * a && p * a < q * b) by (nonlinear_arith)
            requires
                0real <= a < b,
                0real <= p < q,
        ;
    }
}

/// **`root(n, x)` is `r` exactly when `r` is the root**: there is never a second one.
pub proof fn lemma_root(n: nat, x: real, r: real)
    requires
        n >= 1,
    ensures
        root(n, x) == Some(r) <==> is_root(r, n, x),
{
    if is_root(r, n, x) {
        let c = choose|r: real| is_root(r, n, x);
        if c < r {
            lemma_power_grows(c, r, n);
        } else if r < c {
            lemma_power_grows(r, c, n);
        }
    }
}

/// **There is no zeroth root**: `root(0, x)` is `None` (every `r` has `r^0 == 1`, so a zeroth root
/// would be arbitrary).
pub proof fn lemma_root_zero(x: real)
    ensures
        root(0, x) is None,
{
}

/// None of a number is 0.
pub proof fn lemma_none_of(x: real, y: real)
    requires
        x == 0real,
    ensures
        x * y == 0real,
{
}

/// A positive number over a positive one is positive.
pub proof fn lemma_over_pos(a: real, b: real)
    requires
        a > 0real && b > 0real,
    ensures
        a / b > 0real,
{
    assert(a / b > 0real) by (nonlinear_arith)
        requires
            a > 0real,
            b > 0real,
    ;
}

/// A number over `b` is the number times `1 / b`.
pub proof fn lemma_over_as_product(a: real, b: real)
    requires
        b != 0real,
    ensures
        a / b == (1real / b) * a,
{
    assert(a / b == (1real / b) * a) by (nonlinear_arith)
        requires
            b != 0real,
    ;
}

/// **A negative number has no square root.**
pub proof fn lemma_root_negative(x: real)
    requires
        x < 0real,
    ensures
        root(2, x) is None,
{
    if exists|r: real| is_root(r, 2, x) {
        let r = choose|r: real| is_root(r, 2, x);
        lemma_square(r);
        assert(r * r >= 0real) by (nonlinear_arith);
    }
}

/// **Every number that is not negative has a square root**, from `coral-real-axioms`'
/// `axiom_square_root`.
pub proof fn lemma_root_exists(x: real)
    requires
        x >= 0real,
    ensures
        root(2, x) is Some,
{
    axiom_square_root(x);
    let r = choose|r: real| is_square_root(r, x);
    lemma_square(r);
    lemma_root(2, x, r);
}

/// The square root's defining equation, unfolded.
pub proof fn lemma_square(r: real)
    ensures
        power(r, 2) == r * r,
{
    reveal_with_fuel(power, 3);
}

} // verus!
