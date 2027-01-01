//! **The nearest half is the operator's nearest number.** A size `v` stands as `r` times
//! `2^(d - 8)`, with `r` below 8, and at least 4 where `d` is not 0. From one power of two to the
//! next the 8-bit numbers lie one behind the other by half of `2^(d - 8)`, and below the first
//! power down to 0 by half of `2^-8`. So `n` halves are the number of code `8 d + n`, and the even
//! code of two equally near ones is the even count.
//!
//! `n` may be 16, the first number of the next power of two, or 8, whose neighbour below lies half
//! as far away as the one above. No number lies just between there, so neither is a tie.
#[cfg(verus_keep_ghost)]
use crate::proofs::rounding::{is_nearest, reals::*};
#[cfg(verus_keep_ghost)]
use coral_math::{field::pow2_real, index::*};
#[cfg(verus_keep_ghost)]
use coral_op_quant::grid::*;
use vstd::prelude::*;

verus! {

/// The powers of two that the numbers of the format are made of.
proof fn lemma_a_power(k: int)
    requires
        -9 <= k <= 7,
    ensures
        pow2_real(k) > 0real,
        k < 7 ==> pow2_real(k + 1) == 2real * pow2_real(k),
        pow2_real(-9) == 1real / 512real,
        pow2_real(6) == 64real && pow2_real(7) == 128real,
{
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(-9) == 1real / 512real && pow2_real(-8) == 1real / 256real);
    assert(pow2_real(-7) == 1real / 128real && pow2_real(-6) == 1real / 64real);
    assert(pow2_real(-5) == 1real / 32real && pow2_real(-4) == 1real / 16real);
    assert(pow2_real(-3) == 1real / 8real && pow2_real(-2) == 1real / 4real);
    assert(pow2_real(-1) == 1real / 2real && pow2_real(0) == 1real);
    assert(pow2_real(1) == 2real && pow2_real(2) == 4real && pow2_real(3) == 8real);
    assert(pow2_real(4) == 16real && pow2_real(5) == 32real);
    assert(pow2_real(6) == 64real && pow2_real(7) == 128real);
}

/// **A code by its octave**: `d` powers of two over the first, `n` of the octave's steps from 0.
/// Of the first octave all numbers from 0 on are meant, of each other one those from 8 on; 16 is
/// the first of the next.
pub(crate) proof fn lemma_code_in_octave(d: nat, n: nat)
    requires
        d == 0 || 8 <= n,
        n <= 16 && 8 * d + n <= TOP_CODE,
    ensures
        code_value((8 * d + n) as nat) == n as real * pow2_real(d - 9),
{
    let c = (8 * d + n) as nat;
    let (u, m, own) = (pow2_real(d - 9), n as real, (8 + c % 8) as real);
    lemma_code_value(c);
    lemma_a_power(d - 9);
    if n == 16 {
        assert(c / 8 == d + 2 && c % 8 == 0);
        assert(c / 8 - 10 == d - 9 + 1);
        assert(pow2_real(c / 8 - 10) == 2real * u);
        lemma_same_factor(own, 8real, pow2_real(c / 8 - 10));
        lemma_same_factor(m, 16real, u);
        assert(8real * (2real * u) == 16real * u);
    } else if n >= 8 {
        assert(c / 8 == d + 1 && c % 8 == n - 8);
        assert(c / 8 - 10 == d - 9);
        lemma_same_factor(own, m, u);
    } else {
        assert(d == 0 && c == n && c < 8);
        assert(u == 1real / 512real);
        lemma_same_factor(u, 1real / 512real, m);
        assert(m * (1real / 512real) == m / 512real);
    }
}

/// **A number that is as near to the number of code `c` as to that of a neighbour rounds to it too,
/// if `c` is even.** The rule's `lemma_rounds_to` has the numbers that are nearer to it.
pub(crate) proof fn lemma_rounds_to_even(v: real, c: nat)
    requires
        c <= TOP_CODE,
        c > 0 ==> {
            let both = code_value((c - 1) as nat) + code_value(c);
            2real * v > both || (2real * v == both && c % 2 == 0)
        },
        c < TOP_CODE ==> {
            let both = code_value(c) + code_value(c + 1);
            2real * v < both || (2real * v == both && c % 2 == 0)
        },
    ensures
        best_code(v, TOP_CODE as nat) == c,
{
    let k = best_code(v, TOP_CODE as nat);
    lemma_best_code(v, TOP_CODE as nat);
    if k != c {
        assert(better_code(v, k, c));
        if k < c {
            lemma_values_grow(k, c);
            if k + 1 < c {
                lemma_values_grow(k, (c - 1) as nat);
            } else {
                assert(k == c - 1);
            }
        } else {
            lemma_values_grow(c, k);
            if c + 1 < k {
                lemma_values_grow(c + 1, k);
            } else {
                assert(k == c + 1);
            }
        }
    }
}

/// Two numbers of one unit, added.
proof fn lemma_two_steps(a: real, b: real, u: real)
    ensures
        a * u + b * u == (a + b) * u,
{
    lemma_real_distrib(u, a, b);
    lemma_real_mul_comm(u, a);
    lemma_real_mul_comm(u, b);
    lemma_real_mul_comm(u, a + b);
}

/// A size up to 448 is less than 15 powers of two over the first, and with 14 it is at most 7
/// units.
proof fn lemma_powers_within(r: real, d: nat)
    requires
        0real <= r < 8real,
        d > 0 ==> r >= 4real,
        r * pow2_real(d - 8) <= 448real,
    ensures
        d <= 14,
        d == 14 ==> r <= 7real,
{
    lemma_a_power(6);
    if d == 14 {
        lemma_same_factor(pow2_real(d - 8), 64real, r);
        assert(r * 64real <= 448real);
    }
    if d >= 15 {
        let p = pow2_real(d - 8);
        if d > 15 {
            vstd::arithmetic::power2::lemma_pow2_strictly_increases(7, (d - 8) as nat);
        }
        assert(p >= 128real);
        lemma_in_order(4real, r, p);
    }
}

/// **The code of `v = r 2^(d - 8)` is `8 d + n`**, where `n` is the nearest number of halves to
/// `r`, and its number is so many halves of `2^(d - 8)`.
pub(crate) proof fn lemma_nearest_code(r: real, d: nat, n: nat)
    requires
        0real <= r < 8real,
        d > 0 ==> r >= 4real,
        is_nearest(r, n),
        r * pow2_real(d - 8) <= 448real,
    ensures
        8 * d + n <= TOP_CODE,
        best_code(r * pow2_real(d - 8), TOP_CODE as nat) == 8 * d + n,
        code_value(8 * d + n) == (n as real / 2real) * pow2_real(d - 8),
{
    let (u, x, m) = (pow2_real(d - 9), 4real * r, n as real);
    let v = r * pow2_real(d - 8);
    lemma_powers_within(r, d);
    lemma_a_power(d - 9);
    assert(d - 9 + 1 == d - 8);
    assert(n <= 16 && (d > 0 ==> 8 <= n) && (d == 14 ==> n <= 14));
    let c = (8 * d + n) as nat;
    assert(2real * v == x * u) by {
        lemma_real_mul_assoc(r, 2real, u);
        lemma_real_mul_assoc(2real, r * 2real, u);
        assert(r * (2real * u) == v);
        assert(2real * (r * 2real) == x);
    }
    lemma_code_in_octave(d, n);
    assert((m / 2real) * pow2_real(d - 8) == m * u) by {
        lemma_real_mul_assoc(m / 2real, 2real, u);
    }
    if c > 0 {
        if n > 8 || d == 0 {
            lemma_code_in_octave(d, (n - 1) as nat);
            assert(((n - 1) as nat) as real == m - 1real);
            lemma_same_factor(((n - 1) as nat) as real, m - 1real, u);
            assert(code_value((c - 1) as nat) == (m - 1real) * u) by {
                assert(c - 1 == 8 * d + (n - 1));
            }
            lemma_two_steps(m - 1real, m, u);
            lemma_in_order(m - 1real + m, x, u);
        } else {
            lemma_code_in_octave((d - 1) as nat, 15);
            lemma_a_power(d - 10);
            assert(d - 10 + 1 == d - 9);
            assert(code_value((c - 1) as nat) == 15real * pow2_real(d - 10)) by {
                assert(c - 1 == 8 * (d - 1) + 15 && (d - 1) - 9 == d - 10);
            }
            lemma_same_factor(m, 8real, u);
            lemma_in_order(16real, x, u);
        }
    }
    if c < TOP_CODE {
        if n < 16 {
            lemma_code_in_octave(d, n + 1);
            assert((n + 1) as real == m + 1real);
            lemma_same_factor((n + 1) as real, m + 1real, u);
            assert(code_value(c + 1) == (m + 1real) * u) by {
                assert(c + 1 == 8 * d + (n + 1));
            }
            lemma_two_steps(m, m + 1real, u);
            lemma_in_order(x, m + (m + 1real), u);
        } else {
            lemma_code_in_octave(d + 1, 9);
            assert(code_value(c + 1) == 9real * (2real * u)) by {
                assert(c + 1 == 8 * (d + 1) + 9 && (d + 1) - 9 == d - 8);
            }
            lemma_same_factor(m, 16real, u);
            lemma_in_order(x, 32real, u);
        }
    }
    lemma_rounds_to_even(v, c);
}

} // verus!
