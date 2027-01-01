//! **The numbers of a binary field stand in the order of their patterns.** The place of a pattern
//! (`place_by_bits`) is an integer made of its bits alone: the middle and its size, up where the
//! sign is 0 and down where it is 1. Of two patterns that stand for numbers the larger number has
//! the larger place, and equal numbers have one place, both zeros too (`lemma_place_order`).
//!
//! Numbers next to 0 have places like all others, so a comparison of places does not take them for
//! 0, as an arithmetic unit may. An infinity has its place beyond all numbers on its side
//! (`lemma_infinity_beyond`). Of a pattern that is no number at all it is only said that its place
//! is one of the others' range (`lemma_place_range`).
#[cfg(verus_keep_ghost)]
use crate::field::{
    exp_field, field_val, lemma_field_digits, magnitude, man_field, non_finite, pow2_real,
    sign_field, FieldLayout, Special,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_small_mod},
    mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way},
    power2::{
        lemma2_to64, lemma_pow2_adds, lemma_pow2_pos, lemma_pow2_strictly_increases,
        lemma_pow2_unfold, pow2,
    },
};
use vstd::prelude::*;

verus! {

/// How many patterns a layout has with one sign.
pub open spec fn half_of(l: FieldLayout) -> nat {
    pow2(l.man_bits + l.exp_bits)
}

/// The pattern without its sign.
pub open spec fn size_of(l: FieldLayout, bits: nat) -> nat {
    if bits < half_of(l) {
        bits
    } else {
        (bits - half_of(l)) as nat
    }
}

/// The place of a pattern in the order of the numbers.
pub open spec fn place_by_bits(l: FieldLayout, bits: nat) -> int {
    if bits < half_of(l) {
        (half_of(l) + size_of(l, bits)) as int
    } else {
        half_of(l) - size_of(l, bits)
    }
}

/// `bits` is a pattern of the layout.
pub open spec fn is_pattern(l: FieldLayout, bits: nat) -> bool {
    bits < 2 * half_of(l)
}

/// A size as a multiple of the smallest number: of `m` where the exponent field is 0, and of
/// `2^man_bits + m`, doubled for each exponent from 2 on.
pub open spec fn steps_of(l: FieldLayout, size: nat) -> nat {
    let (e, m) = (size / pow2(l.man_bits), size % pow2(l.man_bits));
    if e == 0 {
        m
    } else {
        (pow2(l.man_bits) + m) * pow2((e - 1) as nat)
    }
}

/// The smallest number above 0.
pub open spec fn smallest(l: FieldLayout) -> real {
    pow2_real(1 - l.bias - l.man_bits)
}

/// The place of any pattern, of one that is no number too, is from 1 to below twice the middle.
pub proof fn lemma_place_range(l: FieldLayout, bits: nat)
    requires
        is_pattern(l, bits),
    ensures
        1 <= place_by_bits(l, bits) < 2 * half_of(l),
{
    lemma_pow2_pos(l.man_bits + l.exp_bits);
}

/// Both zeros have the middle place.
pub proof fn lemma_place_of_zeros(l: FieldLayout)
    ensures
        place_by_bits(l, 0) == half_of(l),
        place_by_bits(l, half_of(l)) == half_of(l),
{
    lemma_pow2_pos(l.man_bits + l.exp_bits);
}

/// `2^(j + d)` is `2^d` times `2^j`, also for a `j` below 0.
pub proof fn lemma_shifted(j: int, d: nat)
    ensures
        pow2_real(j + d) == (pow2(d) as real) * pow2_real(j),
{
    let k = j + d;
    lemma_pow2_pos(d);
    if j >= 0 {
        lemma_pow2_adds(d, j as nat);
        assert(pow2(k as nat) == pow2(d) * pow2(j as nat));
        assert((pow2(d) * pow2(j as nat)) as real == (pow2(d) as real) * (pow2(j as nat) as real))
            by (nonlinear_arith);
    } else {
        let below = pow2((-j) as nat) as real;
        lemma_pow2_pos((-j) as nat);
        if k >= 0 {
            // 2^d = 2^k 2^-j
            lemma_pow2_adds(k as nat, (-j) as nat);
            assert(pow2(d) == pow2(k as nat) * pow2((-j) as nat));
            let up = pow2(k as nat) as real;
            assert(pow2(d) as real == up * below) by (nonlinear_arith)
                requires
                    pow2(d) == pow2(k as nat) * pow2((-j) as nat),
                    up == pow2(k as nat) as real,
                    below == pow2((-j) as nat) as real,
            ;
            assert((up * below) * (1real / below) == up) by (nonlinear_arith)
                requires
                    below > 0real,
            ;
        } else {
            // 2^-j = 2^d 2^-k
            lemma_pow2_adds(d, (-k) as nat);
            lemma_pow2_pos((-k) as nat);
            assert(pow2((-j) as nat) == pow2(d) * pow2((-k) as nat));
            let (up, rest) = (pow2(d) as real, pow2((-k) as nat) as real);
            assert(below == up * rest) by (nonlinear_arith)
                requires
                    pow2((-j) as nat) == pow2(d) * pow2((-k) as nat),
                    up == pow2(d) as real,
                    rest == pow2((-k) as nat) as real,
                    below == pow2((-j) as nat) as real,
            ;
            assert(up * (1real / (up * rest)) == 1real / rest) by (nonlinear_arith)
                requires
                    up > 0real,
                    rest > 0real,
            ;
        }
    }
}

/// The smallest number is above 0.
pub proof fn lemma_smallest_pos(l: FieldLayout)
    ensures
        smallest(l) > 0real,
{
    let n = 1 - l.bias - l.man_bits;
    if n >= 0 {
        lemma_pow2_pos(n as nat);
    } else {
        lemma_pow2_pos((-n) as nat);
        let p = pow2((-n) as nat) as real;
        assert(1real / p > 0real) by (nonlinear_arith)
            requires
                p > 0real,
        ;
    }
}

/// The fields of a pattern, by its size.
proof fn lemma_fields(l: FieldLayout, bits: nat)
    requires
        is_pattern(l, bits),
    ensures
        sign_field(l, bits) == (if bits < half_of(l) {
            0nat
        } else {
            1nat
        }),
        exp_field(l, bits) == size_of(l, bits) / pow2(l.man_bits),
        man_field(l, bits) == size_of(l, bits) % pow2(l.man_bits),
        size_of(l, bits) < half_of(l),
{
    let (big_m, big_e) = (pow2(l.man_bits), pow2(l.exp_bits));
    let size = size_of(l, bits);
    let (e, m) = (size / big_m, size % big_m);
    let s = if bits < half_of(l) {
        0nat
    } else {
        1nat
    };
    lemma_pow2_pos(l.man_bits);
    lemma_pow2_adds(l.man_bits, l.exp_bits);
    lemma_fundamental_div_mod(size as int, big_m as int);
    lemma_mul_is_commutative(big_m as int, e as int);
    lemma_mul_is_commutative(big_m as int, big_e as int);
    assert(e < big_e) by (nonlinear_arith)
        requires
            size == big_m * e + m,
            size < big_m * big_e,
            m >= 0,
            big_m > 0,
    ;
    lemma_mul_is_distributive_add_other_way(big_m as int, (s * big_e) as int, e as int);
    assert((s * big_e) * big_m == s * (big_e * big_m)) by (nonlinear_arith);
    assert(s * half_of(l) + size == bits) by (nonlinear_arith)
        requires
            s == 0 && size == bits || s == 1 && size == bits - half_of(l),
    ;
    lemma_field_digits(l, bits, s, e, m);
}

/// A pattern's magnitude is so many times the smallest number.
proof fn lemma_magnitude(l: FieldLayout, bits: nat)
    requires
        is_pattern(l, bits),
    ensures
        magnitude(l, bits) == (steps_of(l, size_of(l, bits)) as real) * smallest(l),
{
    lemma_fields(l, bits);
    let (e, m) = (exp_field(l, bits), man_field(l, bits));
    if e > 0 {
        let (j, d) = (1 - l.bias - l.man_bits, (e - 1) as nat);
        lemma_shifted(j, d);
        assert(j + d == e - l.bias - l.man_bits);
        let (a, b, c) = ((pow2(l.man_bits) + m) as nat, pow2(d), smallest(l));
        assert((a as real) * ((b as real) * c) == ((a * b) as real) * c) by (nonlinear_arith);
    }
}

/// A larger size is more steps.
proof fn lemma_steps_grow(l: FieldLayout, small: nat, large: nat)
    requires
        small < large,
    ensures
        steps_of(l, small) < steps_of(l, large),
{
    let big_m = pow2(l.man_bits);
    lemma_pow2_pos(l.man_bits);
    let (e, m) = (small / big_m, small % big_m);
    let (f, n) = (large / big_m, large % big_m);
    lemma_fundamental_div_mod(small as int, big_m as int);
    lemma_fundamental_div_mod(large as int, big_m as int);
    assert(e <= f) by (nonlinear_arith)
        requires
            small == big_m * e + m,
            large == big_m * f + n,
            small < large,
            n < big_m,
            big_m > 0,
    ;
    if e == f {
        assert(m < n) by (nonlinear_arith)
            requires
                small == big_m * e + m,
                large == big_m * f + n,
                small < large,
                e == f,
        ;
        if e > 0 {
            let p = pow2((e - 1) as nat);
            lemma_pow2_pos((e - 1) as nat);
            assert((big_m + m) * p < (big_m + n) * p) by (nonlinear_arith)
                requires
                    m < n,
                    p > 0,
            ;
        }
    } else {
        // Below all numbers of the next exponent, and those of `f` begin there or later.
        let q = pow2((f - 1) as nat);
        lemma_pow2_pos((f - 1) as nat);
        assert(steps_of(l, small) < big_m * pow2(e)) by {
            if e == 0 {
                lemma2_to64();
                assert(big_m * 1 == big_m);
            } else {
                let p = pow2((e - 1) as nat);
                lemma_pow2_unfold(e);
                lemma_pow2_pos((e - 1) as nat);
                assert((big_m + m) * p < big_m * (2 * p)) by (nonlinear_arith)
                    requires
                        m < big_m,
                        p > 0,
                ;
            }
        }
        assert(pow2(e) <= q) by {
            if e < f - 1 {
                lemma_pow2_strictly_increases(e, (f - 1) as nat);
            }
        }
        assert(big_m * pow2(e) <= (big_m + n) * q) by (nonlinear_arith)
            requires
                pow2(e) <= q,
                n >= 0,
                big_m >= 0,
                q >= 0,
        ;
    }
}

/// The steps of 0.
proof fn lemma_no_steps(l: FieldLayout)
    ensures
        steps_of(l, 0) == 0,
{
    lemma_pow2_pos(l.man_bits);
    assert(0nat / pow2(l.man_bits) == 0 && 0nat % pow2(l.man_bits) == 0) by (nonlinear_arith)
        requires
            pow2(l.man_bits) > 0,
    ;
}

/// The number of a pattern, as steps of the smallest one with their sign.
proof fn lemma_number(l: FieldLayout, bits: nat, a: real)
    requires
        is_pattern(l, bits),
        field_val(l, bits) == Scalar::Finite(a),
    ensures
        a == (if bits < half_of(l) {
            steps_of(l, size_of(l, bits)) as int
        } else {
            -(steps_of(l, size_of(l, bits)) as int)
        }) as real * smallest(l),
{
    lemma_fields(l, bits);
    lemma_magnitude(l, bits);
    let (n, u) = (steps_of(l, size_of(l, bits)) as int, smallest(l));
    assert(((-n) as real) * u == -((n as real) * u)) by (nonlinear_arith);
}

/// **The order of the places is the order of the numbers.**
pub proof fn lemma_place_order(l: FieldLayout, p: nat, q: nat, a: real, b: real)
    requires
        is_pattern(l, p),
        is_pattern(l, q),
        field_val(l, p) == Scalar::Finite(a),
        field_val(l, q) == Scalar::Finite(b),
    ensures
        place_by_bits(l, p) > place_by_bits(l, q) <==> a > b,
        place_by_bits(l, p) == place_by_bits(l, q) <==> a == b,
{
    let (s, t) = (size_of(l, p), size_of(l, q));
    let (m, n) = (steps_of(l, s) as int, steps_of(l, t) as int);
    let x = if p < half_of(l) {
        m
    } else {
        -m
    };
    let y = if q < half_of(l) {
        n
    } else {
        -n
    };
    let u = smallest(l);
    lemma_number(l, p, a);
    lemma_number(l, q, b);
    lemma_smallest_pos(l);
    if s < t {
        lemma_steps_grow(l, s, t);
    }
    if t < s {
        lemma_steps_grow(l, t, s);
    }
    lemma_no_steps(l);
    if s > 0 {
        lemma_steps_grow(l, 0, s);
    }
    if t > 0 {
        lemma_steps_grow(l, 0, t);
    }
    assert(place_by_bits(l, p) > place_by_bits(l, q) <==> x > y);
    assert(place_by_bits(l, p) == place_by_bits(l, q) <==> x == y);
    assert((x as real) * u > (y as real) * u <==> x > y) by (nonlinear_arith)
        requires
            u > 0real,
    ;
    assert((x as real) * u == (y as real) * u <==> x == y) by (nonlinear_arith)
        requires
            u > 0real,
    ;
}

/// The size of an infinity: all ones in the exponent, none behind.
pub open spec fn infinity_of(l: FieldLayout) -> nat {
    ((pow2(l.exp_bits) - 1) * pow2(l.man_bits)) as nat
}

/// It for the two formats with 8 bits of exponent, bf16 and f32.
pub proof fn lemma_infinity_of(l: FieldLayout)
    requires
        l.exp_bits == 8,
        l.man_bits == 7 || l.man_bits == 23,
    ensures
        infinity_of(l) == if l.man_bits == 7 {
            0x7F80int
        } else {
            0x7F80_0000
        },
{
    lemma2_to64();
    let (x, y) = (pow2(l.exp_bits) as int, pow2(l.man_bits) as int);
    assert(x == 256 && y == if l.man_bits == 7 {
        128int
    } else {
        0x80_0000
    });
    assert((x - 1) * y == 255 * y) by (nonlinear_arith)
        requires
            x == 256,
    ;
}

/// **An infinity has its place beyond all numbers on its side**, in a layout that has one.
pub proof fn lemma_infinity_beyond(l: FieldLayout, bits: nat)
    requires
        l.special is Ieee,
        is_pattern(l, bits),
        !non_finite(l, bits),
    ensures
        infinity_of(l) < half_of(l),
        place_by_bits(l, bits) < place_by_bits(l, infinity_of(l)),
        place_by_bits(l, bits) > place_by_bits(l, half_of(l) + infinity_of(l)),
{
    let (big_m, big_e) = (pow2(l.man_bits), pow2(l.exp_bits));
    let size = size_of(l, bits);
    let (e, m) = (size / big_m, size % big_m);
    lemma_pow2_pos(l.man_bits);
    lemma_pow2_pos(l.exp_bits);
    lemma_pow2_adds(l.man_bits, l.exp_bits);
    lemma_fields(l, bits);
    lemma_fundamental_div_mod(size as int, big_m as int);
    assert(e < big_e) by (nonlinear_arith)
        requires
            size == big_m * e + m,
            size < big_m * big_e,
            m >= 0,
            big_m > 0,
    ;
    assert(e < big_e - 1);
    let top = infinity_of(l);
    assert(top == (big_e - 1) * big_m && (big_e - 1) * big_m >= 0) by (nonlinear_arith)
        requires
            big_e >= 1,
            top == ((big_e - 1) * big_m) as nat,
    ;
    assert(size < top) by (nonlinear_arith)
        requires
            size == big_m * e + m,
            m < big_m,
            e < big_e - 1,
            top == (big_e - 1) * big_m,
    ;
    assert(top < big_m * big_e) by (nonlinear_arith)
        requires
            top == (big_e - 1) * big_m,
            big_m > 0,
    ;
}

/// **Next to 0 there is an order too**: the smallest number above 0 and the largest below it have
/// the places on both sides of the middle, which is both zeros'.
pub proof fn lemma_next_to_zero(l: FieldLayout)
    requires
        l.man_bits >= 1,
        l.exp_bits >= 1,
    ensures
        is_pattern(l, 1) && is_pattern(l, half_of(l) + 1),
        field_val(l, 1) == Scalar::Finite(smallest(l)),
        field_val(l, half_of(l) + 1) == Scalar::Finite(-smallest(l)),
        smallest(l) > 0real,
        place_by_bits(l, 1) == half_of(l) + 1,
        place_by_bits(l, half_of(l) + 1) == half_of(l) - 1,
{
    lemma2_to64();
    let (big_m, big_e) = (pow2(l.man_bits), pow2(l.exp_bits));
    lemma_pow2_unfold(l.man_bits);
    lemma_pow2_pos((l.man_bits - 1) as nat);
    lemma_pow2_unfold(l.exp_bits);
    lemma_pow2_pos((l.exp_bits - 1) as nat);
    lemma_pow2_adds(l.man_bits, l.exp_bits);
    assert(big_m >= 2 && big_e >= 2);
    assert(half_of(l) >= 4) by (nonlinear_arith)
        requires
            half_of(l) == big_m * big_e,
            big_m >= 2,
            big_e >= 2,
    ;
    lemma_small_mod(1, big_m);
    assert(1nat / big_m == 0) by (nonlinear_arith)
        requires
            big_m >= 2,
    ;
    lemma_fields(l, 1);
    lemma_fields(l, half_of(l) + 1);
    lemma_smallest_pos(l);
    assert(1real * smallest(l) == smallest(l));
}

} // verus!
