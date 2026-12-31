//! **The numbers of the run as 16-bit floats**: 0, 1, 2, 3 and 6, each from its bits. The value
//! over a pattern's fields is shown once, and each number is a lemma of its own: four in one body
//! made a step that some solver seeds do not find.
#[cfg(verus_keep_ghost)]
use crate::unit::lemma_same_times;
#[cfg(verus_keep_ghost)]
use coral_format_tensor::numeric::bf16_layout;
#[cfg(verus_keep_ghost)]
use coral_math::field::{
    field_val, lemma_field_digits, lemma_field_val_normal, magnitude, man_field, pow2_real,
};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_real_mul_assoc, lemma_real_mul_comm},
    vector::lemma_quotient_multiple,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    mul::{lemma_mul_basics, lemma_mul_is_commutative},
    power2::{lemma2_to64, pow2},
};
use vstd::prelude::*;

verus! {

/// Equal factors have equal products.
proof fn lemma_same_product(a: real, b: real, c: real, d: real)
    requires
        a == c && b == d,
    ensures
        a * b == c * d,
{
}

/// `n r = x` for `n = x d` and `d r = 1`.
proof fn lemma_multiple_over(n: real, d: real, r: real, x: real)
    requires
        n == x * d,
        d * r == 1real,
    ensures
        n * r == x,
{
    lemma_real_mul_assoc(x, d, r);
    lemma_same_product(n, r, x * d, r);
    lemma_same_product(x, d * r, x, 1real);
    assert(x * 1real == x);
}

/// The bits 0 are the number 0.
pub proof fn lemma_bf16_zero()
    ensures
        field_val(bf16_layout(), 0) == Scalar::Finite(0real),
{
    let l = bf16_layout();
    lemma2_to64();
    lemma_mul_basics(pow2(l.man_bits) as int);
    lemma_mul_basics(pow2(l.exp_bits) as int);
    lemma_same_times((0 * pow2(l.exp_bits) + 0) as int, 0, pow2(l.man_bits) as int);
    lemma_field_digits(l, 0, 0, 0, 0);
    let y = pow2_real(1 - l.bias - l.man_bits);
    lemma_same_product(man_field(l, 0) as real, y, 0real, y);
    assert(0real * y == 0real);
    assert(magnitude(l, 0) == 0real);
}

/// The value of exponent field `e` and fraction `m`, the sign bit clear: `(128 + m) * 2^(e - 134)`.
proof fn lemma_bf16_fields(bits: nat, e: nat, m: nat)
    requires
        bits == e * 128 + m,
        0 < e < 255,
        m < 128,
    ensures
        field_val(bf16_layout(), bits) == Scalar::Finite(((128 + m) as real) * pow2_real(e - 134)),
{
    let l = bf16_layout();
    lemma2_to64();
    lemma_mul_basics(pow2(l.exp_bits) as int);
    lemma_same_times((0 * pow2(l.exp_bits) + e) as int, e as int, pow2(l.man_bits) as int);
    lemma_mul_is_commutative(e as int, pow2(l.man_bits) as int);
    lemma_same_times(pow2(l.man_bits) as int, 128, e as int);
    lemma_field_digits(l, bits, 0, e, m);
    lemma_field_val_normal(l, bits, 0, e, m);
    assert(e - l.bias - l.man_bits == e - 134 && pow2(l.man_bits) + m == 128 + m);
}

proof fn lemma_bf16_one()
    ensures
        field_val(bf16_layout(), 16256) == Scalar::Finite(1real),
{
    lemma2_to64();
    lemma_bf16_fields(16256, 127, 0);
    assert(pow2_real(-7) == 1real / 128real);
    lemma_same_product((128 + 0) as real, pow2_real(-7), 128real, 1real / 128real);
    lemma_quotient_multiple(1real / 128real, 128real);
    lemma_real_mul_comm(1real / 128real, 128real);
    assert(128real * (1real / 128real) == 1real);
}

proof fn lemma_bf16_two()
    ensures
        field_val(bf16_layout(), 16384) == Scalar::Finite(2real),
{
    lemma2_to64();
    lemma_bf16_fields(16384, 128, 0);
    assert(pow2_real(-6) == 1real / 64real);
    lemma_same_product((128 + 0) as real, pow2_real(-6), 128real, 1real / 64real);
    lemma_quotient_multiple(1real / 64real, 64real);
    lemma_real_mul_comm(1real / 64real, 64real);
    assert(64real * (1real / 64real) == 1real);
    lemma_multiple_over(128real, 64real, 1real / 64real, 2real);
}

proof fn lemma_bf16_three()
    ensures
        field_val(bf16_layout(), 16448) == Scalar::Finite(3real),
{
    lemma2_to64();
    lemma_bf16_fields(16448, 128, 64);
    assert(pow2_real(-6) == 1real / 64real);
    lemma_same_product((128 + 64) as real, pow2_real(-6), 192real, 1real / 64real);
    lemma_quotient_multiple(1real / 64real, 64real);
    lemma_real_mul_comm(1real / 64real, 64real);
    assert(64real * (1real / 64real) == 1real);
    lemma_multiple_over(192real, 64real, 1real / 64real, 3real);
}

proof fn lemma_bf16_six()
    ensures
        field_val(bf16_layout(), 16576) == Scalar::Finite(6real),
{
    lemma2_to64();
    lemma_bf16_fields(16576, 129, 64);
    assert(pow2_real(-5) == 1real / 32real);
    lemma_same_product((128 + 64) as real, pow2_real(-5), 192real, 1real / 32real);
    lemma_quotient_multiple(1real / 32real, 32real);
    lemma_real_mul_comm(1real / 32real, 32real);
    assert(32real * (1real / 32real) == 1real);
    lemma_multiple_over(192real, 32real, 1real / 32real, 6real);
}

/// A positive normal number from its bits, its exponent field and its fraction.
pub proof fn lemma_bf16_normal(bits: nat, e: nat, m: nat, x: real)
    requires
        (bits, e, m, x) == (16256nat, 127nat, 0nat, 1real) || (bits, e, m, x) == (
            16384nat,
            128nat,
            0nat,
            2real,
        ) || (bits, e, m, x) == (16448nat, 128nat, 64nat, 3real) || (bits, e, m, x) == (
            16576nat,
            129nat,
            64nat,
            6real,
        ),
    ensures
        field_val(bf16_layout(), bits) == Scalar::Finite(x),
{
    if e == 127 {
        lemma_bf16_one();
    } else if e == 128 && m == 0 {
        lemma_bf16_two();
    } else if e == 128 {
        lemma_bf16_three();
    } else {
        lemma_bf16_six();
    }
}

} // verus!
