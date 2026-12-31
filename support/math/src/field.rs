//! **The exact value of a binary floating-point field.** A layout names a sign bit, `exp_bits`
//! exponent bits, `man_bits` mantissa bits, the exponent bias and which patterns are not finite
//! (`Special`). `field_val(layout, bits)` decodes the low `1 + exp_bits + man_bits` bits of `bits`
//! to `coral_spec`'s `Scalar`: `NonFinite` for the layout's special patterns, else `Finite` of the
//! exact dyadic value, subnormals included. It is total over bit patterns and never gives NaN or
//! Inf a finite value.
//!
//! There is no format list here: a codec row in a format plugin names its own layout (BF16 is 8
//! exponent bits, 7 mantissa bits, bias 127, `Ieee`; F32 is 8, 23, 127, `Ieee`) and states its
//! decode through `field_val`.
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::pow2;

verus! {

/// Which bit patterns of a layout are not finite.
pub enum Special {
    /// An all-ones exponent is Inf or NaN (IEEE 754 binary formats, BF16).
    Ieee,
    /// Only the all-ones pattern (exponent and mantissa) is NaN; an all-ones exponent otherwise
    /// encodes finite values (FP8 E4M3).
    FiniteOnly,
}

/// A binary floating-point field layout.
pub struct FieldLayout {
    /// Exponent bits.
    pub exp_bits: nat,
    /// Mantissa (fraction) bits.
    pub man_bits: nat,
    /// The exponent bias.
    pub bias: int,
    /// Which patterns are not finite.
    pub special: Special,
}

/// `2^n` as a real, for any integer `n`.
pub open spec fn pow2_real(n: int) -> real {
    if n >= 0 {
        pow2(n as nat) as real
    } else {
        1real / (pow2((-n) as nat) as real)
    }
}

/// The mantissa field of `bits`.
pub open spec fn man_field(l: FieldLayout, bits: nat) -> nat {
    bits % pow2(l.man_bits)
}

/// The exponent field of `bits`.
pub open spec fn exp_field(l: FieldLayout, bits: nat) -> nat {
    (bits / pow2(l.man_bits)) % pow2(l.exp_bits)
}

/// The sign bit of `bits` (1 is negative).
pub open spec fn sign_field(l: FieldLayout, bits: nat) -> nat {
    (bits / pow2(l.man_bits + l.exp_bits)) % 2
}

/// `bits` is one of the layout's patterns that are not finite.
pub open spec fn non_finite(l: FieldLayout, bits: nat) -> bool {
    let all_ones_exp = exp_field(l, bits) == pow2(l.exp_bits) - 1;
    match l.special {
        Special::Ieee => all_ones_exp,
        Special::FiniteOnly => all_ones_exp && man_field(l, bits) == pow2(l.man_bits) - 1,
    }
}

/// The magnitude of a finite pattern: `man * 2^(1 - bias - man_bits)` when the exponent field is 0
/// (subnormal), else `(2^man_bits + man) * 2^(exp - bias - man_bits)`.
pub open spec fn magnitude(l: FieldLayout, bits: nat) -> real {
    let (e, m) = (exp_field(l, bits), man_field(l, bits));
    if e == 0 {
        (m as real) * pow2_real(1 - l.bias - l.man_bits)
    } else {
        ((pow2(l.man_bits) + m) as real) * pow2_real(e - l.bias - l.man_bits)
    }
}

/// **The exact value of `bits` under layout `l`.**
pub open spec fn field_val(l: FieldLayout, bits: nat) -> Scalar {
    if non_finite(l, bits) {
        Scalar::NonFinite
    } else if sign_field(l, bits) == 1 {
        Scalar::Finite(-magnitude(l, bits))
    } else {
        Scalar::Finite(magnitude(l, bits))
    }
}

/// **The fields of a pattern built from its digits**: `bits = (s 2^exp_bits + e) 2^man_bits + m`
/// with `s < 2`, `e < 2^exp_bits` and `m < 2^man_bits` has sign `s`, exponent field `e` and
/// mantissa field `m`. Codec rows state concrete decodes through it.
pub proof fn lemma_field_digits(l: FieldLayout, bits: nat, s: nat, e: nat, m: nat)
    requires
        s < 2,
        e < pow2(l.exp_bits),
        m < pow2(l.man_bits),
        bits == (s * pow2(l.exp_bits) + e) * pow2(l.man_bits) + m,
    ensures
        sign_field(l, bits) == s,
        exp_field(l, bits) == e,
        man_field(l, bits) == m,
{
    let (big_m, big_e) = (pow2(l.man_bits) as int, pow2(l.exp_bits) as int);
    let q = s * big_e + e;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(bits as int, big_m, q, m as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(q, big_e, s as int, e as int);
    vstd::arithmetic::power2::lemma_pow2_adds(l.man_bits, l.exp_bits);
    vstd::arithmetic::power2::lemma_pow2_pos(l.man_bits);
    vstd::arithmetic::power2::lemma_pow2_pos(l.exp_bits);
    vstd::arithmetic::div_mod::lemma_div_denominator(bits as int, big_m, big_e);
    vstd::arithmetic::div_mod::lemma_small_mod(s, 2);
}

/// **The value of a finite normal pattern from its digits**: with the fields `s`, `e > 0` and `m`
/// of `bits` (`lemma_field_digits`) and the pattern not special, `field_val` is
/// `+-(2^man_bits + m) 2^(e - bias - man_bits)`. Stating the value over the digits, not over the
/// field functions, lets a caller evaluate it at literal digits.
pub proof fn lemma_field_val_normal(l: FieldLayout, bits: nat, s: nat, e: nat, m: nat)
    requires
        sign_field(l, bits) == s,
        exp_field(l, bits) == e,
        man_field(l, bits) == m,
        e > 0,
        !non_finite(l, bits),
    ensures
        field_val(l, bits) == (if s == 1 {
            Scalar::Finite(-(((pow2(l.man_bits) + m) as real) * pow2_real(e - l.bias - l.man_bits)))
        } else {
            Scalar::Finite(((pow2(l.man_bits) + m) as real) * pow2_real(e - l.bias - l.man_bits))
        }),
{
}

} // verus!
