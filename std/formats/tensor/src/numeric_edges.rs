//! Edge values of the plain number formats: what each format decodes at its boundary bit patterns,
//! stated at concrete bytes (a cell is a number's bytes, least significant first).
//!
//! - bf16 and f32: the largest finite number (and that it is `format()`'s `largest`), the
//!   infinities, a quiet and a signalling NaN, the smallest normal and subnormal numbers, and both
//!   zeros; every pattern whose exponent is not all ones is finite and at most `largest` in
//!   magnitude.
//! - u8, i32, u32, i64 and u64: the largest value. For all but u8 also the smallest value and 0,
//!   for i32 and i64 also -1.
//!
//! Planted control `mut-numeric-bf16-largest-ulp` (`numeric.rs`) makes bf16's `largest` one unit in
//! the last place too small; `edge_bf16_largest_is_format_largest` must refuse it.
#[cfg(verus_keep_ghost)]
use crate::numeric::{
    bf16_layout, bits_of, f32_layout, lemma_four_bytes, lemma_two_bytes, Bf16, F32, I32, I64, U32,
    U64, U8,
};
#[cfg(verus_keep_ghost)]
use coral_math::field::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{
    lemma_real_distrib, lemma_real_mul_comm, lemma_real_mul_nonneg, lemma_scaled_frac_le,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::RealData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::decode_word;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{
    lemma2_to64, lemma2_to64_rest, lemma_pow2_adds, lemma_pow2_pos, lemma_pow2_strictly_increases,
    pow2,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Helpers
/// The powers of two the edge values name, as numbers.
proof fn lemma_pow2_values()
    ensures
        pow2(104) == 0x100_0000_0000_0000_0000_0000_0000,
        pow2(120) == 0x100_0000_0000_0000_0000_0000_0000_0000,
        pow2(126) == 0x4000_0000_0000_0000_0000_0000_0000_0000,
        pow2(127) == 0x8000_0000_0000_0000_0000_0000_0000_0000,
        pow2(133) == 0x40 * pow2(127),
        pow2(149) == 0x40_0000 * pow2(127),
{
    lemma2_to64();
    lemma2_to64_rest();
    lemma_pow2_adds(64, 40);
    lemma_pow2_adds(64, 56);
    lemma_pow2_adds(64, 62);
    lemma_pow2_adds(64, 63);
    lemma_pow2_adds(127, 6);
    lemma_pow2_adds(127, 22);
}

/// The powers of two the edge values name, as reals.
proof fn lemma_pow2_real_values()
    ensures
        pow2_real(104) == 20282409603651670423947251286016real,
        pow2_real(120) == 1329227995784915872903807060280344576real,
        pow2_real(126) == 85070591730234615865843651857942052864real,
        pow2_real(127) == 170141183460469231731687303715884105728real,
        pow2_real(-7) == 1real / 128real,
        pow2_real(-23) == 1real / 8388608real,
        pow2_real(-126) == 1real / 85070591730234615865843651857942052864real,
        pow2_real(-133) == 1real / (64real * 170141183460469231731687303715884105728real),
        pow2_real(-149) == 1real / (4194304real * 170141183460469231731687303715884105728real),
{
    lemma2_to64();
    lemma_pow2_values();
    assert(pow2(133) as real == 64real * 170141183460469231731687303715884105728real);
    assert(pow2(149) as real == 4194304real * 170141183460469231731687303715884105728real);
}

/// The value of a `RealData` with denominator 1: `num 2^exp2`.
proof fn lemma_real_data_val(r: RealData, num: int, exp2: nat)
    requires
        r.num == num,
        r.den == 1,
        r.exp2 == exp2,
    ensures
        r.val() == (num as real) * pow2_real(exp2 as int),
{
    assert(r.den as real == 1real);
    assert(r.num as real / r.den as real == num as real);
    assert(pow2(r.exp2 as nat) == pow2(exp2));
    assert(pow2_real(exp2 as int) == pow2(exp2) as real);
    assert(r.val() == (r.num as real / r.den as real) * (pow2(r.exp2 as nat) as real));
}

/// `x y = y` when `x == 1`.
pub(crate) proof fn lemma_unit_factor(x: real, y: real)
    requires
        x == 1real,
    ensures
        x * y == y,
{
}

/// `x y = 0` when `x == 0`.
proof fn lemma_zero_factor(x: real, y: real)
    requires
        x == 0real,
    ensures
        x * y == 0real,
{
}

/// `0 <= 1 / d <= 1` for a positive integer `d`.
pub(crate) proof fn lemma_recip_le_one(d: nat)
    requires
        d > 0,
    ensures
        0real <= 1real / (d as real) <= 1real,
{
    let r = 1real / (d as real);
    lemma_scaled_frac_le(1, d as int, 1, 1, 1, 1, 1);
    lemma_scaled_frac_le(0, 1, 1, d as int, 1, 1, 1);
    assert((1int * 1int) as real == 1real);
    lemma_unit_factor(1real, r);
    lemma_real_mul_comm(r, 1real);
    assert(r * ((1int * 1int) as real) == r);
}

/// `0 <= a p <= c q` for `0 <= a <= c` and `0 <= p <= q`.
pub(crate) proof fn lemma_scale_le(a: real, p: real, c: real, q: real)
    requires
        0real <= a <= c,
        0real <= p <= q,
    ensures
        0real <= a * p <= c * q,
{
    lemma_real_mul_nonneg(a, p);
    lemma_real_mul_nonneg(c - a, p);
    lemma_real_mul_nonneg(c, q - p);
    lemma_real_distrib(p, a, c - a);
    lemma_real_distrib(c, p, q - p);
    lemma_real_mul_comm(a, p);
    lemma_real_mul_comm(c - a, p);
    lemma_real_mul_comm(p, c);
    assert(a + (c - a) == c);
    assert(p + (q - p) == q);
}

/// `0 <= 2^k <= 2^n` for integers `k <= n` with `n >= 0`.
proof fn lemma_pow2_real_le(k: int, n: int)
    requires
        k <= n,
        0 <= n,
    ensures
        0real <= pow2_real(k) <= pow2_real(n),
{
    lemma_pow2_pos(n as nat);
    assert(pow2_real(n) == pow2(n as nat) as real);
    if k >= 0 {
        assert(pow2_real(k) == pow2(k as nat) as real);
        if k < n {
            lemma_pow2_strictly_increases(k as nat, n as nat);
        }
    } else {
        let d = pow2((-k) as nat);
        lemma_pow2_pos((-k) as nat);
        assert(pow2_real(k) == 1real / (d as real));
        lemma_recip_le_one(d);
    }
}

/// **Under an IEEE layout with 8 exponent bits and bias 127, a pattern whose exponent is not all
/// ones is finite and at most `top 2^ex` in magnitude**, with `top = 2^(man_bits + 1) - 1` and
/// `ex = 127 - man_bits`: the value of the all-ones mantissa at exponent 254.
proof fn lemma_ieee8_at_most_largest(l: FieldLayout, bits: nat, top: int, ex: int)
    requires
        l.exp_bits == 8,
        l.bias == 127,
        l.special is Ieee,
        top == 2 * pow2(l.man_bits) - 1,
        ex == 127 - l.man_bits,
        ex >= 0,
        exp_field(l, bits) < 255,
    ensures
        field_val(l, bits) is Finite,
        -((top as real) * pow2_real(ex)) <= field_val(l, bits)->Finite_0,
        field_val(l, bits)->Finite_0 <= (top as real) * pow2_real(ex),
{
    let (e, m) = (exp_field(l, bits), man_field(l, bits));
    lemma2_to64();
    lemma_pow2_pos(l.man_bits);
    vstd::arithmetic::div_mod::lemma_mod_bound(bits as int, pow2(l.man_bits) as int);
    assert(!non_finite(l, bits));
    if e == 0 {
        lemma_pow2_real_le(1 - l.bias - l.man_bits, ex);
        lemma_scale_le(m as real, pow2_real(1 - l.bias - l.man_bits), top as real, pow2_real(ex));
    } else {
        lemma_pow2_real_le(e - l.bias - l.man_bits, ex);
        lemma_scale_le(
            (pow2(l.man_bits) + m) as real,
            pow2_real(e - l.bias - l.man_bits),
            top as real,
            pow2_real(ex),
        );
    }
}

/// A cell of 2 bytes decodes as bf16 through `field_val` of its bits.
proof fn lemma_bf16_cell(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
    ensures
        Bf16::decode(w, 0, seq![b]) == field_val(bf16_layout(), bits_of(b)),
        bits_of(b) == b[0] + 256 * b[1],
{
    lemma_two_bytes(b);
    assert(seq![b][0] == b);
}

/// A cell of 4 bytes decodes as f32 through `field_val` of its bits.
proof fn lemma_f32_cell(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
    ensures
        F32::decode(w, 0, seq![b]) == field_val(f32_layout(), bits_of(b)),
        bits_of(b) == b[0] + 256 * b[1] + 65536 * b[2] + 16777216 * b[3],
{
    lemma_four_bytes(b);
    assert(seq![b][0] == b);
}

// ---------------------------------------------------------------- bf16
/// bf16 0x7F7F, the largest finite number, is `(2 - 2^-7) 2^127`.
proof fn edge_bf16_largest(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0x7F && b[1] == 0x7F,
    ensures
        Bf16::decode(w, 0, seq![b]) == Scalar::Finite((2real - pow2_real(-7)) * pow2_real(127)),
{
    let l = bf16_layout();
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_pow2_real_values();
    lemma_field_digits(l, 0x7F7F, 0, 254, 127);
    lemma_field_val_normal(l, 0x7F7F, 0, 254, 127);
    assert(field_val(l, 0x7F7F) == Scalar::Finite(255real * pow2_real(120)));
    assert((2real - pow2_real(-7)) * pow2_real(127) == 255real * pow2_real(120));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(255real * pow2_real(120)));
}

/// bf16 0x7F7F is `format()`'s `largest`.
proof fn edge_bf16_largest_is_format_largest(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0x7F && b[1] == 0x7F,
    ensures
        Bf16::decode(w, 0, seq![b]) == Scalar::Finite((Bf16::format(w)->Float_largest).val()),
{
    let l = bf16_layout();
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_field_digits(l, 0x7F7F, 0, 254, 127);
    lemma_field_val_normal(l, 0x7F7F, 0, 254, 127);
    assert(field_val(l, 0x7F7F) == Scalar::Finite(255real * pow2_real(120)));
    lemma_real_data_val(Bf16::format(w)->Float_largest, 255, 120);
    assert(field_val(l, bits_of(b)) == Scalar::Finite(255real * pow2_real(120)));
}

/// Every bf16 pattern whose exponent is not all ones is finite and at most `format()`'s `largest`
/// in magnitude.
proof fn edge_bf16_finite_at_most_largest(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        exp_field(bf16_layout(), bits_of(b)) < 255,
    ensures
        Bf16::decode(w, 0, seq![b]) is Finite,
        -(Bf16::format(w)->Float_largest).val() <= Bf16::decode(w, 0, seq![b])->Finite_0,
        Bf16::decode(w, 0, seq![b])->Finite_0 <= (Bf16::format(w)->Float_largest).val(),
{
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_ieee8_at_most_largest(bf16_layout(), bits_of(b), 255, 120);
    lemma_real_data_val(Bf16::format(w)->Float_largest, 255, 120);
}

/// bf16 0x7F80 (+inf) is not finite.
proof fn edge_bf16_pos_inf(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0x80 && b[1] == 0x7F,
    ensures
        Bf16::decode(w, 0, seq![b]) is NonFinite,
{
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_field_digits(bf16_layout(), 0x7F80, 0, 255, 0);
}

/// bf16 0xFF80 (-inf) is not finite.
proof fn edge_bf16_neg_inf(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0x80 && b[1] == 0xFF,
    ensures
        Bf16::decode(w, 0, seq![b]) is NonFinite,
{
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_field_digits(bf16_layout(), 0xFF80, 1, 255, 0);
}

/// bf16 0x7FC0 (a quiet NaN) is not finite.
proof fn edge_bf16_quiet_nan(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0xC0 && b[1] == 0x7F,
    ensures
        Bf16::decode(w, 0, seq![b]) is NonFinite,
{
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_field_digits(bf16_layout(), 0x7FC0, 0, 255, 0x40);
}

/// bf16 0x7F81 (a signalling NaN) is not finite.
proof fn edge_bf16_signalling_nan(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0x81 && b[1] == 0x7F,
    ensures
        Bf16::decode(w, 0, seq![b]) is NonFinite,
{
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_field_digits(bf16_layout(), 0x7F81, 0, 255, 1);
}

/// bf16 0x0080, the smallest normal number, is `2^-126`.
proof fn edge_bf16_smallest_normal(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0x80 && b[1] == 0x00,
    ensures
        Bf16::decode(w, 0, seq![b]) == Scalar::Finite(pow2_real(-126)),
{
    let l = bf16_layout();
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_pow2_real_values();
    lemma_field_digits(l, 0x0080, 0, 1, 0);
    lemma_field_val_normal(l, 0x0080, 0, 1, 0);
    assert(field_val(l, 0x0080) == Scalar::Finite(128real * pow2_real(-133)));
    assert(128real * pow2_real(-133) == pow2_real(-126));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(pow2_real(-126)));
}

/// bf16 0x0001, the smallest subnormal number, is `2^-133`.
proof fn edge_bf16_smallest_subnormal(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0x01 && b[1] == 0x00,
    ensures
        Bf16::decode(w, 0, seq![b]) == Scalar::Finite(pow2_real(-133)),
{
    let l = bf16_layout();
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_field_digits(l, 0x0001, 0, 0, 1);
    lemma_unit_factor(man_field(l, 0x0001) as real, pow2_real(1 - l.bias - l.man_bits));
    assert(magnitude(l, 0x0001) == pow2_real(-133));
    assert(field_val(l, 0x0001) == Scalar::Finite(pow2_real(-133)));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(pow2_real(-133)));
}

/// bf16 0x0000 (+0) is 0.
proof fn edge_bf16_pos_zero(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0x00 && b[1] == 0x00,
    ensures
        Bf16::decode(w, 0, seq![b]) == Scalar::Finite(0real),
{
    let l = bf16_layout();
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_field_digits(l, 0x0000, 0, 0, 0);
    lemma_zero_factor(man_field(l, 0x0000) as real, pow2_real(1 - l.bias - l.man_bits));
    assert(magnitude(l, 0x0000) == 0real);
    assert(field_val(l, 0x0000) == Scalar::Finite(0real));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(0real));
}

/// bf16 0x8000 (-0) is 0.
proof fn edge_bf16_neg_zero(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
        b[0] == 0x00 && b[1] == 0x80,
    ensures
        Bf16::decode(w, 0, seq![b]) == Scalar::Finite(0real),
{
    let l = bf16_layout();
    lemma_bf16_cell(w, b);
    lemma2_to64();
    lemma_field_digits(l, 0x8000, 1, 0, 0);
    lemma_zero_factor(man_field(l, 0x8000) as real, pow2_real(1 - l.bias - l.man_bits));
    assert(magnitude(l, 0x8000) == 0real);
    assert(field_val(l, 0x8000) == Scalar::Finite(0real));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(0real));
}

// ---------------------------------------------------------------- f32
/// f32 0x7F7FFFFF, the largest finite number, is `(2 - 2^-23) 2^127`.
proof fn edge_f32_largest(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0xFF && b[1] == 0xFF && b[2] == 0x7F && b[3] == 0x7F,
    ensures
        F32::decode(w, 0, seq![b]) == Scalar::Finite((2real - pow2_real(-23)) * pow2_real(127)),
{
    let l = f32_layout();
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_pow2_real_values();
    lemma_field_digits(l, 0x7F7F_FFFF, 0, 254, 0x7F_FFFF);
    lemma_field_val_normal(l, 0x7F7F_FFFF, 0, 254, 0x7F_FFFF);
    assert(field_val(l, 0x7F7F_FFFF) == Scalar::Finite(16777215real * pow2_real(104)));
    assert((2real - pow2_real(-23)) * pow2_real(127) == 16777215real * pow2_real(104));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(16777215real * pow2_real(104)));
}

/// f32 0x7F7FFFFF is `format()`'s `largest`.
proof fn edge_f32_largest_is_format_largest(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0xFF && b[1] == 0xFF && b[2] == 0x7F && b[3] == 0x7F,
    ensures
        F32::decode(w, 0, seq![b]) == Scalar::Finite((F32::format(w)->Float_largest).val()),
{
    let l = f32_layout();
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_field_digits(l, 0x7F7F_FFFF, 0, 254, 0x7F_FFFF);
    lemma_field_val_normal(l, 0x7F7F_FFFF, 0, 254, 0x7F_FFFF);
    assert(field_val(l, 0x7F7F_FFFF) == Scalar::Finite(16777215real * pow2_real(104)));
    lemma_real_data_val(F32::format(w)->Float_largest, 0xFF_FFFF, 104);
    assert(field_val(l, bits_of(b)) == Scalar::Finite(16777215real * pow2_real(104)));
}

/// Every f32 pattern whose exponent is not all ones is finite and at most `format()`'s `largest` in
/// magnitude.
proof fn edge_f32_finite_at_most_largest(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        exp_field(f32_layout(), bits_of(b)) < 255,
    ensures
        F32::decode(w, 0, seq![b]) is Finite,
        -(F32::format(w)->Float_largest).val() <= F32::decode(w, 0, seq![b])->Finite_0,
        F32::decode(w, 0, seq![b])->Finite_0 <= (F32::format(w)->Float_largest).val(),
{
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_ieee8_at_most_largest(f32_layout(), bits_of(b), 0xFF_FFFF, 104);
    lemma_real_data_val(F32::format(w)->Float_largest, 0xFF_FFFF, 104);
}

/// f32 0x7F800000 (+inf) is not finite.
proof fn edge_f32_pos_inf(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x80 && b[3] == 0x7F,
    ensures
        F32::decode(w, 0, seq![b]) is NonFinite,
{
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_field_digits(f32_layout(), 0x7F80_0000, 0, 255, 0);
}

/// f32 0xFF800000 (-inf) is not finite.
proof fn edge_f32_neg_inf(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x80 && b[3] == 0xFF,
    ensures
        F32::decode(w, 0, seq![b]) is NonFinite,
{
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_field_digits(f32_layout(), 0xFF80_0000, 1, 255, 0);
}

/// f32 0x7FC00000 (a quiet NaN) is not finite.
proof fn edge_f32_quiet_nan(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0xC0 && b[3] == 0x7F,
    ensures
        F32::decode(w, 0, seq![b]) is NonFinite,
{
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_field_digits(f32_layout(), 0x7FC0_0000, 0, 255, 0x40_0000);
}

/// f32 0x7F800001 (a signalling NaN) is not finite.
proof fn edge_f32_signalling_nan(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x01 && b[1] == 0x00 && b[2] == 0x80 && b[3] == 0x7F,
    ensures
        F32::decode(w, 0, seq![b]) is NonFinite,
{
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_field_digits(f32_layout(), 0x7F80_0001, 0, 255, 1);
}

/// f32 0x00800000, the smallest normal number, is `2^-126`.
proof fn edge_f32_smallest_normal(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x80 && b[3] == 0x00,
    ensures
        F32::decode(w, 0, seq![b]) == Scalar::Finite(pow2_real(-126)),
{
    let l = f32_layout();
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_pow2_real_values();
    lemma_field_digits(l, 0x0080_0000, 0, 1, 0);
    lemma_field_val_normal(l, 0x0080_0000, 0, 1, 0);
    assert(field_val(l, 0x0080_0000) == Scalar::Finite(8388608real * pow2_real(-149)));
    assert(8388608real * pow2_real(-149) == pow2_real(-126));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(pow2_real(-126)));
}

/// f32 0x00000001, the smallest subnormal number, is `2^-149`.
proof fn edge_f32_smallest_subnormal(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x01 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x00,
    ensures
        F32::decode(w, 0, seq![b]) == Scalar::Finite(pow2_real(-149)),
{
    let l = f32_layout();
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_field_digits(l, 0x0000_0001, 0, 0, 1);
    lemma_unit_factor(man_field(l, 0x0000_0001) as real, pow2_real(1 - l.bias - l.man_bits));
    assert(magnitude(l, 0x0000_0001) == pow2_real(-149));
    assert(field_val(l, 0x0000_0001) == Scalar::Finite(pow2_real(-149)));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(pow2_real(-149)));
}

/// f32 0x00000000 (+0) is 0.
proof fn edge_f32_pos_zero(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x00,
    ensures
        F32::decode(w, 0, seq![b]) == Scalar::Finite(0real),
{
    let l = f32_layout();
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_field_digits(l, 0x0000_0000, 0, 0, 0);
    lemma_zero_factor(man_field(l, 0x0000_0000) as real, pow2_real(1 - l.bias - l.man_bits));
    assert(magnitude(l, 0x0000_0000) == 0real);
    assert(field_val(l, 0x0000_0000) == Scalar::Finite(0real));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(0real));
}

/// f32 0x80000000 (-0) is 0.
proof fn edge_f32_neg_zero(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x80,
    ensures
        F32::decode(w, 0, seq![b]) == Scalar::Finite(0real),
{
    let l = f32_layout();
    lemma_f32_cell(w, b);
    lemma2_to64();
    lemma_field_digits(l, 0x8000_0000, 1, 0, 0);
    lemma_zero_factor(man_field(l, 0x8000_0000) as real, pow2_real(1 - l.bias - l.man_bits));
    assert(magnitude(l, 0x8000_0000) == 0real);
    assert(field_val(l, 0x8000_0000) == Scalar::Finite(0real));
    assert(field_val(l, bits_of(b)) == Scalar::Finite(0real));
}

// ---------------------------------------------------------------- Integers (the core's
// decode_word)
/// i32 0x7FFFFFFF is `2^31 - 1`.
proof fn edge_i32_max(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0xFF && b[1] == 0xFF && b[2] == 0xFF && b[3] == 0x7F,
    ensures
        I32::decode(w, 0, seq![b]) == Scalar::Finite(2147483647real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// i32 0x80000000 is `-2^31`.
proof fn edge_i32_min(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x80,
    ensures
        I32::decode(w, 0, seq![b]) == Scalar::Finite(-2147483648real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// i32 0xFFFFFFFF is -1.
proof fn edge_i32_minus_one(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0xFF && b[1] == 0xFF && b[2] == 0xFF && b[3] == 0xFF,
    ensures
        I32::decode(w, 0, seq![b]) == Scalar::Finite(-1real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// i32 0x00000000 is 0.
proof fn edge_i32_zero(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x00,
    ensures
        I32::decode(w, 0, seq![b]) == Scalar::Finite(0real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// u8 0xFF is 255, and not -1.
proof fn edge_u8_max(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 1,
        b[0] == 0xFF,
    ensures
        U8::decode(w, 0, seq![b]) == Scalar::Finite(255real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// u32 0xFFFFFFFF is `2^32 - 1`.
proof fn edge_u32_max(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0xFF && b[1] == 0xFF && b[2] == 0xFF && b[3] == 0xFF,
    ensures
        U32::decode(w, 0, seq![b]) == Scalar::Finite(4294967295real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// u32 0x00000000 is 0, the smallest.
proof fn edge_u32_zero(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 4,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x00,
    ensures
        U32::decode(w, 0, seq![b]) == Scalar::Finite(0real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// i64 0x7FFFFFFFFFFFFFFF is `2^63 - 1`.
proof fn edge_i64_max(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 8,
        b[0] == 0xFF && b[1] == 0xFF && b[2] == 0xFF && b[3] == 0xFF,
        b[4] == 0xFF && b[5] == 0xFF && b[6] == 0xFF && b[7] == 0x7F,
    ensures
        I64::decode(w, 0, seq![b]) == Scalar::Finite(9223372036854775807real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// i64 0x8000000000000000 is `-2^63`.
proof fn edge_i64_min(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 8,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x00,
        b[4] == 0x00 && b[5] == 0x00 && b[6] == 0x00 && b[7] == 0x80,
    ensures
        I64::decode(w, 0, seq![b]) == Scalar::Finite(-9223372036854775808real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// i64 0xFFFFFFFFFFFFFFFF is -1.
proof fn edge_i64_minus_one(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 8,
        b[0] == 0xFF && b[1] == 0xFF && b[2] == 0xFF && b[3] == 0xFF,
        b[4] == 0xFF && b[5] == 0xFF && b[6] == 0xFF && b[7] == 0xFF,
    ensures
        I64::decode(w, 0, seq![b]) == Scalar::Finite(-1real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// i64 0x0000000000000000 is 0.
proof fn edge_i64_zero(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 8,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x00,
        b[4] == 0x00 && b[5] == 0x00 && b[6] == 0x00 && b[7] == 0x00,
    ensures
        I64::decode(w, 0, seq![b]) == Scalar::Finite(0real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// u64 0xFFFFFFFFFFFFFFFF is `2^64 - 1`.
proof fn edge_u64_max(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 8,
        b[0] == 0xFF && b[1] == 0xFF && b[2] == 0xFF && b[3] == 0xFF,
        b[4] == 0xFF && b[5] == 0xFF && b[6] == 0xFF && b[7] == 0xFF,
    ensures
        U64::decode(w, 0, seq![b]) == Scalar::Finite(18446744073709551615real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

/// u64 0x0000000000000000 is 0, the smallest.
proof fn edge_u64_zero(w: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 8,
        b[0] == 0x00 && b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x00,
        b[4] == 0x00 && b[5] == 0x00 && b[6] == 0x00 && b[7] == 0x00,
    ensures
        U64::decode(w, 0, seq![b]) == Scalar::Finite(0real),
{
    reveal(decode_word);
    assert(seq![b][0] == b);
}

} // verus!
