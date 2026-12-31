//! Whether every number in an array of cells is at most `2^exp` in magnitude. In both
//! floating-point formats read here the exponent bits lie in the cell's last two bytes, as `finite`
//! says. A number is at most `2^exp` in magnitude when its exponent is below that of `2^exp`, or is
//! the same with a fraction of zero. The sign bit plays no part.
#[cfg(verus_keep_ghost)]
use crate::finite::lemma_cell;
#[cfg(verus_keep_ghost)]
use crate::numeric::{bits_of, float_in, lemma_four_bytes, lemma_two_bytes};
use coral_math::field::FieldLayout;
#[cfg(verus_keep_ghost)]
use crate::numeric_edges::{lemma_recip_le_one, lemma_scale_le, lemma_unit_factor};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_real_mul_assoc, lemma_real_mul_comm, lemma_scaled_frac_le};
#[cfg(verus_keep_ghost)]
use coral_math::field::{
    exp_field, field_val, lemma_field_digits, magnitude, man_field, non_finite, pow2_real,
};
use coral_plan_ir::plugin::codec::Within;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::{cell_at, cells_within, within};
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_mod_bound},
    power2::{lemma2_to64, lemma_pow2_pos, lemma_pow2_unfold, pow2},
};
use vstd::prelude::*;

verus! {

/// The exponent bits of a cell, from its last two bytes.
spec fn exponent(c: Seq<u8>) -> int {
    2 * (c[c.len() - 1] % 128) + c[c.len() - 2] / 128
}

/// The exponent and fraction bits of the cell are those of a number of at most `2^exp` in
/// magnitude.
spec fn small(c: Seq<u8>, exp: int) -> bool {
    ||| exponent(c) < 127 + exp
    ||| exponent(c) == 127 + exp && c[c.len() - 2] % 128 == 0 && forall|i: int|
        0 <= i < c.len() - 2 ==> c[i] == 0
}

/// Whether the cell of `n` bytes that starts at byte `at` is `small`.
fn small_cell(bytes: &[u8], at: usize, n: usize, exp: u32) -> (ok: bool)
    requires
        n == 2 || n == 4,
        at + n <= bytes@.len(),
        exp <= 127,
    ensures
        ok ==> small(bytes@.subrange(at as int, at + n), exp as int),
{
    assert(bytes.len() == bytes@.len());
    let (lo, hi) = (bytes[at + (n - 2)], bytes[at + (n - 1)]);
    let e: u32 = 2 * (hi % 128) as u32 + (lo / 128) as u32;
    e < 127 + exp || (e == 127 + exp && lo % 128 == 0 && (n == 2 || (bytes[at] == 0 && bytes[at + 1]
        == 0)))
}

/// **Whether every cell of `bytes`, `n` bytes each, is a number of layout `l` of at most `2^exp` in
/// magnitude.** `read` reads a cell in that layout.
pub(crate) fn magnitudes_within(
    bytes: &[u8],
    n: usize,
    exp: u32,
    l: Ghost<FieldLayout>,
    read: Ghost<spec_fn(Seq<u8>) -> Scalar>,
) -> (r: Within)
    requires
        n == 2 || n == 4,
        l@.exp_bits == 8,
        l@.man_bits == 8 * n - 9,
        l@.bias == 127,
        l@.special is Ieee,
        forall|c: Seq<u8>| c.len() == n ==> #[trigger] (read@)(c) == float_in(l@, n as nat, c),
    ensures
        r is Yes ==> cells_within(bytes@, n as nat, read@, exp as nat),
{
    let (count, rest) = (bytes.len() / n, bytes.len() % n);
    if rest != 0 || exp > 127 {
        return Within::Unsupported;
    }
    proof {
        lemma_fundamental_div_mod(bytes@.len() as int, n as int);
    }
    let mut e: usize = 0;
    let mut at: usize = 0;
    while e < count
        invariant
            n == 2 || n == 4,
            exp <= 127,
            e <= count,
            at == n * e,
            bytes@.len() == n * count,
            forall|k: int|
                0 <= k < e ==> small(#[trigger] cell_at(bytes@, n as nat, k), exp as int),
        decreases count - e,
    {
        proof {
            lemma_cell(bytes@, n as nat, count as int, e as int);
        }
        assert(bytes.len() == bytes@.len());
        if !small_cell(bytes, at, n, exp) {
            return Within::Above(e);
        }
        assert(cell_at(bytes@, n as nat, e as int) == bytes@.subrange(at as int, at + n));
        e += 1;
        at += n;
    }
    proof {
        reveal(cells_within);
        assert forall|k: int| 0 <= k < count implies within(
            (read@)(#[trigger] cell_at(bytes@, n as nat, k)),
            exp as nat,
        ) by {
            lemma_cell(bytes@, n as nat, count as int, k);
            lemma_small(l@, cell_at(bytes@, n as nat, k), exp as nat);
        }
    }
    Within::Yes
}

/// A `small` cell is a number of at most `2^exp` in magnitude.
proof fn lemma_small(l: FieldLayout, c: Seq<u8>, exp: nat)
    requires
        c.len() == 2 || c.len() == 4,
        l.exp_bits == 8,
        l.man_bits == 8 * c.len() - 9,
        l.bias == 127,
        l.special is Ieee,
        exp <= 127,
        small(c, exp as int),
    ensures
        within(float_in(l, c.len(), c), exp),
{
    lemma2_to64();
    let (n, bits) = (c.len(), bits_of(c));
    let (lo, hi) = (c[n - 2] as int, c[n - 1] as int);
    let (s, e) = ((hi / 128) as nat, exponent(c) as nat);
    if n == 2 {
        lemma_two_bytes(c);
        lemma_field_digits(l, bits, s, e, (lo % 128) as nat);
    } else {
        lemma_four_bytes(c);
        let m = (c[0] + 256 * c[1] + 65536 * (lo % 128)) as nat;
        assert(pow2(l.exp_bits) == 256 && pow2(l.man_bits) == 0x80_0000);
        assert((s * pow2(l.exp_bits) + e) * pow2(l.man_bits) == (s * 256 + e) * 0x80_0000);
        assert(bits == (s * 256 + e) * 0x80_0000 + m);
        lemma_field_digits(l, bits, s, e, m);
    }
    lemma_magnitude(l, bits, exp);
}

/// `magnitude` is at most `2^exp` for an exponent field below that of `2^exp`, or the same with no
/// fraction.
proof fn lemma_magnitude(l: FieldLayout, bits: nat, exp: nat)
    requires
        l.exp_bits == 8,
        l.bias == 127,
        l.special is Ieee,
        exp <= 127,
        exp_field(l, bits) < 127 + exp || (exp_field(l, bits) == 127 + exp && man_field(l, bits)
            == 0),
    ensures
        within(field_val(l, bits), exp),
{
    let (e, m, top) = (exp_field(l, bits) as int, man_field(l, bits), pow2(l.man_bits));
    lemma2_to64();
    lemma_pow2_pos(l.man_bits);
    lemma_mod_bound(bits as int, top as int);
    assert(!non_finite(l, bits));
    assert(pow2_real(exp as int) == pow2(exp) as real);
    // The exponent `j` of the factor `2^j` of the fraction, and what `2^man_bits` times that factor
    // is.
    let j = (if e == 0 {
        1
    } else {
        e
    }) - 127 - l.man_bits;
    lemma_pow2_real_shift(j, l.man_bits);
    lemma_pow2_real_grows(j, 0);
    if e == 127 + exp {
        assert((top + m) as real == top as real);
    } else {
        lemma_pow2_real_step(j + l.man_bits);
        lemma_pow2_real_grows(j + l.man_bits + 1, (exp - (j + l.man_bits + 1)) as nat);
        let a = if e == 0 {
            m as real
        } else {
            (top + m) as real
        };
        lemma_scale_le(a, pow2_real(j), 2real * top as real, pow2_real(j));
        lemma_real_mul_assoc(2real, top as real, pow2_real(j));
    }
    assert(0real <= magnitude(l, bits) <= pow2(exp) as real);
}

/// `2^(j + 1) = 2 2^j`.
proof fn lemma_pow2_real_step(j: int)
    ensures
        pow2_real(j + 1) == 2real * pow2_real(j),
{
    lemma2_to64();
    if j >= 0 {
        lemma_pow2_unfold((j + 1) as nat);
        assert(pow2((j + 1) as nat) as real == 2real * pow2(j as nat) as real);
    } else {
        let d = pow2((-j - 1) as nat);
        lemma_pow2_pos((-j - 1) as nat);
        lemma_pow2_unfold((-j) as nat);
        // 1 / d = 2 (1 / 2d), by one inequality each way.
        let (whole, half) = (1real / (d as real), 1real / ((2 * d) as real));
        lemma_scaled_frac_le(1, 2 * d as int, 1, d as int, 1, 2, 1);
        lemma_scaled_frac_le(1, d as int, 1, 2 * d as int, 1, 1, 2);
        lemma_real_mul_comm(half, 2real);
        lemma_real_mul_comm(whole, 1real);
        lemma_unit_factor(1real, whole);
        assert((1int * 2) as real == 2real && (1int * 1) as real == 1real);
        assert(whole == 2real * half);
        assert(pow2((-j) as nat) == 2 * d);
        assert(pow2_real(j) == half);
        if j == -1 {
            assert((-j - 1) as nat == 0 && pow2(0) == 1);
            assert(d as real == 1real);
            assert(whole == 1real);
            assert(pow2_real(0) == pow2(0) as real);
            assert(pow2_real(j + 1) == 1real);
        } else {
            assert(pow2_real(j + 1) == whole);
        }
    }
}

/// `2^(j + d) = 2^d 2^j`.
pub(crate) proof fn lemma_pow2_real_shift(j: int, d: nat)
    ensures
        pow2_real(j + d) == pow2(d) as real * pow2_real(j),
    decreases d,
{
    lemma2_to64();
    if d > 0 {
        lemma_pow2_real_shift(j, (d - 1) as nat);
        lemma_pow2_real_step(j + d - 1);
        lemma_pow2_unfold(d);
        let (x, p) = (pow2((d - 1) as nat) as real, pow2_real(j));
        assert(pow2(d) as real == 2real * x);
        lemma_real_mul_assoc(2real, x, p);
    } else {
        lemma_unit_factor(1real, pow2_real(j));
    }
}

/// `0 <= 2^j <= 2^(j + d)`.
pub(crate) proof fn lemma_pow2_real_grows(j: int, d: nat)
    ensures
        0real <= pow2_real(j) <= pow2_real(j + d),
    decreases d,
{
    if d > 0 {
        lemma_pow2_real_grows(j, (d - 1) as nat);
        lemma_pow2_real_step(j + d - 1);
    } else if j < 0 {
        lemma_pow2_pos((-j) as nat);
        lemma_recip_le_one(pow2((-j) as nat));
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use crate::numeric::{Bf16, F32, I32};
    use coral_plan_ir::plugin::codec::{CodecSpec, Within};

    /// Every code of bf16, against every power of two from 1 up that f32 has, compared with the
    /// machine's own f32.
    #[test]
    fn every_bf16_code_is_judged_as_its_number() {
        for exp in 0..=127 {
            let most = f32::from_bits((127 + exp) << 23);
            for code in 0..=u16::MAX {
                let x = f32::from_bits(u32::from(code) << 16);
                let want = if x.abs() <= most {
                    Within::Yes
                } else {
                    Within::Above(0)
                };
                assert_eq!(
                    Bf16::first_above(&[], &code.to_le_bytes(), exp),
                    want,
                    "{code:#06x} against 2^{exp}"
                );
            }
        }
    }

    #[test]
    fn f32_edges_are_judged_as_their_numbers() {
        let at = |x: f32| F32::first_above(&[], &x.to_le_bytes(), 16);
        for x in [
            0.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            1.0,
            65535.996,
            65536.0,
        ] {
            assert_eq!((at(x), at(-x)), (Within::Yes, Within::Yes), "{x}");
        }
        // The next number above 2^16, one whose fraction is in its lowest byte only, and larger
        // ones.
        for x in [
            f32::from_bits(0x4780_0001),
            f32::from_bits(0x4780_0100),
            65792.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ] {
            assert_eq!((at(x), at(-x)), (Within::Above(0), Within::Above(0)), "{x}");
        }
    }

    #[test]
    fn the_first_larger_element_is_named() {
        let mut cells = [0x4780u16; 8];
        cells[5] = 0xc781;
        cells[7] = 0x4781;
        let bytes: Vec<u8> = cells.iter().flat_map(|c| c.to_le_bytes()).collect();
        assert_eq!(Bf16::first_above(&[], &bytes, 16), Within::Above(5));
        assert_eq!(Bf16::first_above(&[], &bytes[..10], 16), Within::Yes);
    }

    #[test]
    fn what_no_check_reads_is_unsupported() {
        assert_eq!(
            Bf16::first_above(&[], &[0; 3], 16),
            Within::Unsupported,
            "a part of a cell"
        );
        assert_eq!(
            Bf16::first_above(&[], &[0; 2], 128),
            Within::Unsupported,
            "a size that is no number of the format"
        );
        assert_eq!(
            I32::first_above(&[], &[0; 4], 16),
            Within::Unsupported,
            "an integer format"
        );
    }
}
