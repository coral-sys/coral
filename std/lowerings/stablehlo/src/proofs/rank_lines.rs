//! **The printed lines of a key do what its meaning says** ([`crate::ir::Operation::RankKey`]). The
//! meaning says that the key stands in the order of a number, among keys of numbers of one format.
//! The lines (`crate::builder::rank`) make an integer of the bits that this number has in f32:
//! its place in the order of all f32 numbers, or, for a bf16, the place of the upper half.
//!
//! Dropping the lower half loses nothing of a number that a bf16 has (`lemma_upper_half`). Of
//! another one it would: 1 and 1 + 2^-20 have one upper half. This is why the meaning asks for the
//! logits themselves.
#[cfg(verus_keep_ghost)]
use crate::builder::rank::{is_none_of, key_of, key_width, place, upper};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use coral_math::{
    field::{
        exp_field, field_val, magnitude, man_field, pow2_real, sign_field, FieldLayout, Special,
    },
    field_order::*,
    index::lemma_real_mul_assoc,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, pow2};
use vstd::prelude::*;

verus! {

/// Where a number of format `e` keeps its sign, exponent and fraction: a bf16, or else an f32.
pub(crate) open spec fn layout_of(e: Element) -> FieldLayout {
    FieldLayout {
        exp_bits: 8,
        man_bits: if e is Bf16 {
            7
        } else {
            23
        },
        bias: 127,
        special: Special::Ieee,
    }
}

/// **The f32 bits `p` are those of a logit of value `x` that came in format `from`**: they are the
/// number `x`, and a pattern of that format is it too.
pub(crate) open spec fn is_logit(from: Element, p: nat, x: real) -> bool {
    &&& p < 0x1_0000_0000 && field_val(layout_of(Element::F32), p) == Scalar::Finite(x)
    &&& exists|q: nat|
        q < pow2(key_width(from)) && #[trigger] field_val(layout_of(from), q) == Scalar::Finite(x)
}

/// The powers of 2 that occur here.
proof fn lemma_powers()
    ensures
        pow2(7) == 0x80 && pow2(8) == 0x100 && pow2(15) == 0x8000 && pow2(16) == 0x1_0000,
        pow2(23) == 0x80_0000 && pow2(31) == 0x8000_0000 && pow2(32) == 0x1_0000_0000,
        half_of(layout_of(Element::Bf16)) == 0x8000,
        half_of(layout_of(Element::F32)) == 0x8000_0000,
{
    lemma2_to64();
}

/// The f32 with 16 zeros behind the bits of a bf16 is the same number.
proof fn lemma_widened(q: nat)
    requires
        q < 0x1_0000,
    ensures
        field_val(layout_of(Element::F32), q * 0x1_0000) == field_val(layout_of(Element::Bf16), q),
{
    lemma_powers();
    let (s, t) = (layout_of(Element::Bf16), layout_of(Element::F32));
    let p = q * 0x1_0000;
    let (e, m) = (exp_field(s, q), man_field(s, q));
    assert(q / 0x80 == p / 0x80_0000);
    assert(exp_field(t, p) == e);
    assert(man_field(t, p) == m * 0x1_0000) by {
        assert(q == (q / 0x80) * 0x80 + m);
        assert(p == (q / 0x80) * 0x80_0000 + m * 0x1_0000);
    }
    assert(sign_field(t, p) == sign_field(s, q)) by {
        assert(q / 0x8000 == p / 0x8000_0000);
        assert(pow2(s.man_bits + s.exp_bits) == 0x8000);
        assert(pow2(t.man_bits + t.exp_bits) == 0x8000_0000);
    }
    // What the fraction gains by the zeros, its unit loses.
    let (n, j) = if e == 0 {
        (m, 1 - 127 - 23)
    } else {
        (0x80 + m, e - 127 - 23)
    };
    lemma_shifted(j, 16);
    assert(pow2_real(j + 16) == 65536real * pow2_real(j));
    lemma_real_mul_assoc(n as real, 65536real, pow2_real(j));
    assert((n * 0x1_0000) as real == n as real * 65536real);
    assert(magnitude(t, p) == magnitude(s, q));
}

/// **The upper half of a bf16 number's f32 is that bf16**, but for the sign of a zero, which does
/// not change its place.
proof fn lemma_upper_half(p: nat, x: real)
    requires
        is_logit(Element::Bf16, p, x),
    ensures
        ({
            let l = layout_of(Element::Bf16);
            &&& p / 0x1_0000 < 0x1_0000 && field_val(l, p / 0x1_0000) == Scalar::Finite(x)
        }),
{
    lemma_powers();
    let (s, t) = (layout_of(Element::Bf16), layout_of(Element::F32));
    let q = choose|q: nat|
        q < pow2(key_width(Element::Bf16)) && #[trigger] field_val(s, q) == Scalar::Finite(x);
    let wide = q * 0x1_0000;
    lemma_widened(q);
    // They are one number, so they stand at one place.
    lemma_place_order(t, p, wide, x, x);
    assert(place_by_bits(t, p) == place_by_bits(t, wide));
    if p == wide {
        assert(p / 0x1_0000 == q);
    } else {
        assert((p == 0 && wide == 0x8000_0000) || (p == 0x8000_0000 && wide == 0));
        assert(p / 0x1_0000 == 0 || p / 0x1_0000 == 0x8000);
        lemma_widened(p / 0x1_0000);
        assert((p / 0x1_0000) * 0x1_0000 == p);
    }
}

/// The lines' integer is the place of a pattern of the format, which is the number.
proof fn lemma_place_of_logit(from: Element, p: nat, x: real) -> (q: nat)
    requires
        from is Bf16 || from is F32,
        is_logit(from, p, x),
    ensures
        is_pattern(layout_of(from), q) && field_val(layout_of(from), q) == Scalar::Finite(x),
        place(key_width(from), upper(key_width(from), p as int)) == place_by_bits(
            layout_of(from),
            q,
        ),
        1 <= place_by_bits(layout_of(from), q) < pow2(key_width(from)),
{
    lemma_powers();
    let q = if from is Bf16 {
        lemma_upper_half(p, x);
        p / 0x1_0000
    } else {
        p
    };
    lemma_place_range(layout_of(from), q);
    q
}

/// The bits of a number are not those of none.
proof fn lemma_some(from: Element, p: nat, x: real)
    requires
        is_logit(from, p, x),
    ensures
        !is_none_of(p as int),
{
    lemma_powers();
    let l = layout_of(Element::F32);
    let n = p as u64;
    assert(n & 0x7FFF_FFFFu64 == n % 0x8000_0000u64) by (bit_vector);
    if is_none_of(p as int) {
        let (high, low) = (p / 0x8000_0000, p % 0x8000_0000);
        assert(p == high * 0x8000_0000 + low && 0x7F80_0000 < low < 0x8000_0000);
        assert(p / 0x80_0000 == high * 0x100 + 0xFF);
        assert(exp_field(l, p) == 0xFF);
        assert(field_val(l, p) is NonFinite);
    }
}

/// **The integers that the lines make of two logits stand as the logits do**, and each is from 1 to
/// below 2^16 or 2^32: what `HloNum::Ranked` says of a key. The flag changes nothing of a number.
pub(crate) proof fn theorem_lines_rank(
    from: Element,
    (p, q): (nat, nat),
    (x, y): (real, real),
    none_first: bool,
)
    requires
        from is Bf16 || from is F32,
        is_logit(from, p, x) && is_logit(from, q, y),
    ensures
        ({
            let bits = key_width(from);
            let (k, m) = (key_of(p as int, bits, none_first), key_of(q as int, bits, none_first));
            &&& k > m <==> x > y
            &&& k == m <==> x == y
            &&& 1 <= k < pow2(bits)
        }),
{
    lemma_some(from, p, x);
    lemma_some(from, q, y);
    let u = lemma_place_of_logit(from, p, x);
    let v = lemma_place_of_logit(from, q, y);
    lemma_place_order(layout_of(from), u, v, x, y);
}

} // verus!
