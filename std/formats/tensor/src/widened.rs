//! Scales converted to 32-bit floats without rounding.
//!
//! - `widened`: a bf16 number as an f32. It has the same sign, exponent and fraction bits, then
//!   16 zero bits. It is the same number for each of the 65,536 patterns, subnormals included, and
//!   an infinity or a NaN stays one that is not finite.
//! - `powered`: an E8M0 byte, which is a power of two, as an f32.
//!
//! A checkpoint can hold the scales of FP8 weights in either form, and the GPU kernels read them as
//! f32.
#[cfg(verus_keep_ghost)]
use crate::numeric::{
    bf16_layout, bits_of, f32_layout, float_in, lemma_four_bytes, lemma_two_bytes, Bf16, F32,
};
#[cfg(verus_keep_ghost)]
use crate::quant::ue8m0_val;
#[cfg(verus_keep_ghost)]
use crate::within::lemma_pow2_real_shift;
#[cfg(verus_keep_ghost)]
use coral_math::field::{
    exp_field, field_val, lemma_field_digits, magnitude, man_field, non_finite, pow2_real,
    sign_field,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_real_mul_assoc, lemma_real_mul_comm};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecSpec;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, pow2};
use vstd::prelude::*;

verus! {

/// The 4 bytes of the f32 that equals the bf16 number in the 2 bytes `b`. The least significant
/// byte is first, so the zeros come first.
// verus-lint: allow(bytes, no-new-open-spec): which bytes hold the wider number
pub open spec fn widened(b: Seq<u8>) -> Seq<u8> {
    seq![0u8, 0u8, b[0], b[1]]
}

/// `65536 a` times `2^n` is `a` times `2^(n + 16)`.
proof fn lemma_sixteen_more(a: nat, n: int)
    ensures
        (65536 * a) as real * pow2_real(n) == a as real * pow2_real(n + 16),
{
    lemma2_to64();
    lemma_pow2_real_shift(n, 16);
    let (x, p) = (a as real, pow2_real(n));
    assert((65536 * a) as real == 65536real * x);
    lemma_real_mul_comm(65536real, x);
    lemma_real_mul_assoc(x, 65536real, p);
}

/// The bits `x` of a bf16 number, followed by 16 zero bits, are the same number in the f32 layout.
proof fn lemma_widened_bits(x: nat, y: nat)
    requires
        x < 65536 && y == 65536 * x,
    ensures
        field_val(f32_layout(), y) == field_val(bf16_layout(), x),
{
    let (h, l) = (bf16_layout(), f32_layout());
    lemma2_to64();
    let (m, q) = (x % 128, x / 128);
    let (e, s) = (q % 256, q / 256);
    assert(s < 2 && x == (s * 256 + e) * 128 + m);
    lemma_field_digits(h, x, s, e, m);
    assert(y == (s * 256 + e) * 8388608 + 65536 * m);
    lemma_field_digits(l, y, s, e, 65536 * m);
    assert(magnitude(l, y) == magnitude(h, x)) by {
        if e == 0 {
            lemma_sixteen_more(m, -149);
        } else {
            lemma_sixteen_more(128 + m, e - 150);
            assert(65536 * (128 + m) == 8388608 + 65536 * m);
        }
    }
}

/// The f32 in the bytes `widened(b)` is the bf16 number in `b`, as the two layouts read them.
pub(crate) proof fn lemma_widened_in(b: Seq<u8>)
    requires
        b.len() == 2,
    ensures
        float_in(f32_layout(), 4, widened(b)) == float_in(bf16_layout(), 2, b),
{
    lemma_two_bytes(b);
    lemma_four_bytes(widened(b));
    lemma_widened_bits(bits_of(b), bits_of(widened(b)));
}

/// **`widened(b)` decodes to the same value as `b`**, for every pattern; where one is not finite,
/// neither is the other.
pub proof fn lemma_widened(narrow: Seq<nat>, wide: Seq<nat>, b: Seq<u8>)
    requires
        b.len() == 2,
    ensures
        F32::decode(wide, 0, seq![widened(b)]) == Bf16::decode(narrow, 0, seq![b]),
{
    let c = widened(b);
    assert(seq![b][0] == b && seq![c][0] == c);
    lemma_widened_in(b);
}

/// Appends to `out` the 4 bytes `widened` of each 2 bytes of `bytes`, in order.
pub fn push_widened(out: &mut Vec<u8>, bytes: &[u8])
    requires
        bytes@.len() % 2 == 0,
        old(out)@.len() + 2 * bytes@.len() <= usize::MAX,
    ensures
        final(out)@.len() == old(out)@.len() + 2 * bytes@.len(),
        final(out)@.take(old(out)@.len() as int) == old(out)@,
        forall|k: int|
            0 <= k < bytes@.len() / 2 ==> #[trigger] final(out)@.subrange(
                old(out)@.len() + 4 * k,
                old(out)@.len() + 4 * k + 4,
            ) == widened(bytes@.subrange(2 * k, 2 * k + 2)),
{
    let ghost (start, first) = (out@, out@.len() as int);
    let mut i: usize = 0;
    while i < bytes.len()
        invariant
            i <= bytes@.len() && i % 2 == 0 && bytes@.len() % 2 == 0,
            first == start.len() && first + 2 * bytes@.len() <= usize::MAX,
            out@.len() == first + 2 * i,
            out@.take(first) == start,
            forall|k: int|
                0 <= k < i / 2 ==> #[trigger] out@.subrange(first + 4 * k, first + 4 * k + 4)
                    == widened(bytes@.subrange(2 * k, 2 * k + 2)),
        decreases bytes@.len() - i,
    {
        let ghost before = out@;
        out.push(0);
        out.push(0);
        out.push(bytes[i]);
        out.push(bytes[i + 1]);
        proof {
            assert(out@.take(first) =~= before.take(first));
            assert forall|k: int| 0 <= k < i / 2 + 1 implies #[trigger] out@.subrange(
                first + 4 * k,
                first + 4 * k + 4,
            ) == widened(bytes@.subrange(2 * k, 2 * k + 2)) by {
                let there = out@.subrange(first + 4 * k, first + 4 * k + 4);
                if k < i / 2 {
                    assert(there =~= before.subrange(first + 4 * k, first + 4 * k + 4));
                } else {
                    assert(there =~= widened(bytes@.subrange(2 * k, 2 * k + 2)));
                }
            }
        }
        i += 2;
    }
}

// ---------------------------------------------------------------- A power of two in a byte
/// The 4 bytes of the f32 `2^(b - 127)`, least significant first: `b` is its exponent field, and
/// its fraction is zero. For `b == 0` the number is subnormal: `2^-127` is half of the smallest
/// normal f32, so its fraction holds the one bit. The byte 255 is a NaN in E8M0 and gives an
/// infinity here; neither is finite.
// verus-lint: allow(bytes, no-new-open-spec): which bytes hold the power as a float
pub open spec fn powered(b: u8) -> Seq<u8> {
    seq![
        0u8,
        0u8,
        if b == 0 {
            64u8
        } else if b % 2 == 1 {
            128u8
        } else {
            0u8
        },
        (b / 2) as u8,
    ]
}

/// **`powered(b)` is the power of two that `b` stands for**, for every byte; for 255 neither is
/// finite.
pub(crate) proof fn lemma_powered_in(b: u8)
    ensures
        float_in(f32_layout(), 4, powered(b)) == ue8m0_val(b),
{
    let (l, y) = (f32_layout(), bits_of(powered(b)));
    lemma_four_bytes(powered(b));
    lemma2_to64();
    if b == 0 {
        assert(y == (0 * 256 + 0) * 8388608 + 4194304);
        lemma_field_digits(l, y, 0, 0, 4194304);
        lemma_pow2_real_shift(-149, 22);
        assert(magnitude(l, y) == pow2_real(-127));
    } else {
        assert(y == (0 * 256 + b) * 8388608 + 0);
        lemma_field_digits(l, y, 0, b as nat, 0);
        if b < 255 {
            lemma_pow2_real_shift(b - 150, 23);
            assert(magnitude(l, y) == pow2_real(b - 127));
        }
    }
}

/// `powered` of each byte of `bytes`, in order. `None` when the length of the result would not fit
/// in a `usize`.
pub fn powers(bytes: &[u8]) -> (r: Option<Vec<u8>>)
    ensures
        r matches Some(v) ==> v@.len() == 4 * bytes@.len() && forall|k: int|
            0 <= k < bytes@.len() ==> #[trigger] v@.subrange(4 * k, 4 * k + 4) == powered(
                bytes@[k],
            ),
        r is None ==> bytes@.len() > usize::MAX / 4,
{
    if bytes.len() > usize::MAX / 4 {
        return None;
    }
    let mut out: Vec<u8> = Vec::with_capacity(4 * bytes.len());
    let mut i: usize = 0;
    while i < bytes.len()
        invariant
            i <= bytes@.len() && bytes@.len() <= usize::MAX / 4,
            out@.len() == 4 * i,
            forall|k: int|
                0 <= k < i ==> #[trigger] out@.subrange(4 * k, 4 * k + 4) == powered(bytes@[k]),
        decreases bytes@.len() - i,
    {
        let ghost before = out@;
        let b = bytes[i];
        out.push(0);
        out.push(0);
        out.push(
            if b == 0 {
                64
            } else if b % 2 == 1 {
                128
            } else {
                0
            },
        );
        out.push(b / 2);
        proof {
            assert forall|k: int| 0 <= k < i + 1 implies #[trigger] out@.subrange(4 * k, 4 * k + 4)
                == powered(bytes@[k]) by {
                let there = out@.subrange(4 * k, 4 * k + 4);
                if k < i {
                    assert(there =~= before.subrange(4 * k, 4 * k + 4));
                } else {
                    assert(there =~= powered(bytes@[k]));
                }
            }
        }
        i += 1;
    }
    Some(out)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{powers, push_widened};

    /// Each byte gives the power of two that it stands for, and 255 gives a float that is not
    /// finite.
    #[test]
    fn each_byte_is_its_power_of_two() {
        let all: Vec<u8> = (0..=255).collect();
        let floats = powers(&all).expect("they are few");
        assert_eq!(floats.len(), 4 * all.len());
        for (b, four) in all.iter().zip(floats.chunks_exact(4)) {
            let float = f32::from_le_bytes(four.try_into().expect("four bytes"));
            if *b == 255 {
                assert!(!float.is_finite(), "{float}");
            } else {
                assert_eq!(f64::from(float), 2f64.powi(i32::from(*b) - 127), "byte {b}");
            }
        }
        assert_eq!(powers(&[]), Some(vec![]));
    }

    /// The 16 bits are the upper half of the 32, and bytes already in the output stay.
    #[test]
    fn every_pattern_is_the_upper_half() {
        let all: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let mut out = vec![7u8; 3];
        push_widened(&mut out, &all);
        assert_eq!((out.len(), &out[..3]), (3 + 4 * 65_536, &[7u8; 3][..]));
        for (code, wide) in (0..=u16::MAX).zip(out[3..].chunks_exact(4)) {
            assert_eq!(wide, (u32::from(code) << 16).to_le_bytes(), "{code:#06x}");
        }
    }
}
