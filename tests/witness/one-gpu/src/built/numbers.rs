//! **What the run's bytes say in the builder's formats**: the table's and the logits' numbers are
//! `f32` and are 0 or 1 here, a word is an `i32` and is below 256.
#[cfg(verus_keep_ghost)]
use {
    coral_format_tensor::numeric::{bits_of, f32_layout, lemma_four_bytes, F32, I32},
    coral_math::field::*,
    coral_plan_ir::plugin::codec::CodecSpec,
    coral_spec::model::eval::Scalar,
    vstd::arithmetic::power2::lemma2_to64,
};
use vstd::prelude::*;

verus! {

/// None of a number is 0.
proof fn lemma_none_of(x: real, y: real)
    requires
        x == 0real,
    ensures
        x * y == 0real,
{
}

/// **The four bytes of 1 and of 0 as `f32`**: 1 has the exponent 127, which is the bias, and no
/// fraction.
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub proof fn lemma_f32_of(w: Seq<nat>, b: Seq<u8>, one: bool)
    requires
        b == (if one {
            seq![0u8, 0, 0x80, 0x3f]
        } else {
            seq![0u8, 0, 0, 0]
        }),
    ensures
        F32::decode(w, 0, seq![b]) == Scalar::Finite(
            if one {
                1real
            } else {
                0real
            },
        ),
{
    let l = f32_layout();
    assert(b.len() == 4);
    lemma_four_bytes(b);
    lemma2_to64();
    assert(seq![b][0] == b);
    if one {
        lemma_field_digits(l, 0x3F80_0000, 0, 127, 0);
        lemma_field_val_normal(l, 0x3F80_0000, 0, 127, 0);
        assert(pow2_real(127 - 127 - 23) == 1real / 8388608real);
        assert(field_val(l, 0x3F80_0000) == Scalar::Finite(8388608real * (1real / 8388608real)));
        assert(bits_of(b) == 0x3F80_0000);
    } else {
        lemma_field_digits(l, 0, 0, 0, 0);
        let (m, p) = (man_field(l, 0) as real, pow2_real(1 - l.bias - l.man_bits));
        lemma_none_of(m, p);
        assert(magnitude(l, 0) == 0real);
        assert(bits_of(b) == 0);
    }
}

/// **The four bytes of a small number as `i32`**: the lowest byte is the number.
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub proof fn lemma_i32_of(w: Seq<nat>, b: Seq<u8>, n: u8)
    requires
        b == seq![n, 0u8, 0, 0],
    ensures
        I32::decode(w, 0, seq![b]) == Scalar::Finite(n as real),
{
    assert(b.len() == 4);
    assert(seq![b][0] == b);
}

} // verus!
