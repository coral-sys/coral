//! **What is asked of a codec of floats** ([`crate::proofs::floats`], `decodes_float`): one that
//! takes an infinity for a number is refused.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::floats::*;
#[cfg(verus_keep_ghost)]
use coral_math::field::{field_val, lemma_field_digits};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::lemma2_to64;
use vstd::prelude::*;

verus! {

/// **A table that reads the bf16 `0x7F80` as a number is refused**: it is plus infinity.
proof fn an_infinity_that_is_a_number_is_refused(cx: CodecEnv, c: CodecId)
    requires
        (cx.decode)(c, 0, seq![seq![0x80u8, 0x7Fu8]]) is Finite,
    ensures
        !decodes_float(cx, c, layout_of_float(Element::Bf16), 2),
{
    let b = seq![0x80u8, 0x7Fu8];
    let l = layout_of_float(Element::Bf16);
    assert(little_endian(b) == 0x7F80) by {
        reveal_with_fuel(little_endian, 3);
        assert(b.drop_first() =~= seq![0x7Fu8]);
        assert(seq![0x7Fu8].drop_first() =~= Seq::<u8>::empty());
    }
    lemma2_to64();
    lemma_field_digits(l, 0x7F80, 0, 255, 0);
    assert(field_val(l, 0x7F80) is NonFinite);
    reveal(decodes_float);
}

} // verus!
