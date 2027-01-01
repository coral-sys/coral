//! **What the flag of a key does** ([`crate::ir::Operation::RankKey`], `none_first`), said of the
//! integers that the key's lines make of 32 bits (`crate::builder::rank`), for keys of both
//! widths:
//! - with it, bits that are no number come before all numbers, whatever their sign
//!   (`none_comes_first`);
//! - without it, the pattern of a NaN whose sign is 1 comes behind all numbers, so the row would go
//!   on as if it were well (`without_the_flag_a_negative_none_comes_last`);
//! - of a number the flag changes nothing (`of_a_number_the_flag_changes_nothing`);
//! - no lines are those of a key with the flag and of one without it
//!   (`no_lines_are_of_both_flags`). So a text that has the one is refused where the other is
//!   asked. The checked printer gives lines of each (`key_lines`), so neither asks for what nothing
//!   does.
//!
//! **The meaning of a key says none of this** (`rank_key`): of bits that are no number it says that
//! nothing is known, with the flag and without. So no theorem about a whole text says that a row
//! with such a score is refused; what is proved of the flag is what stands here, about the lines.
#[cfg(verus_keep_ghost)]
use crate::builder::rank::*;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Instruction, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::cases::as_they_are;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, pow2};
use vstd::prelude::*;

verus! {

/// 32 bits.
spec fn is_bits(n: int) -> bool {
    0 <= n < 0x1_0000_0000
}

/// The two widths of a key.
spec fn is_width(bits: nat) -> bool {
    bits == 16 || bits == 32
}

/// The bits without their sign.
proof fn lemma_without_sign(n: int)
    requires
        is_bits(n),
    ensures
        is_none_of(n) == (0x7F80_0000 < n < 0x8000_0000 || 0xFF80_0000 < n),
{
    let x = n as u64;
    assert(x & 0x7FFF_FFFFu64 == if x < 0x8000_0000u64 {
        x
    } else {
        (x - 0x8000_0000u64) as u64
    }) by (bit_vector)
        requires
            x < 0x1_0000_0000u64,
    ;
}

/// The powers that the places are made of.
proof fn lemma_middles()
    ensures
        pow2(15) == 0x8000 && pow2(16) == 0x1_0000 && pow2(31) == 0x8000_0000 && pow2(32)
            == 0x1_0000_0000,
{
    lemma2_to64();
}

/// **With the flag bits that are no number come first**: their key is above that of every number,
/// an infinity's too.
proof fn none_comes_first(n: int, m: int, bits: nat)
    requires
        is_bits(n) && is_bits(m) && is_width(bits),
        is_none_of(n) && !is_none_of(m),
    ensures
        key_of(n, bits, true) > key_of(m, bits, true),
{
    lemma_middles();
    lemma_without_sign(m);
}

/// **Without it a NaN whose sign is 1 comes last**, behind every number.
proof fn without_the_flag_a_negative_none_comes_last(m: int, bits: nat)
    requires
        is_bits(m) && is_width(bits) && !is_none_of(m),
    ensures
        is_none_of(0xFFC0_0000),
        key_of(0xFFC0_0000, bits, false) < key_of(m, bits, false),
{
    lemma_middles();
    lemma_without_sign(m);
    lemma_without_sign(0xFFC0_0000);
}

/// **Of a number the flag changes nothing**, so what is proved of the keys of numbers is one with
/// it and without.
proof fn of_a_number_the_flag_changes_nothing(m: int, bits: nat)
    requires
        !is_none_of(m),
    ensures
        key_of(m, bits, true) == key_of(m, bits, false),
{
}

/// The keys of the two NaN of most programs differ by the flag, whatever their sign.
proof fn lemma_two_keys(n: int, bits: nat)
    requires
        n == 0x7FC0_0000 || n == 0xFFC0_0000,
        is_width(bits),
    ensures
        is_bits(n) && is_none_of(n),
        key_of(n, bits, true) != key_of(n, bits, false),
{
    lemma_middles();
    lemma_without_sign(n);
}

/// A run whose one input is the bits `n` at every place.
spec fn run_on(n: int) -> RunStart {
    RunStart {
        chips: 1,
        inputs: seq![|c: int, i: HloIndex| HloNum::Int(n)],
        exact: false,
        decode: |e: Element, p: int| HloNum::Unknown,
        kernels: arbitrary(),
        own: as_they_are(),
    }
}

/// **No lines are those of a key with the flag and of one without**: on the bits of one NaN they
/// would have to give two integers. By the one with its sign 1 and by the one with its sign 0, each
/// for itself.
proof fn no_lines_are_of_both_flags(steps: Seq<Instruction>, v: Val, of: Seq<Ty>, n: int)
    requires
        n == 0x7FC0_0000 || n == 0xFFC0_0000,
    ensures
        !(are_key_lines(steps, v, of, true) && are_key_lines(steps, v, of, false)),
{
    if are_key_lines(steps, v, of, true) && are_key_lines(steps, v, of, false) {
        lemma_key_lines_say(steps, v, of, true);
        lemma_key_lines_say(steps, v, of, false);
        let bits = key_width(of[0].element);
        let w = run_on(n);
        lemma_two_keys(n, bits);
        reveal(lines_key);
        assert(is_word((w.inputs[0])(0, Seq::empty())));
    }
}

} // verus!
