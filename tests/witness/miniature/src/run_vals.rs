//! Values of the runs: the BF16 bit patterns the concrete runs store, and what they decode to.
//!
//! The values follow model.rs's exact ops on the fixed tokens (step 1 `[1, 1/2]`; step 2
//! `[2^67, 1]`, or `[1, 1/2]` in the clean run; step 3 `[1/2, 1]`) with identity weights,
//! `w_norm = [1, 1]` and the table `[1, 1/2]`; every value is exact in BF16. A pattern is stored
//! little-endian: low byte at element offset `2e`, high byte at `2e + 1`.
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use crate::model::*;
use crate::terms::*;
use coral_math::index::*;
use vstd::prelude::*;

verus! {

/// The low byte of a BF16 bit pattern.
pub open spec fn b1_lo(bits: nat) -> u8 {
    (bits % 256) as u8
}

// The high byte.
pub open spec fn b1_hi(bits: nat) -> u8 {
    (bits / 256) as u8
}

pub open spec fn b1_dec(bits: nat) -> Scalar {
    b1_bf16(b1_lo(bits), b1_hi(bits))
}

// The patterns used. Each one's comment gives it in hex, and its value.
/// 0x0000 = 0
pub open spec fn b1_c_zero() -> nat {
    0
}

/// 0x3E80 = 1/4
pub open spec fn b1_c_quarter() -> nat {
    16000
}

/// 0x3F00 = 1/2
pub open spec fn b1_c_half() -> nat {
    16128
}

/// 0x3F80 = 1
pub open spec fn b1_c_one() -> nat {
    16256
}

/// 0x3F90 = 9/8
pub open spec fn b1_c_9_8() -> nat {
    16272
}

/// 0x3FD0 = 13/8
pub open spec fn b1_c_13_8() -> nat {
    16336
}

/// 0x4008 = 17/8
pub open spec fn b1_c_17_8() -> nat {
    16392
}

/// 0x4010 = 9/4
pub open spec fn b1_c_9_4() -> nat {
    16400
}

/// 0x4050 = 13/4
pub open spec fn b1_c_13_4() -> nat {
    16464
}

/// 0x6100 = 2^67
pub open spec fn b1_c_2p67() -> nat {
    24832
}

/// 0x7FC0 = quiet NaN
pub open spec fn b1_c_nan() -> nat {
    32704
}

pub proof fn lemma_b1_pow2_small()
    ensures
        b1_pow2(0) == 1real,
        b1_pow2(1) == 2real,
        b1_pow2(2) == 4real,
{
    reveal_with_fuel(b1_pow2, 3);
}

pub proof fn lemma_b1_pow2_pos(n: nat)
    ensures
        b1_pow2(n) > 0real,
    decreases n,
{
    if n > 0 {
        lemma_b1_pow2_pos((n - 1) as nat);
    }
}

pub proof fn lemma_b1_dec_zero()
    ensures
        b1_dec(b1_c_zero()) == Scalar::Finite(0real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_pos(126);
    let p = b1_pow2(126);
    assert(b1_lo(0) == 0u8 && b1_hi(0) == 0u8);
    assert(b1_bf16(0u8, 0u8) == Scalar::Finite(1real * (0nat as real / 128real) / p));
    assert(1real * (0nat as real / 128real) == 0real);
    lemma_zero_over(p);
}

pub proof fn lemma_b1_dec_quarter()
    ensures
        b1_dec(b1_c_quarter()) == Scalar::Finite(1real / 4real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_small();
    assert(b1_lo(16000) == 128u8 && b1_hi(16000) == 62u8);
    assert(b1_bf16(128u8, 62u8) == Scalar::Finite(
        1real * (1real + 0nat as real / 128real) / b1_pow2(2),
    ));
    assert(b1_pow2(2) == 4real);
    assert(1real * (1real + 0nat as real / 128real) / 4real == 1real / 4real);
}

pub proof fn lemma_b1_dec_half()
    ensures
        b1_dec(b1_c_half()) == Scalar::Finite(1real / 2real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_small();
    assert(b1_lo(16128) == 0u8 && b1_hi(16128) == 63u8);
    assert(b1_bf16(0u8, 63u8) == Scalar::Finite(
        1real * (1real + 0nat as real / 128real) / b1_pow2(1),
    ));
    assert(b1_pow2(1) == 2real);
    assert(1real * (1real + 0nat as real / 128real) / 2real == 1real / 2real);
}

pub proof fn lemma_b1_dec_one()
    ensures
        b1_dec(b1_c_one()) == Scalar::Finite(1real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_small();
    assert(b1_lo(16256) == 128u8 && b1_hi(16256) == 63u8);
    assert(b1_bf16(128u8, 63u8) == Scalar::Finite(
        1real * (1real + 0nat as real / 128real) * b1_pow2(0),
    ));
    assert(b1_pow2(0) == 1real);
    assert(1real * (1real + 0nat as real / 128real) * 1real == 1real);
}

pub proof fn lemma_b1_dec_9_8()
    ensures
        b1_dec(b1_c_9_8()) == Scalar::Finite(9real / 8real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_small();
    assert(b1_lo(16272) == 144u8 && b1_hi(16272) == 63u8);
    assert(b1_bf16(144u8, 63u8) == Scalar::Finite(
        1real * (1real + 16nat as real / 128real) * b1_pow2(0),
    ));
    assert(b1_pow2(0) == 1real);
    assert(1real * (1real + 16nat as real / 128real) * 1real == 9real / 8real);
}

pub proof fn lemma_b1_dec_13_8()
    ensures
        b1_dec(b1_c_13_8()) == Scalar::Finite(13real / 8real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_small();
    assert(b1_lo(16336) == 208u8 && b1_hi(16336) == 63u8);
    assert(b1_bf16(208u8, 63u8) == Scalar::Finite(
        1real * (1real + 80nat as real / 128real) * b1_pow2(0),
    ));
    assert(b1_pow2(0) == 1real);
    assert(1real * (1real + 80nat as real / 128real) * 1real == 13real / 8real);
}

pub proof fn lemma_b1_dec_17_8()
    ensures
        b1_dec(b1_c_17_8()) == Scalar::Finite(17real / 8real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_small();
    assert(b1_lo(16392) == 8u8 && b1_hi(16392) == 64u8);
    assert(b1_bf16(8u8, 64u8) == Scalar::Finite(
        1real * (1real + 8nat as real / 128real) * b1_pow2(1),
    ));
    assert(b1_pow2(1) == 2real);
    assert(1real * (1real + 8nat as real / 128real) * 2real == 17real / 8real);
}

pub proof fn lemma_b1_dec_9_4()
    ensures
        b1_dec(b1_c_9_4()) == Scalar::Finite(9real / 4real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_small();
    assert(b1_lo(16400) == 16u8 && b1_hi(16400) == 64u8);
    assert(b1_bf16(16u8, 64u8) == Scalar::Finite(
        1real * (1real + 16nat as real / 128real) * b1_pow2(1),
    ));
    assert(b1_pow2(1) == 2real);
    assert(1real * (1real + 16nat as real / 128real) * 2real == 9real / 4real);
}

pub proof fn lemma_b1_dec_13_4()
    ensures
        b1_dec(b1_c_13_4()) == Scalar::Finite(13real / 4real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_small();
    assert(b1_lo(16464) == 80u8 && b1_hi(16464) == 64u8);
    assert(b1_bf16(80u8, 64u8) == Scalar::Finite(
        1real * (1real + 80nat as real / 128real) * b1_pow2(1),
    ));
    assert(b1_pow2(1) == 2real);
    assert(1real * (1real + 80nat as real / 128real) * 2real == 13real / 4real);
}

pub proof fn lemma_b1_dec_nan()
    ensures
        b1_dec(b1_c_nan()) == Scalar::NonFinite,
{
    reveal(b1_bf16);
    assert(b1_lo(32704) == 192u8 && b1_hi(32704) == 127u8);
}

/// Every small pattern's decode.
pub proof fn lemma_b1_dec_small()
    ensures
        b1_dec(b1_c_zero()) == Scalar::Finite(0real),
        b1_dec(b1_c_quarter()) == Scalar::Finite(1real / 4real),
        b1_dec(b1_c_half()) == Scalar::Finite(1real / 2real),
        b1_dec(b1_c_one()) == Scalar::Finite(1real),
        b1_dec(b1_c_9_8()) == Scalar::Finite(9real / 8real),
        b1_dec(b1_c_13_8()) == Scalar::Finite(13real / 8real),
        b1_dec(b1_c_17_8()) == Scalar::Finite(17real / 8real),
        b1_dec(b1_c_9_4()) == Scalar::Finite(9real / 4real),
        b1_dec(b1_c_13_4()) == Scalar::Finite(13real / 4real),
        b1_dec(b1_c_nan()) == Scalar::NonFinite,
{
    lemma_b1_dec_zero();
    lemma_b1_dec_quarter();
    lemma_b1_dec_half();
    lemma_b1_dec_one();
    lemma_b1_dec_9_8();
    lemma_b1_dec_13_8();
    lemma_b1_dec_17_8();
    lemma_b1_dec_9_4();
    lemma_b1_dec_13_4();
    lemma_b1_dec_nan();
}

/// `2^(a + b) = 2^a * 2^b`.
pub proof fn lemma_b1_pow2_add(a: nat, b: nat)
    ensures
        b1_pow2(a + b) == b1_pow2(a) * b1_pow2(b),
    decreases b,
{
    if b > 0 {
        lemma_b1_pow2_add(a, (b - 1) as nat);
        assert(b1_pow2(a + b) == 2real * b1_pow2((a + b - 1) as nat));
        assert(b1_pow2(b) == 2real * b1_pow2((b - 1) as nat));
        lemma_real_mul_left_comm(2real, b1_pow2(a), b1_pow2((b - 1) as nat));
    } else {
        assert(b1_pow2(0) == 1real);
    }
}

pub proof fn lemma_b1_pow2_67()
    ensures
        b1_pow2(67) == 147573952589676412928real,
{
    reveal_with_fuel(b1_pow2, 9);
    assert(b1_pow2(8) == 256real);
    assert(b1_pow2(3) == 8real);
    lemma_b1_pow2_add(8, 8);
    assert(b1_pow2(16) == 65536real);
    lemma_b1_pow2_add(16, 16);
    assert(b1_pow2(32) == 4294967296real);
    lemma_b1_pow2_add(32, 32);
    assert(b1_pow2(64) == 18446744073709551616real);
    lemma_b1_pow2_add(64, 3);
}

pub proof fn lemma_b1_dec_2p67()
    ensures
        b1_dec(b1_c_2p67()) == Scalar::Finite(147573952589676412928real),
{
    reveal(b1_bf16);
    lemma_b1_pow2_67();
    assert(b1_lo(24832) == 0u8 && b1_hi(24832) == 97u8);
}

} // verus!
