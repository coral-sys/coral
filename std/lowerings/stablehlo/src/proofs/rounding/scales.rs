//! **A group's scale is the operator's**: the least power of two from `2^-least` on by which the
//! group's largest size is at most 448.
#[cfg(verus_keep_ghost)]
use crate::proofs::rounding::{parts::*, reals::*};
#[cfg(verus_keep_ghost)]
use coral_math::{field::pow2_real, index::lemma_real_mul_comm, vector::lemma_quotient_times};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    mx::mx_scale,
    scale::{doubled_to, lemma_doubled_to, lemma_pow2_real_next, lemma_two_at_is_power, two_at},
};
use vstd::prelude::*;

verus! {

/// What a group may have at the least scale.
pub(crate) open spec fn least_top(least: nat) -> real {
    pow2_real(-least) * 448real
}

/// By how many powers of two the text can go over the least scale.
pub(crate) open spec fn most_doublings() -> nat {
    183
}

/// No float reaches this power of two.
proof fn lemma_past_floats_is_a_power()
    ensures
        pow2_real(128) == 340282366920938463463374607431768211456real,
{
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma_pow2_adds(64, 64);
    assert(18446744073709551616int * 18446744073709551616int
        == 340282366920938463463374607431768211456int) by (compute);
}

/// **They are enough** for every number below `2^128`, from a least scale of `2^-57` on.
pub(crate) proof fn lemma_doublings_are_enough(a: real, least: nat)
    requires
        0real <= a < 340282366920938463463374607431768211456real,
        least <= 57,
    ensures
        on_the_way(a, (least_top(least), false), most_doublings(), (a, 0)),
{
    let (low, all, end) = (pow2_real(-least), pow2_real(183), pow2_real(183 - least));
    lemma_twos(-least, 183);
    lemma_twos_grow(126, 183 - least);
    lemma_pow2_real_next(126);
    lemma_pow2_real_next(127);
    lemma_past_floats_is_a_power();
    let top = least_top(least);
    lemma_comes_in_front(top, low, 448real, all, end);
    assert(top > 0real);
    lemma_begins_down(a, (top, false), 183);
}

/// **At the end of the way the scale is the operator's.**
pub(crate) proof fn lemma_scale_is_the_rules(a: real, least: nat, (y, d): (real, nat))
    requires
        on_the_way(a, (least_top(least), false), 0, (y, d)),
    ensures
        mx_scale(a, 8, least) == pow2_real(d - least),
{
    let (low, top, up) = (pow2_real(-least), least_top(least), pow2_real(d as int));
    let q = a / top;
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(0) == 1real);
    lemma_same_factor(pow2_real(0), 1real, top);
    assert(top * 1real == top);
    lemma_twos(-least, d as int);
    lemma_twos(d as int, 0);
    lemma_quotient_times(a, top);
    // It is not past `2^d` ..
    lemma_order_kept(y, top, up);
    lemma_order_kept(q, up, top);
    lemma_real_mul_comm(top, up);
    assert(q <= up);
    if d > 0 {
        // .. and it is past half of that.
        let half = pow2_real(d - 1);
        lemma_pow2_real_next(d - 1);
        lemma_twos(-1, d as int);
        lemma_one_after_another(top * pow2_real(-1), top, pow2_real(-1), up, half);
        lemma_real_mul_comm(top, half);
        lemma_order_kept(top * pow2_real(-1), y, up);
        lemma_order_kept(half, q, top);
        lemma_two_at_is_power(33);
        lemma_two_at_is_power(33 + d);
        lemma_doubled_to(33, 33 + d, q);
        assert(doubled_to(1real, q) == up);
    } else {
        reveal_with_fuel(doubled_to, 1);
        assert(doubled_to(1real, q) == 1real);
    }
}

/// **And it is no more than `2^120`**, for a group of numbers below `2^128`: at half of it the
/// group did not fit yet, and 448 times `2^120` is past every float.
pub(crate) proof fn lemma_scale_in_range(a: real, least: nat, (y, d): (real, nat))
    requires
        on_the_way(a, (least_top(least), false), 0, (y, d)),
        a < 340282366920938463463374607431768211456real,
    ensures
        d - least <= 120,
{
    if d > 0 {
        let (low, top, up) = (pow2_real(-least), least_top(least), pow2_real(d as int));
        let (half, before) = (pow2_real(d - 1), pow2_real(d - 1 - least));
        // What was left passed half the top, so the group passes the top times half of `2^d`.
        lemma_twos(-1, d as int);
        lemma_one_after_another(top * pow2_real(-1), top, pow2_real(-1), up, half);
        lemma_twos(d as int, 0);
        lemma_order_kept(top * pow2_real(-1), y, up);
        assert(a > top * half);
        lemma_twos(-least, d - 1);
        lemma_comes_in_front(top, low, 448real, half, before);
        assert(a > 448real * before);
        if d - least > 120 {
            lemma_twos_grow(120, d - 1 - least);
            lemma_twos(120, 8);
            lemma_past_floats_is_a_power();
            vstd::arithmetic::power2::lemma2_to64();
            assert(pow2_real(8) == 256real);
            lemma_same_factor(pow2_real(8), 256real, pow2_real(120));
            assert(pow2_real(128) == pow2_real(120) * 256real);
        }
    }
}

} // verus!
