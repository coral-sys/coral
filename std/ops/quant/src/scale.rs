//! A group's scale: the number its codes are multiplied by. It is computed from the largest
//! magnitude of the group's inputs.
#[cfg(verus_keep_ghost)]
use coral_math::field::pow2_real;
#[cfg(verus_keep_ghost)]
use coral_math::index::{
    lemma_real_distrib, lemma_real_mul_assoc, lemma_real_mul_comm, lemma_real_mul_left_comm,
    lemma_real_mul_nonneg,
};
#[cfg(verus_keep_ghost)]
use coral_math::vector::{lemma_quotient_multiple, lemma_quotient_times};
use vstd::prelude::*;

verus! {

/// The absolute value.
// verus-lint: allow(no-new-open-spec): the absolute value
pub open spec fn size_of_real(x: real) -> real {
    if x >= 0real {
        x
    } else {
        -x
    }
}

/// The larger of two numbers.
// verus-lint: allow(no-new-open-spec): the maximum of two
pub open spec fn larger_of(x: real, y: real) -> real {
    if x >= y {
        x
    } else {
        y
    }
}

/// The largest magnitude in `x`; 0 when `x` is empty.
#[verifier::opaque]
pub open spec fn largest_size(x: Seq<real>) -> real
    decreases x.len(),
{
    if x.len() == 0 {
        0real
    } else {
        larger_of(largest_size(x.drop_last()), size_of_real(x.last()))
    }
}

/// The least magnitude of a group: `10^-10`, and in form 2 `1 / 512`. No group's magnitude counts
/// as less, so no scale is 0.
// verus-lint: allow(no-new-open-spec): the two constants of the meaning
pub open spec fn magnitude_floor(form: nat) -> real {
    if form == 2 {
        1real / 512real
    } else {
        1real / 10_000_000_000real
    }
}

/// `a`: the largest magnitude of a group, at least [`magnitude_floor`].
// verus-lint: allow(no-new-open-spec): the meaning's first line
pub open spec fn group_magnitude(form: nat, x: Seq<real>) -> real {
    larger_of(magnitude_floor(form), largest_size(x))
}

/// `2^-33`, the least power of two that is at least `10^-10` ([`lemma_two_above`]).
// verus-lint: allow(no-new-open-spec): one constant of the meaning
pub open spec fn first_two() -> real {
    1real / 8_589_934_592real
}

/// An upper bound on how many doublings of `p` stay below `y`.
// verus-lint: allow(no-new-open-spec): the measure by which `doubled_to` ends
pub open spec fn doublings_left(p: real, y: real) -> int {
    if p >= y {
        0
    } else {
        ((y - p) * 8_589_934_592real).floor() + 1
    }
}

/// `p` doubled until it is at least `y`.
#[verifier::opaque]
pub open spec fn doubled_to(p: real, y: real) -> real
    decreases doublings_left(p, y),
{
    if p >= y || p < first_two() {
        p
    } else {
        doubled_to(2real * p, y)
    }
}

/// `S(a)`, the scale of a group whose magnitude is `a`. Forms 0 and 2: `a / 448`. Form 1: the least
/// power of two that is at least `max(10^-10, a / 448)` ([`lemma_two_above`]).
// verus-lint: allow(no-new-open-spec): the meaning's second line
pub open spec fn scale_of(form: nat, a: real) -> real {
    if form == 1 {
        doubled_to(first_two(), larger_of(magnitude_floor(form), a / 448real))
    } else {
        a / 448real
    }
}

/// No magnitude in `x` is above the largest, and one of them is equal to it.
pub proof fn lemma_largest_size(x: Seq<real>)
    ensures
        largest_size(x) >= 0real,
        forall|i: int| 0 <= i < x.len() ==> size_of_real(#[trigger] x[i]) <= largest_size(x),
        x.len() > 0 ==> exists|i: int|
            0 <= i < x.len() && size_of_real(#[trigger] x[i]) == largest_size(x),
    decreases x.len(),
{
    reveal(largest_size);
    if x.len() > 0 {
        let rest = x.drop_last();
        lemma_largest_size(rest);
        assert forall|i: int| 0 <= i < x.len() implies size_of_real(#[trigger] x[i])
            <= largest_size(x) by {
            if i < rest.len() {
                assert(rest[i] == x[i]);
            }
        }
        if largest_size(x) == size_of_real(x.last()) {
            assert(size_of_real(x[x.len() - 1]) == largest_size(x));
        } else {
            let i = choose|i: int|
                0 <= i < rest.len() && size_of_real(#[trigger] rest[i]) == largest_size(rest);
            assert(size_of_real(x[i]) == largest_size(x));
        }
    }
}

/// `2^(k - 33)`, defined by doubling ([`lemma_two_at_is_power`]).
#[verifier::opaque]
pub open spec fn two_at(k: nat) -> real
    decreases k,
{
    if k == 0 {
        first_two()
    } else {
        2real * two_at((k - 1) as nat)
    }
}

/// Each power is twice the one before it, and `two_at(k)` is at least `(k + 1) 2^-33`, so the
/// powers grow past every number.
pub proof fn lemma_two_at(k: nat)
    ensures
        two_at(k) * 8_589_934_592real >= (k + 1) as real,
        two_at(k) >= first_two(),
        two_at(k + 1) == 2real * two_at(k),
    decreases k,
{
    reveal_with_fuel(two_at, 2);
    if k > 0 {
        lemma_two_at((k - 1) as nat);
        assert(two_at(k) == 2real * two_at((k - 1) as nat));
    }
}

/// Doubling from the power `two_at(j)` ends at `two_at(k)`, if that is the first power that is at
/// least `y`.
pub proof fn lemma_doubled_to(j: nat, k: nat, y: real)
    requires
        j <= k,
        two_at(k) >= y,
        k > 0 ==> two_at(k) < 2real * y,
    ensures
        doubled_to(two_at(j), y) == two_at(k),
    decreases k - j,
{
    reveal_with_fuel(doubled_to, 2);
    lemma_two_at(j);
    if j < k {
        lemma_two_grows(j, k);
        lemma_doubled_to(j + 1, k, y);
    }
}

/// A smaller power is at most half of a larger one.
proof fn lemma_two_grows(j: nat, k: nat)
    requires
        j < k,
    ensures
        2real * two_at(j) <= two_at(k),
    decreases k - j,
{
    lemma_two_at(j);
    if j + 1 < k {
        lemma_two_grows(j + 1, k);
        lemma_two_at(j + 1);
    }
}

/// Doubling from `two_at(j)` ends at some `two_at(k)`: the first that is at least `y`.
proof fn lemma_doubling_ends(j: nat, y: real) -> (k: nat)
    requires
        j > 0 ==> two_at(j) < 2real * y,
    ensures
        doubled_to(two_at(j), y) == two_at(k),
        two_at(k) >= y,
        k > 0 ==> two_at(k) < 2real * y,
    decreases doublings_left(two_at(j), y),
{
    lemma_two_at(j);
    if two_at(j) >= y {
        lemma_doubled_to(j, j, y);
        j
    } else {
        let k = lemma_doubling_ends(j + 1, y);
        reveal_with_fuel(doubled_to, 2);
        k
    }
}

/// `2^(n + 1)` is twice `2^n`.
pub proof fn lemma_pow2_real_next(n: int)
    ensures
        pow2_real(n) > 0real,
        pow2_real(n + 1) == 2real * pow2_real(n),
{
    if n >= 0 {
        vstd::arithmetic::power2::lemma_pow2_unfold((n + 1) as nat);
        vstd::arithmetic::power2::lemma_pow2_pos(n as nat);
        assert(((n + 1) as nat - 1) as nat == n as nat);
        let (low, high) = (
            vstd::arithmetic::power2::pow2(n as nat),
            vstd::arithmetic::power2::pow2((n + 1) as nat),
        );
        assert(high == 2 * low);
        assert(high as real == 2real * low as real);
    } else {
        let p = vstd::arithmetic::power2::pow2((-n - 1) as nat) as real;
        vstd::arithmetic::power2::lemma_pow2_pos((-n - 1) as nat);
        vstd::arithmetic::power2::lemma_pow2_unfold((-n) as nat);
        vstd::arithmetic::power2::lemma2_to64();
        let half = 1real / (2real * p);
        assert((-n) as nat - 1 == (-n - 1) as nat);
        assert(vstd::arithmetic::power2::pow2((-n) as nat) as real == 2real * p);
        assert(pow2_real(n) == half);
        // half (2 p) == 1, so (2 half) p == 1, and 1 / p is 2 half.
        lemma_quotient_times(1real, 2real * p);
        lemma_real_mul_left_comm(half, 2real, p);
        lemma_real_mul_assoc(2real, half, p);
        lemma_quotient_multiple(2real * half, p);
        assert(1real / p == 2real * half);
        if half <= 0real {
            lemma_real_mul_nonneg(-half, 2real * p);
            lemma_real_distrib(2real * p, -half, half);
            lemma_real_mul_comm(2real * p, -half);
            lemma_real_mul_comm(2real * p, half);
            assert(-half + half == 0real);
            lemma_real_mul_comm(2real * p, 0real);
        }
        if n == -1 {
            // (2 half) 1 == 1.
            assert(p == 1real);
            lemma_real_mul_comm(2real * half, 1real);
            assert(2real * half == 1real);
            assert(pow2_real(0) == 1real);
        } else {
            assert((-(n + 1)) as nat == (-n - 1) as nat);
            assert(pow2_real(n + 1) == 1real / p);
        }
    }
}

/// `two_at(k)` is `2^(k - 33)`.
pub proof fn lemma_two_at_is_power(k: nat)
    ensures
        two_at(k) == pow2_real(k - 33),
    decreases k,
{
    reveal_with_fuel(two_at, 2);
    if k == 0 {
        vstd::arithmetic::power2::lemma2_to64();
        vstd::arithmetic::power2::lemma_pow2_unfold(33);
        assert(pow2_real(-33) == 1real / 8_589_934_592real);
    } else {
        lemma_two_at_is_power((k - 1) as nat);
        lemma_pow2_real_next(k - 34);
    }
}

/// **The scale of form 1 is the least power of two that is large enough**: it is a power of two, it
/// is at least `max(10^-10, a / 448)`, and half of it is not.
pub proof fn lemma_two_above(form: nat, a: real) -> (n: int)
    requires
        form == 1,
    ensures
        scale_of(form, a) == pow2_real(n),
        scale_of(form, a) >= larger_of(magnitude_floor(form), a / 448real),
        scale_of(form, a) / 2real < larger_of(magnitude_floor(form), a / 448real),
{
    let y = larger_of(magnitude_floor(form), a / 448real);
    reveal_with_fuel(two_at, 1);
    assert(two_at(0) == first_two());
    let k = lemma_doubling_ends(0, y);
    lemma_two_at_is_power(k);
    k - 33
}

} // verus!
