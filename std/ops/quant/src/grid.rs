//! The numbers of the 8-bit format E4M3 and the rounding to them. A code is the low 7 bits of a
//! stored byte: `0..=126` are the numbers from 0 to 448, in order. Code 127 is no number, and the
//! byte's top bit is the sign.
#[cfg(verus_keep_ghost)]
use coral_math::field::{
    exp_field, lemma_field_digits, magnitude, man_field, pow2_real, FieldLayout, Special,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_real_distrib, lemma_real_mul_comm};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::pow2;
use vstd::prelude::*;

verus! {

/// The largest code of a number: 448.
pub const TOP_CODE: u64 = 126;

/// E4M3: 4 exponent bits, 3 fraction bits, bias 7, and no infinity.
// verus-lint: allow(no-new-open-spec): the format's four constants
pub open spec fn e4m3_layout() -> FieldLayout {
    FieldLayout { exp_bits: 4, man_bits: 3, bias: 7, special: Special::FiniteOnly }
}

/// The number that code `c = 8 e + m` stands for: `m / 512` below 8, and `(8 + m) 2^(e - 10)` from
/// 8 on. It is the format's own value ([`lemma_code_value`]).
#[verifier::opaque]
pub open spec fn code_value(c: nat) -> real {
    if c < 8 {
        (c as real) / 512real
    } else {
        ((8 + c % 8) as real) * pow2_real(c / 8 - 10)
    }
}

/// The distance between two numbers.
// verus-lint: allow(no-new-open-spec): an absolute difference
pub open spec fn apart(x: real, y: real) -> real {
    if x >= y {
        x - y
    } else {
        y - x
    }
}

/// Code `k` represents `v` better than code `c` does: its number is nearer, or equally near and `k`
/// is even.
// verus-lint: allow(no-new-open-spec): the rounding rule, read by the claim
pub open spec fn better_code(v: real, k: nat, c: nat) -> bool {
    apart(v, code_value(k)) < apart(v, code_value(c)) || (apart(v, code_value(k)) == apart(
        v,
        code_value(c),
    ) && k % 2 == 0)
}

/// The best code for `v` among `0..=n`.
#[verifier::opaque]
pub open spec fn best_code(v: real, n: nat) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        let c = best_code(v, (n - 1) as nat);
        if better_code(v, n, c) {
            n
        } else {
            c
        }
    }
}

/// **`E4M3(v)`**: the finite E4M3 number nearest to `v`; of two equally near ones, the one with the
/// even code ([`lemma_best_code`]). Above 448 the result is 448, below -448 it is -448.
#[verifier::opaque]
pub open spec fn e4m3(v: real) -> real {
    if v >= 0real {
        code_value(best_code(v, TOP_CODE as nat))
    } else {
        -code_value(best_code(-v, TOP_CODE as nat))
    }
}

/// The powers of two from `2^-9` to `2^5`: each is positive, each is twice the one before it, and
/// some have their values written out.
proof fn lemma_powers(n: int)
    requires
        -9 <= n <= 5,
    ensures
        pow2_real(n) > 0real,
        n < 5 ==> pow2_real(n + 1) == 2real * pow2_real(n),
        pow2_real(-9) == 1real / 512real,
        pow2_real(-3) == 1real / 8real,
        pow2_real(-2) == 1real / 4real,
        pow2_real(-1) == 1real / 2real,
        pow2_real(4) == 16real,
        pow2_real(5) == 32real,
{
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(-9) == 1real / 512real);
    assert(pow2_real(-8) == 1real / 256real);
    assert(pow2_real(-7) == 1real / 128real);
    assert(pow2_real(-6) == 1real / 64real);
    assert(pow2_real(-5) == 1real / 32real);
    assert(pow2_real(-4) == 1real / 16real);
    assert(pow2_real(-3) == 1real / 8real);
    assert(pow2_real(-2) == 1real / 4real);
    assert(pow2_real(-1) == 1real / 2real);
    assert(pow2_real(0) == 1real);
    assert(pow2_real(1) == 2real);
    assert(pow2_real(2) == 4real);
    assert(pow2_real(3) == 8real);
    assert(pow2_real(4) == 16real);
    assert(pow2_real(5) == 32real);
}

/// The number of a code, written out, and that it is the number that the format's layout gives.
pub proof fn lemma_code_value(c: nat)
    requires
        c <= TOP_CODE,
    ensures
        c < 8 ==> code_value(c) == (c as real) / 512real,
        c >= 8 ==> code_value(c) == ((8 + c % 8) as real) * pow2_real(c / 8 - 10),
        code_value(c) == magnitude(e4m3_layout(), c),
{
    reveal(code_value);
    vstd::arithmetic::power2::lemma2_to64();
    lemma_powers(-9);
    let l = e4m3_layout();
    let (e, m) = (c / 8, c % 8);
    vstd::arithmetic::mul::lemma_mul_is_commutative(e as int, 8);
    vstd::arithmetic::mul::lemma_mul_is_commutative(0, 16);
    assert(0nat * pow2(l.exp_bits) + e == e);
    assert(c == (0nat * pow2(l.exp_bits) + e) * pow2(l.man_bits) + m);
    lemma_field_digits(l, c, 0, e, m);
    assert(exp_field(l, c) == e && man_field(l, c) == m);
    if c < 8 {
        assert(pow2_real(1 - l.bias - l.man_bits) == 1real / 512real);
        lemma_real_mul_comm(m as real, 1real / 512real);
    } else {
        assert(pow2(l.man_bits) + m == 8 + m);
    }
}

/// The number of a code from 8 on, for a caller that knows the power of two.
proof fn lemma_normal_value(c: nat, p: real)
    requires
        8 <= c <= TOP_CODE,
        pow2_real(c / 8 - 10) == p,
    ensures
        code_value(c) == ((8 + c % 8) as real) * p,
{
    lemma_code_value(c);
}

/// The numbers of some codes: those that the worked case of [`crate::edges`] and the lemmas below
/// need.
pub proof fn lemma_some_values()
    ensures
        code_value(0) == 0real,
        code_value(8) == 8real / 512real,
        code_value(56) == 1real,
        code_value(68) == 3real,
        code_value(78) == 7real,
        code_value(112) == 128real,
        code_value(113) == 144real,
        code_value(114) == 160real,
        code_value(124) == 384real,
        code_value(125) == 416real,
        code_value(126) == 448real,
{
    lemma_powers(-9);
    lemma_code_value(0);
    lemma_normal_value(8, 1real / 512real);
    lemma_normal_value(56, 1real / 8real);
    lemma_normal_value(68, 1real / 4real);
    lemma_normal_value(78, 1real / 2real);
    lemma_normal_value(112, 16real);
    lemma_normal_value(113, 16real);
    lemma_normal_value(114, 16real);
    lemma_normal_value(124, 32real);
    lemma_normal_value(125, 32real);
    lemma_normal_value(126, 32real);
}

/// The number of the next code is larger.
proof fn lemma_value_step(c: nat)
    requires
        c < TOP_CODE,
    ensures
        code_value(c) < code_value(c + 1),
{
    lemma_code_value(c);
    lemma_code_value(c + 1);
    lemma_powers(-9);
    if c == 7 {
        lemma_some_values();
    }
    if c >= 8 {
        let (e, m, p) = (c / 8, c % 8, pow2_real(c / 8 - 10));
        lemma_powers(e - 10);
        if m < 7 {
            assert((c + 1) / 8 == e && (c + 1) % 8 == m + 1);
            lemma_real_distrib(p, (8 + m) as real, 1real);
            lemma_real_mul_comm(p, (8 + m) as real);
            lemma_real_mul_comm(p, (8 + m) as real + 1real);
            assert((8 + (m + 1)) as real == (8 + m) as real + 1real);
            assert(code_value(c) == (8 + m) as real * p);
            assert(code_value(c + 1) == ((8 + m) as real + 1real) * p);
            assert(p * 1real == p);
        } else {
            assert((c + 1) / 8 == e + 1 && (c + 1) % 8 == 0);
            assert(code_value(c) == 15real * p);
            assert(code_value(c + 1) == 8real * pow2_real(e + 1 - 10));
        }
    }
}

/// A larger code is a larger number.
pub proof fn lemma_values_grow(a: nat, b: nat)
    requires
        a < b <= TOP_CODE,
    ensures
        code_value(a) < code_value(b),
    decreases b - a,
{
    lemma_value_step(a);
    if a + 1 < b {
        lemma_values_grow(a + 1, b);
    }
}

/// Every code's number is between 0 and 448.
pub proof fn lemma_value_range(c: nat)
    requires
        c <= TOP_CODE,
    ensures
        0real <= code_value(c) <= 448real,
{
    lemma_some_values();
    if c > 0 {
        lemma_values_grow(0, c);
    }
    if c < TOP_CODE {
        lemma_values_grow(c, TOP_CODE as nat);
    }
}

/// **`best_code` is the nearest code, and the even one of two equally near**: it is better than
/// every other code.
pub proof fn lemma_best_code(v: real, n: nat)
    requires
        n <= TOP_CODE,
    ensures
        best_code(v, n) <= n,
        forall|k: nat|
            k <= n && k != best_code(v, n) ==> #[trigger] better_code(v, best_code(v, n), k),
    decreases n,
{
    reveal(best_code);
    if n > 0 {
        let before = (n - 1) as nat;
        let c = best_code(v, before);
        lemma_best_code(v, before);
        lemma_values_grow(c, n);
        if better_code(v, n, c) {
            assert forall|k: nat| k <= n && k != n implies #[trigger] better_code(v, n, k) by {
                if k != c {
                    assert(better_code(v, c, k));
                }
            }
        } else if apart(v, code_value(n)) == apart(v, code_value(c)) && c < before {
            // Two equally near codes have no code between them.
            assert(better_code(v, c, before));
            lemma_values_grow(c, before);
            lemma_values_grow(before, n);
        }
    }
}

/// A number that is nearer to the number of code `c` than to that of either neighbour rounds to it.
pub proof fn lemma_rounds_to(v: real, c: nat)
    requires
        c <= TOP_CODE,
        c > 0 ==> 2real * v > code_value((c - 1) as nat) + code_value(c),
        c < TOP_CODE ==> 2real * v < code_value(c) + code_value(c + 1),
    ensures
        best_code(v, TOP_CODE as nat) == c,
{
    let k = best_code(v, TOP_CODE as nat);
    lemma_best_code(v, TOP_CODE as nat);
    if k != c {
        assert(better_code(v, k, c));
        if k < c {
            lemma_values_grow(k, c);
            if k + 1 < c {
                lemma_values_grow(k, (c - 1) as nat);
            }
        } else {
            lemma_values_grow(c, k);
            if c + 1 < k {
                lemma_values_grow(c + 1, k);
            }
        }
    }
}

/// A number of the format rounds to itself.
pub proof fn lemma_e4m3_of_value(c: nat)
    requires
        c <= TOP_CODE,
    ensures
        e4m3(code_value(c)) == code_value(c),
{
    reveal(e4m3);
    lemma_value_range(c);
    if c > 0 {
        lemma_values_grow((c - 1) as nat, c);
    }
    if c < TOP_CODE {
        lemma_values_grow(c, c + 1);
    }
    lemma_rounds_to(code_value(c), c);
}

/// A number that is not negative rounds to the number of a code.
pub proof fn lemma_e4m3_is_code(v: real)
    ensures
        v >= 0real ==> e4m3(v) == code_value(best_code(v, TOP_CODE as nat)),
        best_code(v, TOP_CODE as nat) <= TOP_CODE,
{
    reveal(e4m3);
    lemma_best_code(v, TOP_CODE as nat);
}

} // verus!
