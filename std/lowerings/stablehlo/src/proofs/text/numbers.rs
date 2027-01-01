//! **The digits of a number say the number** (`lemma_decimal`, `lemma_whole_number`), and the
//! characters of a decimal its value (`lemma_scientific`).
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::cut::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_associative, lemma_mul_is_commutative};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power::{lemma_pow0, lemma_pow1, lemma_pow_adds, lemma_pow_positive, pow};
#[cfg(verus_keep_ghost)]
use coral_math::fractions::*;
use vstd::prelude::*;

verus! {

/// A digit.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn is_digit(c: char) -> bool {
    '0' <= c <= '9'
}

/// The number that digits are.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn value(s: Seq<char>) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        value(s.drop_last()) * 10 + (s.last() as u32 - 48)
    }
}

/// The digits of `n`: at least one, the first a 0 for 0 alone, and their number is `n`.
pub proof fn lemma_decimal_is(n: nat)
    ensures
        made_of(decimal(n), |c: char| is_digit(c)),
        decimal(n).len() >= 1,
        value(decimal(n)) == n,
        is_digit(decimal(n)[0]),
        decimal(n)[0] == '0' ==> n == 0,
    decreases n,
{
    reveal(made_of);
    reveal_with_fuel(value, 2);
    let c = ((48 + n % 10) as u8) as char;
    assert(is_digit(c) && c as u32 == 48 + n % 10);
    if n >= 10 {
        lemma_decimal_is(n / 10);
        let front = decimal(n / 10);
        assert(decimal(n) == front.push(c));
        assert(decimal(n).drop_last() =~= front);
        assert(decimal(n)[0] == front[0]);
    } else {
        assert(decimal(n) == seq![c]);
        assert(decimal(n).drop_last() =~= Seq::<char>::empty());
    }
}

/// **The same digits, the same number.**
pub proof fn lemma_decimal(n: nat, m: nat)
    requires
        decimal(n) == decimal(m),
    ensures
        n == m,
{
    lemma_decimal_is(n);
    lemma_decimal_is(m);
}

/// Two numbers, each with what follows, no digit: the same number and the same rest.
pub proof fn lemma_decimal_then(n: nat, x: Seq<char>, m: nat, y: Seq<char>)
    requires
        decimal(n) + x == decimal(m) + y,
        stops(x, |c: char| is_digit(c)) && stops(y, |c: char| is_digit(c)),
    ensures
        n == m,
        x == y,
{
    lemma_decimal_is(n);
    lemma_decimal_is(m);
    lemma_until(decimal(n), x, decimal(m), y, |c: char| is_digit(c));
}

/// Some powers of ten.
pub proof fn lemma_tens()
    ensures
        pow(10, 15) == 1_000_000_000_000_000,
        pow(10, 18) == 1_000_000_000_000_000_000,
        pow(10, 20) == 100_000_000_000_000_000_000,
{
    reveal_with_fuel(pow, 6);
    assert(pow(10, 3) == 1_000 && pow(10, 5) == 100_000);
    lemma_pow_adds(10, 5, 5);
    lemma_pow_adds(10, 10, 5);
    lemma_pow_adds(10, 15, 3);
    lemma_pow_adds(10, 15, 5);
}

/// How many digits a number below a power of ten has at the most.
pub proof fn lemma_few_digits(n: nat, k: nat)
    requires
        k >= 1,
        n < pow(10, k),
    ensures
        decimal(n).len() <= k,
    decreases k,
{
    if n >= 10 {
        if k == 1 {
            lemma_pow1(10);
        } else {
            lemma_pow1(10);
            lemma_pow_adds(10, (k - 1) as nat, 1);
            assert(pow(10, k) == pow(10, (k - 1) as nat) * 10);
            lemma_tenth_below(n, pow(10, (k - 1) as nat));
            lemma_few_digits(n / 10, (k - 1) as nat);
        }
    }
}

/// The characters of a whole number: a minus or a digit in front, and digits.
pub proof fn lemma_whole_number_is(n: int)
    ensures
        whole_number(n).len() >= 1,
        n < 0 ==> whole_number(n)[0] == '-' && whole_number(n).drop_first() == decimal(-n as nat),
        n >= 0 ==> whole_number(n) == decimal(n as nat) && is_digit(whole_number(n)[0]),
        made_of(whole_number(n), |c: char| is_digit(c) || c == '-'),
{
    reveal_strlit("-");
    reveal(made_of);
    if n < 0 {
        lemma_decimal_is(-n as nat);
        assert(whole_number(n).drop_first() =~= decimal(-n as nat));
    } else {
        lemma_decimal_is(n as nat);
    }
}

/// **The same characters, the same whole number.**
pub proof fn lemma_whole_number(n: int, m: int)
    requires
        whole_number(n) == whole_number(m),
    ensures
        n == m,
{
    lemma_whole_number_is(n);
    lemma_whole_number_is(m);
    if n < 0 {
        lemma_decimal(-n as nat, -m as nat);
    } else {
        lemma_decimal(n as nat, m as nat);
    }
}

/// Digits without the zeros at their end: the beginning of all, whose number is so many tens less.
pub proof fn lemma_without_zeros(s: Seq<char>)
    requires
        s.len() >= 1,
        made_of(s, |c: char| is_digit(c)),
    ensures
        ({
            let own = without_zeros(s);
            &&& 1 <= own.len() <= s.len() && own == s.take(own.len() as int)
            &&& own.len() > 1 ==> own.last() != '0'
            &&& made_of(own, |c: char| is_digit(c))
            &&& value(s) == value(own) * pow(10, (s.len() - own.len()) as nat)
        }),
    decreases s.len(),
{
    reveal(made_of);
    lemma_pow0(10);
    let own = without_zeros(s);
    if s.len() > 1 && s.last() == '0' {
        let front = s.drop_last();
        lemma_without_zeros(front);
        let k = (front.len() - own.len()) as nat;
        assert(own =~= s.take(own.len() as int));
        lemma_pow1(10);
        lemma_pow_adds(10, k, 1);
        assert(value(s) == value(front) * 10);
        lemma_mul_is_associative(value(own), pow(10, k), 10);
    } else {
        assert(s.take(s.len() as int) =~= s);
    }
}

/// The parts of the characters of a decimal.
pub ghost struct DecimalParts {
    /// All digits.
    pub all: Seq<char>,
    /// Those before the zeros at the end.
    pub own: Seq<char>,
    /// Those that stand behind the point.
    pub behind: Seq<char>,
    /// The exponent.
    pub exponent: int,
}

/// The parts of `d / 10^k`.
#[verifier::opaque]
pub open spec fn parts(d: int, k: nat) -> DecimalParts {
    let all = decimal(vstd::math::abs(d) as nat);
    let own = without_zeros(all);
    DecimalParts {
        all,
        own,
        behind: if own.len() == 1 {
            "0"@
        } else {
            own.drop_first()
        },
        exponent: if d == 0 {
            0
        } else {
            all.len() - 1 - k
        },
    }
}

/// The characters behind the first digit.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn after_first(z: DecimalParts) -> Seq<char> {
    "."@ + (z.behind + ("e"@ + whole_number(z.exponent)))
}

/// The sign of a number.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn sign_text(d: int) -> Seq<char> {
    if d < 0 {
        seq!['-']
    } else {
        Seq::empty()
    }
}

/// What the parts are: digits, and the number is theirs.
pub proof fn lemma_digits_of_parts(d: int, k: nat)
    ensures
        ({
            let z = parts(d, k);
            &&& 1 <= z.own.len() <= z.all.len() && is_digit(z.own[0])
            &&& z.own[0] == '0' ==> d == 0
            &&& d == 0 ==> z.own == seq!['0']
            &&& made_of(z.own, |c: char| is_digit(c)) && made_of(z.behind, |c: char| is_digit(c))
            &&& z.behind.len() >= 1 && (z.own.len() > 1 ==> z.behind.last() != '0')
            &&& vstd::math::abs(d) == value(z.own) * pow(10, (z.all.len() - z.own.len()) as nat)
        }),
{
    reveal(parts);
    let z = parts(d, k);
    lemma_decimal_is(vstd::math::abs(d) as nat);
    lemma_without_zeros(z.all);
    assert(z.own[0] == z.all[0]);
    reveal_strlit("0");
    if d == 0 {
        assert(z.all == seq![(48u8 + 0u8) as char]);
        assert(z.own =~= seq!['0']);
    }
    reveal(made_of);
}

/// The text of a decimal is made of its parts.
proof fn lemma_text_of_parts(d: int, k: nat)
    ensures
        ({
            let z = parts(d, k);
            scientific(d, k) == sign_text(d) + (z.own.take(1) + after_first(z))
        }),
{
    reveal(scientific);
    reveal(parts);
    let z = parts(d, k);
    let sign = if d < 0 {
        "-"@
    } else {
        ""@
    };
    reveal_strlit("-");
    reveal_strlit("");
    assert(sign =~= sign_text(d));
    lemma_right_6(sign, z.own.take(1), "."@, z.behind, "e"@, whole_number(z.exponent));
}

/// Both.
pub proof fn lemma_parts(d: int, k: nat)
    ensures
        ({
            let z = parts(d, k);
            &&& 1 <= z.own.len() <= z.all.len() && is_digit(z.own[0])
            &&& z.own[0] == '0' ==> d == 0
            &&& d == 0 ==> z.own == seq!['0']
            &&& made_of(z.own, |c: char| is_digit(c)) && made_of(z.behind, |c: char| is_digit(c))
            &&& z.behind.len() >= 1 && (z.own.len() > 1 ==> z.behind.last() != '0')
            &&& vstd::math::abs(d) == value(z.own) * pow(10, (z.all.len() - z.own.len()) as nat)
            &&& scientific(d, k) == (if d < 0 {
                seq!['-']
            } else {
                Seq::empty()
            }) + (seq![z.own[0]] + after_first(z))
        }),
{
    reveal(scientific);
    reveal(parts);
    let z = parts(d, k);
    lemma_digits_of_parts(d, k);
    lemma_text_of_parts(d, k);
    assert(z.own.take(1) =~= seq![z.own[0]]);
}

/// The digits are the first one and those behind the point, unless a lone 0 stands there.
proof fn lemma_same_own(z: DecimalParts, y: DecimalParts)
    requires
        z.own.len() >= 1 && y.own.len() >= 1 && z.own[0] == y.own[0] && z.behind == y.behind,
        z.behind == (if z.own.len() == 1 {
            "0"@
        } else {
            z.own.drop_first()
        }),
        y.behind == (if y.own.len() == 1 {
            "0"@
        } else {
            y.own.drop_first()
        }),
        z.own.len() > 1 ==> z.behind.last() != '0',
        y.own.len() > 1 ==> y.behind.last() != '0',
    ensures
        z.own == y.own,
{
    reveal_strlit("0");
    if z.own.len() == 1 && y.own.len() > 1 {
        assert(y.behind.last() == '0');
    }
    if y.own.len() == 1 && z.own.len() > 1 {
        assert(z.behind.last() == '0');
    }
    assert(z.own.len() > 1 ==> z.own =~= seq![z.own[0]] + z.behind);
    assert(y.own.len() > 1 ==> y.own =~= seq![y.own[0]] + y.behind);
    assert(z.own =~= y.own);
}

/// The characters behind the first digit say what is behind the point, and the exponent.
proof fn lemma_same_after(z: DecimalParts, y: DecimalParts)
    requires
        after_first(z) == after_first(y),
        made_of(z.behind, |c: char| is_digit(c)) && made_of(y.behind, |c: char| is_digit(c)),
    ensures
        z.behind == y.behind && z.exponent == y.exponent,
{
    let (n, k) = (whole_number(z.exponent), whole_number(y.exponent));
    lemma_behind("."@, z.behind + ("e"@ + n), y.behind + ("e"@ + k));
    assert("e"@.len() > 0 && "e"@[0] == 'e') by {
        reveal_strlit("e");
    }
    lemma_first("e"@, n);
    lemma_first("e"@, k);
    lemma_until(z.behind, "e"@ + n, y.behind, "e"@ + k, |c: char| is_digit(c));
    lemma_behind("e"@, n, k);
    lemma_whole_number(z.exponent, y.exponent);
}

/// Two decimals with the same characters have the same sign and the same parts.
proof fn lemma_same_parts(d: int, k: nat, d2: int, k2: nat)
    requires
        scientific(d, k) == scientific(d2, k2),
    ensures
        (d < 0) == (d2 < 0),
        parts(d, k).own == parts(d2, k2).own,
        parts(d, k).exponent == parts(d2, k2).exponent,
{
    reveal(scientific);
    reveal(parts);
    let (z, y) = (parts(d, k), parts(d2, k2));
    lemma_parts(d, k);
    lemma_parts(d2, k2);
    let (text, text2) = (scientific(d, k), scientific(d2, k2));
    assert(d < 0 ==> text[0] == '-');
    assert(d >= 0 ==> text[0] == z.own[0]);
    assert(d2 < 0 ==> text2[0] == '-');
    assert(d2 >= 0 ==> text2[0] == y.own[0]);
    assert((d < 0) == (d2 < 0));
    let sign = if d < 0 {
        seq!['-']
    } else {
        Seq::<char>::empty()
    };
    lemma_behind(sign, seq![z.own[0]] + after_first(z), seq![y.own[0]] + after_first(y));
    assert((seq![z.own[0]] + after_first(z))[0] == z.own[0]);
    assert((seq![y.own[0]] + after_first(y))[0] == y.own[0]);
    lemma_behind(seq![z.own[0]], after_first(z), after_first(y));
    lemma_same_after(z, y);
    lemma_same_own(z, y);
}

/// **The same characters, the same decimal**: `d / 10^k` is `d2 / 10^k2`.
pub proof fn lemma_scientific(d: int, k: nat, d2: int, k2: nat)
    requires
        scientific(d, k) == scientific(d2, k2),
    ensures
        d * pow(10, k2) == d2 * pow(10, k),
{
    reveal(scientific);
    reveal(parts);
    let (z, y) = (parts(d, k), parts(d2, k2));
    lemma_parts(d, k);
    lemma_parts(d2, k2);
    lemma_same_parts(d, k, d2, k2);
    if d == 0 || d2 == 0 {
        assert(d == 0 && d2 == 0);
    } else {
        let v = value(z.own);
        let (a, b) = ((z.all.len() - z.own.len()) as nat, (y.all.len() - y.own.len()) as nat);
        assert(a + k2 == b + k);
        lemma_pow_adds(10, a, k2);
        lemma_pow_adds(10, b, k);
        lemma_mul_is_associative(v, pow(10, a), pow(10, k2));
        lemma_mul_is_associative(v, pow(10, b), pow(10, k));
        let (n, m) = (vstd::math::abs(d) as int, vstd::math::abs(d2) as int);
        assert(n * pow(10, k2) == m * pow(10, k));
        lemma_with_sign((n, m), (d, d2), (pow(10, k2), pow(10, k)));
    }
}

} // verus!
