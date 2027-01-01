//! **A constant's characters say its number** (`lemma_constant`): two constants of one type with
//! the same characters are one number. Of fractions it is so because no two entries of the table
//! have the same characters, and none has those of a short decimal (`lemma_ratios_apart`).
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Number};
#[cfg(verus_keep_ghost)]
use crate::meaning::num::number;
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::{cut::*, numbers::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power::{lemma_pow_positive, pow};
#[cfg(verus_keep_ghost)]
use coral_math::fractions::*;
use vstd::prelude::*;

verus! {

/// The `n` characters of `s` from place `i` on are digits.
spec fn digits_from(s: Seq<char>, i: int, n: nat) -> bool
    decreases n,
{
    n == 0 || (is_digit(s[i]) && digits_from(s, i + 1, (n - 1) as nat))
}

/// So is each of them.
proof fn lemma_digits_from(s: Seq<char>, i: int, n: nat, j: int)
    requires
        digits_from(s, i, n),
        i <= j < i + n,
    ensures
        is_digit(s[j]),
    decreases n,
{
    if j > i {
        lemma_digits_from(s, i + 1, (n - 1) as nat, j);
    }
}

/// A text with a minus has one character more in front.
spec fn sign_of(s: Seq<char>) -> int {
    if s[0] == '-' {
        1
    } else {
        0
    }
}

/// What tells the entries' texts apart: the last character, the first one, and how many there are.
spec fn mark(s: Seq<char>) -> (char, char, nat) {
    (s.last(), s[0], s.len())
}

/// The marks of the table, in its order.
spec fn mark_of(k: int) -> (char, char, nat) {
    if k == 0 {
        ('0', '2', 22)
    } else if k == 1 {
        ('1', '-', 22)
    } else if k == 2 {
        ('2', '4', 21)
    } else if k == 3 {
        ('3', '8', 20)
    } else if k == 4 {
        ('3', '-', 21)
    } else if k == 5 {
        ('4', '-', 21)
    } else if k == 6 {
        ('5', '2', 19)
    } else if k == 7 {
        ('6', '2', 21)
    } else if k == 8 {
        ('7', '-', 21)
    } else if k == 9 {
        ('9', '1', 21)
    } else {
        ('0', '1', 20)
    }
}

/// What the proofs need of an entry's text: its mark, and fifteen digits behind the point, or
/// fourteen in the one entry that has fewer.
proof fn lemma_entry(k: int)
    requires
        0 <= k < RATIOS@.len(),
    ensures
        RATIOS@.len() == 11,
        RATIOS@[k].under > 0,
        ({
            let s = RATIOS@[k].text@;
            &&& mark(s) == mark_of(k)
            &&& digits_from(
                s,
                sign_of(s) + 2,
                if k == 6 {
                    14
                } else {
                    15
                },
            )
            &&& k == 6 ==> s[16] == 'e' && s[17] == '-' && s[18] == '5'
        }),
{
    reveal_with_fuel(digits_from, 16);
    if k == 0 {
        reveal_strlit("2.3283064365386963e-10");
    } else if k == 1 {
        reveal_strlit("-1.6666666666666666e-1");
    } else if k == 2 {
        reveal_strlit("4.1666666666666664e-2");
    } else if k == 3 {
        reveal_strlit("8.333333333333333e-3");
    } else if k == 4 {
        reveal_strlit("-1.388888888888889e-3");
    } else if k == 5 {
        reveal_strlit("-1.984126984126984e-4");
    } else if k == 6 {
        reveal_strlit("2.48015873015873e-5");
    } else if k == 7 {
        reveal_strlit("2.7557319223985893e-6");
    } else if k == 8 {
        reveal_strlit("-2.755731922398589e-7");
    } else if k == 9 {
        reveal_strlit("1.4629180792719126e-9");
    } else {
        reveal_strlit("1.2608037774058554e0");
    }
}

/// Where the `e` of a text in such parts stands, and what is behind it.
proof fn lemma_e_behind(sign: Seq<char>, c: char, behind: Seq<char>, e: Seq<char>)
    ensures
        ({
            let s = sign + (seq![c] + ("."@ + (behind + ("e"@ + e))));
            let at = (sign.len() + 2 + behind.len()) as int;
            &&& at < s.len() && s[at] == 'e' && s.skip(at + 1) == e
            &&& s[0] == if sign.len() == 0 {
                c
            } else {
                sign[0]
            }
        }),
{
    reveal_strlit(".");
    reveal_strlit("e");
    let s = sign + (seq![c] + ("."@ + (behind + ("e"@ + e))));
    assert(s.skip((sign.len() + 2 + behind.len() + 1) as int) =~= e);
}

/// Where the `e` of a decimal stands, and what is behind it.
proof fn lemma_where_e(d: int, k: nat)
    requires
        -1_000_000_000_000_000 < d < 1_000_000_000_000_000,
    ensures
        ({
            let (s, z) = (scientific(d, k), parts(d, k));
            let at = sign_of(s) + 2 + z.behind.len();
            &&& z.behind.len() <= 14 && at < s.len() && s[at] == 'e'
            &&& s.skip(at + 1) == whole_number(z.exponent)
            &&& z.behind.len() == 14 ==> z.exponent == 14 - k
        }),
{
    reveal(scientific);
    reveal(parts);
    let z = parts(d, k);
    lemma_parts(d, k);
    lemma_tens();
    lemma_few_digits(vstd::math::abs(d) as nat, 15);
    reveal_strlit("0");
    lemma_e_behind(sign_text(d), z.own[0], z.behind, whole_number(z.exponent));
}

/// A decimal with fewer than fourteen digits behind its point has none where such a text has one.
proof fn lemma_fewer_behind(s: Seq<char>, d: int, k: nat)
    requires
        -1_000_000_000_000_000 < d < 1_000_000_000_000_000,
        scientific(d, k) == s && parts(d, k).behind.len() < 14,
    ensures
        !digits_from(s, sign_of(s) + 2, 14),
{
    reveal(scientific);
    reveal(parts);
    lemma_where_e(d, k);
    if digits_from(s, sign_of(s) + 2, 14) {
        lemma_digits_from(s, sign_of(s) + 2, 14, sign_of(s) + 2 + parts(d, k).behind.len());
    }
}

/// One with fourteen has an exponent from -4 on.
proof fn lemma_fourteen_behind(s: Seq<char>, d: int, k: nat)
    requires
        k <= 18,
        -1_000_000_000_000_000 < d < 1_000_000_000_000_000,
        scientific(d, k) == s && parts(d, k).behind.len() >= 14,
        s.len() == 19 && s[0] == '2',
    ensures
        s[17] != '-' || s[18] != '5',
{
    reveal(scientific);
    reveal(parts);
    lemma_where_e(d, k);
    let e = s.skip(17);
    if s[17] == '-' && s[18] == '5' {
        assert(e.len() == 2 && e[0] == '-' && e[1] == '5');
        lemma_no_fifth(parts(d, k).exponent, e);
    }
}

/// Such a text is not that of a decimal: the one entry with fourteen digits behind its point.
proof fn lemma_no_decimal_of_fourteen(s: Seq<char>, d: int, k: nat)
    requires
        k <= 18,
        -1_000_000_000_000_000 < d < 1_000_000_000_000_000,
        digits_from(s, sign_of(s) + 2, 14),
        s.len() == 19 && s[0] == '2' && s[16] == 'e' && s[17] == '-' && s[18] == '5',
    ensures
        scientific(d, k) != s,
{
    reveal(scientific);
    reveal(parts);
    if scientific(d, k) == s {
        if parts(d, k).behind.len() < 14 {
            lemma_fewer_behind(s, d, k);
        } else {
            lemma_fourteen_behind(s, d, k);
        }
    }
}

/// No exponent from -4 on has the characters `-5`.
proof fn lemma_no_fifth(n: int, e: Seq<char>)
    requires
        n >= -4,
        e.len() == 2 && e[0] == '-' && e[1] == '5',
    ensures
        whole_number(n) != e,
{
    if whole_number(n) == e {
        lemma_whole_number_is(n);
        let m = -n as nat;
        assert(e.drop_first() =~= seq!['5']);
        assert(decimal(m) == seq![((48 + m) as u8) as char]);
        assert(decimal(m)[0] == '5');
    }
}

/// Nor is one with fifteen digits behind its point.
proof fn lemma_no_decimal_of_fifteen(s: Seq<char>, d: int, k: nat)
    requires
        -1_000_000_000_000_000 < d < 1_000_000_000_000_000,
        digits_from(s, sign_of(s) + 2, 15),
    ensures
        scientific(d, k) != s,
{
    reveal(scientific);
    reveal(parts);
    if scientific(d, k) == s {
        let z = parts(d, k);
        lemma_where_e(d, k);
        lemma_parts(d, k);
        lemma_digits_from(s, sign_of(s) + 2, 15, sign_of(s) + 2 + z.behind.len());
        assert(false);
    }
}

/// **No entry has the characters of a short decimal.**
proof fn lemma_no_decimal(n: int, d: int, k: nat)
    requires
        0 <= n < RATIOS@.len(),
        k <= 18,
        -1_000_000_000_000_000 < d < 1_000_000_000_000_000,
    ensures
        scientific(d, k) != RATIOS@[n].text@,
{
    reveal(scientific);
    let s = RATIOS@[n].text@;
    lemma_entry(n);
    if n == 6 {
        lemma_no_decimal_of_fourteen(s, d, k);
    } else {
        lemma_no_decimal_of_fifteen(s, d, k);
    }
}

/// **The table's texts are apart**: the same characters, the same entry.
pub proof fn lemma_ratios_apart(n: int, m: int)
    requires
        0 <= n < RATIOS@.len(),
        0 <= m < RATIOS@.len(),
        RATIOS@[n].text@ == RATIOS@[m].text@,
    ensures
        n == m,
{
    lemma_entry(n);
    lemma_entry(m);
}

/// **No two entries are one fraction**, as fractions and not as pairs of numbers.
pub proof fn lemma_fractions_apart(n: int, m: int, over: int, under: int)
    requires
        under > 0,
        is_entry(n, over, under) && is_entry(m, over, under),
    ensures
        n == m,
{
    let (a, b) = (RATIOS@[n].over as int, RATIOS@[n].under as int);
    let (c, d) = (RATIOS@[m].over as int, RATIOS@[m].under as int);
    lemma_by_one_fraction((a, b), (c, d), (over, under));
    assert(RATIOS@.len() == 11);
}

/// The fraction has a short decimal.
pub(crate) open spec fn has_decimal(over: int, under: int) -> bool {
    first_decimal(over, under, 0) is Some
}

/// The first decimal is one.
pub(crate) proof fn lemma_first_decimal(over: int, under: int, k: nat)
    ensures
        first_decimal(over, under, k) matches Some((d, j)) ==> is_decimal(over, under, d, j),
    decreases 19 - k,
{
    if k <= 18 && !is_decimal(over, under, over * pow(10, k) / under, k) {
        lemma_first_decimal(over, under, (k + 1) as nat);
    }
}

/// Where there is one with as many places or more, there is a first one.
pub(crate) proof fn lemma_decimal_found(over: int, under: int, (d, j): (int, nat), k: nat)
    requires
        under > 0,
        is_decimal(over, under, d, j),
        k <= j,
    ensures
        first_decimal(over, under, k) is Some,
    decreases j - k,
{
    if k == j {
        assert(over * pow(10, k) / under == d) by {
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(d, under);
            vstd::arithmetic::mul::lemma_mul_is_commutative(d, under);
        }
    } else if !is_decimal(over, under, over * pow(10, k) / under, k) {
        lemma_decimal_found(over, under, (d, j), (k + 1) as nat);
    }
}

/// The first entry is one.
pub(crate) proof fn lemma_first_entry(over: int, under: int, k: nat)
    ensures
        first_entry(over, under, k) matches Some(n) ==> is_entry(n as int, over, under),
    decreases RATIOS@.len() - k,
{
    if k < RATIOS@.len() && !is_entry(k as int, over, under) {
        lemma_first_entry(over, under, (k + 1) as nat);
    }
}

/// Where there is one from `k` on, there is a first one.
pub(crate) proof fn lemma_entry_found(over: int, under: int, n: int, k: nat)
    requires
        under > 0,
        is_entry(n, over, under),
        k <= n,
    ensures
        first_entry(over, under, k) is Some,
    decreases n - k,
{
    if !is_entry(k as int, over, under) {
        lemma_entry_found(over, under, n, (k + 1) as nat);
    }
}

/// Which decimal a fraction's text has.
proof fn lemma_short_text(a: int, b: int) -> (r: (int, nat))
    requires
        has_decimal(a, b) && b > 0,
    ensures
        is_decimal(a, b, r.0, r.1),
        ratio_text(a, b) == Some(scientific(r.0, r.1)),
{
    reveal(scientific);
    lemma_first_decimal(a, b, 0);
    first_decimal(a, b, 0)->0
}

/// Which entry.
proof fn lemma_table_text(a: int, b: int) -> (n: int)
    requires
        !has_decimal(a, b),
        ratio_text(a, b) is Some,
    ensures
        is_entry(n, a, b),
        ratio_text(a, b) == Some(RATIOS@[n].text@),
{
    lemma_first_entry(a, b, 0);
    first_entry(a, b, 0)->0 as int
}

/// **The same characters, the same fraction.**
pub proof fn lemma_ratio(a: int, b: int, c: int, d: int)
    requires
        ratio_text(a, b) is Some,
        ratio_text(a, b) == ratio_text(c, d),
    ensures
        b > 0 && d > 0,
        a * d == c * b,
{
    assert(b > 0 && d > 0);
    if has_decimal(a, b) && has_decimal(c, d) {
        let (x, k) = lemma_short_text(a, b);
        let (y, j) = lemma_short_text(c, d);
        lemma_scientific(x, k, y, j);
        lemma_pow_positive(10, k);
        lemma_pow_positive(10, j);
        lemma_by_decimals((a, b), (c, d), (x, pow(10, k)), (y, pow(10, j)));
    } else if has_decimal(a, b) {
        let (x, k) = lemma_short_text(a, b);
        let n = lemma_table_text(c, d);
        lemma_no_decimal(n, x, k);
    } else if has_decimal(c, d) {
        let (y, j) = lemma_short_text(c, d);
        let n = lemma_table_text(a, b);
        lemma_no_decimal(n, y, j);
    } else {
        let n = lemma_table_text(a, b);
        let m = lemma_table_text(c, d);
        lemma_ratios_apart(n, m);
        lemma_entry(n);
        lemma_by_one_fraction((a, b), (c, d), (RATIOS@[n].over as int, RATIOS@[n].under as int));
    }
}

/// The characters of a fraction begin with a digit or a minus and have a point in the second or
/// third place, so they are none of minus infinity.
proof fn lemma_no_infinity(a: int, b: int)
    requires
        ratio_text(a, b) is Some,
    ensures
        ratio_text(a, b)->0 != "0xFF80"@,
        ratio_text(a, b)->0 != "0xFF800000"@,
{
    reveal_strlit("0xFF80");
    reveal_strlit("0xFF800000");
    let s = ratio_text(a, b)->0;
    if has_decimal(a, b) {
        let (x, k) = lemma_short_text(a, b);
        lemma_parts(x, k);
        reveal_strlit(".");
        assert(x >= 0 ==> s[1] == '.');
        assert(x < 0 ==> s[0] == '-');
    } else {
        let n = lemma_table_text(a, b);
        lemma_entry(n);
        assert(s.len() >= 19);
    }
}

/// The characters of `2 sqrt(2 / pi)` are none of a fraction: they have fifteen digits behind the
/// point, which no short decimal has, and no entry of the table begins, ends and is as long as
/// they.
proof fn lemma_no_root(a: int, b: int)
    requires
        ratio_text(a, b) is Some,
    ensures
        ratio_text(a, b)->0 != "1.595769121605731e0"@,
{
    let s = "1.595769121605731e0"@;
    reveal_strlit("1.595769121605731e0");
    assert(digits_from(s, sign_of(s) + 2, 15)) by {
        reveal_with_fuel(digits_from, 16);
    }
    if has_decimal(a, b) {
        let (x, k) = lemma_short_text(a, b);
        lemma_no_decimal_of_fifteen(s, x, k);
    } else {
        let n = lemma_table_text(a, b);
        lemma_entry(n);
        assert(mark(s) == ('0', '1', 19nat));
    }
}

/// A character that a fraction's text may have.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn in_ratio(c: char) -> bool {
    is_digit(c) || c == '-' || c == '.' || c == 'e'
}

/// Each character of a short text is one of these: `n` of them from place `i` on.
spec fn ratio_from(s: Seq<char>, i: int, n: nat) -> bool
    decreases n,
{
    n == 0 || (in_ratio(s[i]) && ratio_from(s, i + 1, (n - 1) as nat))
}

/// So is each of them.
proof fn lemma_ratio_from(s: Seq<char>, i: int, n: nat, j: int)
    requires
        ratio_from(s, i, n),
        i <= j < i + n,
    ensures
        in_ratio(s[j]),
    decreases n,
{
    if j > i {
        lemma_ratio_from(s, i + 1, (n - 1) as nat, j);
    }
}

/// The table's texts have no other characters.
proof fn lemma_entry_is(k: int)
    requires
        0 <= k < RATIOS@.len(),
    ensures
        ratio_from(RATIOS@[k].text@, 0, RATIOS@[k].text@.len()),
{
    reveal_with_fuel(ratio_from, 23);
    if k == 0 {
        reveal_strlit("2.3283064365386963e-10");
    } else if k == 1 {
        reveal_strlit("-1.6666666666666666e-1");
    } else if k == 2 {
        reveal_strlit("4.1666666666666664e-2");
    } else if k == 3 {
        reveal_strlit("8.333333333333333e-3");
    } else if k == 4 {
        reveal_strlit("-1.388888888888889e-3");
    } else if k == 5 {
        reveal_strlit("-1.984126984126984e-4");
    } else if k == 6 {
        reveal_strlit("2.48015873015873e-5");
    } else if k == 7 {
        reveal_strlit("2.7557319223985893e-6");
    } else if k == 8 {
        reveal_strlit("-2.755731922398589e-7");
    } else if k == 9 {
        reveal_strlit("1.4629180792719126e-9");
    } else {
        reveal_strlit("1.2608037774058554e0");
    }
}

/// **The characters of a fraction**: digits, a point, an `e` and a minus.
pub proof fn lemma_ratio_is(a: int, b: int)
    requires
        ratio_text(a, b) is Some,
    ensures
        made_of(ratio_text(a, b)->0, |c: char| in_ratio(c)),
{
    reveal(parts);
    let s = ratio_text(a, b)->0;
    let p = |c: char| in_ratio(c);
    if has_decimal(a, b) {
        let (x, k) = lemma_short_text(a, b);
        let z = parts(x, k);
        lemma_parts(x, k);
        lemma_whole_number_is(z.exponent);
        let e = whole_number(z.exponent);
        reveal_strlit(".");
        reveal_strlit("e");
        lemma_made_of_more(z.behind, |c: char| is_digit(c), p);
        lemma_made_of_more(e, |c: char| is_digit(c) || c == '-', p);
        let sign = if x < 0 {
            seq!['-']
        } else {
            Seq::<char>::empty()
        };
        assert(made_of("."@, p) && made_of("e"@, p) && made_of(sign, p) && made_of(
            seq![z.own[0]],
            p,
        )) by {
            reveal(made_of);
        }
        lemma_made_of_both("e"@, e, p);
        lemma_made_of_both(z.behind, "e"@ + e, p);
        lemma_made_of_both("."@, z.behind + ("e"@ + e), p);
        lemma_made_of_both(seq![z.own[0]], after_first(z), p);
        lemma_made_of_both(sign, seq![z.own[0]] + after_first(z), p);
    } else {
        let n = lemma_table_text(a, b);
        lemma_entry_is(n);
        reveal(made_of);
        assert forall|j: int| 0 <= j < s.len() implies p(#[trigger] s[j]) by {
            lemma_ratio_from(s, 0, s.len(), j);
        }
    }
}

/// The number that a float's constant is, as a fraction.
spec fn fraction(n: Number) -> (int, int) {
    match n {
        Number::Int(i) => (i as int, 1),
        Number::Ratio(a, b) => (a as int, b as int),
        Number::TwiceRootOfTwoOverPi | Number::MinusInfinity => (0, 0),
    }
}

/// **The same characters, the same number** of the type.
pub proof fn lemma_constant(n: Number, m: Number, e: Element)
    requires
        constant_text(n, e) is Some,
        constant_text(n, e) == constant_text(m, e),
    ensures
        number(n, e) == number(m, e),
{
    reveal(constant_text);
    reveal(number);
    reveal_strlit("false");
    reveal_strlit("true");
    if float_format(e) {
        let ((a, b), (c, d)) = (fraction(n), fraction(m));
        let of_fractions = |x: Number| x is Int || x is Ratio;
        reveal_strlit("1.595769121605731e0");
        reveal_strlit("0xFF80");
        reveal_strlit("0xFF800000");
        if of_fractions(n) {
            lemma_no_infinity(a, b);
            lemma_no_root(a, b);
        }
        if of_fractions(m) {
            lemma_no_infinity(c, d);
            lemma_no_root(c, d);
        }
        if of_fractions(n) && of_fractions(m) {
            lemma_ratio(a, b, c, d);
            lemma_one_real(a, b, c, d);
            assert(a as real / 1real == a as real);
            assert(c as real / 1real == c as real);
        }
    } else if !(e is Bool) {
        match (n, m) {
            (Number::Int(i), Number::Int(j)) => lemma_whole_number(i as int, j as int),
            _ => {},
        }
    }
}

} // verus!
