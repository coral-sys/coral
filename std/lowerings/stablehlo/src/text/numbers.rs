//! **Numbers as characters, in checked code**: each function adds to a text just what the
//! specification has ([`crate::meaning::text`]).
#![allow(
    clippy::single_char_add_str,
    reason = "the statement adds it as a text, `+ \"(\"@`, and the proof says it in the same words"
)]
use crate::ir::{is_float, Element, Number};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
use crate::meaning::text::RATIOS;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::{cut::*, fractions::*, numbers::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power::{lemma_pow0, lemma_pow1, lemma_pow_adds, pow};
#[cfg(verus_keep_ghost)]
use coral_math::fractions::*;
use vstd::prelude::*;

verus! {

/// The digits of `n`.
fn digits(n: u64) -> (r: Vec<char>)
    ensures
        r@ == decimal(n as nat),
    decreases n,
{
    let mut out = if n >= 10 {
        digits(n / 10)
    } else {
        Vec::new()
    };
    let ghost was = out@;
    out.push((48 + (n % 10) as u8) as char);
    proof {
        if n >= 10 {
            assert(was == decimal(n as nat / 10));
        } else {
            assert(out@ =~= seq![((48 + n) as u8) as char]);
        }
        assert(out@ =~= decimal(n as nat));
    }
    out
}

/// Adds `n` in digits.
pub(super) fn put_decimal(out: &mut String, n: u64)
    ensures
        final(out)@ == old(out)@ + decimal(n as nat),
    decreases n,
{
    let ghost was = out@;
    if n >= 10 {
        put_decimal(out, n / 10);
    }
    out.push((48 + (n % 10) as u8) as char);
    proof {
        if n >= 10 {
            assert(decimal(n as nat) == decimal(n as nat / 10).push(
                ((48 + n as nat % 10) as u8) as char,
            ));
        }
        assert(out@ =~= was + decimal(n as nat));
    }
}

/// Adds `n` with its sign.
pub(super) fn put_whole(out: &mut String, n: i64)
    ensures
        final(out)@ == old(out)@ + whole_number(n as int),
{
    let ghost was = out@;
    if n < 0 {
        out.push_str("-");
        put_decimal(out, (-(n as i128)) as u64);
        proof {
            assert(out@ =~= was + whole_number(n as int));
        }
    } else {
        put_decimal(out, n as u64);
    }
}

/// How many of the digits stand before the zeros at their end; one at least.
fn without_end(all: &[char]) -> (n: usize)
    requires
        all@.len() >= 1,
    ensures
        1 <= n <= all@.len(),
        without_zeros(all@) == all@.take(n as int),
{
    let mut n = all.len();
    proof {
        assert(all@.take(n as int) =~= all@);
    }
    while n > 1 && all[n - 1] == '0'
        invariant
            1 <= n <= all@.len(),
            without_zeros(all@.take(n as int)) == without_zeros(all@),
        decreases n,
    {
        proof {
            assert(all@.take(n as int).drop_last() =~= all@.take(n - 1));
        }
        n -= 1;
    }
    proof {
        let left = all@.take(n as int);
        assert(left.len() == n && left.last() == all@[n - 1]);
        assert(without_zeros(left) == left);
    }
    n
}

/// Adds what stands behind the point: the digits from the second to the `n`-th, or a 0.
fn put_behind(out: &mut String, all: &[char], n: usize)
    requires
        1 <= n <= all@.len(),
    ensures
        ({
            let own = all@.take(n as int);
            final(out)@ == old(out)@ + if own.len() == 1 {
                "0"@
            } else {
                own.drop_first()
            }
        }),
{
    if n == 1 {
        out.push_str("0");
        return;
    }
    let ghost (front, own) = (out@, all@.take(n as int));
    let mut i: usize = 1;
    proof {
        assert(front + own.subrange(1, 1) =~= front);
    }
    while i < n
        invariant
            1 <= i <= n <= all@.len(),
            own == all@.take(n as int),
            out@ == front + own.subrange(1, i as int),
        decreases n - i,
    {
        out.push(all[i]);
        proof {
            assert(own.subrange(1, i + 1) =~= own.subrange(1, i as int).push(own[i as int]));
            assert(front + own.subrange(1, i + 1) =~= (front + own.subrange(1, i as int)).push(
                own[i as int],
            ));
        }
        i += 1;
    }
    proof {
        assert(own.subrange(1, n as int) =~= own.drop_first());
    }
}

/// Adds a number's sign and the first of its digits.
fn put_first(out: &mut String, negative: bool, first: char)
    ensures
        final(out)@ == old(out)@ + (if negative {
            "-"@
        } else {
            ""@
        }) + seq![first],
{
    let ghost was = out@;
    if negative {
        out.push_str("-");
    }
    out.push(first);
    proof {
        reveal_strlit("");
        let sign = if negative {
            "-"@
        } else {
            ""@
        };
        assert(out@ =~= was + sign + seq![first]);
    }
}

/// The exponent of `size / 10^k`, where `size` has `many` digits.
fn exponent_of(size: u64, many: usize, k: u64) -> (r: i64)
    requires
        many == decimal(size as nat).len(),
        k <= 18,
    ensures
        r == if size == 0 {
            0
        } else {
            many - 1 - k
        },
{
    if size == 0 {
        return 0;
    }
    proof {
        lemma_few_digits_of_a_word(size);
        lemma_decimal_is(size as nat);
    }
    many as i64 - 1 - k as i64
}

/// The pieces of `d / 10^k`, one added behind the other, are its characters.
proof fn lemma_pieces(was: Seq<char>, d: int, k: nat, (own, behind): (Seq<char>, Seq<char>), e: int)
    requires
        own == without_zeros(decimal(vstd::math::abs(d) as nat)),
        behind == if own.len() == 1 {
            "0"@
        } else {
            own.drop_first()
        },
        e == if d == 0 {
            0
        } else {
            decimal(vstd::math::abs(d) as nat).len() - 1 - k
        },
    ensures
        was + (if d < 0 {
            "-"@
        } else {
            ""@
        }) + own.take(1) + "."@ + behind + "e"@ + whole_number(e) == was + scientific(d, k),
{
    reveal(scientific);
    let sign = if d < 0 {
        "-"@
    } else {
        ""@
    };
    lemma_added_6(was, sign, own.take(1), "."@, behind, "e"@, whole_number(e));
}

/// `d / 10^k` as a float; `d` is `size`, less than nothing if `negative`.
fn put_scientific(out: &mut String, negative: bool, size: u64, k: u64)
    requires
        k <= 18,
        negative ==> size > 0,
    ensures
        ({
            let d = if negative {
                -(size as int)
            } else {
                size as int
            };
            final(out)@ == old(out)@ + scientific(d, k as nat)
        }),
{
    proof {
        reveal(scientific);
    }
    let ghost was = out@;
    let ghost d = if negative {
        -(size as int)
    } else {
        size as int
    };
    let all = digits(size);
    proof {
        lemma_decimal_is(size as nat);
    }
    let n = without_end(all.as_slice());
    let ghost own = all@.take(n as int);
    put_first(out, negative, all[0]);
    proof {
        assert(own.take(1) =~= seq![all@[0]]);
    }
    out.push_str(".");
    put_behind(out, all.as_slice(), n);
    out.push_str("e");
    let exponent = exponent_of(size, all.len(), k);
    put_whole(out, exponent);
    proof {
        let behind = if own.len() == 1 {
            "0"@
        } else {
            own.drop_first()
        };
        assert(vstd::math::abs(d) == size as int);
        lemma_pieces(was, d, k as nat, (own, behind), exponent as int);
    }
}

/// A word has twenty digits at the most.
proof fn lemma_few_digits_of_a_word(n: u64)
    ensures
        decimal(n as nat).len() <= 20,
{
    lemma_tens();
    lemma_few_digits(n as nat, 20);
}

/// One more place behind the point, one more zero: the characters stay.
proof fn lemma_one_more_zero(d: int, k: nat)
    ensures
        scientific(d * 10, k + 1) == scientific(d, k),
{
    reveal(scientific);
    let n = vstd::math::abs(d) as nat;
    if d != 0 {
        let (s, t) = (decimal(n), decimal(n * 10));
        assert(vstd::math::abs(d * 10) == n * 10);
        assert(t == s.push('0')) by {
            assert((n * 10) / 10 == n && (n * 10) % 10 == 0);
            assert((48u8 + 0u8) as char == '0');
        }
        lemma_decimal_is(n);
        assert(t.drop_last() =~= s);
        assert(without_zeros(t) == without_zeros(s));
    }
}

/// The same with `j` more.
proof fn lemma_more_zeros(d: int, k: nat, j: nat)
    ensures
        scientific(d * pow(10, j), k + j) == scientific(d, k),
    decreases j,
{
    reveal(scientific);
    if j == 0 {
        lemma_pow0(10);
    } else {
        lemma_more_zeros(d, k, (j - 1) as nat);
        lemma_pow_adds(10, (j - 1) as nat, 1);
        lemma_pow1(10);
        let e = d * pow(10, (j - 1) as nat);
        lemma_times_ten(d, pow(10, (j - 1) as nat));
        lemma_one_more_zero(e, (k + j - 1) as nat);
    }
}

/// **A fraction has one text**, whichever decimal of it is taken.
proof fn lemma_one_decimal(over: int, under: int, (d, k): (int, nat), (e, j): (int, nat))
    requires
        under > 0,
        is_decimal(over, under, d, k) && is_decimal(over, under, e, j),
        k <= j,
    ensures
        scientific(d, k) == scientific(e, j),
{
    reveal(scientific);
    let i = (j - k) as nat;
    lemma_pow_adds(10, k, i);
    let (p, q) = (pow(10, k), pow(10, i));
    lemma_more_places((over, under), (d, p), (e, q));
    lemma_more_zeros(d, k, i);
}

/// The text of a fraction that has a decimal is that of this one.
proof fn lemma_decimal_text(over: int, under: int, d: int, k: nat)
    requires
        under > 0,
        is_decimal(over, under, d, k),
    ensures
        ratio_text(over, under) == Some(scientific(d, k)),
{
    reveal(scientific);
    lemma_decimal_found(over, under, (d, k), 0);
    lemma_first_decimal(over, under, 0);
    let (e, j) = first_decimal(over, under, 0)->0;
    if k <= j {
        lemma_one_decimal(over, under, (d, k), (e, j));
    } else {
        lemma_one_decimal(over, under, (e, j), (d, k));
    }
}

/// `over / under` as a decimal of at most fifteen digits and eighteen places: its digits as a
/// number without a sign, and how many places.
fn decimal_of(over: i64, under: u64) -> (r: Option<(u64, u64)>)
    requires
        under > 0,
    ensures
        r matches Some((size, k)) ==> is_decimal(
            over as int,
            under as int,
            if over < 0 {
                -(size as int)
            } else {
                size as int
            },
            k as nat,
        ) && (over < 0 ==> size > 0),
        r is None ==> !has_decimal(over as int, under as int),
{
    let negative = over < 0;
    let size: u128 = if negative {
        (-(over as i128)) as u128
    } else {
        over as u128
    };
    let ghost (o, u) = (over as int, under as int);
    let mut k: u64 = 0;
    let mut p: u128 = 1;
    proof {
        lemma_pow0(10);
        lemma_tens();
    }
    while k <= 18
        invariant
            k <= 19,
            u == under > 0,
            o == over,
            negative == (o < 0),
            size == vstd::math::abs(o),
            size <= 0x8000_0000_0000_0000,
            k <= 18 ==> p == pow(10, k as nat) && 0 < p <= 1_000_000_000_000_000_000,
            pow(10, 18) == 1_000_000_000_000_000_000,
            forall|d: int, j: nat| j < k ==> !#[trigger] is_decimal(o, u, d, j),
        decreases 19 - k,
    {
        proof {
            lemma_product_within(
                size as int,
                p as int,
                0x8000_0000_0000_0000,
                1_000_000_000_000_000_000,
            );
        }
        let all: u128 = size * p;
        let n: u128 = all / under as u128;
        let whole = all.is_multiple_of(under as u128);
        proof {
            lemma_divided(o, u, size as int, p as int, n as int, whole, k as nat);
        }
        if whole && n < 1_000_000_000_000_000 {
            proof {
                if negative {
                    lemma_factor_positive(size as int, p as int, n as int, u);
                }
            }
            return Some((n as u64, k));
        }
        proof {
            assert forall|d: int, j: nat| j < k + 1 implies !#[trigger] is_decimal(o, u, d, j) by {
                if j == k && is_decimal(o, u, d, j) {
                    assert(vstd::math::abs(d) == n);
                }
            }
            if k < 18 {
                lemma_pow_adds(10, k as nat, 1);
                lemma_pow1(10);
                vstd::arithmetic::power::lemma_pow_positive(10, (k + 1) as nat);
                vstd::arithmetic::power::lemma_pow_increases(10, (k + 1) as nat, 18);
            }
        }
        if k < 18 {
            p *= 10;
        }
        k += 1;
    }
    proof {
        lemma_first_decimal(o, u, 0);
    }
    None
}

/// The division that `decimal_of` does says all about the decimals with `k` places.
proof fn lemma_divided(o: int, u: int, size: int, p: int, n: int, whole: bool, k: nat)
    requires
        u > 0 && k <= 18,
        size == vstd::math::abs(o),
        p == pow(10, k) && p > 0,
        n == (size * p) / u,
        whole == ((size * p) % u == 0),
    ensures
        n >= 0,
        whole ==> size * p == n * u,
        whole && n < 1_000_000_000_000_000 ==> is_decimal(
            o,
            u,
            if o < 0 {
                -n
            } else {
                n
            },
            k,
        ),
        forall|d: int| #[trigger] is_decimal(o, u, d, k) ==> whole && vstd::math::abs(d) == n,
{
    let all = size * p;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(all, u);
    vstd::arithmetic::mul::lemma_mul_is_commutative(u, n);
    lemma_product_within(size, p, size, p);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(all, u);
    if whole {
        lemma_product_with_sign(o, p, n, u);
    }
    assert forall|d: int| #[trigger] is_decimal(o, u, d, k) implies whole && vstd::math::abs(d)
        == n by {
        let e = vstd::math::abs(d) as int;
        lemma_size_of_product(o, p, d, u);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(all, u, e, 0);
    }
}

/// The entry of the table that is `over / under`.
fn entry_of(over: i64, under: u64) -> (r: Option<usize>)
    requires
        under > 0,
    ensures
        r matches Some(k) ==> is_entry(k as int, over as int, under as int),
        r is None ==> forall|k: int| !#[trigger] is_entry(k, over as int, under as int),
{
    let mut k: usize = 0;
    while k < RATIOS.len()
        invariant
            k <= RATIOS@.len(),
            under > 0,
            forall|j: int| 0 <= j < k ==> !#[trigger] is_entry(j, over as int, under as int),
        decreases RATIOS@.len() - k,
    {
        let entry = &RATIOS[k];
        proof {
            lemma_words_product(entry.over, under);
            lemma_words_product(over, entry.under);
        }
        if entry.over as i128 * under as i128 == over as i128 * entry.under as i128 {
            return Some(k);
        }
        k += 1;
    }
    None
}

/// Adds a fraction; `false` for one that no text may have, and then nothing is added.
fn put_ratio(out: &mut String, over: i64, under: u64) -> (r: bool)
    ensures
        r == (ratio_text(over as int, under as int) is Some),
        final(out)@ == old(out)@ + (if r {
            ratio_text(over as int, under as int)->0
        } else {
            Seq::empty()
        }),
{
    let ghost none = Seq::<char>::empty();
    let ghost was = out@;
    proof {
        assert(was + none =~= was);
    }
    if under == 0 {
        return false;
    }
    if let Some((size, k)) = decimal_of(over, under) {
        proof {
            let d = if over < 0 {
                -(size as int)
            } else {
                size as int
            };
            lemma_decimal_text(over as int, under as int, d, k as nat);
        }
        put_scientific(out, over < 0, size, k);
        return true;
    }
    if let Some(k) = entry_of(over, under) {
        proof {
            lemma_entry_found(over as int, under as int, k as int, 0);
            lemma_first_entry(over as int, under as int, 0);
            let n = first_entry(over as int, under as int, 0)->0;
            lemma_fractions_apart(n as int, k as int, over as int, under as int);
        }
        out.push_str(RATIOS[k].text);
        return true;
    }
    proof {
        lemma_first_entry(over as int, under as int, 0);
    }
    false
}

/// Adds a constant of type `e`; `false` for one that no text may have, and then nothing is added.
pub(crate) fn put_constant(out: &mut String, n: Number, e: Element) -> (r: bool)
    ensures
        r == (constant_text(n, e) is Some),
        final(out)@ == old(out)@ + (if r {
            constant_text(n, e)->0
        } else {
            Seq::empty()
        }),
{
    proof {
        reveal(constant_text);
    }
    let ghost was = out@;
    proof {
        assert(was + Seq::<char>::empty() =~= was);
    }
    match n {
        Number::Int(i) => {
            if matches!(e, Element::Bool) {
                if i == 0 {
                    out.push_str("false");
                } else if i == 1 {
                    out.push_str("true");
                } else {
                    return false;
                }
                true
            } else if is_float(e) {
                put_ratio(out, i, 1)
            } else {
                put_whole(out, i);
                true
            }
        },
        Number::Ratio(over, under) => is_float(e) && put_ratio(out, over, under),
        Number::TwiceRootOfTwoOverPi => match e {
            Element::Bf16 | Element::F32 => {
                out.push_str("1.595769121605731e0");
                true
            },
            _ => false,
        },
        Number::MinusInfinity => match e {
            Element::Bf16 => {
                out.push_str("0xFF80");
                true
            },
            Element::F32 => {
                out.push_str("0xFF800000");
                true
            },
            _ => false,
        },
    }
}

/// Whether a text may have this constant: what the builder asks before it takes one.
pub(crate) fn has_text(n: Number, e: Element) -> (r: bool)
    ensures
        r == (constant_text(n, e) is Some),
{
    proof {
        reveal(constant_text);
    }
    let mut out = String::new();
    put_constant(&mut out, n, e)
}

/// The digits of a place in a list.
pub(super) fn decimal_of_place(at: usize) -> (r: String)
    ensures
        r@ == decimal(at as nat),
{
    let mut out = String::new();
    put_decimal(&mut out, at as u64);
    proof {
        assert(out@ =~= decimal(at as nat));
    }
    out
}

} // verus!
