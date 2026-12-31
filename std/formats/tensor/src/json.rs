//! **Canonical JSON, read by position**: the lexical pieces a header reader is built from.
//! Canonical means one form per value: no whitespace, no escapes, decimals without leading zeros.
//!
//! Each definition takes the bytes `s` and a position, and returns what it read with the position
//! after it, or `None`. Each exec reader (`*_x`) returns exactly what its definition reads, `None`
//! included, so a caller proves its own grammar over these from the readers' `ensures` alone. An
//! object with a fixed key order is literals between values; a list is a loop over items.
use coral_collections::same::same;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// `l` occurs in `s` at position `i`.
pub closed spec fn lit_at(s: Seq<u8>, i: nat, l: Seq<u8>) -> bool {
    i + l.len() <= s.len() && s.subrange(i as int, (i + l.len()) as int) == l
}

/// Byte `c` is at position `i` of `s`.
pub closed spec fn byte_at(s: Seq<u8>, i: nat, c: char) -> bool {
    i < s.len() && s[i as int] == c as u8
}

/// A byte that stands for itself inside a JSON string: printable ASCII other than `"` and `\`.
spec fn is_plain(b: u8) -> bool {
    ' ' as u8 <= b <= '~' as u8 && b != '"' as u8 && b != '\\' as u8
}

/// The number of plain bytes from position `i`.
spec fn plain_run(s: Seq<u8>, i: nat) -> nat
    decreases s.len() - i,
{
    if i < s.len() && is_plain(s[i as int]) {
        1 + plain_run(s, i + 1)
    } else {
        0
    }
}

/// A quoted string of plain bytes at `i`: its bytes and the position after the closing quote.
pub closed spec fn read_str(s: Seq<u8>, i: nat) -> Option<(Seq<u8>, nat)> {
    let j = i + 1 + plain_run(s, i + 1);
    if byte_at(s, i, '"') && byte_at(s, j, '"') {
        Some((s.subrange((i + 1) as int, j as int), j + 1))
    } else {
        None
    }
}

/// An ASCII digit.
spec fn is_digit(b: u8) -> bool {
    '0' as u8 <= b <= '9' as u8
}

/// The number of digits from position `i`.
spec fn digit_run(s: Seq<u8>, i: nat) -> nat
    decreases s.len() - i,
{
    if i < s.len() && is_digit(s[i as int]) {
        1 + digit_run(s, i + 1)
    } else {
        0
    }
}

/// The value of a digit string.
spec fn digits_value(d: Seq<u8>) -> nat
    decreases d.len(),
{
    if d.len() == 0 {
        0
    } else {
        digits_value(d.drop_last()) * 10 + (d.last() - '0' as u8) as nat
    }
}

/// A decimal at `i` without a leading zero, at most `u64::MAX`: its value and the position after
/// it.
pub closed spec fn read_dec(s: Seq<u8>, i: nat) -> Option<(nat, nat)> {
    let k = digit_run(s, i);
    let v = digits_value(s.subrange(i as int, (i + k) as int));
    if k == 0 || (k > 1 && s[i as int] == '0' as u8) || v > u64::MAX {
        None
    } else {
        Some((v, i + k))
    }
}

/// `byte_at`, exec.
pub fn is_byte_at(s: &[u8], i: usize, c: char) -> (r: bool)
    ensures
        r == byte_at(s@, i as nat, c),
        r ==> i < s.len(),
{
    i < s.len() && s[i] == c as u8
}

/// `lit_at`, exec.
pub fn is_literal_at(s: &[u8], i: usize, l: &[u8]) -> (r: bool)
    ensures
        r == lit_at(s@, i as nat, l@),
        r ==> i + l.len() <= s.len(),
{
    i <= s.len() && l.len() <= s.len() - i && same(slice_subrange(s, i, i + l.len()), l)
}

/// `plain_run`, exec.
fn count_plain_bytes(s: &[u8], i: usize) -> (r: usize)
    requires
        i <= s.len(),
    ensures
        r == plain_run(s@, i as nat),
        i + r <= s.len(),
{
    let mut j = i;
    while j < s.len() && ' ' as u8 <= s[j] && s[j] <= '~' as u8 && s[j] != '"' as u8 && s[j]
        != '\\' as u8
        invariant
            i <= j <= s.len(),
            plain_run(s@, i as nat) == (j - i) + plain_run(s@, j as nat),
        decreases s.len() - j,
    {
        j += 1;
    }
    j - i
}

/// `read_str`, exec.
pub fn parse_string(s: &[u8], i: usize) -> (r: Option<(Vec<u8>, usize)>)
    ensures
        match r {
            Some((v, j)) => read_str(s@, i as nat) == Some((v@, j as nat)) && j <= s.len(),
            None => read_str(s@, i as nat) is None,
        },
{
    if !is_byte_at(s, i, '"') {
        return None;
    }
    let j = i + 1 + count_plain_bytes(s, i + 1);
    if !is_byte_at(s, j, '"') {
        return None;
    }
    Some((copy_range(s, i + 1, j), j + 1))
}

/// A copy of bytes `a..b` of `s`.
fn copy_range(s: &[u8], a: usize, b: usize) -> (v: Vec<u8>)
    requires
        a <= b <= s.len(),
    ensures
        v@ == s@.subrange(a as int, b as int),
{
    let mut v: Vec<u8> = Vec::new();
    let mut m = a;
    assert(s@.subrange(a as int, a as int) =~= Seq::<u8>::empty());
    while m < b
        invariant
            a <= m <= b,
            b <= s.len(),
            v@ == s@.subrange(a as int, m as int),
        decreases b - m,
    {
        v.push(s[m]);
        assert(s@.subrange(a as int, m + 1) =~= s@.subrange(a as int, m as int).push(s@[m as int]));
        m += 1;
    }
    v
}

/// `digit_run`, exec: and the bytes it counts are digits.
fn count_digits(s: &[u8], i: usize) -> (r: usize)
    requires
        i <= s.len(),
    ensures
        r == digit_run(s@, i as nat),
        i + r <= s.len(),
        forall|q: int| i <= q < i + r ==> is_digit(#[trigger] s@[q]),
{
    let mut j = i;
    while j < s.len() && '0' as u8 <= s[j] && s[j] <= '9' as u8
        invariant
            i <= j <= s.len(),
            digit_run(s@, i as nat) == (j - i) + digit_run(s@, j as nat),
            forall|q: int| i <= q < j ==> is_digit(#[trigger] s@[q]),
        decreases s.len() - j,
    {
        j += 1;
    }
    j - i
}

/// `read_dec`, exec.
pub fn parse_decimal(s: &[u8], i: usize) -> (r: Option<(u64, usize)>)
    ensures
        match r {
            Some((v, j)) => read_dec(s@, i as nat) == Some((v as nat, j as nat)) && j <= s.len(),
            None => read_dec(s@, i as nat) is None,
        },
{
    if i >= s.len() {
        return None;
    }
    let k = count_digits(s, i);
    if k == 0 || (k > 1 && s[i] == '0' as u8) {
        return None;
    }
    let v = parse_digits(s, i, k)?;
    Some((v, i + k))
}

/// `digits_value` of the `k` digits from `i`, exec; `None` exactly when it passes `u64::MAX`.
fn parse_digits(s: &[u8], i: usize, k: usize) -> (r: Option<u64>)
    requires
        i + k <= s.len(),
        forall|q: int| i <= q < i + k ==> is_digit(#[trigger] s@[q]),
    ensures
        match r {
            Some(v) => v as nat == digits_value(s@.subrange(i as int, i + k)),
            None => digits_value(s@.subrange(i as int, i + k)) > u64::MAX,
        },
{
    assert(s@.subrange(i as int, i as int) =~= Seq::<u8>::empty());
    let mut v: u64 = 0;
    let mut m: usize = i;
    while m < i + k
        invariant
            i <= m <= i + k,
            i + k <= s.len(),
            v as nat == digits_value(s@.subrange(i as int, m as int)),
            forall|q: int| i <= q < i + k ==> is_digit(#[trigger] s@[q]),
        decreases i + k - m,
    {
        let d = (s[m] - '0' as u8) as u64;
        proof {
            lemma_digits_step(s@, i as int, m as int);
        }
        if v > u64::MAX / 10 || (v == u64::MAX / 10 && d > u64::MAX % 10) {
            proof {
                lemma_digits_prefix(s@, i as int, m + 1, i + k);
            }
            return None;
        }
        v = v * 10 + d;
        m += 1;
    }
    Some(v)
}

/// The value of digits `i..m + 1` is the value of digits `i..m`, times ten, plus digit `m`.
proof fn lemma_digits_step(s: Seq<u8>, i: int, m: int)
    requires
        0 <= i <= m < s.len(),
    ensures
        digits_value(s.subrange(i, m + 1)) == digits_value(s.subrange(i, m)) * 10 + (s[m]
            - '0' as u8) as nat,
{
    assert(s.subrange(i, m + 1).drop_last() =~= s.subrange(i, m));
    assert(s.subrange(i, m + 1).last() == s[m]);
}

/// More digits never make a smaller number.
proof fn lemma_digits_prefix(s: Seq<u8>, i: int, m: int, e: int)
    requires
        0 <= i <= m <= e <= s.len(),
    ensures
        digits_value(s.subrange(i, m)) <= digits_value(s.subrange(i, e)),
    decreases e - m,
{
    if m < e {
        lemma_digits_prefix(s, i, m, e - 1);
        lemma_digits_step(s, i, e - 1);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{is_byte_at, is_literal_at, parse_decimal, parse_string};

    #[test]
    fn strings_are_plain_and_closed() {
        assert_eq!(parse_string(br#"x"a b"y"#, 1), Some((b"a b".to_vec(), 6)));
        assert_eq!(parse_string(br#""""#, 0), Some((Vec::new(), 2)));
        for bad in [
            br#""a"#.as_slice(),
            br#"a""#,
            br#""a\"b""#,
            b"\"\n\"",
            b"\"\x7f\"",
            b"\"\xc3\xa9\"",
            b"",
            b"\"",
        ] {
            assert_eq!(parse_string(bad, 0), None, "{bad:?}");
        }
        assert_eq!(parse_string(b"\"\"", usize::MAX), None);
    }

    #[test]
    fn decimals_have_one_form_and_fit() {
        assert_eq!(parse_decimal(b"0,", 0), Some((0, 1)));
        assert_eq!(parse_decimal(b"[120]", 1), Some((120, 4)));
        assert_eq!(
            parse_decimal(b"18446744073709551615", 0),
            Some((u64::MAX, 20))
        );
        for bad in [
            b"18446744073709551616".as_slice(),
            b"99999999999999999999999",
            b"007",
            b"00",
            b"-1",
            b"+1",
            b"",
        ] {
            assert_eq!(parse_decimal(bad, 0), None, "{bad:?}");
        }
        assert_eq!(parse_decimal(b"1", 1), None);
        assert_eq!(parse_decimal(b"1", usize::MAX), None);
    }

    #[test]
    fn literals_match_whole_and_in_bounds() {
        assert!(is_literal_at(b"abcd", 1, b"bcd"));
        assert!(is_literal_at(b"abcd", 4, b""));
        assert!(!is_literal_at(b"abcd", 2, b"cde"));
        assert!(!is_literal_at(b"abcd", 5, b""));
        assert!(!is_literal_at(b"abcd", 1, b"bd"));
        assert!(is_byte_at(b"{}", 1, '}'));
        assert!(!is_byte_at(b"{}", 2, '}'));
    }
}
