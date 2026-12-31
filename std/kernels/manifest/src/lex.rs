//! **Byte-level reading** for the manifest parser: a line's token boundaries ([`LineTokens`]), byte
//! comparison with a literal, decimal numbers and byte search, each a spec function with an exec
//! function proved equal to it.
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// **The token boundaries of one line** `[ls, le)`: the first six token starts `s0..s5`, the first
/// five token ends `e0..e4` (a missing token starts and ends at `le`), the end of the line with
/// trailing whitespace dropped from `s1` on, and the token count (6 meaning six or more).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LineTokens {
    /// Start of token 0.
    pub s0: usize,
    /// End of token 0.
    pub e0: usize,
    /// Start of token 1.
    pub s1: usize,
    /// End of token 1.
    pub e1: usize,
    /// Start of token 2.
    pub s2: usize,
    /// End of token 2.
    pub e2: usize,
    /// Start of token 3.
    pub s3: usize,
    /// End of token 3.
    pub e3: usize,
    /// Start of token 4.
    pub s4: usize,
    /// End of token 4.
    pub e4: usize,
    /// Start of token 5.
    pub s5: usize,
    /// End of the rest of the line from token 1, trailing whitespace dropped.
    pub rest_end: usize,
    /// The token count, 6 meaning six or more.
    pub count: usize,
}

/// ASCII whitespace: space, tab, newline, vertical tab, form feed, carriage return.
pub open spec fn spec_is_ws(c: u8) -> bool {
    c == 32 || (9 <= c && c <= 13)
}

/// The first non-whitespace index in `[i, end)`, or `end`.
pub open spec fn spec_skip_ws(b: Seq<u8>, i: int, end: int) -> int
    decreases end - i,
{
    if i >= end {
        end
    } else if spec_is_ws(b[i]) {
        spec_skip_ws(b, i + 1, end)
    } else {
        i
    }
}

/// The first whitespace index in `[i, end)`, or `end`.
pub open spec fn spec_tok_end(b: Seq<u8>, i: int, end: int) -> int
    decreases end - i,
{
    if i >= end {
        end
    } else if spec_is_ws(b[i]) {
        i
    } else {
        spec_tok_end(b, i + 1, end)
    }
}

/// `hi` with trailing whitespace down to `lo` dropped.
pub open spec fn spec_rtrim(b: Seq<u8>, lo: int, hi: int) -> int
    decreases hi - lo,
{
    if hi <= lo {
        lo
    } else if spec_is_ws(b[hi - 1]) {
        spec_rtrim(b, lo, hi - 1)
    } else {
        hi
    }
}

/// The token boundaries of the line `[ls, le)`.
pub closed spec fn spec_tokens(b: Seq<u8>, ls: int, le: int) -> LineTokens {
    let s0 = spec_skip_ws(b, ls, le);
    let e0 = spec_tok_end(b, s0, le);
    let s1 = spec_skip_ws(b, e0, le);
    let e1 = spec_tok_end(b, s1, le);
    let s2 = spec_skip_ws(b, e1, le);
    let e2 = spec_tok_end(b, s2, le);
    let s3 = spec_skip_ws(b, e2, le);
    let e3 = spec_tok_end(b, s3, le);
    let s4 = spec_skip_ws(b, e3, le);
    let e4 = spec_tok_end(b, s4, le);
    let s5 = spec_skip_ws(b, e4, le);
    let count: int = if s1 >= le {
        1
    } else if s2 >= le {
        2
    } else if s3 >= le {
        3
    } else if s4 >= le {
        4
    } else if s5 >= le {
        5
    } else {
        6
    };
    LineTokens {
        s0: s0 as usize,
        e0: e0 as usize,
        s1: s1 as usize,
        e1: e1 as usize,
        s2: s2 as usize,
        e2: e2 as usize,
        s3: s3 as usize,
        e3: e3 as usize,
        s4: s4 as usize,
        e4: e4 as usize,
        s5: s5 as usize,
        rest_end: spec_rtrim(b, s1, le) as usize,
        count: count as usize,
    }
}

/// The bytes `[s, e)` are exactly `lit`.
pub closed spec fn tok_eq(b: Seq<u8>, s: int, e: int, lit: Seq<u8>) -> bool {
    e - s == lit.len() && forall|i: int| 0 <= i < lit.len() ==> b[s + i] == lit[i]
}

/// **[`tok_eq`] is subrange equality**: for `[s, e)` inside `b`, the bytes are exactly `lit` when
/// and only when `b`'s subrange `[s, e)` is `lit`.
pub proof fn lemma_tok_eq_subrange(b: Seq<u8>, s: int, e: int, lit: Seq<u8>)
    requires
        0 <= s <= e <= b.len(),
    ensures
        tok_eq(b, s, e, lit) <==> b.subrange(s, e) == lit,
{
    if tok_eq(b, s, e, lit) {
        assert(b.subrange(s, e) =~= lit);
    }
    if b.subrange(s, e) == lit {
        assert forall|i: int| 0 <= i < lit.len() implies b[s + i] == lit[i] by {
            assert(b.subrange(s, e)[i] == b[s + i]);
        }
    }
}

/// Every byte of `[s, e)` is a decimal digit.
pub closed spec fn all_digits(b: Seq<u8>, s: int, e: int) -> bool {
    forall|i: int| s <= i < e ==> 48 <= #[trigger] b[i] && b[i] <= 57
}

/// The decimal value of the digits `[s, e)`.
pub open spec fn dec(b: Seq<u8>, s: int, e: int) -> nat
    decreases e - s,
{
    if e <= s {
        0
    } else {
        dec(b, s, e - 1) * 10 + (b[e - 1] as int - 48) as nat
    }
}

/// The number `[s, e)` writes, if it is one or more digits only and at most `max`.
pub open spec fn spec_number(b: Seq<u8>, s: int, e: int, max: u64) -> Option<u64> {
    if s < e && all_digits(b, s, e) && dec(b, s, e) <= max {
        Some(dec(b, s, e) as u64)
    } else {
        None
    }
}

/// The first index of byte `c` in `[i, end)`, or `end`.
pub open spec fn spec_find(b: Seq<u8>, i: int, end: int, c: u8) -> int
    decreases end - i,
{
    if i >= end {
        end
    } else if b[i] == c {
        i
    } else {
        spec_find(b, i + 1, end, c)
    }
}

#[allow(clippy::manual_range_contains, reason = "Verus verifies the comparison form")]
pub(crate) fn is_ws(c: u8) -> (r: bool)
    ensures
        r == spec_is_ws(c),
{
    c == 32 || (9 <= c && c <= 13)
}

/// The first non-whitespace position of `[i, end)` (`end` if none): `spec_skip_ws`, computed.
pub fn skip_ws(b: &[u8], i: usize, end: usize) -> (r: usize)
    requires
        i <= end <= b@.len(),
    ensures
        r == spec_skip_ws(b@, i as int, end as int),
        i <= r <= end,
{
    let mut j = i;
    while j < end && is_ws(b[j])
        invariant
            i <= j <= end,
            end <= b@.len(),
            spec_skip_ws(b@, j as int, end as int) == spec_skip_ws(b@, i as int, end as int),
        decreases end - j,
    {
        j += 1;
    }
    j
}

/// The end of the token starting at `i` (the first whitespace position, or `end`): `spec_tok_end`,
/// computed.
pub fn tok_end(b: &[u8], i: usize, end: usize) -> (r: usize)
    requires
        i <= end <= b@.len(),
    ensures
        r == spec_tok_end(b@, i as int, end as int),
        i <= r <= end,
{
    let mut j = i;
    while j < end && !is_ws(b[j])
        invariant
            i <= j <= end,
            end <= b@.len(),
            spec_tok_end(b@, j as int, end as int) == spec_tok_end(b@, i as int, end as int),
        decreases end - j,
    {
        j += 1;
    }
    j
}

pub(crate) fn rtrim(b: &[u8], lo: usize, hi: usize) -> (r: usize)
    requires
        lo <= hi <= b@.len(),
    ensures
        r == spec_rtrim(b@, lo as int, hi as int),
        lo <= r <= hi,
{
    let mut j = hi;
    while j > lo && is_ws(b[j - 1])
        invariant
            lo <= j <= hi,
            hi <= b@.len(),
            spec_rtrim(b@, lo as int, j as int) == spec_rtrim(b@, lo as int, hi as int),
        decreases j - lo,
    {
        j -= 1;
    }
    j
}

pub(crate) fn tokens(b: &[u8], ls: usize, le: usize) -> (t: LineTokens)
    requires
        ls <= le <= b@.len(),
    ensures
        t == spec_tokens(b@, ls as int, le as int),
        ls <= t.s0 <= t.e0 <= t.s1 <= t.e1 <= t.s2 <= t.e2 <= t.s3 <= t.e3 <= t.s4 <= t.e4 <= t.s5
            <= le,
        t.s1 <= t.rest_end <= le,
{
    let s0 = skip_ws(b, ls, le);
    let e0 = tok_end(b, s0, le);
    let s1 = skip_ws(b, e0, le);
    let e1 = tok_end(b, s1, le);
    let s2 = skip_ws(b, e1, le);
    let e2 = tok_end(b, s2, le);
    let s3 = skip_ws(b, e2, le);
    let e3 = tok_end(b, s3, le);
    let s4 = skip_ws(b, e3, le);
    let e4 = tok_end(b, s4, le);
    let s5 = skip_ws(b, e4, le);
    let count: usize = if s1 >= le {
        1
    } else if s2 >= le {
        2
    } else if s3 >= le {
        3
    } else if s4 >= le {
        4
    } else if s5 >= le {
        5
    } else {
        6
    };
    let rest_end = rtrim(b, s1, le);
    LineTokens { s0, e0, s1, e1, s2, e2, s3, e3, s4, e4, s5, rest_end, count }
}

/// Whether `a` and `b` are the same bytes: this crate's one loop for it, since it may not use
/// `coral-collections`, whose `same` says it of any integers. The third of the kind is in
/// `runtime/plugin/src/plugin/checkpoint/file.rs`.
pub(crate) fn same_bytes(a: &[u8], b: &[u8]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// Whether the bytes `[s, e)` of `b` are `lit` (`tok_eq`, computed).
pub fn eq_bytes(b: &[u8], s: usize, e: usize, lit: &[u8]) -> (r: bool)
    requires
        s <= e <= b@.len(),
    ensures
        r == tok_eq(b@, s as int, e as int, lit@),
{
    proof {
        lemma_tok_eq_subrange(b@, s as int, e as int, lit@);
    }
    same_bytes(slice_subrange(b, s, e), lit)
}

pub(crate) proof fn lemma_dec_mono(b: Seq<u8>, s: int, i: int, e: int)
    requires
        s <= i <= e,
    ensures
        dec(b, s, i) <= dec(b, s, e),
    decreases e - i,
{
    if i < e {
        lemma_dec_mono(b, s, i, e - 1);
    }
}

/// **The number the bytes `[s, e)` write** (exec form of `spec_number`): one or more decimal digits
/// only, at most `max`.
#[allow(clippy::manual_range_contains, reason = "Verus verifies the comparison form")]
pub fn number(b: &[u8], s: usize, e: usize, max: u64) -> (r: Option<u64>)
    requires
        s <= e <= b@.len(),
    ensures
        r == spec_number(b@, s as int, e as int, max),
{
    if s >= e {
        return None;
    }
    let mut acc: u64 = 0;
    let mut i = s;
    while i < e
        invariant
            s <= i <= e <= b@.len(),
            all_digits(b@, s as int, i as int),
            acc == dec(b@, s as int, i as int),
            acc <= max,
        decreases e - i,
    {
        let c = b[i];
        if c < 48 || c > 57 {
            proof {
                assert(!(48 <= b@[i as int] && b@[i as int] <= 57));
            }
            return None;
        }
        let d = (c - 48) as u64;
        if d > max || acc > (max - d) / 10 {
            proof {
                if d <= max {
                    assert(acc * 10 + d > max);
                }
                assert(dec(b@, s as int, i + 1) == acc * 10 + d);
                lemma_dec_mono(b@, s as int, i + 1, e as int);
            }
            return None;
        }
        proof {
            assert(acc * 10 + d <= max);
        }
        acc = acc * 10 + d;
        i += 1;
    }
    Some(acc)
}

pub(crate) fn find(b: &[u8], i: usize, end: usize, c: u8) -> (r: usize)
    requires
        i <= end <= b@.len(),
    ensures
        r == spec_find(b@, i as int, end as int, c),
        i <= r <= end,
{
    let mut j = i;
    while j < end && b[j] != c
        invariant
            i <= j <= end,
            end <= b@.len(),
            spec_find(b@, j as int, end as int, c) == spec_find(b@, i as int, end as int, c),
        decreases end - j,
    {
        j += 1;
    }
    j
}

} // verus!
