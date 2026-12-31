//! **How a column is written in a step**: the words of one row at a time, then the empty word from
//! the new end to the end that the last record had ([`clear`]). After that end the empty word
//! stands already (`empty_from`), so a record as long as the last one clears nothing.
use crate::column::{fill, put, Column};
#[cfg(verus_keep_ghost)]
use crate::column::{lemma_column_stays, lemma_only_next, lemma_place, lemma_only_same, only, word_of};
#[cfg(verus_keep_ghost)]
use crate::word::{fits, word_at};
use crate::word::number_at;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// From word `end` on, each word of `c` is `empty`.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
#[verifier::opaque]
pub open spec fn empty_from(b: Seq<u8>, c: Column, end: int, empty: int) -> bool {
    forall|k: int| end <= k < c.n && 0 <= k ==> #[trigger] word_of(b, c, k) == empty
}

/// `new` has the words `from..to` of `c` as `f` says, its others as `old`, and nothing but `c` is
/// another.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
#[verifier::opaque]
pub open spec fn run_put(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    from: int,
    to: int,
    f: spec_fn(int) -> int,
) -> bool {
    &&& only(old, new, c)
    &&& forall|k: int| from <= k < to ==> #[trigger] word_of(new, c, k) == f(k - from)
    &&& forall|k: int|
        0 <= k < c.n && !(from <= k < to) ==> #[trigger] word_of(new, c, k) == word_of(old, c, k)
}

/// One word more.
proof fn lemma_run_next(
    old: Seq<u8>,
    mid: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    from: int,
    to: int,
    f: spec_fn(int) -> int,
)
    requires
        0 <= from <= to < c.n && c.wf(old.len() as int),
        run_put(old, mid, c, from, to, f),
        only(mid, new, c) && word_of(new, c, to) == f(to - from),
        forall|k: int|
            0 <= k < c.n && k != to ==> #[trigger] word_of(new, c, k) == word_of(mid, c, k),
    ensures
        run_put(old, new, c, from, to + 1, f),
        new.len() == old.len(),
{
    reveal(run_put);
    reveal(only);
    lemma_only_next(old, mid, new, c);
}

/// **The words from `from` on become `first`, `first + 1` and so on**, `n` of them.
#[inline]
pub fn rise(b: &mut [u8], c: &Column, from: usize, n: usize, first: i64)
    requires
        c.wf(old(b)@.len() as int) && from + n <= c.n,
        first >= 0 && fits(c.kind, first as int) && first + n <= i64::MAX && (n > 0 ==> fits(
            c.kind,
            first + n - 1,
        )),
    ensures
        run_put(old(b)@, final(b)@, *c, from as int, from + n, |i: int| first + i),
        final(b)@.len() == old(b)@.len(),
{
    let ghost f = |i: int| first + i;
    proof {
        reveal(run_put);
        lemma_only_same(b@, *c);
    }
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n && from + n <= c.n,
            c.wf(b@.len() as int) && b@.len() == old(b)@.len(),
            first >= 0 && fits(c.kind, first as int) && first + n <= i64::MAX && (n > 0 ==> fits(
                c.kind,
                first + n - 1,
            )),
            f == (|i: int| first + i),
            run_put(old(b)@, b@, *c, from as int, from + i, f),
        decreases n - i,
    {
        let ghost mid = b@;
        put(b, c, from + i, first + i as i64);
        proof {
            lemma_run_next(old(b)@, mid, b@, *c, from as int, from + i, f);
        }
        i += 1;
    }
}

/// **The words from `from` on become those of `words`.**
#[inline]
pub fn copy(b: &mut [u8], c: &Column, from: usize, words: &[u32])
    requires
        c.wf(old(b)@.len() as int) && from + words@.len() <= c.n,
        forall|i: int| 0 <= i < words@.len() ==> fits(c.kind, #[trigger] words@[i] as int),
    ensures
        run_put(
            old(b)@,
            final(b)@,
            *c,
            from as int,
            from + words@.len(),
            |i: int| words@[i] as int,
        ),
        final(b)@.len() == old(b)@.len(),
{
    let ghost f = |i: int| words@[i] as int;
    proof {
        reveal(run_put);
        lemma_only_same(b@, *c);
    }
    let mut i: usize = 0;
    while i < words.len()
        invariant
            i <= words@.len() && from + words@.len() <= c.n,
            c.wf(b@.len() as int) && b@.len() == old(b)@.len(),
            forall|i: int| 0 <= i < words@.len() ==> fits(c.kind, #[trigger] words@[i] as int),
            f == (|i: int| words@[i] as int),
            run_put(old(b)@, b@, *c, from as int, from + i, f),
        decreases words@.len() - i,
    {
        let ghost mid = b@;
        put(b, c, from + i, words[i] as i64);
        proof {
            lemma_run_next(old(b)@, mid, b@, *c, from as int, from + i, f);
        }
        i += 1;
    }
}

/// **The words from `from` on become the numbers that lie in `text`**, one after the other, each of
/// 32 bits and of kind `k`: a request's text goes into its table from where it lies.
#[inline]
pub fn copy_text(b: &mut [u8], c: &Column, from: usize, text: &[u8], k: WordKindData, n: usize)
    requires
        c.wf(old(b)@.len() as int) && from + n <= c.n && (k is U32 || k is I32) && n * 4
            <= text@.len(),
        forall|i: int| 0 <= i < n ==> fits(c.kind, #[trigger] word_at(text@, i * 4, k.den())),
    ensures
        run_put(
            old(b)@,
            final(b)@,
            *c,
            from as int,
            from + n,
            |i: int| word_at(text@, i * 4, k.den()),
        ),
        final(b)@.len() == old(b)@.len(),
{
    let ghost f = |i: int| word_at(text@, i * 4, k.den());
    proof {
        reveal(run_put);
        lemma_only_same(b@, *c);
    }
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n && from + n <= c.n && (k is U32 || k is I32) && n * 4 <= text@.len(),
            c.wf(b@.len() as int) && b@.len() == old(b)@.len(),
            forall|i: int| 0 <= i < n ==> fits(c.kind, #[trigger] word_at(text@, i * 4, k.den())),
            f == (|i: int| word_at(text@, i * 4, k.den())),
            run_put(old(b)@, b@, *c, from as int, from + i, f),
        decreases n - i,
    {
        let ghost mid = b@;
        assert(text@.len() == vstd::slice::spec_slice_len(text));
        let v = number_at(text, i * 4, k);
        assert(fits(c.kind, word_at(text@, i as int * 4, k.den())));
        put(b, c, from + i, v);
        proof {
            lemma_run_next(old(b)@, mid, b@, *c, from as int, from + i, f);
        }
        i += 1;
    }
}

/// **The column ends at word `end` now**: where the last record's went on, up to `was`, comes the
/// empty word. Nothing is written where `was` is not after `end`.
#[inline]
pub fn clear(b: &mut [u8], c: &Column, end: usize, was: usize, empty: i64)
    requires
        c.wf(old(b)@.len() as int) && was <= c.n && fits(c.kind, empty as int),
        empty_from(old(b)@, *c, was as int, empty as int),
    ensures
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        empty_from(final(b)@, *c, end as int, empty as int),
        forall|k: int|
            0 <= k < end && k < c.n ==> #[trigger] word_of(final(b)@, *c, k) == word_of(
                old(b)@,
                *c,
                k,
            ),
{
    fill(b, c, end, was, empty);
    proof {
        reveal(empty_from);
        reveal(only);
    }
}

/// Another column's empty words stay.
pub proof fn lemma_empty_stays(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    d: Column,
    end: int,
    empty: int,
)
    requires
        only(old, new, c) && crate::column::apart(c, d) && d.wf(old.len() as int),
        empty_from(old, d, end, empty),
    ensures
        empty_from(new, d, end, empty),
{
    reveal(empty_from);
    assert forall|k: int| end <= k < d.n && 0 <= k implies #[trigger] word_of(new, d, k)
        == empty by {
        lemma_column_stays(old, new, c, d, k);
    }
}

/// **Where every byte is 0, every word is.**
pub proof fn lemma_zeros(b: Seq<u8>, c: Column)
    requires
        c.wf(b.len() as int) && forall|j: int| 0 <= j < b.len() ==> #[trigger] b[j] == 0,
    ensures
        empty_from(b, c, 0, 0),
{
    reveal(empty_from);
    assert forall|k: int| 0 <= k < c.n implies #[trigger] word_of(b, c, k) == 0 by {
        reveal(word_of);
        lemma_place(c, b.len() as int, k);
        let s = b.subrange(c.first(k), c.first(k) + c.width());
        assert forall|j: int| 0 <= j < s.len() implies #[trigger] s[j] == 0 by {}
        assert(s.len() == c.width());
        if s.len() == 8 {
            assert(s.subrange(0, 4)[0] == 0 && s.subrange(0, 4)[1] == 0 && s.subrange(0, 4)[2] == 0
                && s.subrange(0, 4)[3] == 0);
            assert(s.subrange(4, 8)[0] == 0 && s.subrange(4, 8)[1] == 0 && s.subrange(4, 8)[2] == 0
                && s.subrange(4, 8)[3] == 0);
        }
    }
}

} // verus!
