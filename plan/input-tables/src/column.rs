//! **A block is a list of columns**: `n` words of one kind, `step` bytes from one to the next. Two
//! columns share no byte, so a word that is written changes no other column (`lemma_column_stays`),
//! whatever the two say.
use crate::word::put_word;
#[cfg(verus_keep_ghost)]
use crate::word::{fits, others_stay, word_at};
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use vstd::prelude::*;

verus! {

/// Where the words of one column lie.
#[derive(Clone, Copy)]
pub struct Column {
    /// The first byte of its first word.
    pub at: usize,
    /// The bytes from one word to the next.
    pub step: usize,
    /// How many words.
    pub n: usize,
    /// What each is.
    pub kind: WordKindData,
}

impl Column {
    /// The bytes of a word.
    // verus-lint: allow(no-new-open-spec): a few words that every use unfolds
    pub open spec fn width(self) -> int {
        word_width(self.kind.den()) as int
    }

    /// The first byte of word `i`.
    // verus-lint: allow(no-new-open-spec): a few words that every use unfolds
    pub open spec fn first(self, i: int) -> int {
        self.at + i * self.step
    }

    /// It lies in a block of `len` bytes, and its own words share no byte.
    // verus-lint: allow(no-new-open-spec): a few words that every use unfolds
    pub open spec fn wf(self, len: int) -> bool {
        &&& self.width() <= self.step
        &&& self.n > 0 ==> self.first(self.n - 1) + self.width() <= len
    }

    /// Byte `j` is one of word `i`.
    // verus-lint: allow(no-new-open-spec): a few words that every use unfolds
    pub open spec fn has(self, i: int, j: int) -> bool {
        0 <= i < self.n && self.first(i) <= j < self.first(i) + self.width()
    }
}

/// **`n` words of `kind` side by side from byte `at` on**: the column of a table whose words follow
/// one another.
// verus-lint: allow(no-new-open-spec): four fields, which every reader of a table's words unfolds
pub open spec fn column_at(at: usize, kind: WordKindData, n: int) -> Column {
    Column { at, step: step_of(kind), n: n as usize, kind }
}

/// The bytes of a word of `kind`, as the step of a column whose words follow one another. Opaque:
/// a law that reads words of such a column has no case of the kind to search; what computes a
/// byte's place reveals it.
#[verifier::opaque]
pub open spec fn step_of(kind: WordKindData) -> usize {
    word_width(kind.den()) as usize
}

/// The bytes of a word.
pub fn width_of(k: WordKindData) -> (w: usize)
    ensures
        w == word_width(k.den()) && w == step_of(k),
{
    proof {
        reveal(step_of);
    }
    match k {
        WordKindData::U8 => 1,
        WordKindData::U32 | WordKindData::I32 => 4,
        WordKindData::U64 | WordKindData::I64 => 8,
    }
}

/// `column_at`, as running code.
pub fn pack(at: usize, kind: WordKindData, n: usize) -> (c: Column)
    ensures
        c == column_at(at, kind, n as int),
{
    Column { at, step: width_of(kind), n, kind }
}

/// Word `i` of `c` in the block `b`.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
#[verifier::opaque]
pub open spec fn word_of(b: Seq<u8>, c: Column, i: int) -> int {
    word_at(b, c.first(i), c.kind.den())
}

/// **The words of `c` in the block `b`**, as numbers: a table's meaning is a statement about
/// these, with no memory and no address. Whether a word is signed is decided by `c.kind` alone
/// (`word_of`): starts, lengths and slot mappings are `I32` (-1 is "none"), block table pages are
/// `U32` words read as `I32`.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
#[verifier::opaque]
pub open spec fn words_of(b: Seq<u8>, c: Column) -> Seq<int> {
    Seq::new(c.n as nat, |i: int| word_of(b, c, i))
}

/// `words_of` has a word for each of `c`, and word `i` is `word_of`'s.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
pub proof fn lemma_words_of(b: Seq<u8>, c: Column)
    ensures
        words_of(b, c).len() == c.n,
        forall|i: int| 0 <= i < c.n ==> #[trigger] words_of(b, c)[i] == word_of(b, c, i),
{
    reveal(words_of);
}

/// Two blocks whose words of `c` agree one by one have the same words of `c`.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
pub proof fn lemma_words_same(b: Seq<u8>, d: Seq<u8>, c: Column)
    requires
        forall|i: int| 0 <= i < c.n ==> #[trigger] word_of(b, c, i) == word_of(d, c, i),
    ensures
        words_of(b, c) == words_of(d, c),
{
    reveal(words_of);
    assert(words_of(b, c) =~= words_of(d, c));
}

/// **A column that shares no byte with `c` has the same words after `c` was written.**
// verus-lint: allow(bytes): the block's bytes are what this crate is about
pub proof fn lemma_words_stay(old: Seq<u8>, new: Seq<u8>, c: Column, d: Column)
    requires
        only(old, new, c) && apart(c, d) && d.wf(old.len() as int),
    ensures
        words_of(new, d) == words_of(old, d),
{
    assert forall|i: int| 0 <= i < d.n implies #[trigger] word_of(new, d, i) == word_of(
        old,
        d,
        i,
    ) by {
        lemma_column_stays(old, new, c, d, i);
    }
    lemma_words_same(new, old, d);
}

/// No byte is a word's of both.
#[verifier::opaque]
pub open spec fn apart(c: Column, d: Column) -> bool {
    forall|i: int, k: int, j: int| !(#[trigger] c.has(i, j) && #[trigger] d.has(k, j))
}

/// `new` is `old` but for words of `c`.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
#[verifier::opaque]
pub open spec fn only(old: Seq<u8>, new: Seq<u8>, c: Column) -> bool {
    new.len() == old.len() && forall|j: int|
        0 <= j < old.len() && (forall|i: int| !#[trigger] c.has(i, j)) ==> #[trigger] new[j]
            == old[j]
}

/// Word `i` lies in the block, and after the words before it.
pub proof fn lemma_place(c: Column, len: int, i: int)
    requires
        c.wf(len) && 0 <= i < c.n,
    ensures
        c.at <= c.first(i) && c.first(i) + c.width() <= len,
{
    vstd::arithmetic::mul::lemma_mul_inequality(i, c.n - 1, c.step as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(i, c.step as int);
}

/// Two words of one column share no byte.
proof fn lemma_words_apart(c: Column, len: int, i: int, k: int)
    requires
        c.wf(len) && 0 <= i < k < c.n,
    ensures
        c.first(i) + c.width() <= c.first(k),
{
    vstd::arithmetic::mul::lemma_mul_inequality(1, k - i, c.step as int);
    vstd::arithmetic::mul::lemma_mul_is_distributive_sub_other_way(c.step as int, k, i);
}

/// **A column that shares no byte with `c` says the same after `c` was written.**
pub proof fn lemma_column_stays(old: Seq<u8>, new: Seq<u8>, c: Column, d: Column, i: int)
    requires
        only(old, new, c) && apart(c, d) && d.wf(old.len() as int) && 0 <= i < d.n,
    ensures
        word_of(new, d, i) == word_of(old, d, i),
{
    reveal(only);
    reveal(apart);
    reveal(word_of);
    lemma_place(d, old.len() as int, i);
    let (at, w) = (d.first(i), d.width());
    assert(new.subrange(at, at + w) =~= old.subrange(at, at + w)) by {
        assert forall|j: int| at <= j < at + w implies #[trigger] new[j] == old[j] by {
            assert(d.has(i, j));
        }
    }
}

/// Written twice, `c` is still all that changed.
pub proof fn lemma_only_next(old: Seq<u8>, mid: Seq<u8>, new: Seq<u8>, c: Column)
    requires
        only(old, mid, c) && only(mid, new, c),
    ensures
        only(old, new, c),
{
    reveal(only);
}

/// Nothing changed.
pub proof fn lemma_only_same(b: Seq<u8>, c: Column)
    ensures
        only(b, b, c),
{
    reveal(only);
}

/// **Word `i` of `c` becomes `v`**: the others of `c` stay, and nothing but `c` changes.
#[inline(always)]
pub fn put(b: &mut [u8], c: &Column, i: usize, v: i64)
    requires
        c.wf(old(b)@.len() as int) && i < c.n && fits(c.kind, v as int),
    ensures
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        word_of(final(b)@, *c, i as int) == v,
        forall|k: int|
            0 <= k < c.n && k != i ==> #[trigger] word_of(final(b)@, *c, k) == word_of(
                old(b)@,
                *c,
                k,
            ),
{
    let bytes = b.len();
    let ghost (was, len) = (b@, bytes as int);
    proof {
        lemma_place(*c, len, i as int);
        vstd::arithmetic::mul::lemma_mul_nonnegative(i as int, c.step as int);
    }
    let at = c.at + i * c.step;
    put_word(b, at, c.kind, v);
    proof {
        reveal(word_of);
        assert(only(was, b@, *c)) by {
            reveal(only);
            assert forall|j: int|
                0 <= j < was.len() && (forall|k: int|
                    !#[trigger] c.has(k, j)) implies #[trigger] b@[j] == was[j] by {
                assert(!c.has(i as int, j));
            }
        }
        assert forall|k: int| 0 <= k < c.n && k != i implies #[trigger] word_of(b@, *c, k)
            == word_of(was, *c, k) by {
            lemma_place(*c, len, k);
            if k < i {
                lemma_words_apart(*c, len, k, i as int);
            } else {
                lemma_words_apart(*c, len, i as int, k);
            }
            let (from, to) = (c.first(k), c.first(k) + c.width());
            assert(b@.subrange(from, to) =~= was.subrange(from, to));
        }
    }
}

/// The words `from..to` of `c` become `v`; its others stay.
pub fn fill(b: &mut [u8], c: &Column, from: usize, to: usize, v: i64)
    requires
        c.wf(old(b)@.len() as int) && to <= c.n && fits(c.kind, v as int),
    ensures
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        forall|k: int| from <= k < to ==> #[trigger] word_of(final(b)@, *c, k) == v,
        forall|k: int|
            0 <= k < c.n && !(from <= k < to) ==> #[trigger] word_of(final(b)@, *c, k) == word_of(
                old(b)@,
                *c,
                k,
            ),
{
    proof {
        lemma_only_same(b@, *c);
    }
    let mut i = from;
    while i < to
        invariant
            from <= i && to <= c.n,
            from <= to ==> i <= to,
            from > to ==> i == from,
            c.wf(b@.len() as int) && fits(c.kind, v as int),
            only(old(b)@, b@, *c) && b@.len() == old(b)@.len(),
            forall|k: int| from <= k < i ==> #[trigger] word_of(b@, *c, k) == v,
            forall|k: int|
                0 <= k < c.n && !(from <= k < i) ==> #[trigger] word_of(b@, *c, k) == word_of(
                    old(b)@,
                    *c,
                    k,
                ),
        decreases to - i,
    {
        let ghost mid = b@;
        put(b, c, i, v);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        i += 1;
    }
}

} // verus!
