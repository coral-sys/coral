//! **One word of a block**: its bytes, written by one copy of one, four or eight, and read back as
//! the core reads them (`decode_word`).
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, le_u32, le_u64, word_width, WordKind};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_four_bytes, lemma_two_halves};
use vstd::prelude::*;

verus! {

/// The word of kind `k` whose first byte is byte `at` of `b`.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes are what this crate is about
pub open spec fn word_at(b: Seq<u8>, at: int, k: WordKind) -> int {
    decode_word(k, b.subrange(at, at + word_width(k)))
}

/// `v` is a number that a word of kind `k` holds.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn fits(k: WordKindData, v: int) -> bool {
    match k {
        WordKindData::U8 => 0 <= v <= u8::MAX,
        WordKindData::U32 => 0 <= v <= u32::MAX,
        WordKindData::I32 => i32::MIN <= v <= i32::MAX,
        WordKindData::U64 => 0 <= v <= u64::MAX,
        WordKindData::I64 => i64::MIN <= v <= i64::MAX,
    }
}

/// `new` is `old` but for the `n` bytes from `at` on.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
pub(crate) open(crate) spec fn others_stay(old: Seq<u8>, new: Seq<u8>, at: int, n: int) -> bool {
    new.len() == old.len() && forall|j: int|
        0 <= j < old.len() && !(at <= j < at + n) ==> #[trigger] new[j] == old[j]
}

/// The bytes of `x` go to byte `at` on.
#[inline(always)]
fn put_four(b: &mut [u8], at: usize, x: u32)
    requires
        at + 4 <= old(b)@.len(),
    ensures
        others_stay(old(b)@, final(b)@, at as int, 4),
        le_u32(final(b)@.subrange(at as int, at + 4)) == x,
{
    let four: [u8; 4] = [x as u8, (x >> 8) as u8, (x >> 16) as u8, (x >> 24) as u8];
    proof {
        lemma_four_bytes(x);
    }
    let (_, rest) = b.split_at_mut(at);
    let (w, _) = rest.split_at_mut(4);
    w.copy_from_slice(&four);
}

/// See [`put_four`].
#[inline(always)]
fn put_eight(b: &mut [u8], at: usize, x: u64)
    requires
        at + 8 <= old(b)@.len(),
    ensures
        others_stay(old(b)@, final(b)@, at as int, 8),
        le_u64(final(b)@.subrange(at as int, at + 8)) == x,
{
    let (lo, hi) = (x as u32, (x >> 32) as u32);
    proof {
        lemma_two_halves(x);
        lemma_four_bytes(lo);
        lemma_four_bytes(hi);
    }
    let eight: [u8; 8] = [
        lo as u8,
        (lo >> 8) as u8,
        (lo >> 16) as u8,
        (lo >> 24) as u8,
        hi as u8,
        (hi >> 8) as u8,
        (hi >> 16) as u8,
        (hi >> 24) as u8,
    ];
    let (_, rest) = b.split_at_mut(at);
    let (w, _) = rest.split_at_mut(8);
    w.copy_from_slice(&eight);
    proof {
        let s = b@.subrange(at as int, at + 8);
        assert(s =~= eight@);
        assert(s.subrange(0, 4) =~= seq![eight@[0], eight@[1], eight@[2], eight@[3]]);
        assert(s.subrange(4, 8) =~= seq![eight@[4], eight@[5], eight@[6], eight@[7]]);
    }
}

/// `v` as an unsigned number of 64 bits, two's complement.
#[inline(always)]
fn unsigned(v: i64) -> (x: u64)
    ensures
        x == if v < 0 {
            v + 0x1_0000_0000_0000_0000
        } else {
            v as int
        },
{
    if v < 0 {
        u64::MAX - (-(v + 1)) as u64
    } else {
        v as u64
    }
}

/// **The word at byte `at` becomes `v`**, and no other byte changes (`others_stay`). A `u32` below
/// 2^31 that is put as an `I32` reads back as the same number.
#[inline(always)]
pub fn put_word(b: &mut [u8], at: usize, k: WordKindData, v: i64)
    requires
        fits(k, v as int),
        at + word_width(k.den()) <= old(b)@.len(),
    ensures
        final(b)@.len() == old(b)@.len(),
        forall|j: int|
            0 <= j < old(b)@.len() && !(at <= j < at + word_width(k.den()))
                ==> #[trigger] final(b)@[j] == old(b)@[j],
        word_at(final(b)@, at as int, k.den()) == v,
{
    match k {
        WordKindData::U64 | WordKindData::I64 => put_eight(b, at, unsigned(v)),
        WordKindData::U32 => put_four(b, at, v as u32),
        WordKindData::I32 => put_four(
            b,
            at,
            if v < 0 {
                u32::MAX - (-(v + 1)) as u32
            } else {
                v as u32
            },
        ),
        WordKindData::U8 => {
            b[at] = v as u8;
            assert(b@.subrange(at as int, at + 1)[0] == v);
        },
    }
}

/// A number of 32 bits is one of its own kind.
pub proof fn lemma_number_fits(b: Seq<u8>, at: int, k: WordKindData)
    requires
        (k is U32 || k is I32) && 0 <= at && at + 4 <= b.len(),
    ensures
        fits(k, word_at(b, at, k.den())),
{
    let w = b.subrange(at, at + 4);
    assert(w =~= b.subrange(at, at + word_width(k.den())));
    assert(w[0] as int + 256 * w[1] as int + 65536 * w[2] as int + 16777216 * w[3] as int == le_u32(
        w,
    ));
}

/// **The number of 32 bits at byte `at`**, unsigned or two's complement, as the core reads it.
#[inline(always)]
pub fn number_at(b: &[u8], at: usize, k: WordKindData) -> (v: i64)
    requires
        (k is U32 || k is I32) && at + 4 <= b@.len(),
    ensures
        v == word_at(b@, at as int, k.den()),
{
    // The four are cut out once, so their bounds are looked at once.
    let len = b.len();
    assert(at + 4 <= len);
    let w = vstd::slice::slice_subrange(b, at, at + 4);
    assert(w@ =~= b@.subrange(at as int, at + word_width(k.den())));
    let x = w[0] as i64 + 256 * w[1] as i64 + 65536 * w[2] as i64 + 16777216 * w[3] as i64;
    assert(x == le_u32(w@));
    match k {
        WordKindData::I32 => if x >= 2147483648 {
            x - 4294967296
        } else {
            x
        },
        _ => x,
    }
}

} // verus!
