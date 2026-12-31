//! **One word of a record's inbox block**: which numbers a word of each kind holds
//! (`in_word_kind`), and the bytes of a written number (`word_put`), which read back as that number
//! (`lemma_word_reads`). A number that its word cannot hold, or a word past the block's end, is
//! refused by name, and nothing is written.
use super::record_writer::WriteFault;
use coral_plan_ir::data::kind_width;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, le_u32, word_width};
use vstd::prelude::*;

verus! {

/// The whole numbers that a word of kind `kind` holds.
#[verifier::opaque]
pub open spec fn in_word_kind(kind: WordKindData, v: int) -> bool {
    match kind {
        WordKindData::U8 => 0 <= v <= u8::MAX,
        WordKindData::U32 => 0 <= v <= u32::MAX,
        WordKindData::I32 => i32::MIN <= v <= i32::MAX,
        WordKindData::U64 => 0 <= v <= u64::MAX,
        WordKindData::I64 => i64::MIN <= v <= i64::MAX,
    }
}

/// Whether a word of kind `kind` holds `v`.
#[allow(clippy::manual_range_contains, reason = "Verus has no specification for RangeInclusive::contains")]
pub fn fits_word_kind(kind: WordKindData, v: i64) -> (r: bool)
    ensures
        r == in_word_kind(kind, v as int),
{
    proof {
        reveal(in_word_kind);
    }
    match kind {
        WordKindData::U8 => 0 <= v && v <= u8::MAX as i64,
        WordKindData::U32 => 0 <= v && v <= u32::MAX as i64,
        WordKindData::I32 => i32::MIN as i64 <= v && v <= i32::MAX as i64,
        WordKindData::U64 => 0 <= v,
        WordKindData::I64 => true,
    }
}

/// Byte `i` of the whole number `n`, counted from the lowest.
spec fn low_byte(n: int, i: nat) -> u8
    decreases i,
{
    if i == 0 {
        (n % 256) as u8
    } else {
        low_byte(n / 256, (i - 1) as nat)
    }
}

/// Byte `i` of number `v` as it stands in a word. A number below 0 is stored as `v + 2^64`.
pub(super) closed spec fn byte_of(v: int, i: nat) -> u8 {
    low_byte(
        if v < 0 {
            v + 0x1_0000_0000_0000_0000
        } else {
            v
        },
        i,
    )
}

/// Byte `b` belongs to the word of kind `kind` at byte `at`.
// verus-lint: allow(no-new-open-spec): two bounds
pub(super) open spec fn in_block(at: int, kind: WordKindData, b: int) -> bool {
    at <= b < at + word_width(kind.den())
}

/// **`after` is `before` with number `v` as the word of kind `kind` at byte `at`, and nothing
/// else.**
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills; what a table's writer proves rests on it
#[verifier::opaque]
pub(super) open spec fn word_put(
    before: Seq<u8>,
    after: Seq<u8>,
    at: int,
    kind: WordKindData,
    v: int,
) -> bool {
    &&& after.len() == before.len() && 0 <= at && at + word_width(kind.den()) <= after.len()
    &&& forall|b: int| #[trigger] in_block(at, kind, b) ==> after[b] == byte_of(v, (b - at) as nat)
    &&& forall|b: int|
        0 <= b < after.len() && !in_block(at, kind, b) ==> #[trigger] after[b] == before[b]
}

/// Writes `v` as a little-endian word of kind `kind` at byte `at`, inside the block.
fn put_word(block: &mut [u8], at: usize, kind: WordKindData, v: i64)
    requires
        in_word_kind(kind, v as int),
        at + word_width(kind.den()) <= old(block)@.len(),
    ensures
        final(block)@.len() == old(block)@.len(),
        word_put(old(block)@, final(block)@, at as int, kind, v as int),
{
    let mut left: u64 = if v < 0 {
        (v as i128 + 0x1_0000_0000_0000_0000) as u64
    } else {
        v as u64
    };
    let width = kind_width(&kind) as usize;
    let mut i: usize = 0;
    let ghost whole = left as int;
    while i < width
        invariant
            i <= width,
            width == word_width(kind.den()),
            at + width <= block@.len(),
            block@.len() == old(block)@.len(),
            forall|k: nat| #[trigger] low_byte(left as int, k) == low_byte(whole, (i + k) as nat),
            forall|b: int|
                at <= b < at + i ==> #[trigger] block@[b] == low_byte(whole, (b - at) as nat),
            forall|b: int|
                0 <= b < block@.len() && !(at <= b < at + i) ==> #[trigger] block@[b] == old(
                    block,
                )@[b],
        decreases width - i,
    {
        let ghost was = left as int;
        assert((*block).len() == block@.len());
        block[at + i] = (left % 256) as u8;
        proof {
            assert(low_byte(was, 0) == low_byte(whole, (i + 0) as nat));
        }
        left /= 256;
        proof {
            assert forall|k: nat| #[trigger]
                low_byte(left as int, k) == low_byte(whole, (i + 1 + k) as nat) by {
                assert(low_byte(was, (k + 1) as nat) == low_byte(was / 256, k));
                assert(low_byte(was, (k + 1) as nat) == low_byte(whole, (i + (k + 1)) as nat));
            }
        }
        i += 1;
    }
    proof {
        reveal(word_put);
    }
}

/// **Writes `v` as a word of kind `kind`** at byte `at` of `block`, a record's whole block. It
/// refuses, and writes nothing, if the word cannot hold the number or does not end inside the
/// block.
pub(super) fn write_word(block: &mut [u8], at: usize, kind: WordKindData, v: i64) -> (r: Result<
    (),
    WriteFault,
>)
    ensures
        final(block)@.len() == old(block)@.len(),
        r is Ok ==> word_put(old(block)@, final(block)@, at as int, kind, v as int) && in_word_kind(
            kind,
            v as int,
        ),
        r is Err ==> final(block)@ == old(block)@,
{
    let fits = fits_word_kind(kind, v);
    if !fits {
        return Err(WriteFault::Word { at });
    }
    if at > block.len() || block.len() - at < kind_width(&kind) as usize {
        return Err(WriteFault::Outside { at });
    }
    put_word(block, at, kind, v);
    Ok(())
}

/// If each number of `x` is 256 times the next one plus a byte of `s`, the four bytes read as the
/// first number modulo 2^32.
// verus-lint: allow(bytes): the bytes of one word
proof fn lemma_half_sum(s: Seq<u8>, x: Seq<int>, low: int, high: int)
    requires
        s.len() == 4 && x.len() == 5,
        x[0] == 256 * x[1] + s[0] && x[1] == 256 * x[2] + s[1],
        x[2] == 256 * x[3] + s[2] && x[3] == 256 * x[4] + s[3],
        x[0] == low + 0x1_0000_0000 * high && 0 <= low < 0x1_0000_0000,
    ensures
        le_u32(s) == low,
{
    assert(x[0] == le_u32(s) + 0x1_0000_0000 * x[4]);
    assert(0 <= le_u32(s) < 0x1_0000_0000);
}

/// Four bytes of `w` that are the lowest four of `n` read as `n` modulo 2^32.
// verus-lint: allow(bytes): the bytes of one word
proof fn lemma_half_reads(w: Seq<u8>, from: int, n: int)
    requires
        0 <= n && 0 <= from && from + 4 <= w.len(),
        w[from] == low_byte(n, 0) && w[from + 1] == low_byte(n, 1) && w[from + 2] == low_byte(n, 2)
            && w[from + 3] == low_byte(n, 3),
    ensures
        le_u32(w.subrange(from, from + 4)) == n % 0x1_0000_0000,
{
    let (a, b, c) = (n / 256, n / 256 / 256, n / 256 / 256 / 256);
    assert(low_byte(n, 1) == low_byte(a, 0));
    assert(low_byte(n, 2) == low_byte(a, 1) && low_byte(a, 1) == low_byte(b, 0));
    assert(low_byte(n, 3) == low_byte(a, 2) && low_byte(a, 2) == low_byte(b, 1) && low_byte(b, 1)
        == low_byte(c, 0));
    lemma_half_sum(
        w.subrange(from, from + 4),
        seq![n, a, b, c, c / 256],
        n % 0x1_0000_0000,
        n / 0x1_0000_0000,
    );
}

/// The upper four bytes of a word of eight are the lowest four of `n / 2^32`.
// verus-lint: allow(bytes): the bytes of one word
proof fn lemma_upper_bytes(w: Seq<u8>, n: int)
    requires
        0 <= n && w.len() == 8,
        w[4] == low_byte(n, 4) && w[5] == low_byte(n, 5) && w[6] == low_byte(n, 6) && w[7]
            == low_byte(n, 7),
    ensures
        w[4] == low_byte(n / 0x1_0000_0000, 0) && w[5] == low_byte(n / 0x1_0000_0000, 1),
        w[6] == low_byte(n / 0x1_0000_0000, 2) && w[7] == low_byte(n / 0x1_0000_0000, 3),
{
    let (a, b, c) = (n / 256, n / 256 / 256, n / 256 / 256 / 256);
    assert(c / 256 == n / 0x1_0000_0000);
    assert(low_byte(n, 4) == low_byte(a, 3) && low_byte(a, 3) == low_byte(b, 2) && low_byte(b, 2)
        == low_byte(c, 1));
    assert(low_byte(n, 5) == low_byte(a, 4) && low_byte(a, 4) == low_byte(b, 3) && low_byte(b, 3)
        == low_byte(c, 2));
    assert(low_byte(n, 6) == low_byte(a, 5) && low_byte(a, 5) == low_byte(b, 4) && low_byte(b, 4)
        == low_byte(c, 3));
    assert(low_byte(n, 7) == low_byte(a, 6) && low_byte(a, 6) == low_byte(b, 5) && low_byte(b, 5)
        == low_byte(c, 4));
}

/// **A word that was written reads back as its number**, by the core's own reading of its bytes.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_word_reads(
    before: Seq<u8>,
    after: Seq<u8>,
    at: int,
    kind: WordKindData,
    v: int,
)
    requires
        word_put(before, after, at, kind, v) && in_word_kind(kind, v),
    ensures
        decode_word(kind.den(), after.subrange(at, at + word_width(kind.den()))) == v,
{
    hide(le_u32);
    reveal(word_put);
    reveal(in_word_kind);
    let width = word_width(kind.den()) as int;
    let w = after.subrange(at, at + width);
    let n = if v < 0 {
        v + 0x1_0000_0000_0000_0000
    } else {
        v
    };
    assert forall|i: int| 0 <= i < width implies #[trigger] w[i] == low_byte(n, i as nat) by {
        assert(in_block(at, kind, at + i));
    }
    if width > 1 {
        lemma_half_reads(w, 0, n);
        if width == 4 {
            assert(w.subrange(0, 4) =~= w);
        } else {
            lemma_upper_bytes(w, n);
            lemma_half_reads(w, 4, n / 0x1_0000_0000);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{fits_word_kind, write_word};
    use crate::staged_facts::record_writer::WriteFault;
    use coral_spec::model::value::WordKindData::{I32, I64, U32, U64, U8};

    /// Control: a number one past either end of what its word holds is refused at its byte, never
    /// cut to fit the word.
    #[test]
    fn a_number_past_its_word_is_refused_at_its_byte() {
        let (i32_low, i32_top, u32_top) = (
            i64::from(i32::MIN),
            i64::from(i32::MAX),
            i64::from(u32::MAX),
        );
        for (kind, low, top) in [(U8, 0, 255), (U32, 0, u32_top), (I32, i32_low, i32_top)] {
            assert!(fits_word_kind(kind, low) && fits_word_kind(kind, top));
            assert!(!fits_word_kind(kind, low - 1) && !fits_word_kind(kind, top + 1));
        }
        assert!(
            fits_word_kind(U64, 0) && fits_word_kind(U64, i64::MAX) && !fits_word_kind(U64, -1)
        );
        assert!(fits_word_kind(I64, i64::MIN) && fits_word_kind(I64, i64::MAX));
        let mut block = [9u8; 8];
        for (x, r) in [
            (i32_top, Ok(())),
            (i32_low, Ok(())),
            (i32_top + 1, Err(4)),
            (i32_low - 1, Err(4)),
        ] {
            assert_eq!(
                write_word(&mut block, 4, I32, x),
                r.map_err(|at| WriteFault::Word { at })
            );
        }
        assert_eq!(block, [9, 9, 9, 9, 0, 0, 0, 128]);
    }

    #[test]
    fn a_word_past_the_block_is_refused_and_nothing_is_written() {
        let mut block = [9u8; 10];
        for at in [7, 10, 11, usize::MAX] {
            assert_eq!(
                write_word(&mut block, at, I32, 1),
                Err(WriteFault::Outside { at })
            );
        }
        assert_eq!(block, [9; 10]);
        assert_eq!(write_word(&mut block, 6, I32, -2), Ok(()));
        assert_eq!(block, [9, 9, 9, 9, 9, 9, 254, 255, 255, 255]);
    }
}
