//! Integer words in a leaf's number format: [`push_word`] appends one integer as a word of a given
//! kind, if the kind can hold it, and proves that the bytes decode to the same integer.
use coral_collections::short::ShortBytes;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::{lemma_u32_bytes, u32_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, le_u32, le_u64, word_width};
use vstd::prelude::*;

verus! {

/// The integers that a word of kind `k` can hold.
// verus-lint: allow(no-new-open-spec): the range of each kind, which admission's refusal names
pub open spec fn holds_int(k: WordKindData, w: int) -> bool {
    match k {
        WordKindData::U8 => 0 <= w <= 255,
        WordKindData::U32 => 0 <= w <= u32::MAX,
        WordKindData::I32 => i32::MIN <= w <= i32::MAX,
        WordKindData::U64 => 0 <= w <= u64::MAX,
        WordKindData::I64 => i64::MIN <= w <= i64::MAX,
    }
}

/// Appends the four little-endian bytes of `x`.
fn push_u32(out: &mut ShortBytes, x: u32)
    ensures
        final(out)@.len() == old(out)@.len() + 4,
        final(out)@.subrange(0, old(out)@.len() as int) == old(out)@,
        le_u32(final(out)@.subrange(old(out)@.len() as int, final(out)@.len() as int)) == x,
{
    out.push((x % 256) as u8);
    out.push((x / 256 % 256) as u8);
    out.push((x / 256 / 256 % 256) as u8);
    out.push((x / 256 / 256 / 256) as u8);
    proof {
        lemma_u32_bytes(x);
        assert(out@ =~= old(out)@ + u32_bytes(x));
        assert(out@.subrange(0, old(out)@.len() as int) =~= old(out)@);
        assert(out@.subrange(old(out)@.len() as int, out@.len() as int) =~= u32_bytes(x));
    }
}

/// Appends `w`, which a 32-bit word of kind `k` holds.
fn push_32(out: &mut ShortBytes, k: WordKindData, w: i128)
    requires
        k is U32 || k is I32,
        holds_int(k, w as int),
    ensures
        final(out)@.len() == old(out)@.len() + word_width(k.den()),
        final(out)@.subrange(0, old(out)@.len() as int) == old(out)@,
        decode_word(k.den(), final(out)@.subrange(old(out)@.len() as int, final(out)@.len() as int))
            == w,
{
    let x: u32 = if w < 0 {
        (w + 4294967296) as u32
    } else {
        w as u32
    };
    push_u32(out, x);
}

/// Appends the eight little-endian bytes of `v`.
fn push_u64(out: &mut ShortBytes, v: u64)
    ensures
        final(out)@.len() == old(out)@.len() + 8,
        final(out)@.subrange(0, old(out)@.len() as int) == old(out)@,
        le_u64(final(out)@.subrange(old(out)@.len() as int, final(out)@.len() as int)) == v,
{
    let ghost n = out@.len();
    let lo = (v % 4294967296) as u32;
    let hi = (v / 4294967296) as u32;
    push_u32(out, lo);
    let ghost mid = out@;
    push_u32(out, hi);
    proof {
        let s = out@.subrange(n as int, out@.len() as int);
        assert(out@.subrange(0, n as int) =~= mid.subrange(0, n as int));
        assert(s.subrange(0, 4) =~= mid.subrange(n as int, n + 4int));
        assert(s.subrange(4, 8) =~= out@.subrange(n + 4int, out@.len() as int));
        assert(v == 4294967296 * (v / 4294967296) + v % 4294967296);
    }
}

/// Appends `w`, which a 64-bit word of kind `k` holds.
fn push_64(out: &mut ShortBytes, k: WordKindData, w: i128)
    requires
        k is U64 || k is I64,
        holds_int(k, w as int),
    ensures
        final(out)@.len() == old(out)@.len() + word_width(k.den()),
        final(out)@.subrange(0, old(out)@.len() as int) == old(out)@,
        decode_word(k.den(), final(out)@.subrange(old(out)@.len() as int, final(out)@.len() as int))
            == w,
{
    let v: u64 = if w < 0 {
        (w + 18446744073709551616) as u64
    } else {
        w as u64
    };
    push_u64(out, v);
}

/// **Appends the integer `w` as one word of kind `k`**, if the kind can hold it (`ok`); otherwise
/// it appends nothing. The appended bytes decode to `w`.
#[allow(clippy::manual_range_contains, reason = "Verus has no specification for RangeInclusive::contains")]
pub fn push_word(out: &mut ShortBytes, k: WordKindData, w: i128) -> (ok: bool)
    ensures
        ok == holds_int(k, w as int),
        ok ==> {
            &&& final(out)@.len() == old(out)@.len() + word_width(k.den())
            &&& final(out)@.subrange(0, old(out)@.len() as int) == old(out)@
            &&& decode_word(
                k.den(),
                final(out)@.subrange(old(out)@.len() as int, final(out)@.len() as int),
            ) == w
        },
        !ok ==> final(out)@ == old(out)@,
{
    let fits = match k {
        WordKindData::U8 => 0 <= w && w <= 255,
        WordKindData::U32 => 0 <= w && w <= u32::MAX as i128,
        WordKindData::I32 => i32::MIN as i128 <= w && w <= i32::MAX as i128,
        WordKindData::U64 => 0 <= w && w <= u64::MAX as i128,
        WordKindData::I64 => i64::MIN as i128 <= w && w <= i64::MAX as i128,
    };
    if !fits {
        return false;
    }
    match k {
        WordKindData::U8 => {
            let ghost n = out@.len();
            out.push(w as u8);
            proof {
                assert(out@.subrange(0, n as int) =~= old(out)@);
                assert(out@.subrange(n as int, out@.len() as int) =~= seq![w as u8]);
            }
        },
        WordKindData::U32 | WordKindData::I32 => push_32(out, k, w),
        WordKindData::U64 | WordKindData::I64 => push_64(out, k, w),
    }
    true
}

} // verus!
