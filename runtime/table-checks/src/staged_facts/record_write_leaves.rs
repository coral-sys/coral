//! **One word of a record's inbox block**: whether a word of its kind holds a number
//! (`fits_word_kind`), and a written number (`word_put`, written by `word::put_word`), which reads
//! back as that number (`word::word_at`). A number that its word cannot hold, or a word past the
//! block's end, is refused by name, and nothing is written.
use super::record_writer::WriteFault;
use coral_plan_ir::data::kind_width;
use coral_spec::model::value::WordKindData;
use coral_plan_input_tables::word::put_word;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::word::{fits, word_at};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use vstd::prelude::*;

verus! {

/// Whether a word of kind `kind` holds `v`.
#[allow(clippy::manual_range_contains, reason = "Verus has no specification for RangeInclusive::contains")]
pub fn fits_word_kind(kind: WordKindData, v: i64) -> (r: bool)
    ensures
        r == fits(kind, v as int),
{
    match kind {
        WordKindData::U8 => 0 <= v && v <= u8::MAX as i64,
        WordKindData::U32 => 0 <= v && v <= u32::MAX as i64,
        WordKindData::I32 => i32::MIN as i64 <= v && v <= i32::MAX as i64,
        WordKindData::U64 => 0 <= v,
        WordKindData::I64 => true,
    }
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
    &&& 0 <= at && at + word_width(kind.den()) <= after.len() && after.len() == before.len()
    &&& forall|b: int|
        0 <= b < after.len() && !(at <= b < at + word_width(kind.den())) ==> #[trigger] after[b]
            == before[b]
    &&& word_at(after, at, kind.den()) == v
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
        r is Ok ==> word_put(old(block)@, final(block)@, at as int, kind, v as int) && fits(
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
    proof {
        reveal(word_put);
    }
    Ok(())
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
