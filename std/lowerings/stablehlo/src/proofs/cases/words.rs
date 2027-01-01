//! **What is asked of a codec of whole numbers** ([`crate::proofs::words`], `has_numbers`): a table
//! that reads words as the core does has it, and one that reads an `i64` otherwise is refused.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::words::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
use vstd::prelude::*;

verus! {

/// A table in which codec 0 reads its bytes as the whole number that `read` says.
// verus-lint: allow(bytes): a codec is what says which number bytes are
spec fn table_of(read: spec_fn(Seq<u8>) -> int) -> ByteReading {
    ByteReading {
        codecs: CodecEnv {
            decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>|
                Scalar::Finite(read(cells[0]) as real),
            float: ISet::empty(),
        },
        codec: |e: Element| CodecId(0),
        kernels: arbitrary(),
    }
}

/// **A codec that reads a word as the core does has the program's numbers**, of each of the three
/// types.
proof fn words_as_the_core_has_them(e: Element)
    requires
        word_in(e) is Some,
    ensures
        has_numbers(table_of(|b: Seq<u8>| decode_word(word_in(e)->0, b)), e),
{
    reveal(decodes_word);
}

/// **One that reads an `i64` as a number without a sign is refused**: eight bytes of 255 are -1 to
/// the program, and to it they are not.
proof fn an_i64_without_its_sign_is_refused()
    ensures
        !has_numbers(table_of(|b: Seq<u8>| le_u64(b)), Element::I64),
{
    let read = |b: Seq<u8>| le_u64(b);
    let (rd, all) = (table_of(read), Seq::new(8, |k: int| 255u8));
    if has_numbers(rd, Element::I64) {
        reveal(decodes_word);
        assert((rd.codecs.decode)((rd.codec)(Element::I64), 0, seq![all]) == Scalar::Finite(
            decode_word(WordKind::I64, all) as real,
        ));
        assert(seq![all][0] == all);
        assert(le_u64(all) == 0xFFFF_FFFF_FFFF_FFFF);
        assert(false);
    }
}

} // verus!
