//! **An integer is one number for a contract and for a program.** A contract reads the bytes of an
//! element by a codec, and a program has them as an integer of its type. For a format of whole
//! numbers the two are the same where the codec reads a word as the core does, which is the plan's
//! own word for it (`coral_plan_ir`'s `decodes_word`): it is proved of each integer format of the
//! library that a plan is opened with (`lemma_format_of` there).
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, readings::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::{is_known, real_of};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::memory::{decode_word, le_u32, le_u64, WordKind},
    model::eval::{CodecId, Scalar},
};
use vstd::prelude::*;

verus! {

/// The word that an array of integers of type `e` has for a contract; none for a u16, which holds
/// the bits of floats alone, and for a truth value. A byte is a word by itself: what stands in it,
/// for example two codes of 4 bits, the operator that reads it says.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each port's and output's proof names
pub open spec fn word_in(e: Element) -> Option<WordKind> {
    match e {
        Element::I32 => Some(WordKind::I32),
        Element::U32 => Some(WordKind::U32),
        Element::I64 => Some(WordKind::I64),
        Element::U8 => Some(WordKind::U8),
        _ => None,
    }
}

/// **Elements of type `e` are numbers to a contract, and those that a program has**: floats, which
/// both read by one codec, or integers whose codec reads the word that they are.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each port's and output's proof names
pub open spec fn has_numbers(rd: ByteReading, e: Element) -> bool {
    float_format(e) || (word_in(e) matches Some(k) && decodes_word(rd.codecs, (rd.codec)(e), k))
}

/// Four bytes are one number for a contract and for a program.
proof fn lemma_four_bytes(bs: Seq<u8>)
    requires
        bs.len() == 4,
    ensures
        little_endian(bs) == le_u32(bs),
        0 <= le_u32(bs) < 0x1_0000_0000,
{
    reveal_with_fuel(little_endian, 5);
    let (a, b, c) = (
        bs.drop_first(),
        bs.drop_first().drop_first(),
        bs.drop_first().drop_first().drop_first(),
    );
    assert(a[0] == bs[1] && b[0] == bs[2] && c[0] == bs[3]);
    assert(c.drop_first().len() == 0);
}

/// Eight bytes too.
pub(crate) proof fn lemma_eight_bytes(bs: Seq<u8>)
    requires
        bs.len() == 8,
    ensures
        little_endian(bs) == le_u64(bs),
        0 <= le_u64(bs) < 0x1_0000_0000_0000_0000,
{
    let (low, high) = (bs.subrange(0, 4), bs.subrange(4, 8));
    lemma_four_bytes(low);
    lemma_four_bytes(high);
    let (a, b, c) = (
        bs.drop_first(),
        bs.drop_first().drop_first(),
        bs.drop_first().drop_first().drop_first(),
    );
    assert(c.drop_first() =~= high);
    assert(little_endian(bs) == bs[0] + 256 * little_endian(a));
    assert(little_endian(a) == bs[1] + 256 * little_endian(b));
    assert(little_endian(b) == bs[2] + 256 * little_endian(c));
    assert(little_endian(c) == bs[3] + 256 * little_endian(high));
}

/// **A contract's word is the program's element**: the same bytes are the same integer.
pub proof fn lemma_word_is_element(rd: ByteReading, e: Element, k: WordKind, bs: Seq<u8>)
    requires
        word_in(e) == Some(k),
        bs.len() == width(e),
    ensures
        element_of(rd, e, bs) == HloNum::Int(decode_word(k, bs)),
{
    if e == Element::I64 {
        lemma_eight_bytes(bs);
    } else if e == Element::U8 {
        reveal_with_fuel(little_endian, 2);
        assert(bs.drop_first().len() == 0);
    } else {
        lemma_four_bytes(bs);
    }
}

/// The number of a 64-bit whole number that lies as two of 32 bits, the low one first: the low
/// one's, where the high one is 0 and the number lies between the two bounds, and else none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a port's proof names
pub open spec fn number_of_halves((low, high): (HloNum, HloNum), least: int, most: int) -> Scalar {
    if high == HloNum::Int(0) {
        number_within(low, least, most)
    } else {
        Scalar::NonFinite
    }
}

/// **A 64-bit number within bounds may lie as two 32-bit ones**, if the bounds are none below 0 and
/// fit in 31 bits: for all eight bytes the contract's number is that of the two halves. So a
/// program takes the low half alone. Above those bounds it is false: the high half then counts, or
/// the low one has a sign of its own.
pub proof fn lemma_within_by_halves(
    rd: ByteReading,
    c: CodecId,
    (least, most): (int, int),
    b: Seq<u8>,
)
    requires
        reads_by(rd, c, CellReading::Within(least, most)),
        0 <= least && most < 0x8000_0000,
        b.len() == 8,
    ensures
        (rd.codecs.decode)(c, 0, seq![b]) == number_of_halves(
            (
                element_of(rd, Element::I32, b.subrange(0, 4)),
                element_of(rd, Element::I32, b.subrange(4, 8)),
            ),
            least,
            most,
        ),
{
    reveal(reads_by);
    let (r, one) = (CellReading::Within(least, most), seq![b]);
    assert(one.len() == r.cells().len() && one[0].len() == width(r.cells()[0]));
    assert((rd.codecs.decode)(c, 0, one) == number_within(
        element_of(rd, Element::I64, b),
        least,
        most,
    ));
    lemma_eight_bytes(b);
    lemma_four_bytes(b.subrange(0, 4));
    lemma_four_bytes(b.subrange(4, 8));
}

/// The neighbours, for the bounds of V4's table of experts: 255 and 256; 5 with a high half of 1; a
/// high half of -1; and a low half whose highest bit is 1.
proof fn halves_and_their_neighbours()
    ensures
        ({
            let n = |low: int, high: int|
                number_of_halves((HloNum::Int(low), HloNum::Int(high)), 0, 255);
            &&& n(255, 0) == Scalar::Finite(255real) && n(256, 0) is NonFinite
            &&& n(5, 0) == Scalar::Finite(5real) && n(5, 1) is NonFinite
            &&& n(5, -1) is NonFinite && n(-0x8000_0000, 0) is NonFinite
        }),
{
}

/// **What a contract reads as a number the program knows, and as the same one.** `float_of` is the
/// contract's reading, whatever the codec is one of.
pub proof fn lemma_known_number(rd: ByteReading, e: Element, bs: Seq<u8>)
    requires
        has_numbers(rd, e),
        bs.len() == width(e),
        float_of(rd, e, bs) is Real,
    ensures
        is_known(e, element_of(rd, e, bs)),
        float_of(rd, e, bs) == HloNum::Real(real_of(element_of(rd, e, bs))),
{
    if !float_format(e) {
        let k = word_in(e)->0;
        lemma_word_is_element(rd, e, k, bs);
        reveal(decodes_word);
        assert((rd.codecs.decode)((rd.codec)(e), 0, seq![bs]) is Finite);
    }
}

/// **Bytes that hold a number of the program are that number to a contract.**
pub proof fn lemma_number_held(rd: ByteReading, e: Element, n: HloNum, bs: Seq<u8>)
    requires
        has_numbers(rd, e),
        bs.len() == width(e),
        is_known(e, n),
        holds_element(rd, e, n, bs),
    ensures
        float_of(rd, e, bs) == HloNum::Real(real_of(n)),
{
    if !float_format(e) {
        let k = word_in(e)->0;
        lemma_word_is_element(rd, e, k, bs);
        reveal(decodes_word);
        assert((rd.codecs.decode)((rd.codec)(e), 0, seq![bs]) is Finite);
    }
}

} // verus!
