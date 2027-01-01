//! **How a number format is read**: which elements of a program its cells are, and what number they
//! stand for ([`CellReading`]). A plain format has one cell, an element whose own number it is.
//! A number kept in 8 bits has two bytes, its code and the scale of its block, and both are whole
//! numbers for a program: it works the number out (`code_number`, `power_named`).
//!
//! **What is no number** (a code without one, a scale of all ones, an integer out of its bounds)
//! leaves the item without inputs, by the core's own word (`item_inputs`), so nothing is asked of a
//! program there.
//!
//! What is proved, a format each (`coral-backend-compiled-texts`, readings.rs): the codec of the
//! linked library reads the bytes of the cells as this number (`reads_by`).
//!
//! **A weight's code may be a chip's own 8-bit float** (`Weighed`). Then its number is the one that
//! the format's codec reads in its byte, as for every float element, and that a chip's element is
//! that number is believed, as of bf16 and f32.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::compose::formats::names_format;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*};
#[cfg(verus_keep_ghost)]
use coral_math::field::pow2_real;
use coral_graph_ir::plugin::text::same_text;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::scalar_mul;
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, Scalar};
use vstd::prelude::*;

verus! {

/// How a number format is read.
pub ghost enum CellReading {
    /// One element of this type: its own number.
    Own(Element),
    /// One byte `b`: the power of two `2^(b - 127)`, and no number at 255.
    Power,
    /// One byte that is an E4M3 code: its number, and none where all bits below the sign are 1.
    Code,
    /// One byte: itself.
    Byte,
    /// One byte: itself if it is within these bounds, both included, and else no number.
    ByteWithin(int, int),
    /// One i64: itself if it is within these bounds, both included, and else no number.
    Within(int, int),
    /// A byte that is an E4M3 code, and one that names the scale of its block: their exact product.
    Scaled,
    /// A code that is an f8E4M3FN element, and the scale of its block, an f32: their exact product.
    Weighed,
}

/// The number that an element is by itself.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn own_number(x: HloNum) -> Scalar {
    match x {
        HloNum::Int(n) => Scalar::Finite(n as real),
        HloNum::Real(r) => Scalar::Finite(r),
        _ => Scalar::NonFinite,
    }
}

/// The power of two that a byte names.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn power_named(x: HloNum) -> Scalar {
    match x {
        HloNum::Int(b) => if 0 <= b < 255 {
            Scalar::Finite(pow2_real(b - 127))
        } else {
            Scalar::NonFinite
        },
        _ => Scalar::NonFinite,
    }
}

/// The integer, if it is within these bounds.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn number_within(x: HloNum, least: int, most: int) -> Scalar {
    match x {
        HloNum::Int(n) => if least <= n <= most {
            Scalar::Finite(n as real)
        } else {
            Scalar::NonFinite
        },
        _ => Scalar::NonFinite,
    }
}

/// The size of the number that the low seven bits `k` of an E4M3 code stand for. In whole numbers
/// it is 2^-9 times `k % 8` where `k / 8` is 0, and else times `(8 + k % 8) 2^(k / 8 - 1)`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn code_size(k: int) -> real {
    if k / 8 == 0 {
        (k % 8) as real * pow2_real(-9)
    } else {
        (8 + k % 8) as real * pow2_real(k / 8 - 10)
    }
}

/// The number of an E4M3 code: its highest bit is the sign, and all ones below it are no number.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn code_number(x: HloNum) -> Scalar {
    match x {
        HloNum::Int(c) => if c % 128 == 127 {
            Scalar::NonFinite
        } else if c >= 128 {
            Scalar::Finite(-code_size(c % 128))
        } else {
            Scalar::Finite(code_size(c))
        },
        _ => Scalar::NonFinite,
    }
}

impl CellReading {
    /// The elements that the cells are, in the order of the format's cells.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn cells(self) -> Seq<Element> {
        match self {
            CellReading::Own(e) => seq![e],
            CellReading::Power
            | CellReading::Code
            | CellReading::Byte
            | CellReading::ByteWithin(..) => seq![Element::U8],
            CellReading::Within(..) => seq![Element::I64],
            CellReading::Scaled => seq![Element::U8, Element::U8],
            CellReading::Weighed => seq![Element::F8E4M3Fn, Element::F32],
        }
    }

    /// **The number that these elements stand for**, or that they are none.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn number(self, xs: Seq<HloNum>) -> Scalar {
        match self {
            CellReading::Own(_) | CellReading::Byte => own_number(xs[0]),
            CellReading::Power => power_named(xs[0]),
            CellReading::Code => code_number(xs[0]),
            CellReading::ByteWithin(least, most)
            | CellReading::Within(least, most) => number_within(xs[0], least, most),
            CellReading::Scaled => scalar_mul(code_number(xs[0]), power_named(xs[1])),
            CellReading::Weighed => scalar_mul(own_number(xs[0]), own_number(xs[1])),
        }
    }
}

/// The two words of a format with bounds: the least number and the greatest. One word, or a least
/// above the greatest, are no bounds.
// verus-lint: allow(no-new-open-spec): the names are a part of a statement, which a reader has to see
pub open spec fn are_bounds(words: Seq<nat>, least: int, most: int) -> bool {
    words.len() == 2 && least == words[0] && most == words[1] && words[0] <= words[1]
}

/// **The codec named `id`, with these words, is read so.**
// verus-lint: allow(no-new-open-spec): the names are a part of a statement, which a reader has to see
pub open spec fn names_reading(id: Seq<char>, words: Seq<nat>, r: CellReading) -> bool {
    match r {
        CellReading::Own(e) => names_format(id, e),
        CellReading::Power => id == "coral/ue8m0"@,
        CellReading::Code => id == "coral/fp8-e4m3"@,
        CellReading::Byte => id == "coral/u8"@,
        CellReading::ByteWithin(least, most) => id == "coral/u8-within"@ && are_bounds(
            words,
            least,
            most,
        ),
        CellReading::Within(least, most) => id == "coral/i64-within"@ && are_bounds(
            words,
            least,
            most,
        ),
        CellReading::Scaled => id == "coral/fp8-e4m3-blk"@ && words == seq![1nat],
        CellReading::Weighed => id == "coral/fp8-e4m3-blk"@ && words == seq![0nat],
    }
}

/// **Codec `c` reads its cells so**: whatever bytes are in them, a cell of the width of its element
/// each, the number for the contract is the one that the program's elements stand for.
#[verifier::opaque]
pub open spec fn reads_by(rd: ByteReading, c: CodecId, r: CellReading) -> bool {
    forall|bytes: Seq<Seq<u8>>|
        bytes.len() == r.cells().len() && (forall|k: int|
            0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(r.cells()[k]))
            ==> #[trigger] (rd.codecs.decode)(c, 0, bytes) == r.number(
            Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
        )
}

/// Where codec `c` gives a number for its cells, it is the one that the program's elements stand
/// for. Weaker than [`reads_by`], and all that what a program takes needs: nothing is asked of it
/// for an item without a number.
#[verifier::opaque]
pub open spec fn numbers_by(rd: ByteReading, c: CodecId, r: CellReading) -> bool {
    forall|bytes: Seq<Seq<u8>>|
        bytes.len() == r.cells().len() && (forall|k: int|
            0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(r.cells()[k])) && (
        #[trigger] (rd.codecs.decode)(c, 0, bytes)) is Finite ==> (rd.codecs.decode)(c, 0, bytes)
            == r.number(Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])))
}

/// A codec that reads its cells so gives these numbers.
pub proof fn lemma_numbers_by(rd: ByteReading, c: CodecId, r: CellReading)
    requires
        reads_by(rd, c, r),
    ensures
        numbers_by(rd, c, r),
{
    reveal(reads_by);
    reveal(numbers_by);
}

/// The row is of a weight's numbers: a code and the scale of its block, an f32.
// verus-lint: allow(no-new-open-spec): the names are a part of a statement, which a reader has to see
pub open spec fn is_weight_row(row: RegisteredSpecWire) -> bool {
    names_reading(row.id@, attr_words(row.attributes@), CellReading::Weighed)
}

/// The reading makes a number of the value of one whole number.
// verus-lint: allow(no-new-open-spec): the names are a part of a statement, which a reader has to see
pub open spec fn is_of_a_value(r: CellReading) -> bool {
    r is Power || r is Code || r is ByteWithin || r is Within
}

/// **The row is of numbers that are made of a whole number's value**, and `r` is how: a code or a
/// scale that is kept by itself, or a number between the two bounds that the row's own words say.
// verus-lint: allow(no-new-open-spec): the names are a part of a statement, which a reader has to see
pub open spec fn is_value_row(row: RegisteredSpecWire, r: CellReading) -> bool {
    &&& is_of_a_value(r)
    &&& names_reading(row.id@, attr_words(row.attributes@), r)
}

/// The bounds that the row's words say, if it has two and the first is not above the second.
fn two_bounds(row: &RegisteredSpecWire) -> (r: Option<(u64, u64)>)
    ensures
        match r {
            Some((least, most)) => are_bounds(
                attr_words(row.attributes@),
                least as int,
                most as int,
            ),
            None => forall|least: int, most: int|
                !are_bounds(attr_words(row.attributes@), least, most),
        },
{
    if row.attributes.len() == 2 && row.attributes[0] <= row.attributes[1] {
        Some((row.attributes[0], row.attributes[1]))
    } else {
        None
    }
}

/// **The bounds of a row of bytes that are numbers between two bounds**, and none of any other row:
/// whoever reads a port by it refuses a row that has one word, or bounds the wrong way round.
#[must_use]
pub fn byte_bounds(row: &RegisteredSpecWire) -> (r: Option<(u64, u64)>)
    ensures
        match r {
            Some((least, most)) => is_value_row(
                *row,
                CellReading::ByteWithin(least as int, most as int),
            ),
            None => forall|least: int, most: int|
                !#[trigger] is_value_row(*row, CellReading::ByteWithin(least, most)),
        },
{
    if same_text(row.id.as_str(), "coral/u8-within") {
        two_bounds(row)
    } else {
        None
    }
}

/// The same of a row of 64-bit whole numbers.
#[must_use]
pub fn word_bounds(row: &RegisteredSpecWire) -> (r: Option<(u64, u64)>)
    ensures
        match r {
            Some((least, most)) => is_value_row(
                *row,
                CellReading::Within(least as int, most as int),
            ),
            None => forall|least: int, most: int|
                !#[trigger] is_value_row(*row, CellReading::Within(least, most)),
        },
{
    if same_text(row.id.as_str(), "coral/i64-within") {
        two_bounds(row)
    } else {
        None
    }
}

/// Whether the row is of scales that are kept by themselves, a byte each that names a power of two.
#[must_use]
pub fn is_power_format(row: &RegisteredSpecWire) -> (r: bool)
    ensures
        r == is_value_row(*row, CellReading::Power),
{
    same_text(row.id.as_str(), "coral/ue8m0")
}

/// Whether the row is of a weight's numbers.
#[must_use]
pub fn is_weight_format(row: &RegisteredSpecWire) -> (r: bool)
    ensures
        r == is_weight_row(*row),
{
    let r = same_text(row.id.as_str(), "coral/fp8-e4m3-blk") && row.attributes.len() == 1
        && row.attributes[0] == 0;
    proof {
        let words = attr_words(row.attributes@);
        assert(words.len() == row.attributes@.len());
        if row.attributes@.len() == 1 {
            assert(words[0] == row.attributes@[0] as nat);
            if words[0] == 0 {
                assert(words =~= seq![0nat]);
            }
        }
    }
    r
}

/// An example: the code 0x3C is 1.5, so in a block of scale 8, named by the byte 130, it is 12, and
/// 0xBC is -12; the smallest code is 2^-9; a code that is no number is none, whatever its scale is;
/// and the byte 255 names no scale.
proof fn a_code_and_its_scale()
    ensures
        ({
            let r = CellReading::Scaled;
            &&& r.number(seq![HloNum::Int(0x3C), HloNum::Int(130)]) == Scalar::Finite(12real)
            &&& r.number(seq![HloNum::Int(0xBC), HloNum::Int(130)]) == Scalar::Finite(-12real)
            &&& r.number(seq![HloNum::Int(1), HloNum::Int(136)]) == Scalar::Finite(1real)
            &&& r.number(seq![HloNum::Int(0x7F), HloNum::Int(130)]) is NonFinite
            &&& r.number(seq![HloNum::Int(0x3C), HloNum::Int(255)]) is NonFinite
        }),
{
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(3) == 8real && pow2_real(9) == 512real);
    assert(pow2_real(-3) == 1real / 8real && pow2_real(-9) == 1real / 512real);
    assert(code_size(60) == 12real * pow2_real(-3) && code_size(60) == 1.5real);
    assert(code_size(1) == 1real * pow2_real(-9) && code_size(1) == 1real / 512real);
    assert(code_number(HloNum::Int(0x3C)) == Scalar::Finite(1.5real));
    assert(code_number(HloNum::Int(0xBC)) == Scalar::Finite(-1.5real));
    assert(code_number(HloNum::Int(1)) == Scalar::Finite(1real / 512real));
    assert(power_named(HloNum::Int(130)) == Scalar::Finite(8real));
    assert(power_named(HloNum::Int(136)) == Scalar::Finite(512real));
}

/// An example of the formats with bounds, those of V4's scales and of its table of experts: a bound
/// is within and the number beside it is not, and a whole number below 0 is none. And no byte names
/// 2^128.
proof fn bounds_and_their_neighbours()
    ensures
        ({
            let (scale, expert) = (CellReading::ByteWithin(118, 129), CellReading::Within(0, 255));
            &&& scale.number(seq![HloNum::Int(118)]) == Scalar::Finite(118real)
            &&& scale.number(seq![HloNum::Int(129)]) == Scalar::Finite(129real)
            &&& scale.number(seq![HloNum::Int(117)]) is NonFinite
            &&& scale.number(seq![HloNum::Int(130)]) is NonFinite
            &&& expert.number(seq![HloNum::Int(255)]) == Scalar::Finite(255real)
            &&& expert.number(seq![HloNum::Int(256)]) is NonFinite
            &&& expert.number(seq![HloNum::Int(-1)]) is NonFinite
            &&& CellReading::Power.number(seq![HloNum::Int(255)]) is NonFinite
            &&& CellReading::Power.number(seq![HloNum::Int(127)]) == Scalar::Finite(1real)
        }),
{
    vstd::arithmetic::power2::lemma2_to64();
}

} // verus!
