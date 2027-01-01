//! **The condition on the codecs' table asks nothing that cannot be**
//! (`every_format_of_v4_at_once`): one reading keeps it for a table with every format of
//! DeepSeek-V4, and finds in each row whose numbers are made of an element one that is a number and
//! one that is none.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::words::lemma_eight_bytes;
#[cfg(verus_keep_ghost)]
use coral_math::field::{lemma_field_digits, lemma_field_val_normal, pow2_real};
use vstd::prelude::*;

verus! {

/// Row `n` has this id and these words.
spec fn row_is(
    codecs: Seq<RegisteredSpecWire>,
    n: int,
    (id, words): (Seq<char>, Seq<nat>),
) -> bool {
    &&& 0 <= n < codecs.len()
    &&& codecs[n].id@ == id && attr_words(codecs[n].attributes@) == words
}

/// Every format of DeepSeek-V4's table at once, and a second row of bytes with other bounds.
spec fn rows_of_v4(codecs: Seq<RegisteredSpecWire>) -> bool {
    &&& codecs.len() == 11
    &&& row_is(codecs, 0, ("coral/fp8-e4m3-blk"@, seq![0nat]))
    &&& row_is(codecs, 1, ("coral/fp8-e4m3"@, seq![]))
    &&& row_is(codecs, 2, ("coral/ue8m0"@, seq![]))
    &&& row_is(codecs, 3, ("coral/u8-within"@, seq![118nat, 129nat]))
    &&& row_is(codecs, 4, ("coral/i64-within"@, seq![0nat, 255nat]))
    &&& row_is(codecs, 5, ("coral/bf16"@, seq![]))
    &&& row_is(codecs, 6, ("coral/f32"@, seq![]))
    &&& row_is(codecs, 7, ("coral/i32"@, seq![]))
    &&& row_is(codecs, 8, ("coral/i64"@, seq![]))
    &&& row_is(codecs, 9, ("coral/u32"@, seq![]))
    &&& row_is(codecs, 10, ("coral/u8-within"@, seq![0nat, 7nat]))
}

/// The row of a format in that table.
spec fn v4s_row_of(e: Element) -> int {
    match e {
        Element::F8E4M3Fn => 1,
        Element::Bf16 => 5,
        Element::F32 => 6,
        Element::I32 => 7,
        Element::I64 => 8,
        _ => 9,
    }
}

/// It has one row of each.
proof fn lemma_rows_of_v4(codecs: Seq<RegisteredSpecWire>)
    requires
        rows_of_v4(codecs),
    ensures
        one_row_each(codecs),
        names_format(codecs[1].id@, Element::F8E4M3Fn),
        names_format(codecs[6].id@, Element::F32),
        is_weight_row(codecs[0]) && is_value_row(codecs[2], CellReading::Power),
        is_value_row(codecs[1], CellReading::Code),
        is_value_row(codecs[3], CellReading::ByteWithin(118, 129)),
        is_value_row(codecs[10], CellReading::ByteWithin(0, 7)),
        is_value_row(codecs[4], CellReading::Within(0, 255)),
{
    reveal(one_row_each);
    lemma_ids();
    assert forall|n: int, e: Element|
        0 <= n < codecs.len() && #[trigger] names_format(codecs[n].id@, e) implies n == v4s_row_of(
        e,
    ) by {
        let own = if n == 1 {
            Element::F8E4M3Fn
        } else if n == 5 {
            Element::Bf16
        } else if n == 6 {
            Element::F32
        } else if n == 7 {
            Element::I32
        } else if n == 8 {
            Element::I64
        } else {
            Element::U32
        };
        assert(n != 0 && n != 2 && n != 3 && n != 4 && n != 10);
        assert(names_format(codecs[n].id@, own));
        lemma_one_format(codecs[n].id@, e, own);
    }
}

// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
/// What the codecs take the cells of row `n` for.
spec fn at(cx: CodecEnv, n: nat, cells: Seq<Seq<u8>>) -> Scalar {
    (cx.decode)(CodecId(n), 0, cells)
}

/// In the rows of one byte they find numbers and none: the scale 2^3, and the byte that names no
/// scale; the lower bound of each row, and a byte beside its bounds that the other row has.
#[verifier::opaque]
spec fn reads_bytes(cx: CodecEnv) -> bool {
    &&& at(cx, 2, seq![seq![130u8]]) == Scalar::Finite(8real)
    &&& at(cx, 2, seq![seq![255u8]]) is NonFinite
    &&& at(cx, 3, seq![seq![118u8]]) == Scalar::Finite(118real)
    &&& at(cx, 3, seq![seq![130u8]]) is NonFinite
    &&& at(cx, 3, seq![seq![5u8]]) is NonFinite
    &&& at(cx, 10, seq![seq![5u8]]) == Scalar::Finite(5real)
    &&& at(cx, 10, seq![seq![118u8]]) is NonFinite
}

/// In the row of 64-bit whole numbers: 255, and none at 256 and at -1.
#[verifier::opaque]
spec fn reads_whole_numbers(cx: CodecEnv) -> bool {
    &&& at(cx, 4, seq![seq![255u8, 0, 0, 0, 0, 0, 0, 0]]) == Scalar::Finite(255real)
    &&& at(cx, 4, seq![seq![0u8, 1, 0, 0, 0, 0, 0, 0]]) is NonFinite
    &&& at(cx, 4, seq![seq![255u8, 255, 255, 255, 255, 255, 255, 255]]) is NonFinite
}

/// In the codes' row and a weight's: the code 0x3C is 1.5, and with the scale 2 behind it, 3; 0x7F
/// is none, with a scale behind it too.
#[verifier::opaque]
spec fn reads_codes(cx: CodecEnv) -> bool {
    &&& at(cx, 1, seq![seq![0x3Cu8]]) == Scalar::Finite(1.5real)
    &&& at(cx, 1, seq![seq![0x7Fu8]]) is NonFinite
    &&& at(cx, 0, seq![seq![0x3Cu8], seq![0u8, 0, 0, 0x40]]) == Scalar::Finite(3real)
    &&& at(cx, 0, seq![seq![0x7Fu8], seq![0u8, 0, 0, 0x40]]) is NonFinite
}

/// **One reading keeps the condition for a table with every format of DeepSeek-V4 at once**, and in
/// each of the rows whose numbers are made of an element it finds one that is a number and one that
/// is none. So no line of `reads_codecs` holds there only because nothing is read.
proof fn every_format_of_v4_at_once(
    m: Module,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
) -> (r: (Sem, ByteReading))
    requires
        rows_of_v4(codecs),
    ensures
        reads_the_tables(r.0, r.1, ops, codecs) && reads_codecs(r.1, codecs) && calls_keep(m, r.1),
        reads_bytes(r.1.codecs) && reads_whole_numbers(r.1.codecs) && reads_codes(r.1.codecs),
{
    lemma_rows_of_v4(codecs);
    lemma_bytes_are_read(codecs, Scalar::NonFinite);
    lemma_whole_numbers_are_read(codecs, Scalar::NonFinite);
    lemma_codes_are_read(codecs, Scalar::NonFinite);
    let r = lemma_they_hold_with(m, ops, codecs, Scalar::NonFinite);
    assert(reads_codecs(r.1, codecs)) by {
        reveal(reads_the_tables);
    }
    r
}

/// One row of a value, for bytes that are the whole number `v`.
// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
proof fn lemma_value_at(
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
    (n, r): (int, CellReading),
    (b, v): (Seq<u8>, int),
)
    requires
        0 <= n < codecs.len() && is_value_row(codecs[n], r),
        of_pattern(r.cells()[0], little_endian(b)) == HloNum::Int(v),
    ensures
        at(plain_codecs(codecs, float), n as nat, seq![b]) == r.number(seq![HloNum::Int(v)]),
{
    lemma_value_of_row(codecs, float, n, r, b);
}

/// The same for one byte.
proof fn lemma_byte_at(
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
    (n, r): (int, CellReading),
    x: u8,
)
    requires
        0 <= n < codecs.len() && is_value_row(codecs[n], r) && r.cells() == seq![Element::U8],
    ensures
        at(plain_codecs(codecs, float), n as nat, seq![seq![x]]) == r.number(
            seq![HloNum::Int(x as int)],
        ),
{
    lemma_one_byte(x);
    lemma_value_at(codecs, float, (n, r), (seq![x], x as int));
}

/// The rows of one byte.
proof fn lemma_bytes_are_read(codecs: Seq<RegisteredSpecWire>, float: Scalar)
    requires
        rows_of_v4(codecs),
    ensures
        reads_bytes(plain_codecs(codecs, float)),
{
    reveal(reads_bytes);
    lemma_rows_of_v4(codecs);
    assert(pow2_real(3) == 8real) by {
        vstd::arithmetic::power2::lemma2_to64();
    }
    let (scale, few, other) = (
        CellReading::Power,
        CellReading::ByteWithin(118, 129),
        CellReading::ByteWithin(0, 7),
    );
    lemma_byte_at(codecs, float, (2, scale), 130);
    lemma_byte_at(codecs, float, (2, scale), 255);
    lemma_byte_at(codecs, float, (3, few), 118);
    lemma_byte_at(codecs, float, (3, few), 130);
    lemma_byte_at(codecs, float, (3, few), 5);
    lemma_byte_at(codecs, float, (10, other), 5);
    lemma_byte_at(codecs, float, (10, other), 118);
}

/// Eight bytes of which the last six are alike, all 0 or all 255.
// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
proof fn lemma_six_alike(b: Seq<u8>, x: u8)
    requires
        b.len() == 8 && (x == 0 || x == 255),
        forall|i: int| 2 <= i < 8 ==> #[trigger] b[i] == x,
    ensures
        little_endian(b) == b[0] + 256 * b[1] + (if x == 0 {
            0int
        } else {
            0xFFFF_FFFF_FFFF_0000int
        }),
{
    lemma_eight_bytes(b);
    let (low, high) = (b.subrange(0, 4), b.subrange(4, 8));
    assert(low[0] == b[0] && low[1] == b[1] && low[2] == x && low[3] == x);
    assert(high[0] == x && high[1] == x && high[2] == x && high[3] == x);
}

/// The row of 64-bit whole numbers, for eight bytes of which the last six are alike.
proof fn lemma_eight_at(
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
    (x, y, z): (u8, u8, u8),
    v: int,
)
    requires
        codecs.len() > 4 && is_value_row(codecs[4], CellReading::Within(0, 255)),
        z == 0 && v == x + 256 * y || x == 255 && y == 255 && z == 255 && v == -1,
    ensures
        at(plain_codecs(codecs, float), 4, seq![seq![x, y, z, z, z, z, z, z]]) == number_within(
            HloNum::Int(v),
            0,
            255,
        ),
{
    let b = seq![x, y, z, z, z, z, z, z];
    lemma_six_alike(b, z);
    lemma_value_at(codecs, float, (4, CellReading::Within(0, 255)), (b, v));
}

/// The row of 64-bit whole numbers.
proof fn lemma_whole_numbers_are_read(codecs: Seq<RegisteredSpecWire>, float: Scalar)
    requires
        rows_of_v4(codecs),
    ensures
        reads_whole_numbers(plain_codecs(codecs, float)),
{
    lemma_rows_of_v4(codecs);
    lemma_eight_at(codecs, float, (255, 0, 0), 255);
    lemma_eight_at(codecs, float, (0, 1, 0), 256);
    lemma_eight_at(codecs, float, (255, 255, 255), -1);
    reveal(reads_whole_numbers);
}

/// The bytes of the scale 2 are the f32 2.
proof fn lemma_the_scale_two()
    ensures
        field_val(layout_of_float(Element::F32), little_endian(seq![0u8, 0, 0, 0x40]) as nat)
            == Scalar::Finite(2real),
{
    reveal_with_fuel(little_endian, 5);
    assert(little_endian(seq![0u8, 0, 0, 0x40]) == 0x4000_0000);
    vstd::arithmetic::power2::lemma2_to64();
    let f = layout_of_float(Element::F32);
    lemma_field_digits(f, 0x4000_0000, 0, 128, 0);
    lemma_field_val_normal(f, 0x4000_0000, 0, 128, 0);
    assert(pow2_real(-22) == 1real / 4194304real);
}

/// The code 0x3C is 1.5.
proof fn lemma_one_and_a_half()
    ensures
        code_number(HloNum::Int(0x3C)) == Scalar::Finite(1.5real),
{
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(-3) == 1real / 8real);
    assert(code_size(60) == 12real * pow2_real(-3));
}

/// The table has the rows of a weight's two elements.
proof fn lemma_both_rows(codecs: Seq<RegisteredSpecWire>)
    requires
        rows_of_v4(codecs),
    ensures
        has_row_of(codecs, Element::F8E4M3Fn) && has_row_of(codecs, Element::F32),
        0 < codecs.len() && is_weight_row(codecs[0]),
{
    lemma_rows_of_v4(codecs);
    reveal(has_row_of);
}

/// One byte is its own number.
// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
proof fn lemma_one_byte(x: u8)
    ensures
        little_endian(seq![x]) == x,
{
    reveal_with_fuel(little_endian, 2);
    assert(seq![x].drop_first().len() == 0);
}

/// A weight's row, for the scale 2.
proof fn lemma_weight_at(codecs: Seq<RegisteredSpecWire>, float: Scalar, x: u8)
    requires
        rows_of_v4(codecs),
    ensures
        at(plain_codecs(codecs, float), 0, seq![seq![x], seq![0u8, 0, 0, 0x40]]) == scalar_mul(
            code_number(HloNum::Int(x as int)),
            Scalar::Finite(2real),
        ),
{
    lemma_both_rows(codecs);
    lemma_the_scale_two();
    lemma_one_byte(x);
    lemma_weight_of_row(codecs, float, 0, (seq![x], seq![0u8, 0, 0, 0x40]));
}

/// The codes' row and a weight's.
proof fn lemma_codes_are_read(codecs: Seq<RegisteredSpecWire>, float: Scalar)
    requires
        rows_of_v4(codecs),
    ensures
        reads_codes(plain_codecs(codecs, float)),
{
    reveal(reads_codes);
    lemma_rows_of_v4(codecs);
    lemma_one_and_a_half();
    lemma_byte_at(codecs, float, (1, CellReading::Code), 0x3C);
    lemma_byte_at(codecs, float, (1, CellReading::Code), 0x7F);
    lemma_weight_at(codecs, float, 0x3C);
    lemma_weight_at(codecs, float, 0x7F);
}

} // verus!
