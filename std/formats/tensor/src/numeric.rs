//! The plain formats: one cell an element, holding one binary floating-point number or one integer,
//! least significant byte first.
//!
//! A floating-point number is coral-math's `field_val` of its bits (`float_in`), and an integer is
//! the core's `decode_word` (`word_in`). A cell of another width, several cells, and a lane other
//! than 0 are no number.
//!
//! Each format is its own `CodecSpec` impl whose `decode` names its layout or word kind, so that
//! the digest of its meaning (`cargo coral meanings`) covers it.
#[cfg(verus_keep_ghost)]
use coral_math::field::*;
use crate::finite::{exponents_finite, whole_cells};
use crate::within::magnitudes_within;
use coral_plan_ir::data::RealData;
use coral_spec::model::value::WordKindData;
use coral_plan_ir::plugin::codec::{as_stored, CodecSpec, Finite, NumberFormat, Within};
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, word_width, WordKind};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2_pos, pow2};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the bytes mean
/// The bits of a number stored least significant byte first.
// verus-lint: allow(no-new-open-spec): the meaning of a stored number; examples and readers unfold it
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub open spec fn bits_of(b: Seq<u8>) -> nat
    decreases b.len(),
{
    if b.len() == 0 {
        0
    } else {
        b[0] as nat + 256 * bits_of(b.drop_first())
    }
}

/// The floating-point number of layout `l` in a cell `b` of `width` bytes.
// verus-lint: allow(no-new-open-spec): the meaning of a stored number; examples and readers unfold it
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub open spec fn float_in(l: FieldLayout, width: nat, b: Seq<u8>) -> Scalar {
    if b.len() == width {
        field_val(l, bits_of(b))
    } else {
        Scalar::NonFinite
    }
}

/// The integer of kind `k` in a cell `b`.
// verus-lint: allow(no-new-open-spec): the meaning of a stored integer; examples and readers unfold it
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub open spec fn word_in(k: WordKind, b: Seq<u8>) -> Scalar {
    if b.len() == word_width(k) {
        Scalar::Finite(decode_word(k, b) as real)
    } else {
        Scalar::NonFinite
    }
}

/// Where a 16-bit brain floating-point number keeps its sign, exponent and fraction. Trust assumption `number-formats`.
// verus-lint: allow(no-new-open-spec): the layout is the meaning of `coral/bf16`
pub open spec fn bf16_layout() -> FieldLayout {
    FieldLayout { exp_bits: 8, man_bits: 7, bias: 127, special: Special::Ieee }
}

/// Where a 32-bit IEEE 754 number keeps its sign, exponent and fraction. Trust assumption `number-formats`.
// verus-lint: allow(no-new-open-spec): the layout is the meaning of `coral/f32`
pub open spec fn f32_layout() -> FieldLayout {
    FieldLayout { exp_bits: 8, man_bits: 23, bias: 127, special: Special::Ieee }
}

// ---------------------------------------------------------------- Shared proofs
/// The cells of a format with one cell of `width` bytes.
pub fn one_cell(width: u64) -> (c: Vec<u64>)
    ensures
        attr_words(c@) == seq![width as nat],
{
    let c = vec![width];
    assert(attr_words(c@) =~= seq![width as nat]);
    c
}

/// The bits of a number of 2 bytes.
pub proof fn lemma_two_bytes(b: Seq<u8>)
    requires
        b.len() == 2,
    ensures
        bits_of(b) == b[0] + 256 * b[1],
{
    reveal_with_fuel(bits_of, 3);
}

/// The bits of a number of 4 bytes.
pub proof fn lemma_four_bytes(b: Seq<u8>)
    requires
        b.len() == 4,
    ensures
        bits_of(b) == b[0] + 256 * b[1] + 65536 * b[2] + 16777216 * b[3],
{
    reveal_with_fuel(bits_of, 5);
}

/// The two readings that a floating-point format has to show: of two cells of `width` bytes, `inf`,
/// whose exponent bits are all ones and whose fraction is 0, is not finite, and `zero`, whose bits
/// are all 0, is finite.
// verus-lint: allow(bytes): a number format says what stored bytes mean
proof fn lemma_readings(l: FieldLayout, width: nat, inf: Seq<u8>, zero: Seq<u8>)
    requires
        l.exp_bits == 8,
        l.special is Ieee,
        inf.len() == width,
        zero.len() == width,
        bits_of(inf) == 255 * pow2(l.man_bits),
        bits_of(zero) == 0,
    ensures
        seq![inf].map_values(|c: Seq<u8>| c.len()) == seq![width],
        seq![zero].map_values(|c: Seq<u8>| c.len()) == seq![width],
        float_in(l, width, inf) is NonFinite,
        float_in(l, width, zero) is Finite,
{
    lemma2_to64();
    lemma_pow2_pos(l.man_bits);
    assert((0 * pow2(l.exp_bits) + 255) * pow2(l.man_bits) + 0 == 255 * pow2(l.man_bits));
    lemma_field_digits(l, bits_of(inf), 0, 255, 0);
    let high = 0 * pow2(l.exp_bits) + 0;
    assert(high == 0);
    lemma_mul_basics(pow2(l.man_bits) as int);
    assert(high * pow2(l.man_bits) + 0 == 0);
    lemma_field_digits(l, 0, 0, 0, 0);
    assert(seq![inf].map_values(|c: Seq<u8>| c.len()) =~= seq![width]);
    assert(seq![zero].map_values(|c: Seq<u8>| c.len()) =~= seq![width]);
}

// ---------------------------------------------------------------- Floating-point formats
/// 16-bit brain floating point.
pub struct Bf16;

impl Named for Bf16 {
    open spec fn id() -> Seq<char> {
        "coral/bf16"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/bf16"
    }
}

impl CodecSpec for Bf16 {
    fn meaning_exec() -> [u8; 32] {
        [
            0x90,
            0x49,
            0x87,
            0x3c,
            0x0b,
            0x7f,
            0xd1,
            0x01,
            0x78,
            0x8b,
            0x4a,
            0x4b,
            0x3b,
            0x3b,
            0x41,
            0x75,
            0xbe,
            0x51,
            0x37,
            0xed,
            0xcb,
            0x3a,
            0x21,
            0x51,
            0xe5,
            0xbb,
            0x60,
            0x8c,
            0x21,
            0xa1,
            0x97,
            0xe2,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    /// Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 16, largest: RealData { num: 255, den: 1, exp2: 120 } }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Float { bits: 16, largest: RealData { num: 255, den: 1, exp2: 120 } }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![2]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(2)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 {
            float_in(bf16_layout(), 2, cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        let (inf, zero) = (seq![0x80u8, 0x7F], seq![0u8, 0]);
        lemma_two_bytes(inf);
        lemma_two_bytes(zero);
        lemma2_to64();
        assert(seq![inf][0] == inf && seq![zero][0] == zero);
        lemma_readings(bf16_layout(), 2, inf, zero);
        (seq![inf], seq![zero])
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 2 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) == float_in(bf16_layout(), 2, c) by {
                assert(seq![c][0] == c);
            }
        }
        exponents_finite(
            bytes,
            2,
            Ghost(bf16_layout()),
            Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])),
        )
    }

    fn first_above(w: &[u64], bytes: &[u8], exp: u32) -> (r: Within) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 2 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) == float_in(bf16_layout(), 2, c) by {
                assert(seq![c][0] == c);
            }
        }
        magnitudes_within(
            bytes,
            2,
            exp,
            Ghost(bf16_layout()),
            Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])),
        )
    }
}

/// 32-bit IEEE 754 floating point.
pub struct F32;

impl Named for F32 {
    open spec fn id() -> Seq<char> {
        "coral/f32"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/f32"
    }
}

impl CodecSpec for F32 {
    fn meaning_exec() -> [u8; 32] {
        [
            0x25,
            0x4d,
            0x07,
            0x48,
            0x48,
            0xf9,
            0xf9,
            0x1b,
            0xc2,
            0x5a,
            0x80,
            0x79,
            0x58,
            0xb3,
            0x2c,
            0x81,
            0x03,
            0x0b,
            0x0a,
            0xfd,
            0x3c,
            0x7b,
            0x0b,
            0xf6,
            0x33,
            0x97,
            0x86,
            0x09,
            0xa0,
            0x74,
            0x06,
            0x7d,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    /// Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 32, largest: RealData { num: 0xFF_FFFF, den: 1, exp2: 104 } }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Float { bits: 32, largest: RealData { num: 0xFF_FFFF, den: 1, exp2: 104 } }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![4]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(4)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 {
            float_in(f32_layout(), 4, cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        let (inf, zero) = (seq![0u8, 0, 0x80, 0x7F], seq![0u8, 0, 0, 0]);
        lemma_four_bytes(inf);
        lemma_four_bytes(zero);
        lemma2_to64();
        assert(seq![inf][0] == inf && seq![zero][0] == zero);
        lemma_readings(f32_layout(), 4, inf, zero);
        (seq![inf], seq![zero])
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 4 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) == float_in(f32_layout(), 4, c) by {
                assert(seq![c][0] == c);
            }
        }
        exponents_finite(
            bytes,
            4,
            Ghost(f32_layout()),
            Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])),
        )
    }

    fn first_above(w: &[u64], bytes: &[u8], exp: u32) -> (r: Within) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 4 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) == float_in(f32_layout(), 4, c) by {
                assert(seq![c][0] == c);
            }
        }
        magnitudes_within(
            bytes,
            4,
            exp,
            Ghost(f32_layout()),
            Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])),
        )
    }
}

/// An example: `1.0` in 16 bits is the bytes 0x80, 0x3F.
pub proof fn example_one()
    ensures
        Bf16::decode(Seq::empty(), 0, seq![seq![0x80u8, 0x3F]]) == Scalar::Finite(1real),
{
    let b = seq![0x80u8, 0x3F];
    assert(b.len() == 2);
    lemma_two_bytes(b);
    lemma2_to64();
    lemma_field_digits(bf16_layout(), 0x3F80, 0, 127, 0);
    assert(pow2_real(-7) == 1real / 128real);
    assert(pow2_real(127 - 127 - 7) == 1real / 128real);
    assert(magnitude(bf16_layout(), 0x3F80) == 128real * (1real / 128real));
    assert(seq![b][0] == b);
}

// ---------------------------------------------------------------- Integer formats
/// A signed 32-bit integer.
pub struct I32;

impl Named for I32 {
    open spec fn id() -> Seq<char> {
        "coral/i32"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/i32"
    }
}

impl CodecSpec for I32 {
    fn meaning_exec() -> [u8; 32] {
        [
            0xed,
            0xca,
            0x67,
            0xde,
            0xd4,
            0x88,
            0xd3,
            0xa8,
            0x40,
            0xdb,
            0x5d,
            0x5b,
            0x04,
            0xae,
            0x8d,
            0x2c,
            0xd7,
            0x31,
            0xbb,
            0xdc,
            0x65,
            0x62,
            0x63,
            0xaf,
            0x0d,
            0x07,
            0x89,
            0x2a,
            0x6b,
            0x70,
            0x64,
            0xc4,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Word(WordKindData::I32)
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Word(WordKindData::I32)
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![4]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(4)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 {
            word_in(WordKind::I32, cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
        assert(Self::cells(w) =~= seq![word_width(WordKind::I32)]);
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        (Seq::empty(), Seq::empty())
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 4 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) is Finite by {
                assert(seq![c][0] == c);
            }
        }
        whole_cells(bytes, 4, Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])))
    }
}

/// A signed 64-bit integer.
pub struct I64;

impl Named for I64 {
    open spec fn id() -> Seq<char> {
        "coral/i64"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/i64"
    }
}

impl CodecSpec for I64 {
    fn meaning_exec() -> [u8; 32] {
        [
            0x73,
            0xd6,
            0x88,
            0x0e,
            0xf3,
            0xb1,
            0xdf,
            0x29,
            0x1d,
            0xe7,
            0x3d,
            0xc8,
            0x4c,
            0xe9,
            0xda,
            0x54,
            0x90,
            0x21,
            0xf0,
            0x01,
            0xf2,
            0x7d,
            0x14,
            0xf5,
            0xea,
            0xf9,
            0xcb,
            0x2e,
            0x85,
            0xbb,
            0xf1,
            0x7b,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Word(WordKindData::I64)
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Word(WordKindData::I64)
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![8]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(8)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 {
            word_in(WordKind::I64, cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
        assert(Self::cells(w) =~= seq![word_width(WordKind::I64)]);
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        (Seq::empty(), Seq::empty())
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 8 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) is Finite by {
                assert(seq![c][0] == c);
            }
        }
        whole_cells(bytes, 8, Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])))
    }
}

/// A byte as the number 0 to 255. If a file stores something else in it, for example two 4-bit
/// codes, the operator that reads it says so.
pub struct U8;

impl Named for U8 {
    open spec fn id() -> Seq<char> {
        "coral/u8"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/u8"
    }
}

impl CodecSpec for U8 {
    fn meaning_exec() -> [u8; 32] {
        [
            0x30,
            0x5c,
            0xe6,
            0x8e,
            0xa6,
            0xf0,
            0x47,
            0x2e,
            0xf2,
            0xd7,
            0x88,
            0x46,
            0x68,
            0x18,
            0x69,
            0x9e,
            0xf3,
            0x1b,
            0x0e,
            0xce,
            0xac,
            0x66,
            0x79,
            0x6b,
            0x7f,
            0x2e,
            0x52,
            0x7d,
            0xe6,
            0xef,
            0x9b,
            0xa3,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Word(WordKindData::U8)
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Word(WordKindData::U8)
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![1]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(1)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 {
            word_in(WordKind::U8, cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
        assert(Self::cells(w) =~= seq![word_width(WordKind::U8)]);
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        (Seq::empty(), Seq::empty())
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 1 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) is Finite by {
                assert(seq![c][0] == c);
            }
        }
        whole_cells(bytes, 1, Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])))
    }
}

/// An unsigned 32-bit integer.
pub struct U32;

impl Named for U32 {
    open spec fn id() -> Seq<char> {
        "coral/u32"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/u32"
    }
}

impl CodecSpec for U32 {
    fn meaning_exec() -> [u8; 32] {
        [
            0xff,
            0x14,
            0x9e,
            0xb4,
            0x4f,
            0x70,
            0xe6,
            0x3b,
            0x41,
            0x40,
            0xc9,
            0x11,
            0xb8,
            0xad,
            0xb6,
            0x74,
            0xf2,
            0x4f,
            0xf8,
            0xfa,
            0x01,
            0xdd,
            0xb7,
            0x39,
            0x46,
            0x74,
            0xb7,
            0xce,
            0x11,
            0xb7,
            0x89,
            0x99,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Word(WordKindData::U32)
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Word(WordKindData::U32)
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![4]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(4)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 {
            word_in(WordKind::U32, cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
        assert(Self::cells(w) =~= seq![word_width(WordKind::U32)]);
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        (Seq::empty(), Seq::empty())
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 4 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) is Finite by {
                assert(seq![c][0] == c);
            }
        }
        whole_cells(bytes, 4, Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])))
    }
}

/// An unsigned 64-bit integer.
pub struct U64;

impl Named for U64 {
    open spec fn id() -> Seq<char> {
        "coral/u64"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/u64"
    }
}

impl CodecSpec for U64 {
    fn meaning_exec() -> [u8; 32] {
        [
            0x64,
            0x75,
            0xb1,
            0x10,
            0x47,
            0xd5,
            0xaa,
            0xa2,
            0xd8,
            0xe5,
            0xac,
            0xdd,
            0x0d,
            0x52,
            0x07,
            0x40,
            0x11,
            0xf9,
            0xf0,
            0xcd,
            0x9a,
            0x58,
            0x8f,
            0x20,
            0x8c,
            0xff,
            0xb0,
            0x42,
            0xa6,
            0x14,
            0x23,
            0xa5,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Word(WordKindData::U64)
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Word(WordKindData::U64)
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![8]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(8)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 {
            word_in(WordKind::U64, cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
        assert(Self::cells(w) =~= seq![word_width(WordKind::U64)]);
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        (Seq::empty(), Seq::empty())
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        proof {
            assert forall|c: Seq<u8>| c.len() == 8 implies #[trigger] Self::decode(
                attr_words(w@),
                0,
                seq![c],
            ) is Finite by {
                assert(seq![c][0] == c);
            }
        }
        whole_cells(bytes, 8, Ghost(|c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c])))
    }
}

} // verus!
