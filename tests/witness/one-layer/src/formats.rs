//! **What the bytes of a cell can say in the formats that the crate knows** (`f32`, `bf16`, `i32`,
//! `i64`, `u32`): 0 in each; each number that some bytes of the same format said; and in 8 bytes
//! each word that a sampler gives.
use super::met::*;
pub use super::names::CellFormat;
use super::operators::*;
#[cfg(verus_keep_ghost)]
use coral_format_tensor::numeric::{
    bf16_layout, bits_of, example_one, f32_layout, float_in, lemma_four_bytes, lemma_two_bytes,
    Bf16, F32,
};
#[cfg(verus_keep_ghost)]
use coral_math::{field::*, real::lemma_none_of};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{is_whole, lemma_whole};
use coral_plan_ir::plugin::codec::CodecSpec;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::lemma2_to64;
use vstd::prelude::*;

verus! {

impl CellFormat {
    /// How many bytes a cell has.
    pub open spec fn width(self) -> nat {
        match self {
            CellFormat::Float => 4,
            CellFormat::Short => 2,
            CellFormat::Word(k) => word_width(k),
        }
    }
}

/// CellFormat `c` of the deployment reads one cell as `f` does.
#[verifier::opaque]
pub open spec fn reads_as(cx: CodecEnv, c: CodecId, f: CellFormat) -> bool {
    match f {
        CellFormat::Float => forall|b: Seq<u8>|
            b.len() == 4 ==> #[trigger] (cx.decode)(c, 0, seq![b]) == F32::decode(
                Seq::empty(),
                0,
                seq![b],
            ),
        CellFormat::Short => forall|b: Seq<u8>|
            b.len() == 2 ==> #[trigger] (cx.decode)(c, 0, seq![b]) == Bf16::decode(
                Seq::empty(),
                0,
                seq![b],
            ),
        CellFormat::Word(k) => decodes_word(cx, c, k),
    }
}

/// Bits 0 are the number 0, as `f32` and as `bf16`.
proof fn lemma_float_zero(l: FieldLayout, b: Seq<u8>)
    requires
        l == f32_layout() || l == bf16_layout(),
        bits_of(b) == 0,
    ensures
        float_in(l, b.len(), b) == Scalar::Finite(0real),
{
    lemma2_to64();
    lemma_field_digits(l, 0, 0, 0, 0);
    let (m, p) = (man_field(l, 0) as real, pow2_real(1 - l.bias - l.man_bits));
    lemma_none_of(m, p);
    assert(magnitude(l, 0) == 0real);
}

/// **Some bytes mean 0**, in each format.
pub proof fn lemma_can_mean_zero(cx: CodecEnv, c: CodecId, f: CellFormat)
    requires
        reads_as(cx, c, f),
    ensures
        can_mean(cx, c, f.width(), 0real),
{
    reveal(reads_as);
    match f {
        CellFormat::Float => {
            let b = seq![0u8, 0, 0, 0];
            lemma_four_bytes(b);
            lemma_float_zero(f32_layout(), b);
            assert(seq![b][0] == b);
            assert(means(cx, c, b, 0real));
        },
        CellFormat::Short => {
            let b = seq![0u8, 0];
            lemma_two_bytes(b);
            lemma_float_zero(bf16_layout(), b);
            assert(seq![b][0] == b);
            assert(means(cx, c, b, 0real));
        },
        CellFormat::Word(k) => {
            reveal(decodes_word);
            let b = Seq::new(word_width(k), |i: int| 0u8);
            assert(decode_word(k, b) == 0) by {
                if word_width(k) == 8 {
                    let (lo, hi) = (b.subrange(0, 4), b.subrange(4, 8));
                    assert(lo[0] == 0 && lo[1] == 0 && lo[2] == 0 && lo[3] == 0);
                    assert(hi[0] == 0 && hi[1] == 0 && hi[2] == 0 && hi[3] == 0);
                }
            }
            assert(means(cx, c, b, 0real));
        },
    }
}

/// The bytes 0x80, 0x3F mean 1 as `bf16`, and two bytes 0 mean 0.
pub proof fn lemma_short_bits(cx: CodecEnv, c: CodecId)
    requires
        reads_as(cx, c, CellFormat::Short),
    ensures
        means(cx, c, seq![0x80u8, 0x3Fu8], 1real) && means(cx, c, seq![0u8, 0u8], 0real),
{
    reveal(reads_as);
    example_one();
    let b = seq![0u8, 0u8];
    lemma_two_bytes(b);
    lemma_float_zero(bf16_layout(), b);
    assert(seq![b][0] == b);
}

/// 8 bytes mean the word that they are.
pub proof fn lemma_word_bytes(cx: CodecEnv, c: CodecId, b: Seq<u8>)
    requires
        reads_as(cx, c, CellFormat::Word(WordKind::I64)) && b.len() == 8,
    ensures
        means(cx, c, b, decode_word(WordKind::I64, b) as real),
{
    reveal(reads_as);
    reveal(decodes_word);
}

/// The low byte of `n / 256^k`.
spec fn digit(n: int, by: int) -> u8 {
    (n / by % 256) as u8
}

/// 8 bytes are the number of their first 4 and, over it, that of the last 4.
proof fn lemma_eight(b: Seq<u8>)
    requires
        b.len() == 8,
    ensures
        le_u64(b) == b[0] + 256 * b[1] + 65536 * b[2] + 16777216 * b[3] + 4294967296 * (b[4] + 256
            * b[5] + 65536 * b[6] + 16777216 * b[7]),
{
    let (lo, hi) = (b.subrange(0, 4), b.subrange(4, 8));
    assert(lo[0] == b[0] && lo[1] == b[1] && lo[2] == b[2] && lo[3] == b[3]);
    assert(hi[0] == b[4] && hi[1] == b[5] && hi[2] == b[6] && hi[3] == b[7]);
}

/// A number below 2^24 is made of its three digits to the base 256.
proof fn lemma_digits(n: int)
    requires
        0 <= n < 16777216,
    ensures
        digit(n, 1) + 256 * digit(n, 256) + 65536 * digit(n, 65536) == n,
{
    assert(n == n / 1 % 256 + 256 * (n / 256 % 256) + 65536 * (n / 65536 % 256));
}

/// **8 bytes can mean each word that a sampler gives**, -1 and -2 among them.
pub proof fn lemma_can_mean_word(cx: CodecEnv, c: CodecId, v: real)
    requires
        reads_as(cx, c, CellFormat::Word(WordKind::I64)) && whole_word(v),
    ensures
        can_mean(cx, c, 8, v),
{
    let n = v.floor();
    let b = if n == -1 {
        seq![255u8, 255, 255, 255, 255, 255, 255, 255]
    } else if n == -2 {
        seq![254u8, 255, 255, 255, 255, 255, 255, 255]
    } else {
        seq![digit(n, 1), digit(n, 256), digit(n, 65536), 0u8, 0, 0, 0, 0]
    };
    assert(decode_word(WordKind::I64, b) == n) by {
        lemma_eight(b);
        if n >= 0 {
            lemma_digits(n);
        }
    }
    lemma_word_bytes(cx, c, b);
    assert(means(cx, c, b, v));
}

/// What a cell of whole numbers says is a whole number, and none below 0 where the kind has no
/// sign.
pub proof fn lemma_word_whole(cx: CodecEnv, c: CodecId, k: WordKind, b: Seq<u8>)
    requires
        reads_as(cx, c, CellFormat::Word(k)) && b.len() == word_width(k),
    ensures
        ({
            let x = (cx.decode)(c, 0, seq![b]);
            &&& x is Finite && is_whole(x->Finite_0, x->Finite_0.floor())
            &&& k is U32 ==> x->Finite_0 >= 0real
        }),
{
    let v = decode_word(k, b) as real;
    assert((cx.decode)(c, 0, seq![b]) == Scalar::Finite(v)) by {
        reveal(reads_as);
        reveal(decodes_word);
    }
    lemma_whole(v, decode_word(k, b));
    if k is U32 {
        assert(decode_word(k, b) == le_u32(b) && le_u32(b) >= 0);
    }
}

} // verus!
