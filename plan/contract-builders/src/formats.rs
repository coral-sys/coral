//! The number formats of a contract, by the names that a text writes. Plain Rust: each is what
//! `coral_plan_schema::binary` says of that format.
#![allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
use crate::buffer::{NumFormat, OwnFormat};
use coral_plan_schema::binary::{codec_place, formats as listed, scaled_with, BinaryFormat, FORMATS};
use crate::build::{back, elem};
use crate::contract::BufferSaid;
use coral_spec::model::value::WordKindData;

/// How many formats the kernels' list has: the number of its codec is less than that.
const fn listed_many() -> u64 {
    FORMATS.len() as u64
}

/// The format `f` of any crate, where it is no listed one.
pub(crate) fn brought(f: NumFormat) -> Option<BinaryFormat> {
    let own = f.own?;
    let plain = BinaryFormat::new(
        own.name,
        f.bits as usize,
        f.elem.map(back),
        own.codec,
        f.code,
    );
    Some(plain.with_words(own.words))
}

/// The formats of other crates that `buffers` have, each once.
pub(crate) fn all_brought(buffers: &[BufferSaid]) -> Vec<BinaryFormat> {
    let mut all: Vec<BinaryFormat> = vec![];
    for f in buffers.iter().filter_map(|b| brought(b.buffer.format)) {
        if !all.contains(&f) {
            all.push(f);
        }
    }
    all
}

/// The format `f` of any crate; `word` is the integer that an element is, if it is one.
pub const fn format(f: BinaryFormat, word: Option<WordKindData>) -> NumFormat {
    NumFormat {
        bits: f.bits() as u64,
        codec: codec_place(f),
        word,
        code: f.word(),
        scaled: scaled_with(f),
        elem: match f.elem() {
            Some(e) => Some(elem(e)),
            None => None,
        },
        own: if codec_place(f) < listed_many() {
            None
        } else {
            Some(OwnFormat {
                name: f.name(),
                codec: f.codec(),
                words: f.words(),
            })
        },
    }
}

/// `bf16`.
pub const bf16: NumFormat = format(listed::bf16, None);
/// `f32`.
pub const f32: NumFormat = format(listed::f32, None);
/// `fp8_e4m3`.
pub const fp8_e4m3: NumFormat = format(listed::fp8_e4m3, None);
/// `fp4_e2m1`.
pub const fp4_e2m1: NumFormat = format(listed::fp4_e2m1, None);
/// `ue8m0`.
pub const ue8m0: NumFormat = format(listed::ue8m0, None);
/// `f16`.
pub const f16: NumFormat = format(listed::f16, None);
/// `i32`.
pub const i32: NumFormat = format(listed::i32, Some(WordKindData::I32));
/// `u32`.
pub const u32: NumFormat = format(listed::u32, Some(WordKindData::U32));
/// `i64`.
pub const i64: NumFormat = format(listed::i64, Some(WordKindData::I64));
/// `u64`.
pub const u64: NumFormat = format(listed::u64, Some(WordKindData::U64));
/// What a tensor map makes of f32 as it loads it; no buffer holds it.
pub const tf32: NumFormat = format(listed::tf32, None);
/// `u8`.
pub const u8: NumFormat = format(listed::u8, Some(WordKindData::U8));
