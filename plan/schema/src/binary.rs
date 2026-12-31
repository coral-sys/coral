//! What a build of a kernel takes, as its manifest states it: a kernel library's table states each
//! build as a [`Binary`], and a contract names a build's parameters. That each argument of a launch
//! fits its parameter the builder of a contract asks (`coral_plan_contract_builders::launch`).

mod early;
mod found;
use early::refuse;
pub use early::{all_laid_out, laid_out, untyped};
pub use found::{constant, place};
pub(crate) use found::scaled_at;

/// How a binary takes one parameter. Each kind is one width and one meaning: nothing is converted
/// between them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinaryParamKind {
    /// An address of values whose format the table does not state, because none of the build's
    /// manifest, spec, declaration and symbol states it.
    Ptr,
    /// The address of values of this format, as the file that the build was made from types it.
    PtrTo(BinaryFormat),
    /// An address the build never reads; always passed as null.
    NullPtr,
    /// 4 bytes, signed.
    I32,
    /// 4 bytes, unsigned.
    U32,
    /// 8 bytes, signed.
    I64,
    /// 8 bytes, unsigned.
    U64,
    /// The 4 bytes of an f32.
    F32Bits,
    /// The 8 bytes of an f64.
    F64Bits,
    /// One byte, 0 or 1.
    Bool,
    /// A tensor map: a buffer with its sizes, encoded by the backend from the build's own table.
    TensorMap(BinaryTensorMap),
    /// A struct whose fields the table does not know. No launch may give one.
    Opaque {
        /// Its bytes.
        bytes: u32,
        /// Its alignment. One that is a field of another struct must state it.
        align: Option<u32>,
    },
}

/// The element type a tensor map was built for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinaryTensorElem {
    /// One byte: a value of any 8-bit format, or two of a 4-bit one.
    U8,
    /// 8 bytes.
    U64,
    /// f16.
    F16,
    /// bf16.
    Bf16,
    /// f32.
    F32,
    /// i32.
    I32,
    /// u32.
    U32,
    /// i64.
    I64,
    /// f32 in memory, each number rounded to 11 significant bits as the map loads it.
    Tf32,
}

/// What the build fixes of a tensor map.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BinaryTensorMap {
    /// The element type.
    pub elem: BinaryTensorElem,
    /// The sizes in elements, innermost first; 0 for one the launch says. Their number is the map's
    /// rank.
    pub sizes: &'static [usize],
}

/// Where a field of a struct passed by value lies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BinaryField {
    /// The struct's place among the binary's parameters.
    pub param: u32,
    /// The field's first byte in the struct.
    pub at: u32,
    /// The field's bytes.
    pub bytes: u32,
}

/// One parameter of a binary.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BinaryParam {
    /// The name its build gives it.
    pub name: &'static str,
    /// How it is passed.
    pub kind: BinaryParamKind,
    /// For a field of a struct passed by value: where. The name is then the field's path,
    /// `params.rank`.
    pub field: Option<BinaryField>,
    /// Whether the build keeps a byte's distance from this pointer in 32 bits. It then reaches
    /// [`RANGE32_BYTES`] and no further: beyond them a load gives zeros or other bytes and a store
    /// is lost, without a fault. Only a pointer has it.
    pub range32: bool,
    /// What the compiler took the value for a multiple of, a power of two: a number's own, an
    /// address's in bytes. 1 where it took nothing. A launch that gives another value gets wrong
    /// results, without a fault.
    pub multiple_of: u64,
}

/// The most bytes a buffer may have at a pointer with [`BinaryParam::range32`]: 2^31 - 2, the
/// length that the compiled code gives the buffer.
pub const RANGE32_BYTES: usize = (1 << 31) - 2;

/// A struct passed by value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BinaryStruct {
    /// Its place among the binary's parameters.
    pub param: u32,
    /// Its name.
    pub name: &'static str,
    /// Its bytes, as the compiled binary's own parameter record states them.
    pub bytes: u32,
    /// Every run `(at, bytes)` that no field covers, the padding between two fields and at the end
    /// included. The backend writes them as 0, or an address of its own where the binary's file
    /// says so.
    pub gaps: &'static [(u32, u32)],
}

/// Whether a collective is a full barrier: no rank's part of it ends before every rank began its
/// own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinaryBarrier {
    /// It is one.
    Full,
    /// One rank can end before another began.
    OneWay,
    /// The table does not say, so no contract may call it.
    Unstated,
}

/// A collective call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BinaryCollective {
    /// The backend's own number: all-reduce 0, all-gather 1, broadcast 2, reduce-scatter 3, send
    /// and receive 4.
    pub code: u8,
    /// Whether it is a full barrier, as the library documents the call. [`told_barrier`] checks it
    /// for the codes above; for any other the table is believed.
    pub barrier: BinaryBarrier,
}

/// What launching a binary calls.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinaryCall {
    /// A code object.
    Code,
    /// The matmul of the pinned library.
    MatmulLib,
    /// A collective.
    Collective(BinaryCollective),
}

/// A contract of a device's crate: its name, and the builds of each of its launches.
pub type ContractBuilds = (&'static str, &'static [&'static [&'static Binary]]);

/// The builds that one row of a contract's text names for one of its launches. `#[kernel_contract]`
/// writes `said` and `all` of the same tokens, those by which the contract itself reads the build.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NamedBuilds {
    /// The path in the text, with a space between two of its words.
    pub said: &'static str,
    /// Whether the path is a list, `each LIST`: the launch then takes the build of its rows.
    pub each: bool,
    /// The build, or those of the list.
    pub all: &'static [&'static Binary],
}

/// One code object or library call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Binary {
    /// The manifest's entry.
    pub entry: &'static str,
    /// What launching it calls.
    pub call: BinaryCall,
    /// Threads a block.
    pub block: [usize; 3],
    /// The whole, non-negative constants it was compiled for that say what it computes. A contract
    /// answers for each.
    pub consts: &'static [(&'static str, usize)],
    /// The constants that only set its speed. A contract may read one.
    pub tune: &'static [(&'static str, usize)],
    /// The constants that `consts` cannot hold, each with the manifest's own word: `-1`, `1.0`,
    /// `1e-06`, `"silu"`. A contract answers for each. One without a value, `null`, is left out.
    pub texts: &'static [(&'static str, &'static str)],
    /// The names in `consts` by which a list picks this build for a launch: of one, the rows it
    /// takes; of two, `low` and `high`, where it takes `low < rows <= high`. None for a build that
    /// stands in no list.
    pub picks: &'static [&'static str],
    /// The names in `consts` that make a block load positions it masks.
    pub masks: &'static [&'static str],
    /// The parameters, in the order the binary takes them.
    pub params: &'static [BinaryParam],
    /// The structs among them.
    pub structs: &'static [BinaryStruct],
}

/// What a contract's buffer is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinaryUse {
    /// Only read.
    Read,
    /// Only written.
    Write,
    /// Read and written.
    Both,
    /// Written by one launch, read by the same or a later one, dead after. Also a buffer of a rank
    /// that a launch reads or writes though its value is nobody's: what a rank sends that has
    /// nothing to send, or what it receives and nobody reads.
    Scratch,
    /// Written and never read.
    Unread,
    /// The pool: the part says which way.
    Pool,
    /// Named by facts; a launch may read it.
    Fact,
}

/// A number format, and all that anything asks of one. Those of [`FORMATS`] have their names in
/// [`formats`]; another crate makes its own with [`BinaryFormat::new`], and a contract names both
/// alike.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BinaryFormat {
    name: &'static str,
    bits: usize,
    elem: Option<BinaryTensorElem>,
    codec: Option<&'static str>,
    codec_args: &'static [u64],
    word: Option<u64>,
}

impl BinaryFormat {
    /// A format of another crate. A name, a codec and a number in an operation each stand for one
    /// format, so none of them may be a listed one's. The fields are private to this module, so
    /// every [`BinaryFormat`] is a listed one or passed these checks:
    ///
    /// ```
    /// use coral_plan_schema::binary::{BinaryFormat, BinaryTensorElem};
    /// #[allow(non_upper_case_globals, reason = "a contract names a format in small letters")]
    /// pub const f16_wide: BinaryFormat =
    ///     BinaryFormat::new("f16_wide", 16, Some(BinaryTensorElem::F16), Some("acme/f16-wide"), None);
    /// ```
    ///
    /// ```compile_fail,E0080
    /// use coral_plan_schema::binary::BinaryFormat;
    /// const FAKE: BinaryFormat = BinaryFormat::new("fake", 8, None, Some("coral/bf16"), None);
    /// ```
    ///
    /// ```compile_fail,E0451
    /// use coral_plan_schema::binary::BinaryFormat;
    /// const FAKE: BinaryFormat = BinaryFormat { name: "fake", bits: 8, elem: None, codec: None, codec_args: &[], word: None };
    /// ```
    #[track_caller]
    pub const fn new(
        name: &'static str,
        bits: usize,
        elem: Option<BinaryTensorElem>,
        codec: Option<&'static str>,
        word: Option<u64>,
    ) -> BinaryFormat {
        let f = BinaryFormat {
            name,
            bits,
            elem,
            codec,
            codec_args: &[],
            word,
        };
        if bits == 0 {
            refuse("a value of this format has no bits: ", name);
        }
        let mut i = 0;
        while i < FORMATS.len() {
            if shared(FORMATS[i], f) {
                refuse(
                    "the list of formats has the name, the codec or the number of this one: ",
                    name,
                );
            }
            i += 1;
        }
        let mut i = 0;
        while i < SCALED.len() {
            if let Some(id) = codec {
                if same(id, SCALED[i].codec) {
                    refuse("codes with a scale have the codec of this one: ", name);
                }
            }
            i += 1;
        }
        f
    }

    /// The same format with `words` for its codec, such as the bounds between which a number lies.
    /// A plan is asked for the codec with just these words.
    #[must_use]
    pub const fn with_words(self, words: &'static [u64]) -> BinaryFormat {
        BinaryFormat {
            codec_args: words,
            ..self
        }
    }

    /// The name contracts use.
    pub const fn name(self) -> &'static str {
        self.name
    }

    /// Bits a value.
    pub const fn bits(self) -> usize {
        self.bits
    }

    /// The element a tensor map over it has.
    pub const fn elem(self) -> Option<BinaryTensorElem> {
        self.elem
    }

    /// The id of the codec that reads its values in a plan; none where no codec is registered.
    pub const fn codec(self) -> Option<&'static str> {
        self.codec
    }

    /// The words of that codec; most have none.
    pub const fn words(self) -> &'static [u64] {
        self.codec_args
    }

    /// Its number as a word of an operation, where it has one.
    pub const fn word(self) -> Option<u64> {
        self.word
    }
}

const fn row(
    name: &'static str,
    bits: usize,
    elem: BinaryTensorElem,
    codec: Option<&'static str>,
    word: Option<u64>,
) -> BinaryFormat {
    BinaryFormat {
        name,
        bits,
        elem: Some(elem),
        codec,
        codec_args: &[],
        word,
    }
}

/// The one list of formats: name, bits, element of a tensor map, codec, number in an operation. A
/// format's place here is the number of its codec in a contract's views until the plan's stands
/// there ([`codec_place`]), and contracts written out by hand hold it: a new one goes to the end.
pub const FORMATS: [BinaryFormat; 14] = [
    row(
        "bf16",
        16,
        BinaryTensorElem::Bf16,
        Some("coral/bf16"),
        Some(0),
    ),
    row("f32", 32, BinaryTensorElem::F32, Some("coral/f32"), Some(1)),
    row(
        "fp8_e4m3",
        8,
        BinaryTensorElem::U8,
        Some("coral/fp8-e4m3"),
        None,
    ),
    row("fp4_e2m1", 4, BinaryTensorElem::U8, None, None),
    row("ue8m0", 8, BinaryTensorElem::U8, Some("coral/ue8m0"), None),
    row("i32", 32, BinaryTensorElem::I32, Some("coral/i32"), None),
    row("u32", 32, BinaryTensorElem::U32, Some("coral/u32"), None),
    row("i64", 64, BinaryTensorElem::I64, Some("coral/i64"), None),
    row("u8", 8, BinaryTensorElem::U8, Some("coral/u8"), None),
    row("f16", 16, BinaryTensorElem::F16, None, None),
    row("fp8_e5m2", 8, BinaryTensorElem::U8, None, None),
    row("u64", 64, BinaryTensorElem::U64, None, None),
    row("i8", 8, BinaryTensorElem::U8, None, None),
    row("tf32", 32, BinaryTensorElem::Tf32, None, None),
];

/// Codes that share a scale: what an element is, the code times its scale, is one format of a plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct BinaryScaled {
    /// The format of the codes.
    pub codes: BinaryFormat,
    /// The format of the scales.
    pub scales: BinaryFormat,
    /// The id of the codec that reads a code with its scale in a plan.
    pub codec: &'static str,
    /// The words of that codec.
    pub words: &'static [u64],
}

/// The one list of codes with scales. A pair's place here is part of its number in a contract's
/// views ([`scaled_with`]), so a new one goes to the end. The list is not public: generated code
/// imports every public name of this module, and a contract's text may have a constant of the same
/// name.
pub(crate) const SCALED: [BinaryScaled; 1] = [BinaryScaled {
    codes: formats::fp8_e4m3,
    scales: formats::f32,
    codec: "coral/fp8-e4m3-blk",
    words: &[0],
}];

/// Where the numbers of [`SCALED`] begin: past every place of [`FORMATS`], and below those of other
/// crates' formats.
const SCALED_FROM: u64 = 1 << 62;

/// For codes that share a scale: the number of the codec of the scales, and that of a code with its
/// scale. None: `codes` are in no pair of the list.
#[must_use]
pub const fn scaled_with(codes: BinaryFormat) -> Option<(u64, u64)> {
    let mut i = 0;
    while i < SCALED.len() {
        if same(SCALED[i].codes.name, codes.name) {
            return Some((codec_place(SCALED[i].scales), SCALED_FROM + i as u64));
        }
        i += 1;
    }
    None
}

/// The format of the list that has this name.
#[track_caller]
pub(crate) const fn listed_format(name: &str) -> BinaryFormat {
    let mut i = 0;
    while i < FORMATS.len() {
        if same(FORMATS[i].name, name) {
            return FORMATS[i];
        }
        i += 1;
    }
    refuse("the list of formats has none called ", name)
}

/// The formats of the list, under the names contracts use.
#[allow(non_upper_case_globals, reason = "these are the names of the formats")]
pub mod formats {
    use super::{listed_format, BinaryFormat};
    /// bf16.
    pub const bf16: BinaryFormat = listed_format("bf16");
    /// f32.
    pub const f32: BinaryFormat = listed_format("f32");
    /// FP8, 4 bits of exponent.
    pub const fp8_e4m3: BinaryFormat = listed_format("fp8_e4m3");
    /// FP4, two a byte. A tensor map over it is one over its bytes, so the innermost size is half
    /// the number of values.
    pub const fp4_e2m1: BinaryFormat = listed_format("fp4_e2m1");
    /// A power of two in a byte.
    pub const ue8m0: BinaryFormat = listed_format("ue8m0");
    /// i32.
    pub const i32: BinaryFormat = listed_format("i32");
    /// u32.
    pub const u32: BinaryFormat = listed_format("u32");
    /// i64.
    pub const i64: BinaryFormat = listed_format("i64");
    /// u8.
    pub const u8: BinaryFormat = listed_format("u8");
    /// f16.
    pub const f16: BinaryFormat = listed_format("f16");
    /// FP8, 5 bits of exponent.
    pub const fp8_e5m2: BinaryFormat = listed_format("fp8_e5m2");
    /// u64.
    pub const u64: BinaryFormat = listed_format("u64");
    /// i8.
    pub const i8: BinaryFormat = listed_format("i8");
    /// What a tensor map makes of f32 as it loads it. No buffer holds it: it has no codec, and a
    /// text says it of an f32 buffer in a map alone, `tmap(x as tf32, ..)`.
    pub const tf32: BinaryFormat = listed_format("tf32");
}

/// The number that stands for `f`'s codec in a contract's views until the plan's does: its place in
/// [`FORMATS`], and for a format of another crate a number past every place, made of its name.
pub const fn codec_place(f: BinaryFormat) -> u64 {
    let mut i = 0;
    while i < FORMATS.len() {
        if same(FORMATS[i].name, f.name) {
            return i as u64;
        }
        i += 1;
    }
    let (name, mut hash, mut i) = (f.name.as_bytes(), 0xCBF2_9CE4_8422_2325_u64, 0);
    while i < name.len() {
        hash = (hash ^ name[i] as u64).wrapping_mul(0x100_0000_01B3);
        i += 1;
    }
    hash | 1 << 63
}

/// Whether two formats have one name, one codec or one number in an operation.
const fn shared(a: BinaryFormat, b: BinaryFormat) -> bool {
    let codec = matches!((a.codec, b.codec), (Some(a), Some(b)) if same(a, b));
    let word = matches!((a.word, b.word), (Some(a), Some(b)) if a == b);
    same(a.name, b.name) || codec || word
}

/// Whether no plan can hold both formats: they are two, and share what stands for one alone, or a
/// number in a contract's views.
pub(crate) fn mixed_up(a: BinaryFormat, b: BinaryFormat) -> bool {
    a != b && (shared(a, b) || codec_place(a) == codec_place(b))
}

/// Whether two names are one. rustc evaluates each step, so the ends are read first: the fields of
/// a struct all begin alike, and the number formats end alike.
pub(crate) const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() || !a.is_empty() && a[0] != b[0] {
        return false;
    }
    let mut i = a.len();
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return false;
        }
    }
    true
}

/// Whether the collective `c` is a full barrier, as its table states it.
///
/// # Errors
///
/// The table states nothing, or is wrong on a code known here: a reduce, a gather and a
/// reduce-scatter are full barriers, a broadcast and a send with its receive are not.
pub const fn told_barrier(c: BinaryCollective) -> Result<bool, &'static str> {
    match (c.barrier, c.code) {
        (BinaryBarrier::Unstated, _) => {
            Err("the table does not say whether this collective is a full barrier: ")
        }
        (BinaryBarrier::Full, 2 | 4) => {
            Err("the table calls this one-way collective a full barrier: ")
        }
        (BinaryBarrier::OneWay, 0 | 1 | 3) => Err("the table calls this full barrier one-way: "),
        (BinaryBarrier::Full, _) => Ok(true),
        (BinaryBarrier::OneWay, _) => Ok(false),
    }
}
