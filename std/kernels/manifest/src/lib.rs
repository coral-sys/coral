//! **The verified parser for `coral-code-object 1` kernel manifests.** A kernel manifest
//! (`std/kernels/<arch>/kernels/<library>/manifests/<entry>.manifest`) is the line-oriented record
//! of one compiled kernel binary: its entry name, symbol, code digest, launch load and ABI.
//! [`parse_manifest`] reads one, and its `ensures` says the result is exactly `spec_parse` of the
//! bytes, so every refusal and every recorded field is the spec's. The parser is generic: it names
//! no kernel library, vendor or device, and binding a parsed manifest to a kernel's contract is a
//! separate step, not done here.
//!
//! The format, one line per fact. A line is split on ASCII whitespace into tokens; blank lines are
//! skipped.
//!
//! - The first line is the header, exactly the two tokens `coral-code-object 1`. A first line that
//!   is not a header is [`ManifestParseError::Header`]; a header of any other version, or with
//!   extra tokens, is [`ManifestParseError::Version`]. A second header line is not a manifest form.
//! - Required, once each: `entry <name>`, `code-sha256 <hex>`. A manifest describes a kernel
//!   binary, a kernel image or a vendor library call ([`CodeForm`]). A kernel binary's also
//!   requires, once each, `symbol <name>`, `block <x>[x<y>[x<z>]]` (each a u32, a missing
//!   dimension 1) and `shared <u32>`. A kernel image (one code object with many entries, a model's
//!   own kernels) is the one with `kernel <symbol> <block> <shared>` lines, one per entry, no two
//!   naming the same symbol ([`ManifestParseError::DuplicateKernel`]); it refuses the kernel
//!   binary's three lines ([`ManifestParseError::KernelLineInImage`]) and `vendor-lib`
//!   ([`ManifestParseError::ImageWithLibrary`]), and its `code-sha256` digests the whole image. A
//!   library call's is the one with a `vendor-lib` line (and no `kernel` lines), its `code-sha256`
//!   digests the library file, and it refuses the kernel binary's three lines
//!   ([`ManifestParseError::KernelLineInLibrary`]).
//! - Optional, at most once each, the value is the rest of the line (one or more tokens): `target`,
//!   `code-text-sha256`, `grid`, `cluster`, `mode`, `rows`, `vendor-lib`, `pdl`.
//! - Repeated, in file order: `param <name> <kind> <divisibility u64> [<hint>]` (the optional hint
//!   is one token, such as `range32`), `const <name> <value>` (a contract-local compile-time
//!   constant), `provenance <rest of line>`, `family <rest of line>` (a kernel family's
//!   declaration, read by the family's binder), `kernel <symbol> <block> <shared>` (a kernel
//!   image's entries), `abi <offset u64> <size u64>` (one parameter of the compiled binary, in
//!   order, as the build read it from the binary: [`AbiLine`]).
//!
//! The `target` line is also typed: [`ManifestTarget`] (vendor and architecture spans, warp width),
//! and a value that is not `<vendor>:<arch>:<warp>` is [`ManifestParseError::Target`].
//!
//! Any other line is [`ManifestParseError::Line`]. Numbers are decimal digits only, within the
//! field's width. The parse keeps every value as a [`ManifestSpan`] into the input, so it copies no
//! bytes and holds no nested containers.
//!
//! # What is established, and what is not
//!
//! Verus proves that the parser accepts and records exactly what its specification says. No code
//! here is trusted without proof, beyond Verus and vstd. A parsed manifest does not say that the
//! kernel binary exists, that its bytes have the recorded digest, or that the kernel does anything
//! in particular. The caller supplies the manifest's bytes and keeps them: the result holds
//! positions into them ([`ManifestSpan`]), not copies and not a borrow. Reading a position with
//! other bytes gives wrong text or a panic. A bad manifest is refused with a
//! [`ManifestParseError`].
//!
//! # Example
//!
//! ```
//! use coral_kernel_manifest::{parse_manifest, ManifestParseError};
//!
//! let text = "coral-code-object 1\nentry add\nsymbol kernel_add\ncode-sha256 ab12\nblock 128\nshared 0\n";
//! let manifest = parse_manifest(text.as_bytes()).expect("a complete manifest");
//! assert_eq!(&text[manifest.entry.start..manifest.entry.end], "add");
//!
//! let refused = parse_manifest(b"coral-code-object 2\n");
//! assert_eq!(refused, Err(ManifestParseError::Version));
//! ```
#![forbid(unsafe_code)]
#![allow(
    clippy::question_mark,
    reason = "verified exec code keeps the match form Verus has specifications for"
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

use vstd::prelude::*;
use vstd::slice::slice_subrange;

mod digest;
mod family;
pub use family::family_spans;
pub use digest::{decode_sha256, SHA256_BYTES, SHA256_HEX_DIGITS};
#[cfg(verus_keep_ghost)]
pub use digest::{
    spec_decode_sha256, spec_hex_value, spec_lower_hex, spec_sha256_byte, spec_sha256_hex,
};
mod lex;
pub use lex::{eq_bytes, number, skip_ws, tok_end, LineTokens};
#[cfg(verus_keep_ghost)]
pub use lex::{
    all_digits, dec, lemma_tok_eq_subrange, spec_find, spec_is_ws, spec_number, spec_rtrim,
    spec_skip_ws, spec_tok_end, spec_tokens, tok_eq,
};
use lex::{find, same_bytes, tokens};
mod target;
pub use target::{ManifestTarget, TARGET_SEP};
#[cfg(verus_keep_ghost)]
pub use target::spec_target_of;
use target::target_of;

pub use enums::{CodeForm, LineKey, ManifestParseError, RequiredLine};

/// The enums with fields, apart so the lint exception below covers only Verus's generated
/// accessors.
#[cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented `arrow_*` field accessors to an enum with fields; plain cargo, which has no accessors, still denies a missing variant or field doc"
    )
)]
mod enums {
    use super::*;

    verus! {

/// **A required manifest line**, named by a missing-line refusal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RequiredLine {
    /// `entry <name>`.
    Entry,
    /// `symbol <name>`.
    Symbol,
    /// `code-sha256 <hex>`.
    CodeSha256,
    /// `block <x>[x<y>[x<z>]]`.
    Block,
    /// `shared <u32>`.
    Shared,
}

/// **Why a manifest is refused.** `at` is the byte offset of the refused line's first byte.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ManifestParseError {
    /// The first line is not a `coral-code-object` header.
    Header,
    /// The header names another version than `1`, or has extra tokens.
    Version,
    /// A line that is not one of the manifest's forms (an unknown key or a wrong token count).
    Line {
        #[doc = "The line's byte offset."]
        at: usize,
    },
    /// A line that may appear once appears again.
    Duplicate {
        #[doc = "The repeated line's byte offset."]
        at: usize,
    },
    /// A number field that is not decimal digits or does not fit its width.
    Number {
        #[doc = "The line's byte offset."]
        at: usize,
    },
    /// A `target` line that is not `<vendor>:<arch>:<warp>` (exactly two `:`, non-empty names, a
    /// `u32` warp).
    Target {
        #[doc = "The line's byte offset."]
        at: usize,
    },
    /// A required line is missing.
    Missing {
        #[doc = "The missing line."]
        line: RequiredLine,
    },
    /// A library-call manifest (one with a `vendor-lib` line) has a kernel binary's line (`symbol`,
    /// `block` or `shared`): a library call has no kernel symbol and no launch geometry.
    KernelLineInLibrary {
        #[doc = "The kernel binary's line."]
        line: RequiredLine,
    },
    /// A kernel image (a manifest with `kernel` lines) also has a kernel binary's line (`symbol`,
    /// `block` or `shared`): an image's symbols and launch loads are its `kernel` lines.
    KernelLineInImage {
        #[doc = "The kernel binary's line."]
        line: RequiredLine,
    },
    /// A kernel image also has a `vendor-lib` line: an image is its own code, not a vendor library
    /// call.
    ImageWithLibrary,
    /// A `kernel` line names a symbol an earlier `kernel` line already named.
    DuplicateKernel {
        #[doc = "The repeated line's byte offset."]
        at: usize,
    },
}

/// **What the manifest's code is**: a kernel binary, with its symbol and launch load, a kernel
/// image, one code object whose entries are the `kernel` lines (in [`ParsedManifest::kernels`]), or
/// a library the call goes through (the `vendor-lib` line, in [`OptionalLines::vendor_lib`]), whose
/// file the `code-sha256` digests.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CodeForm {
    /// A kernel binary.
    Kernel(KernelLine),
    /// A vendor library call.
    Library,
    /// A kernel image: its entries are [`ParsedManifest::kernels`], at least one.
    Image,
}

/// **The key of a manifest line**: its first token.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LineKey {
    /// `coral-code-object`.
    Header,
    /// `entry`.
    Entry,
    /// `symbol`.
    Symbol,
    /// `code-sha256`.
    CodeSha256,
    /// `block`.
    Block,
    /// `shared`.
    Shared,
    /// `param`.
    Param,
    /// `const`.
    Const,
    /// `provenance`.
    Provenance,
    /// `family`.
    Family,
    /// `target`.
    Target,
    /// `code-text-sha256`.
    CodeTextSha256,
    /// `grid`.
    Grid,
    /// `cluster`.
    Cluster,
    /// `mode`.
    Mode,
    /// `rows`.
    Rows,
    /// `vendor-lib`.
    VendorLib,
    /// `pdl`.
    Pdl,
    /// `kernel`.
    Kernel,
    /// `abi`.
    Abi,
    /// Any other first token.
    Unknown,
}

} // verus!
}

verus! {

/// `coral-code-object`.
pub const KW_HEADER: [u8; 17] = [
    99,
    111,
    114,
    97,
    108,
    45,
    99,
    111,
    100,
    101,
    45,
    111,
    98,
    106,
    101,
    99,
    116,
];

/// `1`, the only manifest version.
pub const KW_VERSION_1: [u8; 1] = [49];

/// `entry`.
pub const KW_ENTRY: [u8; 5] = [101, 110, 116, 114, 121];

/// `symbol`.
pub const KW_SYMBOL: [u8; 6] = [115, 121, 109, 98, 111, 108];

/// `code-sha256`.
pub const KW_CODE_SHA256: [u8; 11] = [99, 111, 100, 101, 45, 115, 104, 97, 50, 53, 54];

/// `block`.
pub const KW_BLOCK: [u8; 5] = [98, 108, 111, 99, 107];

/// `shared`.
pub const KW_SHARED: [u8; 6] = [115, 104, 97, 114, 101, 100];

/// `param`.
pub const KW_PARAM: [u8; 5] = [112, 97, 114, 97, 109];

/// `const`.
pub const KW_CONST: [u8; 5] = [99, 111, 110, 115, 116];

/// `provenance`.
pub const KW_PROVENANCE: [u8; 10] = [112, 114, 111, 118, 101, 110, 97, 110, 99, 101];

/// `target`.
pub const KW_TARGET: [u8; 6] = [116, 97, 114, 103, 101, 116];

/// `code-text-sha256`.
pub const KW_CODE_TEXT_SHA256: [u8; 16] = [
    99,
    111,
    100,
    101,
    45,
    116,
    101,
    120,
    116,
    45,
    115,
    104,
    97,
    50,
    53,
    54,
];

/// `grid`.
pub const KW_GRID: [u8; 4] = [103, 114, 105, 100];

/// `cluster`.
pub const KW_CLUSTER: [u8; 7] = [99, 108, 117, 115, 116, 101, 114];

/// `mode`.
pub const KW_MODE: [u8; 4] = [109, 111, 100, 101];

/// `rows`.
pub const KW_ROWS: [u8; 4] = [114, 111, 119, 115];

/// `vendor-lib`.
pub const KW_VENDOR_LIB: [u8; 10] = [118, 101, 110, 100, 111, 114, 45, 108, 105, 98];

/// `pdl`.
pub const KW_PDL: [u8; 3] = [112, 100, 108];

/// `family`.
pub const KW_FAMILY: [u8; 6] = [102, 97, 109, 105, 108, 121];

/// `kernel`.
pub const KW_KERNEL: [u8; 6] = [107, 101, 114, 110, 101, 108];

/// `abi`.
pub const KW_ABI: [u8; 3] = [97, 98, 105];

/// The letter `x` that separates a block's dimensions.
pub const DIM_SEP: u8 = 120;

/// The newline byte that ends a line.
pub const NEWLINE: u8 = 10;

/// **A half-open byte range `[start, end)` of the manifest's bytes.**
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ManifestSpan {
    /// The first byte.
    pub start: usize,
    /// One past the last byte.
    pub end: usize,
}

/// **A `param <name> <kind> <divisibility> [<hint>]` line**: one launch parameter, in order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ParamLine {
    /// The parameter's name.
    pub name: ManifestSpan,
    /// Its kind as the manifest writes it (`ptr`, `i32`, `null`, ...).
    pub kind: ManifestSpan,
    /// The divisibility the compiler specialized it to.
    pub divisibility: u64,
    /// The optional trailing compiler hint (`range32`: the value fits in 32 bits).
    pub hint: Option<ManifestSpan>,
}

/// **An `abi <offset> <size>` line**: one parameter of the compiled binary, in order, as the build
/// read it from the binary's own metadata (CUDA `.nv.info` parameter records, AMD code object
/// `.args`): its byte offset in the parameter block and its size in bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AbiLine {
    /// The parameter's byte offset.
    pub offset: u64,
    /// The parameter's size in bytes.
    pub size: u64,
}

/// **A thread block's size**, `block <x>[x<y>[x<z>]]` (a missing dimension is 1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlockDims {
    /// Threads along x.
    pub x: u32,
    /// Threads along y.
    pub y: u32,
    /// Threads along z.
    pub z: u32,
}

/// **One kernel's launch facts**: its entry symbol, thread block and dynamic shared memory (a
/// kernel binary's `symbol`, `block` and `shared` lines, each required once there and refused in a
/// library-call manifest, or one `kernel` line of a kernel image).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KernelLine {
    /// The kernel's entry symbol.
    pub symbol: ManifestSpan,
    /// The thread block size.
    pub block: BlockDims,
    /// The dynamic shared memory, in bytes.
    pub shared: u32,
}

/// **A `const <name> <value>` line**: one contract-local compile-time constant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ConstLine {
    /// The constant's name.
    pub name: ManifestSpan,
    /// Its value as the manifest writes it.
    pub value: ManifestSpan,
}

/// **The optional once-only lines**, each the rest of its line after the key.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OptionalLines {
    /// `target <rest>`.
    pub target: Option<ManifestSpan>,
    /// `code-text-sha256 <rest>`.
    pub code_text_sha256: Option<ManifestSpan>,
    /// `grid <rest>`.
    pub grid: Option<ManifestSpan>,
    /// `cluster <rest>`.
    pub cluster: Option<ManifestSpan>,
    /// `mode <rest>`.
    pub mode: Option<ManifestSpan>,
    /// `rows <rest>`.
    pub rows: Option<ManifestSpan>,
    /// `vendor-lib <rest>`.
    pub vendor_lib: Option<ManifestSpan>,
    /// `pdl <rest>`: the kernel's programmatic dependent launch behavior (`wait-first`: it waits on
    /// its dependency before any memory access).
    pub pdl: Option<ManifestSpan>,
}

/// **The once-only lines seen so far** during a parse.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Singles {
    /// `entry`.
    pub entry: Option<ManifestSpan>,
    /// `symbol`.
    pub symbol: Option<ManifestSpan>,
    /// `code-sha256`.
    pub code_sha256: Option<ManifestSpan>,
    /// `block`.
    pub block: Option<BlockDims>,
    /// `shared`.
    pub shared: Option<u32>,
    /// The optional lines.
    pub optional: OptionalLines,
    /// The typed `target` line.
    pub target: Option<ManifestTarget>,
}

/// **A parsed manifest**: every line's value, as spans into the parsed bytes.
#[derive(Debug, PartialEq, Eq)]
pub struct ParsedManifest {
    /// The entry the manifest is filed under.
    pub entry: ManifestSpan,
    /// The SHA-256 of the code object (a kernel binary, a kernel image, or the library file a
    /// library call goes through), as hex.
    pub code_sha256: ManifestSpan,
    /// A kernel binary (with its symbol and launch load), a kernel image or a library call.
    pub code: CodeForm,
    /// The optional once-only lines.
    pub optional: OptionalLines,
    /// The `target` line, typed.
    pub target: Option<ManifestTarget>,
    /// The launch parameters, in order.
    pub params: Vec<ParamLine>,
    /// The compile-time constants, in order.
    pub consts: Vec<ConstLine>,
    /// The provenance lines, in order.
    pub provenance: Vec<ManifestSpan>,
    /// The family lines, in order.
    pub family: Vec<ManifestSpan>,
    /// A kernel image's `kernel` lines, in order; empty unless `code` is [`CodeForm::Image`].
    pub kernels: Vec<KernelLine>,
    /// The compiled binary's parameters, in order (`abi` lines).
    pub abis: Vec<AbiLine>,
}

/// **The spec value of a [`ParsedManifest`]**: the same fields, with sequences for the repeated
/// lines.
pub struct ParsedManifestView {
    /// See [`ParsedManifest::entry`].
    pub entry: ManifestSpan,
    /// See [`ParsedManifest::code_sha256`].
    pub code_sha256: ManifestSpan,
    /// See [`ParsedManifest::code`].
    pub code: CodeForm,
    /// See [`ParsedManifest::optional`].
    pub optional: OptionalLines,
    /// See [`ParsedManifest::target`].
    pub target: Option<ManifestTarget>,
    /// See [`ParsedManifest::params`].
    pub params: Seq<ParamLine>,
    /// See [`ParsedManifest::consts`].
    pub consts: Seq<ConstLine>,
    /// See [`ParsedManifest::provenance`].
    pub provenance: Seq<ManifestSpan>,
    /// See [`ParsedManifest::family`].
    pub family: Seq<ManifestSpan>,
    /// See [`ParsedManifest::kernels`].
    pub kernels: Seq<KernelLine>,
    /// See [`ParsedManifest::abis`].
    pub abis: Seq<AbiLine>,
}

impl View for ParsedManifest {
    type V = ParsedManifestView;

    open spec fn view(&self) -> ParsedManifestView {
        ParsedManifestView {
            entry: self.entry,
            code_sha256: self.code_sha256,
            code: self.code,
            optional: self.optional,
            target: self.target,
            params: self.params@,
            consts: self.consts@,
            provenance: self.provenance@,
            family: self.family@,
            kernels: self.kernels@,
            abis: self.abis@,
        }
    }
}

/// **A parse in progress**: whether the header was seen, the once-only lines and the repeated lines
/// so far.
pub struct ParseState {
    /// The header line was read.
    pub header: bool,
    /// The once-only lines so far.
    pub singles: Singles,
    /// The `param` lines so far.
    pub params: Vec<ParamLine>,
    /// The `const` lines so far.
    pub consts: Vec<ConstLine>,
    /// The `provenance` lines so far.
    pub provenance: Vec<ManifestSpan>,
    /// The `family` lines so far.
    pub family: Vec<ManifestSpan>,
    /// The `kernel` lines so far.
    pub kernels: Vec<KernelLine>,
    /// The `abi` lines so far.
    pub abis: Vec<AbiLine>,
}

/// **The spec value of a [`ParseState`].**
pub struct ParseStateView {
    /// See [`ParseState::header`].
    pub header: bool,
    /// See [`ParseState::singles`].
    pub singles: Singles,
    /// See [`ParseState::params`].
    pub params: Seq<ParamLine>,
    /// See [`ParseState::consts`].
    pub consts: Seq<ConstLine>,
    /// See [`ParseState::provenance`].
    pub provenance: Seq<ManifestSpan>,
    /// See [`ParseState::family`].
    pub family: Seq<ManifestSpan>,
    /// See [`ParseState::kernels`].
    pub kernels: Seq<KernelLine>,
    /// See [`ParseState::abis`].
    pub abis: Seq<AbiLine>,
}

impl View for ParseState {
    type V = ParseStateView;

    open spec fn view(&self) -> ParseStateView {
        ParseStateView {
            header: self.header,
            singles: self.singles,
            params: self.params@,
            consts: self.consts@,
            provenance: self.provenance@,
            family: self.family@,
            kernels: self.kernels@,
            abis: self.abis@,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The spec.
// ---------------------------------------------------------------------------------------------------------------
/// The key the token `[s, e)` names.
pub closed spec fn spec_key(b: Seq<u8>, s: int, e: int) -> LineKey {
    if tok_eq(b, s, e, KW_HEADER@) {
        LineKey::Header
    } else if tok_eq(b, s, e, KW_ENTRY@) {
        LineKey::Entry
    } else if tok_eq(b, s, e, KW_SYMBOL@) {
        LineKey::Symbol
    } else if tok_eq(b, s, e, KW_CODE_SHA256@) {
        LineKey::CodeSha256
    } else if tok_eq(b, s, e, KW_BLOCK@) {
        LineKey::Block
    } else if tok_eq(b, s, e, KW_SHARED@) {
        LineKey::Shared
    } else if tok_eq(b, s, e, KW_PARAM@) {
        LineKey::Param
    } else if tok_eq(b, s, e, KW_CONST@) {
        LineKey::Const
    } else if tok_eq(b, s, e, KW_PROVENANCE@) {
        LineKey::Provenance
    } else if tok_eq(b, s, e, KW_FAMILY@) {
        LineKey::Family
    } else if tok_eq(b, s, e, KW_TARGET@) {
        LineKey::Target
    } else if tok_eq(b, s, e, KW_CODE_TEXT_SHA256@) {
        LineKey::CodeTextSha256
    } else if tok_eq(b, s, e, KW_GRID@) {
        LineKey::Grid
    } else if tok_eq(b, s, e, KW_CLUSTER@) {
        LineKey::Cluster
    } else if tok_eq(b, s, e, KW_MODE@) {
        LineKey::Mode
    } else if tok_eq(b, s, e, KW_ROWS@) {
        LineKey::Rows
    } else if tok_eq(b, s, e, KW_VENDOR_LIB@) {
        LineKey::VendorLib
    } else if tok_eq(b, s, e, KW_PDL@) {
        LineKey::Pdl
    } else if tok_eq(b, s, e, KW_KERNEL@) {
        LineKey::Kernel
    } else if tok_eq(b, s, e, KW_ABI@) {
        LineKey::Abi
    } else {
        LineKey::Unknown
    }
}

/// The block size `[s, e)` writes: one to three numbers of at most `u32::MAX`, separated by `x`; a
/// missing dimension is 1.
pub closed spec fn spec_dims(b: Seq<u8>, s: int, e: int) -> Option<BlockDims> {
    let x1 = spec_find(b, s, e, DIM_SEP);
    let x2 = spec_find(b, x1 + 1, e, DIM_SEP);
    let x3 = spec_find(b, x2 + 1, e, DIM_SEP);
    let d0 = spec_number(b, s, x1, u32::MAX as u64);
    let d1 = if x1 < e {
        spec_number(b, x1 + 1, x2, u32::MAX as u64)
    } else {
        Some(1u64)
    };
    let d2 = if x2 < e {
        spec_number(b, x2 + 1, x3, u32::MAX as u64)
    } else {
        Some(1u64)
    };
    if x3 < e {
        None
    } else {
        match (d0, d1, d2) {
            (Some(x), Some(y), Some(z)) => Some(
                BlockDims { x: x as u32, y: y as u32, z: z as u32 },
            ),
            _ => None,
        }
    }
}

/// The optional line `k` names in `o`; `None` for a key that is not an optional line.
pub closed spec fn optional_get(o: OptionalLines, k: LineKey) -> Option<ManifestSpan> {
    match k {
        LineKey::Target => o.target,
        LineKey::CodeTextSha256 => o.code_text_sha256,
        LineKey::Grid => o.grid,
        LineKey::Cluster => o.cluster,
        LineKey::Mode => o.mode,
        LineKey::Rows => o.rows,
        LineKey::VendorLib => o.vendor_lib,
        LineKey::Pdl => o.pdl,
        _ => None,
    }
}

/// `o` with the optional line `k` set to `v`.
pub closed spec fn optional_set(o: OptionalLines, k: LineKey, v: ManifestSpan) -> OptionalLines {
    match k {
        LineKey::Target => OptionalLines { target: Some(v), ..o },
        LineKey::CodeTextSha256 => OptionalLines { code_text_sha256: Some(v), ..o },
        LineKey::Grid => OptionalLines { grid: Some(v), ..o },
        LineKey::Cluster => OptionalLines { cluster: Some(v), ..o },
        LineKey::Mode => OptionalLines { mode: Some(v), ..o },
        LineKey::Rows => OptionalLines { rows: Some(v), ..o },
        LineKey::VendorLib => OptionalLines { vendor_lib: Some(v), ..o },
        LineKey::Pdl => OptionalLines { pdl: Some(v), ..o },
        _ => o,
    }
}

/// `k` is one of the optional once-only lines.
pub open spec fn is_optional(k: LineKey) -> bool {
    match k {
        LineKey::Target
        | LineKey::CodeTextSha256
        | LineKey::Grid
        | LineKey::Cluster
        | LineKey::Mode
        | LineKey::Rows
        | LineKey::VendorLib
        | LineKey::Pdl => true,
        _ => false,
    }
}

/// The spans `a` and `c` lie in `b` and hold the same bytes.
pub closed spec fn span_eq(b: Seq<u8>, a: ManifestSpan, c: ManifestSpan) -> bool {
    &&& a.start <= a.end <= b.len()
    &&& c.start <= c.end <= b.len()
    &&& a.end - a.start == c.end - c.start
    &&& forall|j: int| 0 <= j < a.end - a.start ==> #[trigger] b[a.start + j] == b[c.start + j]
}

/// Some kernel line in `ks` names the symbol `sym` holds.
pub closed spec fn spec_has_symbol(b: Seq<u8>, ks: Seq<KernelLine>, sym: ManifestSpan) -> bool {
    exists|i: int| 0 <= i < ks.len() && span_eq(b, ks[i].symbol, sym)
}

/// One non-blank line after the header, with tokens `t`, starting at byte `at`.
pub closed spec fn spec_line(b: Seq<u8>, t: LineTokens, at: usize, st: ParseStateView) -> Result<
    ParseStateView,
    ManifestParseError,
> {
    let one = ManifestSpan { start: t.s1, end: t.e1 };
    let sg = st.singles;
    let k = spec_key(b, t.s0 as int, t.e0 as int);
    match k {
        LineKey::Entry => if t.count != 2 {
            Err(ManifestParseError::Line { at })
        } else if sg.entry is Some {
            Err(ManifestParseError::Duplicate { at })
        } else {
            Ok(ParseStateView { singles: Singles { entry: Some(one), ..sg }, ..st })
        },
        LineKey::Symbol => if t.count != 2 {
            Err(ManifestParseError::Line { at })
        } else if sg.symbol is Some {
            Err(ManifestParseError::Duplicate { at })
        } else {
            Ok(ParseStateView { singles: Singles { symbol: Some(one), ..sg }, ..st })
        },
        LineKey::CodeSha256 => if t.count != 2 {
            Err(ManifestParseError::Line { at })
        } else if sg.code_sha256 is Some {
            Err(ManifestParseError::Duplicate { at })
        } else {
            Ok(ParseStateView { singles: Singles { code_sha256: Some(one), ..sg }, ..st })
        },
        LineKey::Block => if t.count != 2 {
            Err(ManifestParseError::Line { at })
        } else if sg.block is Some {
            Err(ManifestParseError::Duplicate { at })
        } else {
            match spec_dims(b, t.s1 as int, t.e1 as int) {
                Some(v) => Ok(ParseStateView { singles: Singles { block: Some(v), ..sg }, ..st }),
                None => Err(ManifestParseError::Number { at }),
            }
        },
        LineKey::Shared => if t.count != 2 {
            Err(ManifestParseError::Line { at })
        } else if sg.shared is Some {
            Err(ManifestParseError::Duplicate { at })
        } else {
            match spec_number(b, t.s1 as int, t.e1 as int, u32::MAX as u64) {
                Some(v) => Ok(
                    ParseStateView { singles: Singles { shared: Some(v as u32), ..sg }, ..st },
                ),
                None => Err(ManifestParseError::Number { at }),
            }
        },
        LineKey::Param => if t.count != 4 && t.count != 5 {
            Err(ManifestParseError::Line { at })
        } else {
            let hint = if t.count == 5 {
                Some(ManifestSpan { start: t.s4, end: t.e4 })
            } else {
                None
            };
            match spec_number(b, t.s3 as int, t.e3 as int, u64::MAX) {
                Some(v) => Ok(
                    ParseStateView {
                        params: st.params.push(
                            ParamLine {
                                name: one,
                                kind: ManifestSpan { start: t.s2, end: t.e2 },
                                divisibility: v,
                                hint,
                            },
                        ),
                        ..st
                    },
                ),
                None => Err(ManifestParseError::Number { at }),
            }
        },
        LineKey::Const => if t.count != 3 {
            Err(ManifestParseError::Line { at })
        } else {
            Ok(
                ParseStateView {
                    consts: st.consts.push(
                        ConstLine { name: one, value: ManifestSpan { start: t.s2, end: t.e2 } },
                    ),
                    ..st
                },
            )
        },
        LineKey::Provenance => if t.count < 2 {
            Err(ManifestParseError::Line { at })
        } else {
            Ok(
                ParseStateView {
                    provenance: st.provenance.push(ManifestSpan { start: t.s1, end: t.rest_end }),
                    ..st
                },
            )
        },
        LineKey::Family => if t.count < 2 {
            Err(ManifestParseError::Line { at })
        } else {
            Ok(
                ParseStateView {
                    family: st.family.push(ManifestSpan { start: t.s1, end: t.rest_end }),
                    ..st
                },
            )
        },
        LineKey::Abi => if t.count != 3 {
            Err(ManifestParseError::Line { at })
        } else {
            match (
                spec_number(b, t.s1 as int, t.e1 as int, u64::MAX),
                spec_number(b, t.s2 as int, t.e2 as int, u64::MAX),
            ) {
                (Some(offset), Some(size)) => Ok(
                    ParseStateView { abis: st.abis.push(AbiLine { offset, size }), ..st },
                ),
                _ => Err(ManifestParseError::Number { at }),
            }
        },
        LineKey::Kernel => if t.count != 4 {
            Err(ManifestParseError::Line { at })
        } else {
            match (
                spec_dims(b, t.s2 as int, t.e2 as int),
                spec_number(b, t.s3 as int, t.e3 as int, u32::MAX as u64),
            ) {
                (Some(block), Some(shared)) => if spec_has_symbol(b, st.kernels, one) {
                    Err(ManifestParseError::DuplicateKernel { at })
                } else {
                    Ok(
                        ParseStateView {
                            kernels: st.kernels.push(
                                KernelLine { symbol: one, block, shared: shared as u32 },
                            ),
                            ..st
                        },
                    )
                },
                _ => Err(ManifestParseError::Number { at }),
            }
        },
        LineKey::Target => if t.count != 2 {
            Err(ManifestParseError::Line { at })
        } else if sg.optional.target is Some {
            Err(ManifestParseError::Duplicate { at })
        } else {
            match spec_target_of(b, t.s1 as int, t.e1 as int) {
                Some(tg) => Ok(
                    ParseStateView {
                        singles: Singles {
                            optional: optional_set(sg.optional, LineKey::Target, one),
                            target: Some(tg),
                            ..sg
                        },
                        ..st
                    },
                ),
                None => Err(ManifestParseError::Target { at }),
            }
        },
        _ => if !is_optional(k) || t.count < 2 {
            Err(ManifestParseError::Line { at })
        } else if optional_get(sg.optional, k) is Some {
            Err(ManifestParseError::Duplicate { at })
        } else {
            let v = ManifestSpan { start: t.s1, end: t.rest_end };
            Ok(
                ParseStateView {
                    singles: Singles { optional: optional_set(sg.optional, k, v), ..sg },
                    ..st
                },
            )
        },
    }
}

/// One line `[ls, le)`: the header if none was read yet, else a blank line or `spec_line`.
pub closed spec fn spec_step(b: Seq<u8>, ls: int, le: int, st: ParseStateView) -> Result<
    ParseStateView,
    ManifestParseError,
> {
    let t = spec_tokens(b, ls, le);
    if !st.header {
        if (t.s0 as int) < le && spec_key(b, t.s0 as int, t.e0 as int) == LineKey::Header {
            if t.count == 2 && tok_eq(b, t.s1 as int, t.e1 as int, KW_VERSION_1@) {
                Ok(ParseStateView { header: true, ..st })
            } else {
                Err(ManifestParseError::Version)
            }
        } else {
            Err(ManifestParseError::Header)
        }
    } else if (t.s0 as int) >= le {
        Ok(st)
    } else {
        spec_line(b, t, ls as usize, st)
    }
}

/// The parse from byte `pos` on, with the current line starting at `ls`: each newline ends a line,
/// and the end of the bytes ends the last one.
pub closed spec fn spec_scan(b: Seq<u8>, pos: int, ls: int, st: ParseStateView) -> Result<
    ParseStateView,
    ManifestParseError,
>
    decreases b.len() - pos,
{
    if pos >= b.len() {
        spec_step(b, ls, b.len() as int, st)
    } else if b[pos] == NEWLINE {
        match spec_step(b, ls, pos, st) {
            Ok(st2) => spec_scan(b, pos + 1, pos + 1, st2),
            Err(e) => Err(e),
        }
    } else {
        spec_scan(b, pos + 1, ls, st)
    }
}

/// The empty parse state.
pub closed spec fn spec_init() -> ParseStateView {
    let none = OptionalLines {
        target: None,
        code_text_sha256: None,
        grid: None,
        cluster: None,
        mode: None,
        rows: None,
        vendor_lib: None,
        pdl: None,
    };
    ParseStateView {
        header: false,
        singles: Singles {
            entry: None,
            symbol: None,
            code_sha256: None,
            block: None,
            shared: None,
            optional: none,
            target: None,
        },
        params: Seq::empty(),
        consts: Seq::empty(),
        provenance: Seq::empty(),
        family: Seq::empty(),
        kernels: Seq::empty(),
        abis: Seq::empty(),
    }
}

/// The manifest a finished parse state describes, if every required line was read.
pub closed spec fn spec_finish(st: ParseStateView) -> Result<
    ParsedManifestView,
    ManifestParseError,
> {
    let sg = st.singles;
    match spec_code(sg, st.kernels.len() > 0) {
        Err(e) => Err(e),
        Ok(code) => match (sg.entry, sg.code_sha256) {
            (None, _) => Err(ManifestParseError::Missing { line: RequiredLine::Entry }),
            (_, None) => Err(ManifestParseError::Missing { line: RequiredLine::CodeSha256 }),
            (Some(entry), Some(code_sha256)) => Ok(
                ParsedManifestView {
                    entry,
                    code_sha256,
                    code,
                    optional: sg.optional,
                    target: sg.target,
                    params: st.params,
                    consts: st.consts,
                    provenance: st.provenance,
                    family: st.family,
                    kernels: st.kernels,
                    abis: st.abis,
                },
            ),
        },
    }
}

/// **What the code is**: with `kernel` lines (`image`) a kernel image, which takes neither the
/// kernel binary's lines nor `vendor-lib`; else with a `vendor-lib` line a library call, which
/// takes none of the kernel binary's lines; else a kernel binary, which takes each of them.
pub closed spec fn spec_code(sg: Singles, image: bool) -> Result<CodeForm, ManifestParseError> {
    if image {
        if sg.optional.vendor_lib is Some {
            Err(ManifestParseError::ImageWithLibrary)
        } else if sg.symbol is Some {
            Err(ManifestParseError::KernelLineInImage { line: RequiredLine::Symbol })
        } else if sg.block is Some {
            Err(ManifestParseError::KernelLineInImage { line: RequiredLine::Block })
        } else if sg.shared is Some {
            Err(ManifestParseError::KernelLineInImage { line: RequiredLine::Shared })
        } else {
            Ok(CodeForm::Image)
        }
    } else if sg.optional.vendor_lib is Some {
        if sg.symbol is Some {
            Err(ManifestParseError::KernelLineInLibrary { line: RequiredLine::Symbol })
        } else if sg.block is Some {
            Err(ManifestParseError::KernelLineInLibrary { line: RequiredLine::Block })
        } else if sg.shared is Some {
            Err(ManifestParseError::KernelLineInLibrary { line: RequiredLine::Shared })
        } else {
            Ok(CodeForm::Library)
        }
    } else {
        match (sg.symbol, sg.block, sg.shared) {
            (None, _, _) => Err(ManifestParseError::Missing { line: RequiredLine::Symbol }),
            (_, None, _) => Err(ManifestParseError::Missing { line: RequiredLine::Block }),
            (_, _, None) => Err(ManifestParseError::Missing { line: RequiredLine::Shared }),
            (Some(symbol), Some(block), Some(shared)) => Ok(
                CodeForm::Kernel(KernelLine { symbol, block, shared }),
            ),
        }
    }
}

/// **The manifest `bytes` describe**, or why they describe none.
pub open spec fn spec_parse(bytes: Seq<u8>) -> Result<ParsedManifestView, ManifestParseError> {
    match spec_scan(bytes, 0, 0, spec_init()) {
        Ok(st) => spec_finish(st),
        Err(e) => Err(e),
    }
}

/// The spec value of a parse result.
pub open spec fn parse_view(r: Result<ParsedManifest, ManifestParseError>) -> Result<
    ParsedManifestView,
    ManifestParseError,
> {
    match r {
        Ok(m) => Ok(m@),
        Err(e) => Err(e),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The exec parser.
// ---------------------------------------------------------------------------------------------------------------
fn key_of(b: &[u8], s: usize, e: usize) -> (k: LineKey)
    requires
        s <= e <= b@.len(),
    ensures
        k == spec_key(b@, s as int, e as int),
{
    if eq_bytes(b, s, e, KW_HEADER.as_slice()) {
        LineKey::Header
    } else if eq_bytes(b, s, e, KW_ENTRY.as_slice()) {
        LineKey::Entry
    } else if eq_bytes(b, s, e, KW_SYMBOL.as_slice()) {
        LineKey::Symbol
    } else if eq_bytes(b, s, e, KW_CODE_SHA256.as_slice()) {
        LineKey::CodeSha256
    } else if eq_bytes(b, s, e, KW_BLOCK.as_slice()) {
        LineKey::Block
    } else if eq_bytes(b, s, e, KW_SHARED.as_slice()) {
        LineKey::Shared
    } else if eq_bytes(b, s, e, KW_PARAM.as_slice()) {
        LineKey::Param
    } else if eq_bytes(b, s, e, KW_CONST.as_slice()) {
        LineKey::Const
    } else if eq_bytes(b, s, e, KW_PROVENANCE.as_slice()) {
        LineKey::Provenance
    } else if eq_bytes(b, s, e, KW_FAMILY.as_slice()) {
        LineKey::Family
    } else if eq_bytes(b, s, e, KW_TARGET.as_slice()) {
        LineKey::Target
    } else if eq_bytes(b, s, e, KW_CODE_TEXT_SHA256.as_slice()) {
        LineKey::CodeTextSha256
    } else if eq_bytes(b, s, e, KW_GRID.as_slice()) {
        LineKey::Grid
    } else if eq_bytes(b, s, e, KW_CLUSTER.as_slice()) {
        LineKey::Cluster
    } else if eq_bytes(b, s, e, KW_MODE.as_slice()) {
        LineKey::Mode
    } else if eq_bytes(b, s, e, KW_ROWS.as_slice()) {
        LineKey::Rows
    } else if eq_bytes(b, s, e, KW_VENDOR_LIB.as_slice()) {
        LineKey::VendorLib
    } else if eq_bytes(b, s, e, KW_PDL.as_slice()) {
        LineKey::Pdl
    } else if eq_bytes(b, s, e, KW_KERNEL.as_slice()) {
        LineKey::Kernel
    } else if eq_bytes(b, s, e, KW_ABI.as_slice()) {
        LineKey::Abi
    } else {
        LineKey::Unknown
    }
}

fn dims(b: &[u8], s: usize, e: usize) -> (r: Option<BlockDims>)
    requires
        s <= e <= b@.len(),
    ensures
        r == spec_dims(b@, s as int, e as int),
{
    let max = u32::MAX as u64;
    let x1 = find(b, s, e, DIM_SEP);
    let x2 = if x1 < e {
        find(b, x1 + 1, e, DIM_SEP)
    } else {
        e
    };
    let x3 = if x2 < e {
        find(b, x2 + 1, e, DIM_SEP)
    } else {
        e
    };
    if x3 < e {
        return None;
    }
    let d0 = number(b, s, x1, max);
    let d1 = if x1 < e {
        number(b, x1 + 1, x2, max)
    } else {
        Some(1u64)
    };
    let d2 = if x2 < e {
        number(b, x2 + 1, x3, max)
    } else {
        Some(1u64)
    };
    match (d0, d1, d2) {
        (Some(x), Some(y), Some(z)) => Some(BlockDims { x: x as u32, y: y as u32, z: z as u32 }),
        _ => None,
    }
}

fn optional_set_exec(o: &mut OptionalLines, k: LineKey, v: ManifestSpan)
    requires
        is_optional(k),
    ensures
        *final(o) == optional_set(*old(o), k, v),
{
    match k {
        LineKey::Target => o.target = Some(v),
        LineKey::CodeTextSha256 => o.code_text_sha256 = Some(v),
        LineKey::Grid => o.grid = Some(v),
        LineKey::Cluster => o.cluster = Some(v),
        LineKey::Mode => o.mode = Some(v),
        LineKey::Rows => o.rows = Some(v),
        LineKey::VendorLib => o.vendor_lib = Some(v),
        LineKey::Pdl => o.pdl = Some(v),
        _ => {},
    }
}

fn optional_get_exec(o: &OptionalLines, k: LineKey) -> (r: Option<ManifestSpan>)
    ensures
        r == optional_get(*o, k),
{
    match k {
        LineKey::Target => o.target,
        LineKey::CodeTextSha256 => o.code_text_sha256,
        LineKey::Grid => o.grid,
        LineKey::Cluster => o.cluster,
        LineKey::Mode => o.mode,
        LineKey::Rows => o.rows,
        LineKey::VendorLib => o.vendor_lib,
        LineKey::Pdl => o.pdl,
        _ => None,
    }
}

fn eq_spans(b: &[u8], a: ManifestSpan, c: ManifestSpan) -> (r: bool)
    ensures
        r == span_eq(b@, a, c),
{
    if !(a.start <= a.end && a.end <= b.len() && c.start <= c.end && c.end <= b.len()) {
        return false;
    }
    if a.end - a.start != c.end - c.start {
        return false;
    }
    let (x, y) = (slice_subrange(b, a.start, a.end), slice_subrange(b, c.start, c.end));
    let r = same_bytes(x, y);
    proof {
        let n = a.end - a.start;
        if r {
            assert forall|j: int| 0 <= j < n implies #[trigger] b@[a.start + j] == b@[c.start
                + j] by {
                assert(x@[j] == y@[j]);
            }
        } else if span_eq(b@, a, c) {
            assert forall|j: int| 0 <= j < n implies x@[j] == y@[j] by {
                assert(b@[a.start + j] == b@[c.start + j]);
            }
            assert(x@ =~= y@);
        }
    }
    r
}

fn has_symbol(b: &[u8], ks: &[KernelLine], sym: ManifestSpan) -> (r: bool)
    ensures
        r == spec_has_symbol(b@, ks@, sym),
{
    let mut i: usize = 0;
    while i < ks.len()
        invariant
            i <= ks@.len(),
            forall|j: int| 0 <= j < i ==> !span_eq(b@, #[trigger] ks@[j].symbol, sym),
        decreases ks@.len() - i,
    {
        if eq_spans(b, ks[i].symbol, sym) {
            return true;
        }
        i += 1;
    }
    false
}

fn line(b: &[u8], t: LineTokens, at: usize, st: &mut ParseState) -> (r: Result<
    (),
    ManifestParseError,
>)
    requires
        t.s0 <= t.e0 <= t.s1 <= t.e1 <= t.s2 <= t.e2 <= t.s3 <= t.e3 <= t.s4 <= t.e4 <= b@.len(),
        t.s1 <= t.rest_end <= b@.len(),
    ensures
        match r {
            Ok(_) => spec_line(b@, t, at, old(st)@) == Ok(final(st)@),
            Err(e) => spec_line(b@, t, at, old(st)@) == Err(e),
        },
{
    let one = ManifestSpan { start: t.s1, end: t.e1 };
    let k = key_of(b, t.s0, t.e0);
    match k {
        LineKey::Entry => {
            if t.count != 2 {
                return Err(ManifestParseError::Line { at });
            }
            if st.singles.entry.is_some() {
                return Err(ManifestParseError::Duplicate { at });
            }
            st.singles.entry = Some(one);
            Ok(())
        },
        LineKey::Symbol => {
            if t.count != 2 {
                return Err(ManifestParseError::Line { at });
            }
            if st.singles.symbol.is_some() {
                return Err(ManifestParseError::Duplicate { at });
            }
            st.singles.symbol = Some(one);
            Ok(())
        },
        LineKey::CodeSha256 => {
            if t.count != 2 {
                return Err(ManifestParseError::Line { at });
            }
            if st.singles.code_sha256.is_some() {
                return Err(ManifestParseError::Duplicate { at });
            }
            st.singles.code_sha256 = Some(one);
            Ok(())
        },
        LineKey::Block => {
            if t.count != 2 {
                return Err(ManifestParseError::Line { at });
            }
            if st.singles.block.is_some() {
                return Err(ManifestParseError::Duplicate { at });
            }
            match dims(b, t.s1, t.e1) {
                Some(v) => {
                    st.singles.block = Some(v);
                    Ok(())
                },
                None => Err(ManifestParseError::Number { at }),
            }
        },
        LineKey::Shared => {
            if t.count != 2 {
                return Err(ManifestParseError::Line { at });
            }
            if st.singles.shared.is_some() {
                return Err(ManifestParseError::Duplicate { at });
            }
            match number(b, t.s1, t.e1, u32::MAX as u64) {
                Some(v) => {
                    st.singles.shared = Some(v as u32);
                    Ok(())
                },
                None => Err(ManifestParseError::Number { at }),
            }
        },
        LineKey::Param
        | LineKey::Const
        | LineKey::Provenance
        | LineKey::Family
        | LineKey::Kernel
        | LineKey::Abi
        | LineKey::Header
        | LineKey::Unknown => list_line(b, t, at, k, st),
        LineKey::Target => {
            if t.count != 2 {
                return Err(ManifestParseError::Line { at });
            }
            if st.singles.optional.target.is_some() {
                return Err(ManifestParseError::Duplicate { at });
            }
            match target_of(b, t.s1, t.e1) {
                Some(tg) => {
                    optional_set_exec(&mut st.singles.optional, LineKey::Target, one);
                    st.singles.target = Some(tg);
                    Ok(())
                },
                None => Err(ManifestParseError::Target { at }),
            }
        },
        _ => {
            if t.count < 2 {
                return Err(ManifestParseError::Line { at });
            }
            if optional_get_exec(&st.singles.optional, k).is_some() {
                return Err(ManifestParseError::Duplicate { at });
            }
            optional_set_exec(
                &mut st.singles.optional,
                k,
                ManifestSpan { start: t.s1, end: t.rest_end },
            );
            Ok(())
        },
    }
}

/// `line` for the keys that may come more than once, each adding to its list, and for a key that
/// has no place after the header.
fn list_line(b: &[u8], t: LineTokens, at: usize, k: LineKey, st: &mut ParseState) -> (r: Result<
    (),
    ManifestParseError,
>)
    requires
        t.s0 <= t.e0 <= t.s1 <= t.e1 <= t.s2 <= t.e2 <= t.s3 <= t.e3 <= t.s4 <= t.e4 <= b@.len(),
        t.s1 <= t.rest_end <= b@.len(),
        k == spec_key(b@, t.s0 as int, t.e0 as int),
        k is Param || k is Const || k is Provenance || k is Family || k is Kernel || k is Abi
            || k is Header || k is Unknown,
    ensures
        match r {
            Ok(_) => spec_line(b@, t, at, old(st)@) == Ok(final(st)@),
            Err(e) => spec_line(b@, t, at, old(st)@) == Err(e),
        },
{
    let one = ManifestSpan { start: t.s1, end: t.e1 };
    match k {
        LineKey::Param => {
            if t.count != 4 && t.count != 5 {
                return Err(ManifestParseError::Line { at });
            }
            let hint = if t.count == 5 {
                Some(ManifestSpan { start: t.s4, end: t.e4 })
            } else {
                None
            };
            match number(b, t.s3, t.e3, u64::MAX) {
                Some(v) => {
                    st.params.push(
                        ParamLine {
                            name: one,
                            kind: ManifestSpan { start: t.s2, end: t.e2 },
                            divisibility: v,
                            hint,
                        },
                    );
                    Ok(())
                },
                None => Err(ManifestParseError::Number { at }),
            }
        },
        LineKey::Const => {
            if t.count != 3 {
                return Err(ManifestParseError::Line { at });
            }
            st.consts.push(ConstLine { name: one, value: ManifestSpan { start: t.s2, end: t.e2 } });
            Ok(())
        },
        LineKey::Provenance => {
            if t.count < 2 {
                return Err(ManifestParseError::Line { at });
            }
            st.provenance.push(ManifestSpan { start: t.s1, end: t.rest_end });
            Ok(())
        },
        LineKey::Family => {
            if t.count < 2 {
                return Err(ManifestParseError::Line { at });
            }
            st.family.push(ManifestSpan { start: t.s1, end: t.rest_end });
            Ok(())
        },
        LineKey::Kernel => {
            if t.count != 4 {
                return Err(ManifestParseError::Line { at });
            }
            match (dims(b, t.s2, t.e2), number(b, t.s3, t.e3, u32::MAX as u64)) {
                (Some(block), Some(shared)) => {
                    if has_symbol(b, st.kernels.as_slice(), one) {
                        return Err(ManifestParseError::DuplicateKernel { at });
                    }
                    st.kernels.push(KernelLine { symbol: one, block, shared: shared as u32 });
                    Ok(())
                },
                _ => Err(ManifestParseError::Number { at }),
            }
        },
        LineKey::Abi => {
            if t.count != 3 {
                return Err(ManifestParseError::Line { at });
            }
            match (number(b, t.s1, t.e1, u64::MAX), number(b, t.s2, t.e2, u64::MAX)) {
                (Some(offset), Some(size)) => {
                    st.abis.push(AbiLine { offset, size });
                    Ok(())
                },
                _ => Err(ManifestParseError::Number { at }),
            }
        },
        _ => Err(ManifestParseError::Line { at }),
    }
}

#[allow(clippy::match_like_matches_macro, reason = "Verus verifies the match; `matches!` is not available in exec code")]
fn step(b: &[u8], ls: usize, le: usize, st: &mut ParseState) -> (r: Result<(), ManifestParseError>)
    requires
        ls <= le <= b@.len(),
    ensures
        match r {
            Ok(_) => spec_step(b@, ls as int, le as int, old(st)@) == Ok(final(st)@),
            Err(e) => spec_step(b@, ls as int, le as int, old(st)@) == Err(e),
        },
{
    let t = tokens(b, ls, le);
    if !st.header {
        let is_header = t.s0 < le && match key_of(b, t.s0, t.e0) {
            LineKey::Header => true,
            _ => false,
        };
        if is_header {
            let version_ok = t.count == 2 && eq_bytes(b, t.s1, t.e1, KW_VERSION_1.as_slice());
            if version_ok {
                st.header = true;
                Ok(())
            } else {
                Err(ManifestParseError::Version)
            }
        } else {
            Err(ManifestParseError::Header)
        }
    } else if t.s0 >= le {
        Ok(())
    } else {
        line(b, t, ls, st)
    }
}

/// **Parses a `coral-code-object 1` manifest**, exactly as `spec_parse` says.
pub fn parse_manifest(bytes: &[u8]) -> (r: Result<ParsedManifest, ManifestParseError>)
    ensures
        parse_view(r) == spec_parse(bytes@),
{
    let none = OptionalLines {
        target: None,
        code_text_sha256: None,
        grid: None,
        cluster: None,
        mode: None,
        rows: None,
        vendor_lib: None,
        pdl: None,
    };
    let mut st = ParseState {
        header: false,
        singles: Singles {
            entry: None,
            symbol: None,
            code_sha256: None,
            block: None,
            shared: None,
            optional: none,
            target: None,
        },
        params: Vec::new(),
        consts: Vec::new(),
        provenance: Vec::new(),
        family: Vec::new(),
        kernels: Vec::new(),
        abis: Vec::new(),
    };
    proof {
        assert(st@ == spec_init());
    }
    let n = bytes.len();
    let mut ls: usize = 0;
    let mut pos: usize = 0;
    while pos < n
        invariant
            n == bytes@.len(),
            ls <= pos <= n,
            spec_scan(bytes@, 0, 0, spec_init()) == spec_scan(bytes@, pos as int, ls as int, st@),
        decreases n - pos,
    {
        if bytes[pos] == NEWLINE {
            match step(bytes, ls, pos, &mut st) {
                Ok(()) => {},
                Err(e) => return Err(e),
            }
            ls = pos + 1;
        }
        pos += 1;
    }
    match step(bytes, ls, n, &mut st) {
        Ok(()) => {},
        Err(e) => return Err(e),
    }
    let sg = st.singles;
    let code = match code_of(&sg, !st.kernels.is_empty()) {
        Ok(c) => c,
        Err(e) => return Err(e),
    };
    match (sg.entry, sg.code_sha256) {
        (None, _) => Err(ManifestParseError::Missing { line: RequiredLine::Entry }),
        (_, None) => Err(ManifestParseError::Missing { line: RequiredLine::CodeSha256 }),
        (Some(entry), Some(code_sha256)) => Ok(
            ParsedManifest {
                entry,
                code_sha256,
                code,
                optional: sg.optional,
                target: sg.target,
                params: st.params,
                consts: st.consts,
                provenance: st.provenance,
                family: st.family,
                kernels: st.kernels,
                abis: st.abis,
            },
        ),
    }
}

/// [`spec_code`], computed.
fn code_of(sg: &Singles, image: bool) -> (r: Result<CodeForm, ManifestParseError>)
    ensures
        r == spec_code(*sg, image),
{
    if image {
        if sg.optional.vendor_lib.is_some() {
            return Err(ManifestParseError::ImageWithLibrary);
        }
        if sg.symbol.is_some() {
            Err(ManifestParseError::KernelLineInImage { line: RequiredLine::Symbol })
        } else if sg.block.is_some() {
            Err(ManifestParseError::KernelLineInImage { line: RequiredLine::Block })
        } else {
            if sg.shared.is_some() {
                return Err(ManifestParseError::KernelLineInImage { line: RequiredLine::Shared });
            }
            Ok(CodeForm::Image)
        }
    } else if sg.optional.vendor_lib.is_some() {
        if sg.symbol.is_some() {
            return Err(ManifestParseError::KernelLineInLibrary { line: RequiredLine::Symbol });
        }
        if sg.block.is_some() {
            Err(ManifestParseError::KernelLineInLibrary { line: RequiredLine::Block })
        } else if sg.shared.is_some() {
            Err(ManifestParseError::KernelLineInLibrary { line: RequiredLine::Shared })
        } else {
            Ok(CodeForm::Library)
        }
    } else {
        match (sg.symbol, sg.block, sg.shared) {
            (None, _, _) => Err(ManifestParseError::Missing { line: RequiredLine::Symbol }),
            (_, None, _) => Err(ManifestParseError::Missing { line: RequiredLine::Block }),
            (_, _, None) => Err(ManifestParseError::Missing { line: RequiredLine::Shared }),
            (Some(symbol), Some(block), Some(shared)) => Ok(
                CodeForm::Kernel(KernelLine { symbol, block, shared }),
            ),
        }
    }
}

} // verus!
