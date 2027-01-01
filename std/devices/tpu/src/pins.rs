//! Pins of the files that the TPU opens, one digest for each set: the SHA-256 of the set's list, a
//! line `<path> <sha256 in hex>` for each file, in order. They are reviewed constants, never taken
//! from a caller's config. The programs are a model's, so the pin of their manifests stands in the
//! model's application (`engines/<model>/tpu/src/pins.rs`).
use vstd::prelude::*;

verus! {

/// The digests that a target holds its files against: the plugin's own, [`LIBTPU`], and that of one
/// model's programs.
#[derive(Clone, Copy)]
pub struct MeshPins {
    /// Of the group "TPU runtime": the plugin's library, `libtpu.so`.
    pub runtime: [u8; 32],
    /// Of the group "kernel manifests": a file for each program, which names the digest of its text
    /// and that of the compiled file.
    pub kernel_manifests: [u8; 32],
}

/// **A pin that nobody has filled in.** No set of files has it, and a start that meets it says so
/// and is refused.
pub const PLACEHOLDER: [u8; 32] = [
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
];

/// The plugin's library: `libtpu.so` of libtpu 0.0.55, the version that the programs are built
/// with. The SHA-256 of the list of that one file. `tests/start.rs` has the file's own digest.
pub const LIBTPU: [u8; 32] = [
    0x3e,
    0xd7,
    0x94,
    0xf9,
    0x8b,
    0xf7,
    0xde,
    0xdf,
    0x32,
    0x8e,
    0xfb,
    0xdc,
    0xdd,
    0x74,
    0xc1,
    0xa3,
    0x8a,
    0x1c,
    0xc5,
    0xa8,
    0x0f,
    0x1d,
    0x8f,
    0xd6,
    0xe8,
    0x83,
    0x3f,
    0xd3,
    0xf8,
    0xdc,
    0x06,
    0x0b,
];

} // verus!
