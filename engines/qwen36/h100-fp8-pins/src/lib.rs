//! **What a server of Qwen3.6 on FP8 weights opens, pinned**: its lists of files, and a digest for
//! each. These are reviewed constants, never taken from a caller's config.
//! `tests/plans/tests/h100_pins.rs` compares each with the committed tree. Each digest is made with
//! `coral-tcb`'s SHA-256 (trust assumption `digest`).
#![forbid(unsafe_code)]

use coral_device_h100::pins::{Pins, MATRIX_LIBRARY, RUNTIME};
use vstd::prelude::*;

verus! {

/// The manifests of the group "kernel manifests" of a server of Qwen3.6 on FP8 weights, in the same
/// form as the card's own list (`coral_device_h100::pins::KERNELS`).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const QWEN36_FP8_KERNELS: &'static str = include_str!("../kernels.txt");

/// The manifests of the group "pick manifests", in the same form.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const QWEN36_FP8_PICKS: &'static str = include_str!("../picks.txt");

/// The files of the group "struct tables", in the same form.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const QWEN36_FP8_STRUCTS: &'static str = include_str!("../structs.txt");

/// The digest of the names and digests of the manifests in [`QWEN36_FP8_KERNELS`].
pub const QWEN36_FP8_KERNEL_MANIFESTS: [u8; 32] = [
    0xb9,
    0x69,
    0x7d,
    0x2b,
    0x5d,
    0xcf,
    0x48,
    0x18,
    0xf2,
    0xd8,
    0x5f,
    0x22,
    0x0e,
    0x0f,
    0x9f,
    0xd9,
    0x59,
    0x6c,
    0x60,
    0x39,
    0x88,
    0xb6,
    0x9c,
    0xdb,
    0x04,
    0x26,
    0x75,
    0x24,
    0x7b,
    0xd3,
    0xaf,
    0xf1,
];

/// The same over [`QWEN36_FP8_PICKS`].
pub const QWEN36_FP8_PICK_MANIFESTS: [u8; 32] = [
    0x3d,
    0x47,
    0x04,
    0xea,
    0x38,
    0x10,
    0x70,
    0x80,
    0xb8,
    0xfa,
    0x3c,
    0x4e,
    0xd8,
    0x6c,
    0x00,
    0x4c,
    0x65,
    0x80,
    0x85,
    0x3a,
    0x9f,
    0x4c,
    0x7c,
    0x8b,
    0x81,
    0x0a,
    0xaf,
    0xd7,
    0xf4,
    0x0a,
    0x64,
    0x9c,
];

/// The same over [`QWEN36_FP8_STRUCTS`].
pub const QWEN36_FP8_STRUCT_TABLES: [u8; 32] = [
    0x24,
    0x75,
    0xe7,
    0x97,
    0x05,
    0x4d,
    0x49,
    0x35,
    0x82,
    0x09,
    0x99,
    0xe5,
    0x9c,
    0x66,
    0x1e,
    0x0a,
    0xdf,
    0xaa,
    0x21,
    0xe1,
    0x0c,
    0x84,
    0x7d,
    0xdf,
    0xf4,
    0x71,
    0x21,
    0x7f,
    0x13,
    0xc5,
    0x31,
    0x7e,
];

/// **The pins of an H100 that serves Qwen3.6 on FP8 weights**: its own lists, and from the card the
/// CUDA runtime and cuBLASLt, with the two address alignments that cuBLASLt asks for. The lists
/// name the builds that the model's plans launch, at every step size. No collective library is
/// pinned, since these pins are for one GPU.
pub const H100_QWEN36_FP8: Pins = Pins {
    kernel_manifests: QWEN36_FP8_KERNEL_MANIFESTS,
    pick_manifests: QWEN36_FP8_PICK_MANIFESTS,
    runtime: RUNTIME,
    matrix_library: MATRIX_LIBRARY,
    matrix_operand: 16,
    matrix_workspace: 256,
    collective_library: None,
    bands: None,
    struct_tables: Some(QWEN36_FP8_STRUCT_TABLES),
};

} // verus!
