//! **What a server of DeepSeek-V4 opens, pinned**: its lists of files, and a digest for each. These
//! are reviewed constants, never taken from a caller's config. `tests/plans/tests/h100_pins.rs`
//! compares each with the committed tree. Each digest is made with `coral-tcb`'s SHA-256 (trust
//! assumption `digest`).
#![forbid(unsafe_code)]

use coral_device_h100::pins::{Pins, BANDS_FOUR, COLLECTIVE_LIBRARY_OF_FOUR, MATRIX_LIBRARY, RUNTIME};
use vstd::prelude::*;

verus! {

/// The manifests of the group "kernel manifests" of a server of DeepSeek-V4: the builds that
/// `opened.txt` names, in the same form as the card's own list
/// (`coral_device_h100::pins::KERNELS`).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const DEEPSEEK4_KERNELS: &'static str = include_str!("../kernels.txt");

/// The manifests of the group "pick manifests", in the same form.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const DEEPSEEK4_PICKS: &'static str = include_str!("../picks.txt");

/// The files of the group "struct tables", in the same form.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const DEEPSEEK4_STRUCTS: &'static str = include_str!("../structs.txt");

/// The digest of the names and digests of the manifests in [`DEEPSEEK4_KERNELS`].
pub const DEEPSEEK4_KERNEL_MANIFESTS: [u8; 32] = [
    0xa7,
    0x2d,
    0xe5,
    0xe3,
    0x8d,
    0x63,
    0x58,
    0x43,
    0xb3,
    0xc4,
    0xae,
    0xd2,
    0xda,
    0xa2,
    0x4d,
    0x94,
    0x8c,
    0x13,
    0x2f,
    0xfd,
    0x35,
    0x66,
    0x94,
    0x1c,
    0xab,
    0x56,
    0xc8,
    0x3d,
    0x85,
    0x14,
    0x58,
    0x3d,
];

/// The same over [`DEEPSEEK4_PICKS`].
pub const DEEPSEEK4_PICK_MANIFESTS: [u8; 32] = [
    0xa0,
    0xea,
    0x64,
    0x9c,
    0x41,
    0x1c,
    0x8e,
    0xd4,
    0x0c,
    0x11,
    0xbd,
    0x3e,
    0x02,
    0xce,
    0x9c,
    0xe5,
    0x07,
    0x1a,
    0x8e,
    0x08,
    0x42,
    0x12,
    0xad,
    0xdd,
    0x76,
    0x48,
    0x3a,
    0x41,
    0x8b,
    0x5a,
    0x00,
    0x0e,
];

/// The same over [`DEEPSEEK4_STRUCTS`].
pub const DEEPSEEK4_STRUCT_TABLES: [u8; 32] = [
    0x7e,
    0x45,
    0xb6,
    0x1e,
    0x09,
    0xf0,
    0xef,
    0xf4,
    0x18,
    0x8d,
    0xbd,
    0xf7,
    0x34,
    0xab,
    0xdd,
    0xb0,
    0x12,
    0x63,
    0xfe,
    0xed,
    0x52,
    0x3f,
    0xb4,
    0x2a,
    0x51,
    0x4a,
    0x5b,
    0x7a,
    0xfa,
    0x8e,
    0x4f,
    0x75,
];

/// The pins of a server of DeepSeek-V4: its own lists, and the card's vendor files, among them the
/// collective library for four GPUs, and the band table that it opens under.
pub const H100_DEEPSEEK4: Pins = Pins {
    kernel_manifests: DEEPSEEK4_KERNEL_MANIFESTS,
    pick_manifests: DEEPSEEK4_PICK_MANIFESTS,
    runtime: RUNTIME,
    matrix_library: MATRIX_LIBRARY,
    matrix_operand: 16,
    matrix_workspace: 256,
    collective_library: Some(COLLECTIVE_LIBRARY_OF_FOUR),
    bands: Some(BANDS_FOUR),
    struct_tables: Some(DEEPSEEK4_STRUCT_TABLES),
};

} // verus!
