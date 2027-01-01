//! **The pin of Gemma 3 27B's programs on eight v6e chips.** A start prints it, and the tool that
//! asks the proved check of the programs' texts holds its folder against it. A folder of programs
//! has this digest, and no server has started from it on a chip.

/// The SHA-256 of the list of the programs' manifests, a line `<file> <sha256>` for each.
/// `std/devices/tpu-vendor/make_wires.py <texts> <the folder built of them> gemma3-v6e` writes it.
pub const KERNEL_MANIFESTS: [u8; 32] = [
    0xc8, 0x5a, 0x66, 0x76, 0x57, 0xde, 0x14, 0xcc, 0xdf, 0x5e, 0xdb, 0xb9, 0xb2, 0xd3, 0x98, 0x16,
    0x7d, 0x7e, 0xbc, 0x53, 0x15, 0xb2, 0x5a, 0x29, 0x62, 0xf0, 0x14, 0xae, 0x56, 0x09, 0xab, 0x72,
];
