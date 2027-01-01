//! **The pin of DeepSeek-V2-Lite's programs on eight v6e chips.** A constant of this application
//! alone: nothing else can name it, and a start prints it.

/// The SHA-256 of the list of the programs' manifests, a line `<file> <sha256>` for each: of the
/// folder that `tpubuild` built from the texts that the plans of this target launch.
/// `std/devices/tpu-vendor/make_wires.py <texts> <that folder> deepseek2-v6e` writes it anew.
pub(crate) const KERNEL_MANIFESTS: [u8; 32] = [
    0x95, 0xb9, 0x99, 0x80, 0xb5, 0xfe, 0x4b, 0x37, 0xf1, 0x77, 0x65, 0x4d, 0x9f, 0x2c, 0xfd, 0x39,
    0x81, 0xed, 0xd6, 0xdd, 0x0d, 0xb0, 0x7f, 0x5c, 0xab, 0xa9, 0xda, 0x53, 0x02, 0xf8, 0x79, 0x26,
];
