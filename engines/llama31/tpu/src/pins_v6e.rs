//! **The pin of Llama 3.1 8B's programs on eight v6e chips.** A constant of this application alone:
//! nothing else can name it, and a start prints it.

/// The SHA-256 of the list of the programs' manifests, a line `<file> <sha256>` for each: of the
/// folder that `tpubuild` built from the texts that the plans of this target launch. It is of one
/// build of the texts: a build again has other bytes, and so another pin.
/// `std/devices/tpu-vendor/make_wires.py <texts> <that folder> llama31-v6e` writes it anew.
pub(crate) const KERNEL_MANIFESTS: [u8; 32] = [
    0xd3, 0x9b, 0x6d, 0x16, 0xc9, 0xfc, 0xc4, 0x45, 0x1d, 0x9a, 0x20, 0x88, 0xaf, 0x9d, 0x73, 0xd7,
    0x2f, 0x2f, 0x46, 0x35, 0xc7, 0x7d, 0xe2, 0x46, 0x0a, 0x29, 0xa4, 0xc6, 0xe4, 0x67, 0x19, 0x97,
];
