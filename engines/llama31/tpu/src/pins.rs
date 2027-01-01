//! **The pin of Llama 3.1 8B's programs on the mesh.** A constant of this application alone:
//! nothing else can name it, and a start prints it.

/// The SHA-256 of the list of the programs' manifests, a line `<file> <sha256>` for each: of the
/// folder that `tpubuild` built from the texts that the plans of this target launch. It is of one
/// build of the seven texts: a build again has other bytes, and so another pin.
/// `std/devices/tpu-vendor/make_wires.py <texts> <that folder> llama31` writes it anew.
pub(crate) const KERNEL_MANIFESTS: [u8; 32] = [
    0xec, 0x73, 0x33, 0x23, 0x45, 0x04, 0xe2, 0x09, 0x80, 0x06, 0x3f, 0x1a, 0x72, 0x62, 0x9a, 0x12,
    0x00, 0x41, 0xa9, 0xc0, 0x46, 0x70, 0xd1, 0x67, 0x2f, 0x16, 0xa3, 0x89, 0xe2, 0x5d, 0x5e, 0x98,
];
