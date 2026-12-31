//! Pins of the files that an H100 opens: one digest for each set, and the lists by which its
//! manifests are read. They are reviewed constants, never taken from a caller's config.
//! `tests/pins.rs` compares the pins of the vendor's files with the committed tree, and
//! `tests/plans/tests/h100_pins.rs` the lists and their pins. Each digest is `coral-tcb`'s SHA-256
//! (trust assumption `digest`).
pub use crate::collectives::{BANDS, BANDS_FOUR, HALVES_OF_FOUR, TABLES, TUNED_WORLDS};
use coral_backend_cuda::vendor::DriverBuild;
pub use coral_backend_gpu_init::Pins;
use vstd::prelude::*;

verus! {

/// The manifests of the group "kernel manifests", in the order of their file names: one line for
/// each kernel that a served plan launches, `<entry> <path below std/kernels/h100> <sha256 of the
/// manifest>`. A line that starts with `#` is a comment.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const KERNELS: &'static str = include_str!("../kernels.txt");

/// The manifests of the group "pick manifests", in the same form.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PICKS: &'static str = include_str!("../picks.txt");

/// The tables of the group "struct tables", in the same form: one for each kernel of [`KERNELS`]
/// that takes a struct.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const STRUCTS: &'static str = include_str!("../structs.txt");

/// The CUDA runtime: the SHA-256 of `cuda/closure-files`, which lists each file's path and SHA-256.
pub const RUNTIME: [u8; 32] = [
    0x67,
    0xf5,
    0x1e,
    0xb4,
    0x7a,
    0x3a,
    0xff,
    0x8a,
    0x35,
    0x2c,
    0x11,
    0x48,
    0x46,
    0x98,
    0x57,
    0x64,
    0x2b,
    0xb2,
    0xce,
    0xf0,
    0xbc,
    0xf4,
    0x00,
    0x0b,
    0x7a,
    0x3b,
    0xeb,
    0xad,
    0xdf,
    0x9c,
    0x34,
    0x99,
];

/// cuBLASLt: the SHA-256 of `cublaslt/library-files`, a list of the same form with one file.
pub const MATRIX_LIBRARY: [u8; 32] = [
    0x58,
    0x7e,
    0x3c,
    0x55,
    0xbe,
    0x8c,
    0x69,
    0x82,
    0x43,
    0xb3,
    0x12,
    0x3f,
    0xef,
    0x51,
    0x5f,
    0x25,
    0x05,
    0x34,
    0x72,
    0x2a,
    0x29,
    0x08,
    0x29,
    0x23,
    0x8e,
    0xae,
    0xc9,
    0x9d,
    0xee,
    0xcb,
    0x26,
    0xaf,
];

/// NCCL: the SHA-256 of `libnccl.so.2` of NCCL 2.30.7, which every manifest of `nccl/manifests`
/// names.
pub const NCCL: [u8; 32] = [
    0x61,
    0x89,
    0x68,
    0xee,
    0x27,
    0x70,
    0x41,
    0x75,
    0x15,
    0x12,
    0xe6,
    0x19,
    0x19,
    0x01,
    0x32,
    0xa9,
    0xbd,
    0xf3,
    0x51,
    0xc3,
    0xce,
    0x71,
    0x29,
    0xc7,
    0x34,
    0x84,
    0xf6,
    0xef,
    0x44,
    0x1a,
    0xd6,
    0x92,
];

/// The collective library for a group of two: the SHA-256 of the list, in the same form, of
/// `libnccl.so.2` ([`NCCL`]) and the reviewed tuner plug-in `coral_tuner.so`, whose pin is also in
/// the binding that loads it. The launch digests of the collectives are made from this digest.
pub const COLLECTIVE_LIBRARY: [u8; 32] = [
    0x37,
    0xa1,
    0xf5,
    0x57,
    0x93,
    0xc9,
    0xbb,
    0x00,
    0x54,
    0x11,
    0xbe,
    0x03,
    0x79,
    0xb6,
    0xda,
    0x01,
    0x75,
    0x76,
    0x16,
    0x31,
    0xb6,
    0xb4,
    0xc3,
    0xd0,
    0x8a,
    0xad,
    0x36,
    0x98,
    0x05,
    0x5a,
    0x26,
    0xe6,
];

/// The collective library for a group of four. Its tuner plug-in is a different file, which also
/// computes small sums itself (`nccl/tuner/sum_four`).
pub const COLLECTIVE_LIBRARY_OF_FOUR: [u8; 32] = [
    0x50,
    0x75,
    0x39,
    0x8b,
    0xdd,
    0x66,
    0x6e,
    0xd8,
    0x0c,
    0x5b,
    0xb4,
    0xe0,
    0x81,
    0x57,
    0x71,
    0x17,
    0xa8,
    0xfb,
    0x0d,
    0x31,
    0x53,
    0xda,
    0x42,
    0x7e,
    0x07,
    0xbd,
    0xb9,
    0x34,
    0xac,
    0xf1,
    0x4d,
    0x27,
];

/// **The most copies between the host and the GPU that stand before one event**: the MI210's
/// number, 64 pages of 20 pieces. A page is one call here, or a call for each piece. Nobody
/// measured another number on an H100.
pub const MOST_COPIES: usize = 1_280;

/// The manifests of the code objects: the SHA-256 of a list `<file name> <sha256>` with one line
/// for each manifest in [`KERNELS`]. Each manifest names its object's SHA-256, so this pins the
/// objects too.
pub const KERNEL_MANIFESTS: [u8; 32] = [
    0xbd,
    0x23,
    0xf5,
    0x53,
    0x63,
    0x4f,
    0x2f,
    0x4e,
    0xd3,
    0x60,
    0xbc,
    0x21,
    0xfd,
    0x89,
    0x46,
    0xea,
    0x06,
    0xa2,
    0xd2,
    0x69,
    0xec,
    0x65,
    0xec,
    0xcf,
    0x05,
    0xf3,
    0x85,
    0x39,
    0x11,
    0x29,
    0x87,
    0xed,
];

/// The manifests of the cuBLASLt picks: the same digest over [`PICKS`].
pub const PICK_MANIFESTS: [u8; 32] = [
    0xd1,
    0xf1,
    0x94,
    0x48,
    0xe8,
    0x5c,
    0xf1,
    0x25,
    0x30,
    0xe6,
    0x1d,
    0xc8,
    0xde,
    0x15,
    0xad,
    0xe8,
    0xcd,
    0xf9,
    0x1f,
    0xec,
    0x9a,
    0xbe,
    0xad,
    0x83,
    0x3f,
    0xf7,
    0x40,
    0xbd,
    0xea,
    0x92,
    0x8a,
    0x19,
];

/// The tables of the kernels' struct fields: the same digest over [`STRUCTS`]. What a table says is
/// believed: no device initialization compares it with the compiled code (assumption
/// `kernel-contracts`).
pub const STRUCT_TABLES: [u8; 32] = [
    0x20,
    0x74,
    0xc7,
    0x6b,
    0x45,
    0xd6,
    0x03,
    0x2e,
    0xbd,
    0x1e,
    0x92,
    0x6d,
    0xc2,
    0x5f,
    0xf7,
    0x30,
    0x8c,
    0x21,
    0xaa,
    0x8e,
    0x94,
    0xf7,
    0xd0,
    0x10,
    0x81,
    0x7c,
    0x09,
    0x1c,
    0xc3,
    0x39,
    0x8d,
    0xd2,
];

/// The H100's own pins for a dense model.
pub const H100: Pins = Pins {
    kernel_manifests: KERNEL_MANIFESTS,
    pick_manifests: PICK_MANIFESTS,
    runtime: RUNTIME,
    matrix_library: MATRIX_LIBRARY,
    // cuBLASLt refuses a product if an operand's address is not a multiple of 16 bytes or the
    // workspace's address is not a multiple of 256. Measured on the pinned library
    // (`std/kernels/h100/kernels/cublaslt/README.md`, "Addresses").
    matrix_operand: 16,
    matrix_workspace: 256,
    collective_library: Some(COLLECTIVE_LIBRARY),
    bands: Some(BANDS),
    struct_tables: Some(STRUCT_TABLES),
};

/// `libcuda.so.1` of build 580.196.07.
const LIBCUDA_580_196_07: [u8; 32] = [
    0xa5,
    0xc7,
    0x7b,
    0xf2,
    0xde,
    0x83,
    0xc0,
    0xec,
    0x06,
    0xec,
    0xd3,
    0x68,
    0xd2,
    0x24,
    0xc3,
    0xe0,
    0xd6,
    0x53,
    0xd6,
    0x58,
    0xd6,
    0xf9,
    0x93,
    0x19,
    0x92,
    0x1e,
    0x97,
    0x6f,
    0x21,
    0x86,
    0x7b,
    0x14,
];

/// `libnvidia-ptxjitcompiler.so.1` of the same build.
const PTX_COMPILER_580_196_07: [u8; 32] = [
    0xb4,
    0x74,
    0x13,
    0x5e,
    0xc7,
    0xf3,
    0x76,
    0xb4,
    0x26,
    0x92,
    0xfc,
    0x91,
    0x4c,
    0x1b,
    0xa7,
    0x4c,
    0x31,
    0x9f,
    0x5d,
    0x91,
    0xb7,
    0x54,
    0xea,
    0x0a,
    0x70,
    0xfc,
    0x42,
    0xb9,
    0x63,
    0xd0,
    0xa9,
    0xbd,
];

/// `libnvidia-nvvm70.so.4` of the same build.
const NVVM_580_196_07: [u8; 32] = [
    0x64,
    0xe6,
    0x2b,
    0xd2,
    0xf7,
    0x63,
    0xc5,
    0x75,
    0x41,
    0x8b,
    0xb7,
    0xd6,
    0x60,
    0xe8,
    0x71,
    0x5c,
    0x57,
    0xd4,
    0x9e,
    0xf6,
    0x66,
    0x40,
    0xa2,
    0x38,
    0x58,
    0x96,
    0x32,
    0x42,
    0x38,
    0x89,
    0x6a,
    0xcd,
];

/// `libnvidia-gpucomp.so.580.196.07`.
const GPU_COMPILER_580_196_07: [u8; 32] = [
    0x92,
    0x06,
    0xa4,
    0x7c,
    0xd2,
    0x0b,
    0x54,
    0x27,
    0xe2,
    0x82,
    0x84,
    0x62,
    0xce,
    0x48,
    0x8a,
    0x85,
    0xc3,
    0x28,
    0x58,
    0x21,
    0x6c,
    0xbd,
    0x28,
    0xc8,
    0xb1,
    0xdd,
    0x00,
    0x69,
    0xea,
    0xcd,
    0xb6,
    0x0c,
];

/// `libnvidia-ml.so.1` of the same build. The file in NVIDIA's package has this digest, and so had
/// the one on the machine where [`DRIVERS`] was read.
const MANAGEMENT_580_196_07: [u8; 32] = [
    0xc2,
    0xc0,
    0x09,
    0x11,
    0x80,
    0x13,
    0x8e,
    0x6c,
    0x16,
    0xcc,
    0xbc,
    0x7f,
    0xd0,
    0x43,
    0xd5,
    0x15,
    0xab,
    0xcb,
    0x01,
    0xfb,
    0x7d,
    0x2e,
    0x88,
    0xd5,
    0x41,
    0x93,
    0xee,
    0xce,
    0xb3,
    0xc8,
    0xcd,
    0x68,
];

/// The first number of the oldest driver that may open though it is not in [`DRIVERS`], for an
/// operator who allows an untested one: NVIDIA supports programs of CUDA 13 on drivers from 580 on.
pub const LEAST_DRIVER: u32 = 580;

/// **The driver builds that an H100 opens on.** Each is listed with the other files that its
/// `libcuda.so.1` loads when a GPU opens, by the names under which it asks for them. The driver
/// comes with the machine, so no package can pin it: opening a GPU hashes the machine's own files
/// and refuses a build that is not listed here (assumption `std/drivers/cuda`). The digests were
/// read on one machine.
///
/// The file for NCCL is read and loaded only when NCCL opens, so device initialization of a single
/// H100 does not touch it. That NCCL loads it when a communicator is joined is known from reading
/// NCCL's source.
pub exec const DRIVERS: [DriverBuild; 1]
    ensures
        DRIVERS@.len() == 1,
{
    [
        DriverBuild {
            version: "580.196.07",
            sha256: LIBCUDA_580_196_07,
            others: &[
                ("libnvidia-ptxjitcompiler.so.1", PTX_COMPILER_580_196_07),
                ("libnvidia-nvvm70.so.4", NVVM_580_196_07),
                ("libnvidia-gpucomp.so.580.196.07", GPU_COMPILER_580_196_07),
            ],
            for_nccl: &[("libnvidia-ml.so.1", MANAGEMENT_580_196_07)],
        },
    ]
}

} // verus!
