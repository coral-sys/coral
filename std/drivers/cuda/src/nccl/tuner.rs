//! **The reviewed tuner plug-ins of NCCL**, by the digests of their files: one for a group of two
//! and one for a group of four. common-ffi's `PinnedTuner` loads one and reads its count of
//! communicators.
use coral_driver_ffi::ReviewedTuner;

/// **The plug-in `coral_tuner.so`**, built from `std/kernels/h100/kernels/nccl/tuner` as the README
/// there says (assumption `std/drivers/cuda`, premise nccl-tuner).
#[derive(Clone, Copy, Debug)]
pub struct NcclTuner;

// SAFETY: the file with this digest is the build of `coral_tuner.c` in that folder, which defines
// `unsigned long coral_tuner_live(void)` as the read of one atomic counter (assumption `code-pin`).
unsafe impl ReviewedTuner for NcclTuner {
    const SHA256: [u8; 32] = [
        0x5a, 0x1e, 0x1d, 0xc0, 0x10, 0x36, 0x40, 0x3a, 0x42, 0x1b, 0x05, 0x9a, 0xba, 0x87, 0x6a,
        0x58, 0xd0, 0xd5, 0xa0, 0x28, 0xd1, 0xa8, 0x62, 0x94, 0xb2, 0xab, 0x12, 0xfe, 0x37, 0x71,
        0x2e, 0x92,
    ];
}

/// **The plug-in of a group of four H100s**: the same tuner, and in the same file our own sums over
/// four GPUs (`nccl/tuner/sum_four`), which replace NCCL's for up to 4,096 rows.
#[derive(Clone, Copy, Debug)]
pub struct SumsTuner;

// SAFETY: the file with this digest is the build of `sum_four/build.sh`, which has `coral_tuner.c`
// in it as it is (assumption `code-pin`).
unsafe impl ReviewedTuner for SumsTuner {
    const SHA256: [u8; 32] = [
        0xa8, 0x98, 0x7c, 0x45, 0x41, 0x7c, 0xd6, 0x21, 0x18, 0xf0, 0x66, 0xb8, 0x34, 0xde, 0x5b,
        0xf1, 0x6a, 0x44, 0x63, 0x49, 0x6b, 0xe4, 0xdd, 0xe9, 0xbf, 0x16, 0xd6, 0x7d, 0xe1, 0x14,
        0x91, 0x1c,
    ];
}
