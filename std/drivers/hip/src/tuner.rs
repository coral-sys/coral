//! **The reviewed tuner plugin of RCCL**: which file it is. Our own sums of two cards stand in the
//! same file (`rccl/tuner/sum_two`). [`coral_driver_ffi::PinnedTuner`] loads it and reads its count
//! of live communicators.
use coral_driver_ffi::ReviewedTuner;

/// **`std/kernels/mi210/kernels/rccl/tuner/coral_tuner.so`**, built as the README there says
/// (assumption `std/drivers/hip`, premise rccl-tuner).
#[derive(Clone, Copy, Debug)]
pub struct RcclTuner;

// SAFETY: the file with this digest is the build of `coral_tuner.c` in that folder with `sum_two` in it
// (`build.sh`), which defines `unsigned long coral_tuner_live(void)` as the read of one atomic counter
// (assumption `code-pin`).
unsafe impl ReviewedTuner for RcclTuner {
    const SHA256: [u8; 32] = [
        0x3e, 0x06, 0x97, 0x1f, 0x94, 0xec, 0xd6, 0xdf, 0xef, 0xd8, 0xbf, 0xbe, 0x04, 0x0a, 0xc8,
        0x93, 0x08, 0x5f, 0x57, 0xdd, 0x27, 0x7b, 0x89, 0x36, 0x7f, 0x1a, 0x3b, 0x82, 0x87, 0x95,
        0x22, 0x66,
    ];
}
