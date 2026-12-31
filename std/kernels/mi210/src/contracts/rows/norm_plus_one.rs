//! The norm that multiplies by `1 + w`.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::row::rms_norm_plus_one;

/// This project's norm, one block a row. A sum of squares past f32 gives a row of zeros and no
/// error word.
#[kernel_contract(
    { binary: RMSNORM_BF16, WIDTH: 5376, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(EPS_NUM, EPS_DEN), on: UNSERVED },
)]
pub fn norm_plus_one<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    rows: Live<ROWS>,
    ROWS_MOST: Of<binary>,
>(
    io: rms_norm_plus_one::Buffers<bf16, WIDTH, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary {
        CORAL_ADD: 0,
        CORAL_RESID_F32: 0,
    });
    launch(
        [ROWS],
        binary {
            x: &io.x,
            w: &flat(io.w, ROWS),
            out: &mut io.y,
            rows: ROWS,
            n: WIDTH,
            eps: bits(EPS_BITS),
        },
    );
    rms_norm_plus_one(io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
