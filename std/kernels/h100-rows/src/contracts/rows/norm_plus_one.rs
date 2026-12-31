//! The norms whose stored weight is the distance from 1, Qwen3.6's, by FlashInfer's CuTe kernels,
//! which vLLM runs for them.
//!
//! The width and the 1 are compiled in: `H` and `weight_bias` of the build. A block takes
//! `rows_per_block` rows and leaves out those past the launch's `M` in its last ones (`rmsnorm.py`,
//! `row_in_bounds`). `eps` must be at least 2^-126, since the root is taken with an instruction
//! that reads less as 0; no plan can state a smaller one, for an operation's words are u64. There
//! is no error word: a row whose sum of squares is no finite number gives zeros or no numbers, and
//! nothing tells.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::row::{add_norm_plus_one_fused_in_place, rms_norm_plus_one};

/// The first norm of a step.
#[kernel_contract(
    { binary: FI_CUTE_RMSNORM_WB1_BF16_H2048, WIDTH: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(EPS_NUM, EPS_DEN), on: UNSERVED },
)]
pub fn norm_plus_one<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    rows: Live<ROWS>,
    ROWS_PER_BLOCK: Of<binary, rows_per_block>,
>(
    io: rms_norm_plus_one::Buffers<bf16, WIDTH, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary {
        H: WIDTH,
        weight_bias: 1,
    });
    launch(
        [div_ceil(ROWS, ROWS_PER_BLOCK)],
        binary {
            mX: fields { ptr: &io.x },
            mW: fields {
                ptr: &flat(io.w, ROWS),
            },
            mY: fields { ptr: &mut io.y },
            M: ROWS,
            eps: bits(EPS_BITS),
        },
    );
    rms_norm_plus_one(io);
    in_ranges![];
}

/// A residual sum with the norm of it, in place: `mX` becomes the norm and `mR` the sum. The norm
/// is taken of the f32 sum, not of the stored one (`fused_add_rmsnorm.py`: `h = x_in + r_in`,
/// stored as `h.to(..)`, then `y = h * rstd * (w + weight_bias)`).
#[kernel_contract(
    { binary: FI_CUTE_FUSED_ADD_RMSNORM_WB1_BF16_H2048, WIDTH: 2048, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(EPS_NUM, EPS_DEN), on: UNSERVED },
)]
pub fn add_norm_plus_one<
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    rows: Live<ROWS>,
    ROWS_PER_BLOCK: Of<binary, rows_per_block>,
>(
    io: add_norm_plus_one_fused_in_place::Buffers<bf16, WIDTH, TERMS, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary {
        H: WIDTH,
        weight_bias: 1,
    });
    launch(
        [div_ceil(ROWS, ROWS_PER_BLOCK)],
        binary {
            mX: fields { ptr: both(io.a) },
            mR: fields { ptr: both(io.b) },
            mW: fields {
                ptr: &flat(io.w, ROWS),
            },
            M: ROWS,
            eps: bits(EPS_BITS),
        },
    );
    add_norm_plus_one_fused_in_place(io);
    in_ranges![];
}
