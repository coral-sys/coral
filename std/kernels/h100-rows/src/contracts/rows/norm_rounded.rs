//! A residual sum, its norm and the norm rounded to FP8, in one launch: Qwen3.6's norms in front of
//! products that read rows rounded so.
//!
//! The kernel is this project's own (`kernels/sm90-qwen/src/coral/add_rmsnorm_fp8.cu`). It stands
//! for [`add_norm_plus_one`](super::norm_plus_one::add_norm_plus_one) and
//! [`quantize_by_group`](super::quantize::quantize_by_group) behind it, and what is said there of
//! the unrounded sum, of `eps`, of a row whose sum of squares is no finite number and of the
//! rounding holds here. FlashInfer and vLLM each have a kernel for the three as well. Both multiply
//! by the weight itself, and this model's norm by 1 plus it.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::quant::{
    add_norm_plus_one_rounded_by_row_in_place, add_norm_plus_one_rounded_in_place,
};

/// `x` becomes the norm, `residual` the sum, and `codes` and `scales` the norm rounded, its scales
/// group by group as the products read them: each group fills its cells up to `ALIGN` rows. A block
/// takes one row.
#[kernel_contract(
    { binary: ADD_RMSNORM_FP8_BF16_H2048, WIDTH: 2048, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(EPS_NUM, EPS_DEN), GROUP: 128, ALIGN: 4, on: UNSERVED },
)]
pub fn add_norm_rounded<
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    const GROUP: usize,
    const ALIGN: usize,
    rows: Live<ROWS>,
>(
    io: add_norm_plus_one_rounded_in_place::Buffers<
        bf16,
        fp8_e4m3,
        WIDTH,
        TERMS,
        EPS_NUM,
        EPS_DEN,
        GROUP,
        { round_up(ROWS, ALIGN) },
        rows,
    >,
) {
    built(binary {
        CORAL_HIDDEN: WIDTH,
        CORAL_WEIGHT_BIAS: 1,
    });
    let l = launch(
        [ROWS],
        binary {
            x: both(io.a),
            residual: both(io.b),
            w: &flat(io.w, ROWS),
            codes: &mut by_group(io.codes, io.scales, ROWS, GROUP),
            scales: io.scales,
            step_g: round_up(ROWS, ALIGN),
            step_m: 1,
            eps: bits(EPS_BITS),
        },
    );
    add_norm_plus_one_rounded_in_place(l, io);
    in_ranges![];
}

/// [`add_norm_rounded`] with the scales row by row, as the experts' products read them.
#[kernel_contract(
    { binary: ADD_RMSNORM_FP8_BF16_H2048, WIDTH: 2048, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(EPS_NUM, EPS_DEN), GROUP: 128, on: UNSERVED },
)]
pub fn add_norm_rounded_by_row<
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    const GROUP: usize,
    rows: Live<ROWS>,
>(
    io: add_norm_plus_one_rounded_by_row_in_place::Buffers<
        bf16,
        fp8_e4m3,
        WIDTH,
        TERMS,
        EPS_NUM,
        EPS_DEN,
        GROUP,
        rows,
    >,
) {
    built(binary {
        CORAL_HIDDEN: WIDTH,
        CORAL_WEIGHT_BIAS: 1,
    });
    launch(
        [ROWS],
        binary {
            x: both(io.a),
            residual: both(io.b),
            w: &flat(io.w, ROWS),
            codes: &mut by_row(io.codes, io.scales, ROWS, GROUP),
            scales: &mut io.scales,
            step_g: 1,
            step_m: WIDTH / GROUP,
            eps: bits(EPS_BITS),
        },
    );
    add_norm_plus_one_rounded_by_row_in_place(io);
    in_ranges![];
}
