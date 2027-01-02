//! The RMS norms of rows that nothing is added to.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::row::rms_norm;

/// What PyTorch's compiler (Inductor) makes of vLLM's own norm, generated for the MI210 and built
/// for sm_90; its speed on an H100 is not measured. The first norm of a step.
#[kernel_contract(
    { binary: IND_86034D73_SM90, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 100_000, on: [ONE_GPU, TWO_GPU_COPY] },
    { binary: IND_7F95A79B_SM90, WIDTH: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
)]
pub fn norm<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    R0_BLOCK: Of<binary>,
>(
    io: rms_norm::Buffers<bf16, WIDTH, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary { R0_BLOCK: WIDTH });
    launch(
        [div_ceil(ROWS, XBLOCK)],
        binary {
            in_ptr0: &io.x,
            in_ptr1: &flat(io.w, ROWS),
            out_ptr1: &mut io.y,
            xnumel: ROWS,
            r0_numel: R0_BLOCK,
        },
    );
    rms_norm(io);
    in_ranges![];
}

/// FlashInfer's norm, whose width and epsilon are arguments and whose stored weight is the whole
/// factor, `weight_bias` 0: the last norm of DeepSeek-V4-Flash. `err` is the step's error word: a
/// row whose sum of squares is no finite number sets a bit of it.
#[kernel_contract(
    { binary: FI_RMSNORM_BF16_V8, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(EPS_NUM, EPS_DEN), on: UNSERVED },
)]
pub fn norm_by_width<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    rows: Live<ROWS>,
>(
    io: rms_norm::Buffers<bf16, WIDTH, EPS_NUM, EPS_DEN, rows>,
    err: Flag![u32],
) {
    let l = launch(
        [ROWS],
        binary {
            input: &io.x,
            weight: &flat(io.w, ROWS),
            output: &mut io.y,
            err: both(err),
            d: WIDTH,
            stride_input: WIDTH,
            stride_output: WIDTH,
            weight_bias: bits(0),
            eps: bits(EPS_BITS),
        },
    );
    // `fi_norm_nf.cu`, lines 69 and 165: the one access is `atomicOr(err, 16u)`, whose old value it
    // drops.
    changes_nothing![at l: all_of(err)];
    rms_norm(io);
    in_ranges![];
}
