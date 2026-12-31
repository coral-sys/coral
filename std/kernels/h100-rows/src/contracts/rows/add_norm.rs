//! A residual sum with the RMS norm of it, in one launch: every norm of a step but the first.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::add_norm;

/// What PyTorch's compiler (Inductor) makes of vLLM's own add and norm, generated for the MI210 and
/// built for sm_90; its speed on an H100 is not measured. The stored sum and the normed row are two
/// new buffers. The norm is taken of the f32 sum, before that is rounded for its buffer.
#[kernel_contract(
    { binary: IND_5727E995_SM90, WIDTH: 4096, TERMS: 2, EPS_NUM: 1, EPS_DEN: 100_000, on: [ONE_GPU, TWO_GPU_COPY] },
    { binary: IND_D10FAD7B_SM90, WIDTH: 2048, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
)]
pub fn add_norm_split<
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    R0_BLOCK: Of<binary>,
>(
    io: add_norm::Buffers<bf16, WIDTH, TERMS, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary { R0_BLOCK: WIDTH });
    launch(
        [div_ceil(ROWS, XBLOCK)],
        binary {
            in_ptr0: &io.a,
            in_ptr1: &io.b,
            in_ptr2: &flat(io.w, ROWS),
            out_ptr1: &mut io.y,
            out_ptr2: &mut io.sum,
            xnumel: ROWS,
            r0_numel: R0_BLOCK,
        },
    );
    add_norm(io);
    in_ranges![];
}
