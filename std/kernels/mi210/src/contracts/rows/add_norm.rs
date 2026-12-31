//! The residual add and the RMS norm after it.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::add_norm;

/// vLLM's Inductor add and norm: the stored sum and the normed row are two new buffers.
#[kernel_contract(
    { binary: IND_5727E995, WIDTH: 4096, TERMS: 2, EPS_NUM: 1, EPS_DEN: 100_000, on: [ONE_GPU, TWO_GPU_COPY] },
)]
pub fn add_norm_split<
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    R0_BLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: add_norm::Buffers<bf16, WIDTH, TERMS, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary {
        R0_BLOCK: WIDTH,
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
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
    requires![ROWS <= ROWS_MOST];
}
