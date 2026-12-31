//! The first RMS norm of a step.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::rms_norm;

/// vLLM's Inductor norm, one program a row.
#[kernel_contract(
    { binary: IND_86034D73, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 100_000, on: [ONE_GPU, TWO_GPU_COPY] },
)]
pub fn norm<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    R0_BLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: rms_norm::Buffers<bf16, WIDTH, EPS_NUM, EPS_DEN, rows>,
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
            in_ptr0: &io.x,
            in_ptr1: &flat(io.w, ROWS),
            out_ptr1: &mut io.y,
            xnumel: ROWS,
            r0_numel: R0_BLOCK,
        },
    );
    rms_norm(io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
