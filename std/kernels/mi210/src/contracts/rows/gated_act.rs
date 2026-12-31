//! The gated activation.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::gated_silu;

/// vLLM's Inductor SiLU and multiply, one element a lane.
#[kernel_contract(
    { binary: IND_267AF156, WIDTH: 14336, on: ONE_GPU },
    { binary: IND_DA55BF16, WIDTH: 7168, on: TWO_GPU_HALF },
)]
pub fn gated_act<
    const WIDTH: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: gated_silu::Buffers<bf16, WIDTH, rows>,
) {
    built(binary { WIDTH });
    let l = launch(
        [div_ceil(ROWS * WIDTH, XBLOCK)],
        binary {
            in_ptr0: io.gate_up,
            out_ptr0: &mut io.y,
            xnumel: ROWS * WIDTH,
        },
    );
    gated_silu(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
