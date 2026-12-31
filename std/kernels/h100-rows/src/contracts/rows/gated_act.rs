//! The gated activation.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::gated_silu;

/// vLLM's Inductor SiLU and multiply, one element a lane, whole and as one of two GPUs' half; a row
/// is its gates, then the values they scale. A gate below about -88.7 gives 0, since the
/// exponential of its negative is no finite f32.
#[kernel_contract(
    { binary: IND_2069F144, WIDTH: 14336, on: ONE_GPU },
    { binary: IND_10D35B16, WIDTH: 7168, on: TWO_GPU_HALF },
)]
pub fn gated_act<const WIDTH: usize, rows: Live<ROWS>, XBLOCK: Of<binary>>(
    io: gated_silu::Buffers<bf16, WIDTH, rows>,
) {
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
}
