//! The gated activation of a layer that vLLM runs without Inductor.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::row::gated_silu;

/// vLLM's SiLU and multiply, one block a row; a row is its gates, then the values they scale. The
/// kernel computes `gate / (1 + exp(-alpha * gate)) * (up + beta)`, so `alpha` is 1 and `beta` 0;
/// `limit` is for a build that clamps, which this one does not. The build of each width is the one
/// object with vLLM's own number of threads for it, `min(WIDTH / LANES, 1024)`: with fewer a row
/// waits for its threads to come round again. A thread takes `LANES` values at a time, and those
/// past the last whole number of them would be left out without a word.
#[kernel_contract(
    { binary: VLLM034_SILU_AND_MUL_BF16_V8_B1024, WIDTH: 10_944, LANES: 8, ONE: bits_of(1, 1), on: UNSERVED },
    { binary: VLLM034_SILU_AND_MUL_BF16_V8, WIDTH: 512, LANES: 8, ONE: bits_of(1, 1), on: UNSERVED },
)]
pub fn silu_and_mul<const WIDTH: usize, const LANES: usize, const ONE: u32, rows: Live<ROWS>>(
    io: gated_silu::Buffers<bf16, WIDTH, rows>,
) {
    let l = launch(
        [ROWS],
        binary {
            out: &mut io.y,
            input: io.gate_up,
            d: WIDTH / LANES * LANES,
            limit: bits(0),
            alpha: bits(ONE),
            beta: bits(0),
        },
    );
    gated_silu(l, io);
    in_ranges![];
}
