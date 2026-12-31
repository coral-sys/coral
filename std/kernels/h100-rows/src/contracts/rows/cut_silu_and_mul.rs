//! The gated activation of DeepSeek-V4-Flash's shared expert.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::cut_gate::cut_gated_silu;

/// vLLM's SiLU and multiply with its clamp, one block a row; a row is its gates, then the values
/// they scale. The kernel cuts a gate at `limit` from above and a value at `limit` on both sides,
/// and computes `gate / (1 + exp(-alpha * gate)) * (up + beta)`, so `alpha` is 1 and `beta` 0. Its
/// cut gate is stored in the format of the row before the SiLU. A thread takes `LANES` values, and
/// those past the last whole number of them would be left out without a word.
///
/// The row is a quarter of the expert's width, on one of four GPUs.
#[kernel_contract(
    { binary: VLLM034_SILU_AND_MUL_CLAMP_BF16_V8_B64, WIDTH: 512, LIMIT: 10, OVER: 1, LANES: 8, CUT: bits_of(10, 1), ONE: bits_of(1, 1), on: UNSERVED },
)]
pub fn cut_silu_and_mul<
    const WIDTH: usize,
    const LIMIT: usize,
    const OVER: usize,
    const LANES: usize,
    const CUT: u32,
    const ONE: u32,
    rows: Live<ROWS>,
>(
    io: cut_gated_silu::Buffers<bf16, WIDTH, LIMIT, OVER, rows>,
) {
    checks![WIDTH % LANES == 0];
    let l = launch(
        [ROWS],
        binary {
            out: &mut io.y,
            input: io.gate_up,
            d: WIDTH / LANES * LANES,
            limit: bits(CUT),
            alpha: bits(ONE),
            beta: bits(0),
        },
    );
    cut_gated_silu(l, io);
    in_ranges![];
}
