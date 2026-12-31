//! The gated activation with GELU.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::gated_gelu_tanh;

/// vLLM's GELU and multiply, one block a row and `VEC` values a thread: it would leave a rest of
/// the row unwritten, so the width has none. The kernel adds `beta` to the second half, without a
/// clamp too; `limit` and `alpha` it does not read.
#[kernel_contract(
    { binary: VLLM_GELU_TANH_MUL_BF16_V8, WIDTH: 10_752, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
)]
pub fn gated_gelu<
    const WIDTH: usize,
    const VEC: usize,
    const ONE_BITS: u32,
    rows: Live<ROWS>,
    ROWS_MOST: Of<binary>,
>(
    io: gated_gelu_tanh::Buffers<bf16, WIDTH, rows>,
) {
    let l = launch(
        [ROWS],
        binary {
            out: &mut io.y,
            input: io.gate_up,
            d: WIDTH / VEC * VEC,
            limit: bits(0),
            alpha: bits(ONE_BITS),
            beta: bits(0),
        },
    );
    gated_gelu_tanh(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
