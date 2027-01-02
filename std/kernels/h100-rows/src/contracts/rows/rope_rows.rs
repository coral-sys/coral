//! The cos and sin rows of a step's positions.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::table::rope_rows;

/// This project's gather, the MI210's source built for sm_90, one block a token. A position outside
/// the table sets a bit of `err` and gives two rows of zeros.
#[kernel_contract(
    { binary: ROPE_ROWS_GATHER_BF16, TABLE_ROWS: 131_072, HALF: 64, TIMES: 2, on: [ONE_GPU, TWO_GPU_COPY] },
    { binary: ROPE_ROWS_GATHER_BF16, TABLE_ROWS: 163_840, HALF: 64, TIMES: 2, on: UNSERVED },
)]
pub fn rope<const TABLE_ROWS: usize, const HALF: usize, const TIMES: usize, tokens: Live<ROWS>>(
    io: rope_rows::Buffers<bf16, TABLE_ROWS, HALF, TIMES, tokens>,
) {
    let l = launch(
        [ROWS],
        binary {
            positions: &io.pos,
            table: &io.rope_table,
            err: both(io.err),
            cos_out: &mut io.cos,
            sin_out: &mut io.sin,
            rows: ROWS,
            half: HALF,
            table_rows: TABLE_ROWS,
        },
    );
    // `rope_gather.hip`, line 36: the one access is `atomicOr(err, ..)`, whose old value it drops.
    changes_nothing![at l: all_of(io.err)];
    rope_rows(l, io);
    in_ranges![];
}
