//! The norm and the rotary turn of q and k.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::rotary_normed;

/// vLLM's Inductor kernel of two parts, q first; its programs are counted part by part, one lane a
/// head, `TILE` of its values at a time. The kernel checks no position. The layers with a window
/// and those without have a table each.
#[kernel_contract(
    { binary: IND_8694C5E8, HEADS: 16, KV_HEADS: 8, HEAD: 128, TIMES: 2, TABLE_ROWS: 131_072, TILE: 64, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
)]
pub fn rotary_normed_qk<
    const HEADS: usize,
    const KV_HEADS: usize,
    const HEAD: usize,
    const TIMES: usize,
    const TABLE_ROWS: usize,
    const TILE: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: rotary_normed::Buffers<
        bf16,
        HEADS,
        KV_HEADS,
        HEAD,
        TIMES,
        TABLE_ROWS,
        EPS_NUM,
        EPS_DEN,
        rows,
    >,
) {
    built(binary {
        R0_BLOCK: TILE,
        HEADS,
        KV_HEADS,
        HEAD,
        TABLE_ROWS,
        EPS_NUM,
        EPS_DEN,
    });
    let l = launch(
        [div_ceil(ROWS * HEADS, XBLOCK) + div_ceil(ROWS * KV_HEADS, XBLOCK)],
        binary {
            in_ptr0: io.qkv,
            in_ptr1: &flat(io.q_w, ROWS),
            in_ptr2: &io.pos,
            in_ptr3: &io.rope_table,
            in_ptr4: &flat(io.k_w, ROWS),
            out_ptr1: &mut io.q_out,
            out_ptr3: &mut io.k_out,
            xnumel_0: ROWS * HEADS,
            xnumel_1: ROWS * KV_HEADS,
        },
    );
    rotary_normed(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
