//! DeepSeek-V4-Flash's queries, and the row that every head reads as key and as value, written into
//! its page.
use crate::binaries::code::*;
use crate::pools::V4_ROWS;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::kept::{query_and_row, PagedRows};

/// vLLM's kernel for both, a warp for each of the `FILLED` heads that FlashMLA takes and one for
/// the kept row, `binary.block / LANES` warps a block. A GPU of four has 16 heads of its own; the
/// others are filled with zeros, and nothing here says so: what FlashMLA gives for them is cut off
/// again.
///
/// It looks every captured token's position up in the table and checks none. A token whose slot is
/// below 0 has a query and keeps nothing. The byte behind a row's seven scales is written as 0.
/// `kv_mxfp8` would keep a row in another model's form; `apply_q_rope` turns the queries.
#[kernel_contract(
    { binary: V4_QUERY_AND_ROW_BF16_H64, S: V4_ROWS, HEADS: 16, FILLED: 64, HEAD: 512, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), BITS: 8, LEAST: 22, LANES: 32, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
)]
pub fn query_and_kept_row<
    const S: PagedRows,
    const HEADS: usize,
    const FILLED: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    const BITS: usize,
    const LEAST: usize,
    const LANES: usize,
    const MOST: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    THREADS: Of<binary, block>,
>(
    io: query_and_row::Buffers<
        bf16,
        S,
        HEADS,
        { (FILLED - HEADS) * HEAD },
        EPS_NUM,
        EPS_DEN,
        BITS,
        LEAST,
        tokens,
        requests,
        pages,
        slots,
    >,
) {
    let only = launch(
        [div_ceil(ROWS * (FILLED + 1), THREADS / LANES)],
        binary {
            q_in: &io.q,
            q_out: &mut io.query,
            kv_in: &io.row,
            k_cache: io.pool as u8,
            slot_mapping: &io.slots,
            position_ids: &io.pos,
            cos_sin_cache: &io.turns,
            eps: bits(EPS_BITS),
            num_tokens_full: ROWS,
            num_tokens_insert: ROWS,
            num_heads_q: HEADS,
            cache_block_size: S.PAGE,
            kv_block_stride: S.PAGE_BYTES,
            kv_mxfp8: false,
            apply_q_rope: true,
        },
    );
    in_ranges![];
    requires![at only: ROWS <= MOST];
    query_and_row(only, io);
}
