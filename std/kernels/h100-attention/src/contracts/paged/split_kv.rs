//! The split attention for steps of one token a request.
use crate::binaries::code::*;
use crate::pools::HEADS_16_2;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::paged::{attend, unified_build, unified_strides, PagedKv};

/// vLLM's split attention for steps of one token a request: the first launch leaves each segment's
/// part in three scratch buffers, the second joins those that it wrote. A token is its request's
/// last, so no position behind it is loaded. Both count a pool's bytes in 64 bits: the page's
/// number is widened before it is multiplied (`triton_unified_attention.py:545-564`, `590-596`).
/// `SCALE_BITS` are the bits of the f32 `1 / sqrt(HEAD)`, `ONE_BITS` those of 1.0, `BIAS_ROW` a
/// stride that the build never uses.
#[kernel_contract(
    { decode: VUA_DECODE_BF16_QH16_G8_D256_P64_S16_I32, reduce: VUA_REDUCE_BF16_QH16_D256_S16_ST3, S: HEADS_16_2, SCALE_BITS: 0x3D80_0000, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, on: UNSERVED },
)]
pub fn split_kv<
    const S: PagedKv,
    const SCALE_BITS: u32,
    const ONE_BITS: u32,
    const BIAS_ROW: usize,
    DECODE_NUM_SEGMENTS_PER_SEQ: Of<decode, NUM_SEGMENTS_PER_SEQ>,
    DECODE_BLOCK_Q: Of<decode, BLOCK_Q>,
    DECODE_TILE_SIZE: Of<decode, TILE_SIZE>,
    tokens: Live<ROWS>,
    requests: Also<ROWS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend::Buffers<bf16, S, tokens, requests, pages, slots>,
    partial: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ * S.HEAD],
    max: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
    sum: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
) {
    masked![none];
    built(decode {
        SLIDING_WINDOW: 0,
        HEAD_SIZE_PADDED: S.HEAD,
        IS_3D: 1,
        USE_QQ_BIAS: 0,
        ..unified_build::<S, 0, 0, 0>()
    });
    built(reduce {
        HEAD_SIZE: S.HEAD,
        num_query_heads: S.HEADS,
        NUM_SEGMENTS_PER_SEQ: DECODE_NUM_SEGMENTS_PER_SEQ,
        BLOCK_Q: DECODE_BLOCK_Q,
        TILE_SIZE: DECODE_TILE_SIZE,
        HEAD_SIZE_PADDED: S.HEAD,
        USE_FP8: 0,
        FP8_MAX: "448.0",
        FP8_MIN: "-448.0",
    });
    let parts = launch(
        [
            div_floor(ROWS, DECODE_BLOCK_Q) + ROWS,
            S.KV_HEADS,
            DECODE_NUM_SEGMENTS_PER_SEQ,
        ],
        decode {
            output_ptr: NULL,
            query_ptr: &io.q,
            key_cache_ptr: io.kv + S.K_AT,
            value_cache_ptr: io.kv + S.V_AT,
            block_tables_ptr: &io.table,
            seq_lens_ptr: &io.lens,
            scale: bits(SCALE_BITS),
            out_scale: bits(ONE_BITS),
            softcap: 0,
            query_start_len_ptr: &io.starts,
            num_seqs: ROWS,
            segm_output_ptr: &mut partial,
            segm_max_ptr: &mut max,
            segm_expsum_ptr: &mut sum,
            ..unified_strides::<bf16, S, BIAS_ROW>()
        },
    );
    let joined = launch(
        [ROWS, S.HEADS],
        reduce {
            output_ptr: &mut io.out,
            segm_output_ptr: &partial,
            segm_max_ptr: &max,
            segm_expsum_ptr: &sum,
            seq_lens_ptr: &io.lens,
            num_seqs: ROWS,
            out_scale_inv: bits(ONE_BITS),
            output_stride_0: S.Q,
            output_stride_1: S.HEAD,
            block_table_stride: S.TABLE_ROW,
            query_start_len_ptr: &io.starts,
        },
    )
    .after(parts);
    requires![at [parts, joined]:
        PAGES <= S.MAX_PAGES,
        forall |r < ROWS| io.starts[r + 1] - io.starts[r] <= 1,
    ];
    in_ranges![];
    attend([parts, joined], [parts, joined], parts, io);
}
