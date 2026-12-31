//! Paged attention: the unified kernel, the split pair, and both in one step.
//!
//! **How many blocks the split pair has along a step's rows is a size, `BLOCKS`, with bounds**: at
//! least what the rows and the requests need, at most `MORE` more. It says how fast a step runs and
//! nothing of what it computes, so the catalog picks it. A block over the need looks for its
//! request in `starts`, inside its `REQS + 1` words, finds that it has no row there, and ends: it
//! loads nothing else of a buffer and stores nothing. READ in the source and, with addresses, in
//! the machine text of the eleven `vua_decode` builds that there are; a new one is read so before
//! it stands in a row here. It rests on `REQS` being at least 1, as every size of a declaration is,
//! and on what `rows_by_request` asks of `starts`. No build reads how many blocks its launch has.
//!
//! The catalog picks vLLM's own count, or one more where that is even (`catalog/blocks.rs`): an
//! MI210 gives a launch's blocks to its units by their number modulo 8, so at a multiple of 8 the
//! blocks that end at once are always the same units', and a part of the card stands idle: MEASURED
//! on one MI210, eight answers of six rows after 17,000 tokens took 14.9 ms with 23 blocks, 22.4
//! with 24 and 14.5 with 25. The unified kernel keeps vLLM's count: with one block more a prompt of
//! 192 rows took 1.27 times as long.
use crate::binaries::code::*;
use crate::pools::{HEADS_16_4, HEADS_16_8, HEADS_32_8};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::attention::attend_layer;
use coral_kernel_contract_parts::paged::{
    lengths, rows_by_request, paged, unified_build, unified_strides, PagedKv,
};

/// vLLM's unified attention. A block takes `BLOCK_Q` query tokens, so it loads up to `BLOCK_Q - 1`
/// positions past a token's own and masks them. A build with a window masks for each token what
/// lies before its own window, and sets to 0 the values before the window of the block's first
/// token: up to `BLOCK_Q - 1` values between the two are multiplied by 0. Those are in the row's
/// ports, which name every position up to its own. `SCALE_BITS` are the bits of the f32
/// `1 / sqrt(DIVISOR)`, `BIAS_ROW` a stride the build never uses.
#[kernel_contract(
    { binary: UATTN_BF16_QH32_KVH8_D128_P16_R32, S: HEADS_32_8, WINDOW: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, BIAS_ROW: 16, on: ONE_GPU_ROWS_16_768 },
    { binary: UATTN_BF16_QH16_KVH4_D128_P16_R32, S: HEADS_16_4, WINDOW: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, BIAS_ROW: 16, on: TWO_GPU_REQUESTS_HALF },
    { binary: UATTN_BF16_QH16_KVH8_D128_P16, S: HEADS_16_8, WINDOW: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, BIAS_ROW: 16, on: UNSERVED },
    { binary: UATTN_BF16_QH16_KVH8_D128_P16_W1024, S: HEADS_16_8, WINDOW: 1024, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, BIAS_ROW: 16, on: UNSERVED },
    { binary: UATTN_BF16_QH16_KVH8_D128_P16_M128, S: HEADS_16_8, WINDOW: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, BIAS_ROW: 16, on: UNSERVED },
    { binary: UATTN_BF16_QH32_KVH8_D128_P16_R32_M128, S: HEADS_32_8, WINDOW: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, BIAS_ROW: 16, on: ONE_GPU_ROWS_FROM_1024 },
    { binary: UATTN_BF16_QH16_KVH4_D128_P16_R32_M128, S: HEADS_16_4, WINDOW: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, BIAS_ROW: 16, on: TWO_GPU_ROWS_FROM_1024_HALF },
)]
pub fn uattn<
    const S: PagedKv,
    const WINDOW: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const SCALE_BITS: u32,
    const BIAS_ROW: usize,
    BINARY_BLOCK_Q: Of<binary, BLOCK_Q>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_layer::Buffers<
        bf16,
        S,
        WINDOW,
        SCALED,
        DIVISOR,
        false,
        tokens,
        requests,
        pages,
        slots,
    >,
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * i + el)][t < tokens, j < S.MAX_LEN, el < S.KV, r < requests, (p, i) = split(j, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && last(t, r) < j && j < last(t, r) + BINARY_BLOCK_Q && j < io.lens[r]
    ];
    built(binary {
        SLIDING_WINDOW: WINDOW,
        NUM_SEGMENTS_PER_SEQ: 1,
        softcap: 0,
        IS_3D: 0,
        out_scale: "1.0",
        USE_QQ_BIAS: 0,
        WINDOW_SEGMENTS: 0,
        ..unified_build::<S, 0, 0, 0>()
    });
    let l = launch(
        [div_floor(ROWS, BINARY_BLOCK_Q) + REQS, S.KV_HEADS],
        binary {
            output_ptr: &mut io.out,
            query_ptr: &io.q,
            key_cache_ptr: io.kv + S.K_AT,
            value_cache_ptr: io.kv + S.V_AT,
            block_tables_ptr: &io.table,
            seq_lens_ptr: &io.lens,
            scale: bits(SCALE_BITS),
            query_start_len_ptr: &io.starts,
            num_seqs: REQS,
            v_cache_delta: 0,
            ..unified_strides::<bf16, S, BIAS_ROW>()
        },
    );
    in_ranges![];
    attend_layer([l], [l], [l], io);
}

/// vLLM's split attention for steps of one token a request: the first launch leaves each segment's
/// part in three scratch buffers, the second joins them. A token is its request's last, so no
/// position past it is loaded; and it is its block's first token, so the values before its window
/// are set to 0. With `WINDOW_SEGMENTS` 1 the segments cut the window, not the whole request.
/// `ONE_BITS` are the bits of the f32 1.0.
#[kernel_contract(
    { decode: VUA_DECODE_BF16_QH32_G4_D128_P16_S32_R32, reduce: VUA_REDUCE_BF16_QH32_G4_D128_S32, S: HEADS_32_8, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: ONE_GPU_ROWS_1 },
    { decode: VUA_DECODE_BF16_QH32_G4_D128_P16_S16_R32, reduce: VUA_REDUCE_BF16_QH32_G4_D128_S16, S: HEADS_32_8, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: ONE_GPU_ROWS_2_12 },
    { decode: VUA_DECODE_BF16_QH16_G4_D128_P16_S64_R32, reduce: VUA_REDUCE_BF16_QH16_G4_D128_S64, S: HEADS_16_4, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: TWO_GPU_ROWS_1_2_HALF },
    { decode: VUA_DECODE_BF16_QH16_G4_D128_P16_S32_R32, reduce: VUA_REDUCE_BF16_QH16_G4_D128_S32, S: HEADS_16_4, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: TWO_GPU_ROWS_4_HALF },
    { decode: VUA_DECODE_BF16_QH16_G4_D128_P16_S16_R32, reduce: VUA_REDUCE_BF16_QH16_G4_D128_S16, S: HEADS_16_4, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: TWO_GPU_ROWS_8_32_HALF },
    { decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S16, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S16, S: HEADS_16_8, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: UNSERVED },
    { decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S16_W1024, S: HEADS_16_8, WINDOW: 1024, WINDOW_SEGMENTS: 1, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: UNSERVED },
    { decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S64, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S64, S: HEADS_16_8, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: UNSERVED },
)]
pub fn split_kv<
    const S: PagedKv,
    const WINDOW: usize,
    const WINDOW_SEGMENTS: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const SCALE_BITS: u32,
    const ONE_BITS: u32,
    const BIAS_ROW: usize,
    const MORE: usize,
    DECODE_NUM_SEGMENTS_PER_SEQ: Of<decode, NUM_SEGMENTS_PER_SEQ>,
    DECODE_BLOCK_Q: Of<decode, BLOCK_Q>,
    DECODE_TILE_SIZE: Of<decode, TILE_SIZE>,
    tokens: Live<ROWS>,
    requests: Also<ROWS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    BLOCKS: Size,
>(
    io: attend_layer::Buffers<
        bf16,
        S,
        WINDOW,
        SCALED,
        DIVISOR,
        false,
        tokens,
        requests,
        pages,
        slots,
    >,
    partial: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ * S.HEAD],
    max: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
    sum: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
) {
    masked![none];
    built(decode {
        SLIDING_WINDOW: WINDOW,
        HEAD_SIZE_PADDED: S.HEAD,
        IS_3D: 1,
        USE_QQ_BIAS: 0,
        WINDOW_SEGMENTS: WINDOW_SEGMENTS,
        ..unified_build::<S, 0, 0, 0>()
    });
    built(reduce {
        HEAD_SIZE: S.HEAD,
        num_query_heads: S.HEADS,
        NUM_SEGMENTS_PER_SEQ: DECODE_NUM_SEGMENTS_PER_SEQ,
        SLIDING_WINDOW: WINDOW,
        BLOCK_Q: DECODE_BLOCK_Q,
        TILE_SIZE: DECODE_TILE_SIZE,
        HEAD_SIZE_PADDED: S.HEAD,
        USE_FP8: 0,
        FP8_MAX: "448.0",
        FP8_MIN: "-448.0",
        WINDOW_SEGMENTS: WINDOW_SEGMENTS,
    });
    let parts = launch(
        [
            within(BLOCKS, div_floor(ROWS, DECODE_BLOCK_Q) + ROWS, MORE),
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
            v_cache_delta: 0,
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
        forall |r < ROWS| io.starts[r + 1] - io.starts[r] <= 1,
    ];
    in_ranges![];
    attend_layer([parts, joined], [parts, joined], [parts], io);
}

/// [`split_kv`]'s two launches for steps in which a request may have several tokens, as an answer
/// beside a question has. A block of the first takes `BLOCK_Q` tokens of one request, so it loads
/// up to `BLOCK_Q - 1` positions past a token's own and masks them, as [`uattn`] does; the second
/// joins each token's own segments. A segment that lies past a token whole leaves nothing for it:
/// its sum is 0, and the join takes nothing of it.
#[kernel_contract(
    { decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S16, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S16, S: HEADS_16_8, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: UNSERVED },
    { decode: VUA_DECODE_BF16_QH32_G4_D128_P16_S16_R32, reduce: VUA_REDUCE_BF16_QH32_G4_D128_S16, S: HEADS_32_8, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: UNSERVED },
    { decode: VUA_DECODE_BF16_QH16_G4_D128_P16_S16_R32, reduce: VUA_REDUCE_BF16_QH16_G4_D128_S16, S: HEADS_16_4, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: UNSERVED },
    { decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S64, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S64, S: HEADS_16_8, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: UNSERVED },
    { decode: VUA_DECODE_BF16_QH16_G4_D128_P16_S64_R32, reduce: VUA_REDUCE_BF16_QH16_G4_D128_S64, S: HEADS_16_4, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: UNSERVED },
    { decode: VUA_DECODE_BF16_QH16_G4_D128_P16_S32_R32, reduce: VUA_REDUCE_BF16_QH16_G4_D128_S32, S: HEADS_16_4, WINDOW: 0, WINDOW_SEGMENTS: 0, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, MORE: crate::pools::MORE_BLOCKS, on: UNSERVED },
)]
pub fn split_kv_rows<
    const S: PagedKv,
    const WINDOW: usize,
    const WINDOW_SEGMENTS: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const SCALE_BITS: u32,
    const ONE_BITS: u32,
    const BIAS_ROW: usize,
    const MORE: usize,
    DECODE_NUM_SEGMENTS_PER_SEQ: Of<decode, NUM_SEGMENTS_PER_SEQ>,
    DECODE_BLOCK_Q: Of<decode, BLOCK_Q>,
    DECODE_TILE_SIZE: Of<decode, TILE_SIZE>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    BLOCKS: Size,
>(
    io: attend_layer::Buffers<
        bf16,
        S,
        WINDOW,
        SCALED,
        DIVISOR,
        false,
        tokens,
        requests,
        pages,
        slots,
    >,
    partial: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ * S.HEAD],
    max: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
    sum: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * i + el)][t < tokens, j < S.MAX_LEN, el < S.KV, r < requests, (p, i) = split(j, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && last(t, r) < j && j < last(t, r) + DECODE_BLOCK_Q && j < io.lens[r]
    ];
    built(decode {
        SLIDING_WINDOW: WINDOW,
        HEAD_SIZE_PADDED: S.HEAD,
        IS_3D: 1,
        USE_QQ_BIAS: 0,
        WINDOW_SEGMENTS: WINDOW_SEGMENTS,
        ..unified_build::<S, 0, 0, 0>()
    });
    built(reduce {
        HEAD_SIZE: S.HEAD,
        num_query_heads: S.HEADS,
        NUM_SEGMENTS_PER_SEQ: DECODE_NUM_SEGMENTS_PER_SEQ,
        SLIDING_WINDOW: WINDOW,
        BLOCK_Q: DECODE_BLOCK_Q,
        TILE_SIZE: DECODE_TILE_SIZE,
        HEAD_SIZE_PADDED: S.HEAD,
        USE_FP8: 0,
        FP8_MAX: "448.0",
        FP8_MIN: "-448.0",
        WINDOW_SEGMENTS: WINDOW_SEGMENTS,
    });
    let parts = launch(
        [
            within(BLOCKS, div_floor(ROWS, DECODE_BLOCK_Q) + REQS, MORE),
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
            num_seqs: REQS,
            segm_output_ptr: &mut partial,
            segm_max_ptr: &mut max,
            segm_expsum_ptr: &mut sum,
            v_cache_delta: 0,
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
            num_seqs: REQS,
            out_scale_inv: bits(ONE_BITS),
            output_stride_0: S.Q,
            output_stride_1: S.HEAD,
            block_table_stride: S.TABLE_ROW,
            query_start_len_ptr: &io.starts,
        },
    )
    .after(parts);
    in_ranges![];
    attend_layer([parts, joined], [parts, joined], [parts], io);
}

/// One attention by two kernels, for steps in which prompts stand beside answers: vLLM's split pair
/// for the first requests, as long as each has at most `FEW` tokens and they end within one block
/// of the unified kernel, and that kernel for all others. The unified kernel gives a request a
/// block of its own, which reads the request's whole text, and for an answer that block has a token
/// or a few. `part` gives each kernel a table of first tokens in which the other one's requests
/// have no token, so each token is written once, whatever the order of the requests is; where a
/// request of many tokens stands first, the unified kernel has them all. Its share begins below
/// `BLOCK_Q`: it finds a block's request by the first rows in blocks, and a table that began later
/// would give its first block a place before the request's tokens. What [`uattn`] and
/// [`split_kv_rows`] say of the positions past a token holds here too, for the larger of the two
/// blocks.
#[kernel_contract(
    { part: STARTS_PARTED, decode: VUA_DECODE_BF16_QH16_G4_D128_P16_S16_R32, reduce: VUA_REDUCE_BF16_QH16_G4_D128_S16, binary: UATTN_BF16_QH16_KVH4_D128_P16_R32_M128, S: HEADS_16_4, WINDOW: 0, FEW: 8, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, EVEN: 2, on: UNSERVED },
)]
pub fn mixed_kv<
    const S: PagedKv,
    const WINDOW: usize,
    const FEW: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const SCALE_BITS: u32,
    const ONE_BITS: u32,
    const BIAS_ROW: usize,
    const EVEN: usize,
    BINARY_BLOCK_Q: Of<binary, BLOCK_Q>,
    DECODE_NUM_SEGMENTS_PER_SEQ: Of<decode, NUM_SEGMENTS_PER_SEQ>,
    DECODE_BLOCK_Q: Of<decode, BLOCK_Q>,
    DECODE_TILE_SIZE: Of<decode, TILE_SIZE>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_layer::Buffers<
        bf16,
        S,
        WINDOW,
        SCALED,
        DIVISOR,
        true,
        tokens,
        requests,
        pages,
        slots,
    >,
    few: Scratch![i32; REQS + 1],
    rest: Scratch![i32; REQS + 1],
    partial: Scratch![f32; BINARY_BLOCK_Q, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ * S.HEAD],
    max: Scratch![f32; BINARY_BLOCK_Q, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
    sum: Scratch![f32; BINARY_BLOCK_Q, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * i + el)][t < tokens, j < S.MAX_LEN, el < S.KV, r < requests, (p, i) = split(j, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && last(t, r) < j && j < last(t, r) + BINARY_BLOCK_Q && j < io.lens[r]
    ];
    built(decode {
        SLIDING_WINDOW: WINDOW,
        HEAD_SIZE_PADDED: S.HEAD,
        IS_3D: 1,
        USE_QQ_BIAS: 0,
        WINDOW_SEGMENTS: 0,
        ..unified_build::<S, 0, 0, 0>()
    });
    built(reduce {
        HEAD_SIZE: S.HEAD,
        num_query_heads: S.HEADS,
        NUM_SEGMENTS_PER_SEQ: DECODE_NUM_SEGMENTS_PER_SEQ,
        SLIDING_WINDOW: WINDOW,
        BLOCK_Q: DECODE_BLOCK_Q,
        TILE_SIZE: DECODE_TILE_SIZE,
        HEAD_SIZE_PADDED: S.HEAD,
        USE_FP8: 0,
        FP8_MAX: "448.0",
        FP8_MIN: "-448.0",
        WINDOW_SEGMENTS: 0,
    });
    built(binary {
        SLIDING_WINDOW: WINDOW,
        NUM_SEGMENTS_PER_SEQ: 1,
        softcap: 0,
        IS_3D: 0,
        out_scale: "1.0",
        USE_QQ_BIAS: 0,
        WINDOW_SEGMENTS: 0,
        ..unified_build::<S, 0, 0, 0>()
    });
    let parted = launch(
        [1],
        part {
            starts: &io.starts,
            few: &mut few,
            rest: &mut rest,
            requests: REQS,
            most: FEW,
            room: BINARY_BLOCK_Q - 1,
        },
    );
    let parts = launch(
        [
            EVEN * div_floor(div_floor(BINARY_BLOCK_Q, DECODE_BLOCK_Q) + REQS, EVEN) + 1,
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
            query_start_len_ptr: &few,
            num_seqs: REQS,
            segm_output_ptr: &mut partial,
            segm_max_ptr: &mut max,
            segm_expsum_ptr: &mut sum,
            v_cache_delta: 0,
            ..unified_strides::<bf16, S, BIAS_ROW>()
        },
    )
    .after(parted);
    let joined = launch(
        [BINARY_BLOCK_Q, S.HEADS],
        reduce {
            output_ptr: &mut io.out,
            segm_output_ptr: &partial,
            segm_max_ptr: &max,
            segm_expsum_ptr: &sum,
            seq_lens_ptr: &io.lens,
            num_seqs: REQS,
            out_scale_inv: bits(ONE_BITS),
            output_stride_0: S.Q,
            output_stride_1: S.HEAD,
            block_table_stride: S.TABLE_ROW,
            query_start_len_ptr: &few,
        },
    )
    .after(parts);
    let others = launch(
        [div_floor(ROWS, BINARY_BLOCK_Q) + REQS, S.KV_HEADS],
        binary {
            output_ptr: both(io.out),
            query_ptr: &io.q,
            key_cache_ptr: io.kv + S.K_AT,
            value_cache_ptr: io.kv + S.V_AT,
            block_tables_ptr: &io.table,
            seq_lens_ptr: &io.lens,
            scale: bits(SCALE_BITS),
            query_start_len_ptr: &rest,
            num_seqs: REQS,
            v_cache_delta: 0,
            ..unified_strides::<bf16, S, BIAS_ROW>()
        },
    )
    .after(joined);
    // No launch is given both: the first one parts the tokens, the others are given the lengths
    // beside its tables. The table's range holds from the start too, for the ports find their pages
    // by it.
    requires![at parted:
        rows_by_request::<tokens, requests>(io.starts),
        lengths::<{ S.MAX_LEN }, requests>(io.lens, io.starts),
        forall |x < slots * S.TABLE_ROW| 0 <= io.table[x] && io.table[x] < pages,
    ];
    // Each kernel finds its tokens by the table that the first launch left it, so that launch says
    // the range and each later one asks for it.
    ensures![at parted:
        forall |r < REQS + 1| 0 <= few[r] && few[r] < BINARY_BLOCK_Q,
        forall |r < REQS| few[r] <= few[r + 1],
        forall |r < REQS + 1| 0 <= rest[r] && rest[r] <= ROWS,
        forall |r < REQS| rest[r] <= rest[r + 1],
        rest[0] < BINARY_BLOCK_Q,
    ];
    requires![at [parts, joined]:
        forall |r < REQS + 1| 0 <= few[r] && few[r] < BINARY_BLOCK_Q,
        forall |r < REQS| few[r] <= few[r + 1],
    ];

    requires![at others:
        forall |r < REQS + 1| 0 <= rest[r] && rest[r] <= ROWS,
        forall |r < REQS| rest[r] <= rest[r + 1],
        rest[0] < BINARY_BLOCK_Q,
    ];
    requires![at [parted, parts, joined, others]:
        BINARY_BLOCK_Q <= ROWS,
    ];
    checks![DECODE_BLOCK_Q <= BINARY_BLOCK_Q];
    in_ranges![];
    attend_layer(
        [parts, joined, others],
        [parts, joined, others],
        [parts, others],
        io,
    );
}

/// [`mixed_kv`] with AMD's paged attention for the prompts, Composable Kernel's `fast`: a block
/// takes `TILE_ROWS` rows of one head of one request, and the grid has the blocks of a request with
/// every row of the step; a block past a request's rows ends at once. It reads a text `TILE_KEYS`
/// positions at a time, and in its last page **to the page's end**: a value there that no position
/// of the text has written it would multiply by 0, and one that is not finite, left by an earlier
/// text, would spoil the row.
///
/// **So no text that it is given ends inside a page.** `part` parts each request's rows at the end
/// of its last full page. The rows up to there go to `fast`, which is told the length that ends
/// there, and beside it the text's own: a block that is told another end than one of a full page of
/// the text writes nothing; those behind it, fewer than a page, go to vLLM's split pair, as all
/// rows of a request with at most `FEW` do. The pair reads no place behind a text's end. Every
/// place that a kernel here reads is one that this request has written, or its own row of this
/// step.
///
/// Each kernel finds a request's rows by a table of first rows without gaps. So `lay` lays the
/// queries together in one store, the pair's rows from 0 on and the others from `REQS * S.PAGE` on,
/// and puts the results back behind both.
///
/// Its places in the pool are 32-bit words, in numbers and then in bytes: `REACH` is the most pages
/// that they name. It is told that number for the size of the pool, from which it makes one more
/// such word. `SCALE_LOG2_BITS` are the bits of the f32 `log2(e) / sqrt(DIVISOR)`: its exponential
/// is one of base 2.
#[kernel_contract(
    { part: PROMPTS_PARTED, lay: ROWS_LAID, decode: VUA_DECODE_BF16_QH16_G4_D128_P16_S16_R32, reduce: VUA_REDUCE_BF16_QH16_G4_D128_S16, fast: CK_PAGED_BF16_H128_P16_M128, S: HEADS_16_4, WINDOW: 0, FEW: 8, SCALED: false, DIVISOR: 128, SCALE_BITS: 1_035_273_459, SCALE_LOG2_BITS: 1_040_356_334, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, TILE_ROWS: 128, TILE_KEYS: 128, TO_THE_NEAREST: 3, REACH: 65_535, EVEN: 2, on: UNSERVED },
    { part: PROMPTS_PARTED, lay: ROWS_LAID, decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S16, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S16, fast: CK_PAGED_BF16_H128_P16_M128, S: HEADS_16_8, WINDOW: 0, FEW: 8, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, SCALE_LOG2_BITS: 1_038_349_461, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, TILE_ROWS: 128, TILE_KEYS: 128, TO_THE_NEAREST: 3, REACH: 65_535, EVEN: 2, on: UNSERVED },
)]
pub fn mixed_ck<
    const S: PagedKv,
    const WINDOW: usize,
    const FEW: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const SCALE_BITS: u32,
    const SCALE_LOG2_BITS: u32,
    const ONE_BITS: u32,
    const BIAS_ROW: usize,
    const TILE_ROWS: usize,
    const TILE_KEYS: usize,
    const TO_THE_NEAREST: usize,
    const REACH: usize,
    const EVEN: usize,
    DECODE_NUM_SEGMENTS_PER_SEQ: Of<decode, NUM_SEGMENTS_PER_SEQ>,
    DECODE_BLOCK_Q: Of<decode, BLOCK_Q>,
    DECODE_TILE_SIZE: Of<decode, TILE_SIZE>,
    rows: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_layer::Buffers<bf16, S, WINDOW, SCALED, DIVISOR, true, rows, requests, pages, slots>,
    few: Scratch![i32; REQS + 1],
    rest: Scratch![i32; REQS + 1],
    full: Scratch![i32; REQS],
    places: Scratch![i32; ROWS],
    laid: Scratch![bf16; REQS * S.PAGE + ROWS, S.Q],
    got: Scratch![bf16; REQS * S.PAGE + ROWS, S.Q],
    partial: Scratch![f32; REQS * S.PAGE, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ * S.HEAD],
    max: Scratch![f32; REQS * S.PAGE, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
    sum: Scratch![f32; REQS * S.PAGE, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * i + el)][t < rows, j < S.MAX_LEN, el < S.KV, r < requests, (p, i) = split(j, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && last(t, r) < j && j < last(t, r) + TILE_ROWS + TILE_KEYS - 1 && j < io.lens[r]
    ];
    built(decode {
        SLIDING_WINDOW: WINDOW,
        HEAD_SIZE_PADDED: S.HEAD,
        IS_3D: 1,
        USE_QQ_BIAS: 0,
        WINDOW_SEGMENTS: 0,
        ..unified_build::<S, 0, 0, 0>()
    });
    built(reduce {
        HEAD_SIZE: S.HEAD,
        num_query_heads: S.HEADS,
        NUM_SEGMENTS_PER_SEQ: DECODE_NUM_SEGMENTS_PER_SEQ,
        SLIDING_WINDOW: WINDOW,
        BLOCK_Q: DECODE_BLOCK_Q,
        TILE_SIZE: DECODE_TILE_SIZE,
        HEAD_SIZE_PADDED: S.HEAD,
        USE_FP8: 0,
        FP8_MAX: "448.0",
        FP8_MIN: "-448.0",
        WINDOW_SEGMENTS: 0,
    });
    // Its exponential is of base 2, which is why it is given another scale than the pair. Without
    // the word for rounding the library cuts its results to 16 bits.
    built(fast {
        CK_TILE_FMHA_FWD_FAST_EXP2: 1,
        CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT: TO_THE_NEAREST,
    });
    let parted = launch(
        [1],
        part {
            starts: &io.starts,
            lens: &io.lens,
            few: &mut few,
            fast: &mut rest,
            full: &mut full,
            places: &mut places,
            requests: REQS,
            rows: ROWS,
            most: FEW,
            page: S.PAGE,
            room: REQS * S.PAGE,
        },
    );
    let together = launch(
        [ROWS],
        lay {
            from: &io.q,
            to: &mut laid,
            places: &places,
            rows: ROWS,
            width: S.Q,
            back: 0,
        },
    )
    .after(parted);
    let prompts = launch(
        [S.HEADS, REQS, div_ceil(ROWS, TILE_ROWS)],
        fast {
            q: &laid + REQS * S.PAGE * S.Q * size(bf16),
            k: io.kv + S.K_AT,
            v: io.kv + S.V_AT,
            o: &mut got + REQS * S.PAGE * S.Q * size(bf16),
            table: &io.table,
            told: &full,
            lens: &io.lens,
            starts: &rest,
            heads: S.HEADS,
            ratio: S.HEADS / S.KV_HEADS,
            pages: PAGES,
            table_row: S.TABLE_ROW,
            stride_q: S.Q,
            stride_kv: S.KV,
            page_stride: S.PAGE_BYTES / size(bf16),
            scale: bits(SCALE_LOG2_BITS),
        },
    )
    .after(together);
    let parts = launch(
        [
            EVEN * div_floor(div_floor(REQS * S.PAGE, DECODE_BLOCK_Q) + REQS, EVEN) + 1,
            S.KV_HEADS,
            DECODE_NUM_SEGMENTS_PER_SEQ,
        ],
        decode {
            output_ptr: NULL,
            query_ptr: &laid,
            key_cache_ptr: io.kv + S.K_AT,
            value_cache_ptr: io.kv + S.V_AT,
            block_tables_ptr: &io.table,
            seq_lens_ptr: &io.lens,
            scale: bits(SCALE_BITS),
            out_scale: bits(ONE_BITS),
            softcap: 0,
            query_start_len_ptr: &few,
            num_seqs: REQS,
            segm_output_ptr: &mut partial,
            segm_max_ptr: &mut max,
            segm_expsum_ptr: &mut sum,
            v_cache_delta: 0,
            ..unified_strides::<bf16, S, BIAS_ROW>()
        },
    )
    .after(prompts);
    let joined = launch(
        [REQS * S.PAGE, S.HEADS],
        reduce {
            output_ptr: &mut got,
            segm_output_ptr: &partial,
            segm_max_ptr: &max,
            segm_expsum_ptr: &sum,
            seq_lens_ptr: &io.lens,
            num_seqs: REQS,
            out_scale_inv: bits(ONE_BITS),
            output_stride_0: S.Q,
            output_stride_1: S.HEAD,
            block_table_stride: S.TABLE_ROW,
            query_start_len_ptr: &few,
        },
    )
    .after(parts);
    let back = launch(
        [ROWS],
        lay {
            from: &got,
            to: &mut io.out,
            places: &places,
            rows: ROWS,
            width: S.Q,
            back: 1,
        },
    )
    .after(joined);
    // The first launch is given the lengths and the first rows, the others the lengths beside its
    // tables. The table's range holds from the start too, for the ports find their pages by it.
    requires![at parted:
        rows_by_request::<rows, requests>(io.starts),
        lengths::<{ S.MAX_LEN }, requests>(io.lens, io.starts),
        forall |x < slots * S.TABLE_ROW| 0 <= io.table[x] && io.table[x] < pages,
    ];
    // Each launch finds its rows by what the first one left it, so that one says the range and each
    // later one asks for it. That `full` ends with a page no fact here can say: `fast` looks at it
    // itself.
    ensures![at parted:
        forall |r < REQS + 1| 0 <= few[r] && few[r] <= REQS * S.PAGE,
        forall |r < REQS| few[r] <= few[r + 1],
        forall |r < REQS + 1| 0 <= rest[r] && rest[r] <= ROWS,
        forall |r < REQS| rest[r] <= rest[r + 1],
        forall |r < REQS| 0 <= full[r] && full[r] <= S.MAX_LEN,
        forall |r < REQS| 0 <= full[r] - rest[r + 1] + rest[r] && full[r] <= io.lens[r],
        forall |t < ROWS| -1 <= places[t] && places[t] < REQS * S.PAGE + ROWS,
    ];
    requires![at [together, back]:
        forall |t < ROWS| -1 <= places[t] && places[t] < REQS * S.PAGE + ROWS,
    ];
    requires![at prompts:
        forall |r < REQS + 1| 0 <= rest[r] && rest[r] <= ROWS,
        forall |r < REQS| rest[r] <= rest[r + 1],
        forall |r < REQS| 0 <= full[r] && full[r] <= S.MAX_LEN,
        forall |r < REQS| 0 <= full[r] - rest[r + 1] + rest[r] && full[r] <= io.lens[r],
    ];
    requires![at [parts, joined]:
        forall |r < REQS + 1| 0 <= few[r] && few[r] <= REQS * S.PAGE,
        forall |r < REQS| few[r] <= few[r + 1],
    ];

    requires![at [parted, together, prompts, parts, joined, back]:
        TILE_ROWS <= ROWS,
        PAGES <= REACH,
    ];
    checks![FEW < S.PAGE, DECODE_BLOCK_Q <= S.PAGE];
    in_ranges![];
    attend_layer(
        [parted, prompts, parts, joined],
        [parted, prompts, parts, joined],
        [prompts, parts],
        io,
    );
}
