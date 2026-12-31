//! Paged attention for a layer whose old pages leave: the unified kernel and the split pair, for
//! one token a request and for several. Such a store is small, so both are the builds that count
//! bytes from K and V in 32 bits: a contract over a store that ends past 2 GiB is refused where it
//! is captured.
//!
//! **The split pair has an odd number of blocks along a step's rows**: vLLM's own count or one
//! more. A block behind the last request reads the table of starts alone and ends; at a multiple of
//! 8 those would leave a part of an MI210 idle ([`super::attention`] has the measurement).
use crate::binaries::code::*;
use crate::pools::HEADS_16_8;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::attention::attend_slid;
use coral_kernel_contract_parts::paged::{paged, unified_build, unified_strides, PagedKv};

/// The kernel of [`super::attention::uattn`] with a window, given a table and lengths that count
/// from the first page kept. It loads whole tiles, from the tile where the window of its block's
/// first token starts up to the block's last token, and no key or value past `listed[r]`. Tiles
/// count from the first page kept too, so what a tile holds before the window is on a page the
/// request still has. The values before the first token's window are set to 0. Those between it and
/// a later token's own window, and those past the token, are multiplied by 0.
///
/// The entries of the table are loaded for the whole tile, also one that lists no page: so a
/// table's row is whole tiles.
///
/// The variants with `SEEN` 0 are for a graph that gives the operator the keys of the window and
/// masks none, as a model's whose positions may be computed in groups.
#[kernel_contract(
    { binary: UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32, S: HEADS_16_8, WINDOW: 1024, SEEN: 1024, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, BIAS_ROW: 16, on: UNSERVED },
    { binary: UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32, S: HEADS_16_8, WINDOW: 1024, SEEN: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, BIAS_ROW: 16, on: UNSERVED },
    { binary: UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32_M128, S: HEADS_16_8, WINDOW: 1024, SEEN: 1024, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, BIAS_ROW: 16, on: UNSERVED },
    { binary: UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32_M128, S: HEADS_16_8, WINDOW: 1024, SEEN: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, BIAS_ROW: 16, on: UNSERVED },
)]
pub fn uattn_slid<
    const S: PagedKv,
    const WINDOW: usize,
    const SEEN: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const SCALE_BITS: u32,
    const BIAS_ROW: usize,
    BINARY_BLOCK_Q: Of<binary, BLOCK_Q>,
    BINARY_TILE_SIZE: Of<binary, TILE_SIZE>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_slid::Buffers<
        bf16,
        S,
        WINDOW,
        SEEN,
        0,
        SCALED,
        DIVISOR,
        tokens,
        requests,
        pages,
        slots,
    >,
) {
    let last = |t, r| io.listed[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * c + el)][t < tokens, i < S.MAX_LEN, el < S.KV, r < requests, (p, c) = split(i, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && last(t, r) < i && i < last(t, r) + BINARY_BLOCK_Q && i < io.listed[r],
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * c + el)][t < tokens, i < S.MAX_LEN, el < S.KV, r < requests, (p, c) = split(i, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && i + WINDOW <= last(t, r) && last(t, r) < i + WINDOW + BINARY_BLOCK_Q - 1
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
            seq_lens_ptr: &io.listed,
            scale: bits(SCALE_BITS),
            query_start_len_ptr: &io.starts,
            num_seqs: REQS,
            v_cache_delta: 0,
            ..unified_strides::<bf16, S, BIAS_ROW>()
        },
    );
    checks![S.PAGE * S.TABLE_ROW % BINARY_TILE_SIZE == 0];
    in_ranges![];
    attend_slid([l], [l], io);
}

/// The pair of [`super::attention::split_kv`] with a window, for steps of one token a request,
/// given the same table and lengths as [`uattn_slid`]. Both launches cut the window into segments
/// by `listed`, so they agree on them. A token is its block's first and its request's last, so no
/// value is multiplied by 0.
#[kernel_contract(
    { decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_R32, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S16_W1024, S: HEADS_16_8, WINDOW: 1024, SEEN: 1024, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, EVEN: 2, on: UNSERVED },
    { decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_R32, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S16_W1024, S: HEADS_16_8, WINDOW: 1024, SEEN: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, EVEN: 2, on: UNSERVED },
)]
pub fn split_kv_slid<
    const S: PagedKv,
    const WINDOW: usize,
    const SEEN: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const SCALE_BITS: u32,
    const ONE_BITS: u32,
    const BIAS_ROW: usize,
    const EVEN: usize,
    DECODE_NUM_SEGMENTS_PER_SEQ: Of<decode, NUM_SEGMENTS_PER_SEQ>,
    DECODE_BLOCK_Q: Of<decode, BLOCK_Q>,
    DECODE_TILE_SIZE: Of<decode, TILE_SIZE>,
    tokens: Live<ROWS>,
    requests: Also<ROWS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_slid::Buffers<
        bf16,
        S,
        WINDOW,
        SEEN,
        0,
        SCALED,
        DIVISOR,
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
        WINDOW_SEGMENTS: 1,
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
        WINDOW_SEGMENTS: 1,
    });
    let parts = launch(
        [
            EVEN * div_floor(div_floor(ROWS, DECODE_BLOCK_Q) + ROWS, EVEN) + 1,
            S.KV_HEADS,
            DECODE_NUM_SEGMENTS_PER_SEQ,
        ],
        decode {
            output_ptr: NULL,
            query_ptr: &io.q,
            key_cache_ptr: io.kv + S.K_AT,
            value_cache_ptr: io.kv + S.V_AT,
            block_tables_ptr: &io.table,
            seq_lens_ptr: &io.listed,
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
            seq_lens_ptr: &io.listed,
            num_seqs: ROWS,
            out_scale_inv: bits(ONE_BITS),
            output_stride_0: S.Q,
            output_stride_1: S.HEAD,
            block_table_stride: S.TABLE_ROW,
            query_start_len_ptr: &io.starts,
        },
    )
    .after(parts);
    checks![S.PAGE * S.TABLE_ROW % DECODE_TILE_SIZE == 0];
    requires![at [parts, joined]:
        forall |r < ROWS| io.starts[r + 1] - io.starts[r] <= 1,
    ];
    in_ranges![];
    attend_slid([parts, joined], [parts], io);
}

/// [`split_kv_slid`]'s two launches for steps in which a request may have several tokens, as one
/// with draft tokens has. The build cuts all positions that a request lists, which are those from
/// the first page that it still has, into segments and not a window's alone: those of a window are
/// its last token's, and the first token's window begins up to `BLOCK_Q - 1` positions before it. A
/// block of the first launch takes `BLOCK_Q` tokens of one request, so what [`uattn_slid`] says of
/// the values that it multiplies by 0 holds here too. The second launch joins each token's own
/// segments, and one that lies outside of a token's window has the sum 0.
#[kernel_contract(
    { decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_ROWS_R32, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S16, S: HEADS_16_8, WINDOW: 1024, SEEN: 1024, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, EVEN: 2, on: UNSERVED },
    { decode: VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_ROWS_R32, reduce: VUA_REDUCE_BF16_QH16_G2_D128_S16, S: HEADS_16_8, WINDOW: 1024, SEEN: 0, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, EVEN: 2, on: UNSERVED },
)]
pub fn split_kv_rows_slid<
    const S: PagedKv,
    const WINDOW: usize,
    const SEEN: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const SCALE_BITS: u32,
    const ONE_BITS: u32,
    const BIAS_ROW: usize,
    const EVEN: usize,
    DECODE_NUM_SEGMENTS_PER_SEQ: Of<decode, NUM_SEGMENTS_PER_SEQ>,
    DECODE_BLOCK_Q: Of<decode, BLOCK_Q>,
    DECODE_TILE_SIZE: Of<decode, TILE_SIZE>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_slid::Buffers<
        bf16,
        S,
        WINDOW,
        SEEN,
        0,
        SCALED,
        DIVISOR,
        tokens,
        requests,
        pages,
        slots,
    >,
    partial: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ * S.HEAD],
    max: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
    sum: Scratch![f32; ROWS, S.HEADS * DECODE_NUM_SEGMENTS_PER_SEQ],
) {
    let last = |t, r| io.listed[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * c + el)][t < tokens, i < S.MAX_LEN, el < S.KV, r < requests, (p, c) = split(i, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && last(t, r) < i && i < last(t, r) + DECODE_BLOCK_Q && i < io.listed[r],
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * c + el)][t < tokens, i < S.MAX_LEN, el < S.KV, r < requests, (p, c) = split(i, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && i + WINDOW <= last(t, r) && last(t, r) < i + WINDOW + DECODE_BLOCK_Q - 1
    ];
    built(decode {
        SLIDING_WINDOW: WINDOW,
        HEAD_SIZE_PADDED: S.HEAD,
        IS_3D: 1,
        USE_QQ_BIAS: 0,
        WINDOW_SEGMENTS: 0,
        ..unified_build::<S, 0, 0, 0>()
    });
    // The segments are of all positions listed, so the join knows of no window.
    built(reduce {
        HEAD_SIZE: S.HEAD,
        num_query_heads: S.HEADS,
        NUM_SEGMENTS_PER_SEQ: DECODE_NUM_SEGMENTS_PER_SEQ,
        SLIDING_WINDOW: 0,
        BLOCK_Q: DECODE_BLOCK_Q,
        TILE_SIZE: DECODE_TILE_SIZE,
        HEAD_SIZE_PADDED: S.HEAD,
        USE_FP8: 0,
        FP8_MAX: "448.0",
        FP8_MIN: "-448.0",
        WINDOW_SEGMENTS: 0,
    });
    let parts = launch(
        [
            EVEN * div_floor(div_floor(ROWS, DECODE_BLOCK_Q) + REQS, EVEN) + 1,
            S.KV_HEADS,
            DECODE_NUM_SEGMENTS_PER_SEQ,
        ],
        decode {
            output_ptr: NULL,
            query_ptr: &io.q,
            key_cache_ptr: io.kv + S.K_AT,
            value_cache_ptr: io.kv + S.V_AT,
            block_tables_ptr: &io.table,
            seq_lens_ptr: &io.listed,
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
            seq_lens_ptr: &io.listed,
            num_seqs: REQS,
            out_scale_inv: bits(ONE_BITS),
            output_stride_0: S.Q,
            output_stride_1: S.HEAD,
            block_table_stride: S.TABLE_ROW,
            query_start_len_ptr: &io.starts,
        },
    )
    .after(parts);
    checks![S.PAGE * S.TABLE_ROW % DECODE_TILE_SIZE == 0];
    in_ranges![];
    attend_slid([parts, joined], [parts], io);
}
