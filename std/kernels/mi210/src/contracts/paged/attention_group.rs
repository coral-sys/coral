//! Paged attention for a model that computes some positions as a group, such as the places of a
//! picture: the unified kernel over the whole request, and over a window whose old pages leave.
use crate::binaries::code::*;
use crate::pools::HEADS_16_8;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::attention::groups_listed;
use coral_kernel_contract_parts::attention_group::attend_group;
use coral_kernel_contract_parts::paged::{paged, unified_build, unified_strides, PagedKv};

/// The kernel of [`super::attention::uattn`] in a build that is given up to `RANGES` runs of
/// positions a request, the groups that the step computes. A block loads its request's keys to
/// their end, and what a token does not see is multiplied by 0. The runs count from `from`, the
/// first page listed, as in [`uattn_group_slid`]: here that is position 0, since `first` is 0.
/// `SCALE_BITS` are the bits of the f32 `1 / sqrt(DIVISOR)`, `BIAS_ROW` a stride the build never
/// uses.
#[kernel_contract(
    { binary: UATTN_BF16_QH16_KVH8_D128_P16_MM8, S: HEADS_16_8, WINDOW: 131_072, SPAN: 131_072, GROUP: 256, RANGES: 8, ENDS: 2, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, BIAS_ROW: 16, on: UNSERVED },
)]
pub fn uattn_group<
    const S: PagedKv,
    const WINDOW: usize,
    const SPAN: usize,
    const GROUP: usize,
    const RANGES: usize,
    const ENDS: usize,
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
    io: attend_group::Buffers<
        bf16,
        S,
        WINDOW,
        SPAN,
        SCALED,
        DIVISOR,
        tokens,
        requests,
        pages,
        slots,
    >,
    runs: In![i32; REQS, RANGES, ENDS],
    from: Facts![i32; REQS],
) {
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * i + el)][t < tokens, j < S.MAX_LEN, el < S.KV, r < requests, (p, i) = split(j, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1] && io.high[t] <= j && j < io.listed[r]
    ];
    built(binary {
        SLIDING_WINDOW: 0,
        NUM_SEGMENTS_PER_SEQ: 1,
        softcap: 0,
        IS_3D: 0,
        out_scale: "1.0",
        USE_QQ_BIAS: 0,
        WINDOW_SEGMENTS: 0,
        ..unified_build::<S, 1, RANGES, 0>()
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
            mm_prefix_range_ptr: &runs,
            query_start_len_ptr: &io.starts,
            num_seqs: REQS,
            v_cache_delta: 0,
            ..unified_strides::<bf16, S, BIAS_ROW>()
        },
    );
    checks![
        WINDOW == S.MAX_LEN,
        SPAN == S.MAX_LEN,
        S.PAGE * S.TABLE_ROW % BINARY_TILE_SIZE == 0
    ];
    requires![at l:
        groups_listed::<RANGES, ENDS, GROUP, tokens, requests>(runs, io.listed, io.starts, io.lens, from, io.high),
        forall |r < requests| from[r] == S.PAGE * io.first[r],
    ];
    in_ranges![];
    attend_group(l, io);
}

/// [`uattn_group`] over the last `WINDOW` positions of a token's own and its whole group, given a
/// table and lengths that count from the first page kept, as [`super::attention_slid::uattn_slid`]
/// is; the runs count from there too. It loads whole tiles, from the one where the window of its
/// block's first token starts, up to the last run that its block's tokens lie in. The values before
/// the first token's window are set to 0; those between it and a later token's own window, and
/// those behind the token's group, are multiplied by 0.
#[kernel_contract(
    { binary: UATTN_BF16_QH16_KVH8_D128_P16_W1024_MM8, S: HEADS_16_8, WINDOW: 1024, GROUP: 256, SPAN: 1279, RANGES: 8, ENDS: 2, SCALED: true, DIVISOR: 168, SCALE_BITS: 1_033_765_299, BIAS_ROW: 16, on: UNSERVED },
)]
pub fn uattn_group_slid<
    const S: PagedKv,
    const WINDOW: usize,
    const GROUP: usize,
    const SPAN: usize,
    const RANGES: usize,
    const ENDS: usize,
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
    io: attend_group::Buffers<
        bf16,
        S,
        WINDOW,
        SPAN,
        SCALED,
        DIVISOR,
        tokens,
        requests,
        pages,
        slots,
    >,
    runs: In![i32; REQS, RANGES, ENDS],
    from: Facts![i32; REQS],
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * c + el)][t < tokens, i < S.MAX_LEN, el < S.KV, r < requests, (p, c) = split(i, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1] && io.high[t] <= from[r] + i && i < io.listed[r],
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * c + el)][t < tokens, i < S.MAX_LEN, el < S.KV, r < requests, (p, c) = split(i, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && i < io.listed[r] && from[r] + i + WINDOW <= last(t, r) && last(t, r) < from[r] + i + WINDOW + BINARY_BLOCK_Q - 1
    ];
    built(binary {
        SLIDING_WINDOW: WINDOW,
        NUM_SEGMENTS_PER_SEQ: 1,
        softcap: 0,
        IS_3D: 0,
        out_scale: "1.0",
        USE_QQ_BIAS: 0,
        WINDOW_SEGMENTS: 0,
        ..unified_build::<S, 1, RANGES, 1>()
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
            mm_prefix_range_ptr: &runs,
            query_start_len_ptr: &io.starts,
            num_seqs: REQS,
            v_cache_delta: 0,
            ..unified_strides::<bf16, S, BIAS_ROW>()
        },
    );
    checks![
        SPAN + 1 == WINDOW + GROUP,
        GROUP <= WINDOW,
        S.PAGE * S.TABLE_ROW % BINARY_TILE_SIZE == 0
    ];
    requires![at l:
        groups_listed::<RANGES, ENDS, GROUP, tokens, requests>(runs, io.listed, io.starts, io.lens, from, io.high),
        forall |r < requests| from[r] == S.PAGE * io.first[r],
    ];
    in_ranges![];
    attend_group(l, io);
}
