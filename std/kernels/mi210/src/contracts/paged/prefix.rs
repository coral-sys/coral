//! Paged attention for the tokens of one long request.
use crate::binaries::code::*;
use crate::pools::{HEADS_16_4, HEADS_32_8};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::attention::attend_layer;
use coral_kernel_contract_parts::paged::{paged, PagedKv};

/// vLLM's prefix attention for one long request. It reads keys and values from the pool alone; `K`
/// and `V` get the query, as vLLM passes it. A block takes `BLOCK_M` query tokens, and every
/// request must fit the grid's blocks.
#[kernel_contract(
    { binary: PFX_FWD_BF16_QH32_KVH8_D128_P16, S: HEADS_32_8, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, D_GROUP: 8, on: ONE_GPU_PROMPT },
    { binary: PFX_FWD_BF16_QH16_KVH4_D128_P16, S: HEADS_16_4, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, D_GROUP: 8, on: TWO_GPU_PROMPT_HALF },
)]
pub fn pfx_fwd<
    const S: PagedKv,
    const SCALE_BITS: u32,
    const ONE_BITS: u32,
    const D_GROUP: usize,
    BINARY_BLOCK_M: Of<binary, BLOCK_M>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_layer::Buffers<bf16, S, 0, false, { S.HEAD }, false, tokens, requests, pages, slots>,
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * i + el)][t < tokens, j < S.MAX_LEN, el < S.KV, r < requests, (p, i) = split(j, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && last(t, r) < j && j < last(t, r) + BINARY_BLOCK_M && j < io.lens[r]
    ];
    built(binary {
        PHYSICAL_BLOCK_SIZE: S.PAGE,
        BLOCK_DMODEL: S.HEAD,
        num_queries_per_kv: S.HEADS / S.KV_HEADS,
        stride_k_cache_bl: S.KV,
        stride_k_cache_x: 1,
        stride_v_cache_d: 1,
        stride_b_loc_s: 1,
        stride_qd: 1,
        stride_kd: 1,
        stride_vd: 1,
        stride_od: 1,
        x: D_GROUP,
        INTERLEAVED_V_PACK_FACTOR: 0,
        SLIDING_WINDOW: 0,
        MAX_CTX_LEN: 0,
        MAX_Q_LEN: 0,
        CAUSAL: 1,
        KV_FROM_CACHE: 1,
        SKIP_DECODE: 0,
        USE_FP8: 0,
        FP8_MAX: "448.0",
        FP8_MIN: "-448.0",
        USE_SINKS: 0,
    });
    let l = launch(
        [REQS, S.HEADS, div_ceil(ROWS, BINARY_BLOCK_M)],
        binary {
            Q: &io.q,
            K: io.q,
            V: io.q,
            K_cache: io.kv + S.K_AT,
            V_cache: io.kv + S.V_AT,
            B_Loc: &io.table,
            sm_scale: bits(SCALE_BITS),
            k_scale: NULL,
            v_scale: NULL,
            out_scale_inv: bits(ONE_BITS),
            B_Start_Loc: &io.starts,
            B_Seqlen: &io.lens,
            Out: &mut io.out,
            stride_b_loc_b: S.TABLE_ROW,
            stride_qbs: S.Q,
            stride_qh: S.HEAD,
            stride_kbs: S.Q,
            stride_kh: S.HEAD,
            stride_vbs: S.Q,
            stride_vh: S.HEAD,
            stride_obs: S.Q,
            stride_oh: S.HEAD,
            stride_k_cache_bs: S.PAGE_BYTES / size(bf16),
            stride_k_cache_h: S.HEAD,
            stride_k_cache_d: D_GROUP,
            stride_v_cache_bs: S.PAGE_BYTES / size(bf16),
            stride_v_cache_h: S.HEAD,
            stride_v_cache_bl: S.KV,
        },
    );
    requires![at l:
        forall |r < requests| io.starts[r + 1] - io.starts[r] <= BINARY_BLOCK_M * div_ceil(ROWS, BINARY_BLOCK_M),
    ];
    in_ranges![];
    attend_layer([l], [l], [l], io);
}
