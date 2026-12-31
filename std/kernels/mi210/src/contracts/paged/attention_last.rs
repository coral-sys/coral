//! Paged attention over the last positions of each request, for a draft model that looks back so
//! far and no farther.
use crate::binaries::code::*;
use crate::pools::{HEADS_16_4, HEADS_16_4_LAST_2048, HEADS_32_8, HEADS_32_8_LAST_2048};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::paged::{attend_last, last_pages, unified_build, PagedKv};

/// The pair of [`super::attention::split_kv`] over a table and lengths that a small kernel of ours
/// makes in front of it: the pages of each request that begin at its first row or behind it,
/// `V.TABLE_ROW` of them at the most. The pair takes no first row, and counts from the first page
/// it is given; no result depends on where that page stands in the text, for the rows of keys were
/// turned by their positions before they were stored. A long text costs what `V.MAX_LEN` positions
/// do.
///
/// **What the pair reads is said by the step's own table, and it goes by `view` and `seen`.** That
/// the two name the same pages, from the first row on, is `last_pages`: the small kernel leaves it
/// and the pair asks for it. The pair is given the step's table and the first rows too, in
/// `rswa_prefix_lens_ptr` and `output_ptr`, which its build never uses (`USE_R_SWA = false`,
/// `IS_3D = true`, by vLLM's source; by the machine text of both builds, `isa/`, the first is not
/// loaded and the second loaded once and written over before any use): the plan verifier wants
/// every table by which the reads are said given to the launch, and startup wants the first rows
/// beside the page table. Neither shows that the pair goes by them.
///
/// The pair writes no result for a request of length 0, so for a request with nothing left the
/// small kernel writes it, zeros: the sum over no position. Each row is written by one of the two.
#[kernel_contract(
    { list: LAST_PAGES, decode: VUA_DECODE_BF16_QH32_G4_D128_P16_S16_R32, reduce: VUA_REDUCE_BF16_QH32_G4_D128_S16, S: HEADS_32_8, V: HEADS_32_8_LAST_2048, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, EVEN: 2, on: UNSERVED },
    { list: LAST_PAGES, decode: VUA_DECODE_BF16_QH16_G4_D128_P16_S16_R32, reduce: VUA_REDUCE_BF16_QH16_G4_D128_S16, S: HEADS_16_4, V: HEADS_16_4_LAST_2048, SCALE_BITS: 1_035_273_459, ONE_BITS: 0x3F80_0000, BIAS_ROW: 16, EVEN: 2, on: UNSERVED },
)]
pub fn split_kv_last<
    const S: PagedKv,
    const V: PagedKv,
    const SCALE_BITS: u32,
    const ONE_BITS: u32,
    const BIAS_ROW: usize,
    const EVEN: usize,
    DECODE_NUM_SEGMENTS_PER_SEQ: Of<decode, NUM_SEGMENTS_PER_SEQ>,
    DECODE_BLOCK_Q: Of<decode, BLOCK_Q>,
    DECODE_TILE_SIZE: Of<decode, TILE_SIZE>,
    LIST_THREADS: Of<list, block>,
    tokens: Live<ROWS>,
    requests: Also<ROWS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_last::Buffers<bf16, S, { V.MAX_LEN }, tokens, requests, pages, slots>,
    view: Scratch![i32; ROWS, V.TABLE_ROW],
    seen: Scratch![i32; ROWS],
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
        WINDOW_SEGMENTS: 0,
        ..unified_build::<S, 0, 0, 0>()
    });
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
    let listed = launch(
        [ROWS, div_ceil(V.TABLE_ROW, LIST_THREADS)],
        list {
            table: &io.table,
            lens: &io.lens,
            first: &io.first_row,
            starts: &io.starts,
            view: &mut view,
            seen: &mut seen,
            out: &mut io.out,
            requests: ROWS,
            table_row: S.TABLE_ROW,
            row: V.TABLE_ROW,
            page: S.PAGE,
            width: S.Q,
        },
    );
    let parts = launch(
        [
            // An odd number, as every split pair here has it ([`super::attention`]).
            EVEN * div_floor(div_floor(ROWS, DECODE_BLOCK_Q) + ROWS, EVEN) + 1,
            S.KV_HEADS,
            DECODE_NUM_SEGMENTS_PER_SEQ,
        ],
        decode {
            // The first rows, which start-up asks to be given beside the step's table (below). This
            // build uses neither: it writes `segm_output_ptr`, and vLLM says of this argument that
            // it is unused and may be any pointer. What keeps the pair from the rows in front of
            // the first one is `view` and `seen`, by `last_pages`.
            output_ptr: reads(io.first_row as bf16, all_rows(io.first_row)),
            query_ptr: &io.q,
            key_cache_ptr: io.kv + S.K_AT,
            value_cache_ptr: io.kv + S.V_AT,
            block_tables_ptr: &view,
            seq_lens_ptr: &seen,
            scale: bits(SCALE_BITS),
            out_scale: bits(ONE_BITS),
            softcap: 0,
            query_start_len_ptr: &io.starts,
            num_seqs: ROWS,
            segm_output_ptr: &mut partial,
            segm_max_ptr: &mut max,
            segm_expsum_ptr: &mut sum,
            v_cache_delta: 0,
            // The step's own table, by which the reads below are said. This build never uses the
            // argument: it is the prefix lengths of a kind of window that the build has not
            // (`USE_R_SWA`), where vLLM too passes a pointer that nobody reads.
            rswa_prefix_lens_ptr: &io.table,
            block_table_stride: V.TABLE_ROW,
            query_stride_0: V.Q,
            query_stride_1: V.HEAD,
            output_stride_0: V.Q,
            output_stride_1: V.HEAD,
            qq_bias_stride_0: BIAS_ROW,
            stride_k_cache_0: V.PAGE_BYTES / size(bf16),
            stride_k_cache_1: V.KV,
            stride_k_cache_2: V.HEAD,
            stride_v_cache_0: V.PAGE_BYTES / size(bf16),
            stride_v_cache_1: V.KV,
            stride_v_cache_2: V.HEAD,
        },
    )
    .after(listed);
    let joined = launch(
        [ROWS, S.HEADS],
        reduce {
            output_ptr: both(io.out),
            segm_output_ptr: &partial,
            segm_max_ptr: &max,
            segm_expsum_ptr: &sum,
            seq_lens_ptr: &seen,
            num_seqs: ROWS,
            out_scale_inv: bits(ONE_BITS),
            output_stride_0: S.Q,
            output_stride_1: S.HEAD,
            block_table_stride: V.TABLE_ROW,
            query_start_len_ptr: &io.starts,
        },
    )
    .after(parts);
    ensures![at listed:
        forall |x < ROWS * V.TABLE_ROW| 0 <= view[x] && view[x] < pages,
        forall |r < ROWS| 0 <= seen[r] && seen[r] <= V.MAX_LEN,
        last_pages::<S, V, requests>(view, seen, io.table, io.lens, io.first_row),
    ];
    requires![at parts:
        forall |x < ROWS * V.TABLE_ROW| 0 <= view[x] && view[x] < pages,
        // It loads the pages that `view` lists, and is said to read those that the step's table
        // has: so that they are the same is asked where it starts.
        last_pages::<S, V, requests>(view, seen, io.table, io.lens, io.first_row),
    ];
    requires![at [parts, joined]:
        forall |r < ROWS| 0 <= seen[r] && seen[r] <= V.MAX_LEN,
    ];

    requires![at [listed, parts, joined]:
        forall |r < ROWS| io.starts[r + 1] - io.starts[r] <= 1,
    ];
    in_ranges![];
    attend_last(
        [listed, parts, joined],
        [listed],
        [listed, parts],
        parts,
        io,
    );
}
