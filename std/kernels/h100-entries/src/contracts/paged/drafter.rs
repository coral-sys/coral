//! What the drafter of DeepSeek-V4-Flash runs beside the model's own kernels: the means that it
//! starts from, a kept row of each row of the model, and the attention of a block of draft tokens.
//! Its kept rows are of [`V4_ROWS`] and lie in the store that keeps every page.
use crate::binaries::code::*;
use crate::pools::{kept_scale, kept_scale_log2, V4_ROWS};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::drafted::{
    attend_own_block, keep_row, listed_block, means_of_copies, norm_beside, picked_sum,
    query_and_block_row,
};
use coral_kernel_contract_parts::kept::PagedRows;

/// The means of the copies behind three layers, one launch of a small kernel of this project, a
/// block a token and layer. vLLM takes torch's mean and copies the three together.
#[kernel_contract({ binary: V4_COPIES_MEAN_BF16, COPIES: 4, WIDTH: 4096, LAYERS: 3, PAIR: 2, on: UNSERVED })]
pub fn drafter_means<
    const COPIES: usize,
    const WIDTH: usize,
    const LAYERS: usize,
    const PAIR: usize,
    tokens: Live<ROWS>,
>(
    io: means_of_copies::Buffers<bf16, COPIES, WIDTH, tokens>,
) {
    built(binary { LAYERS });
    launch(
        [ROWS, LAYERS],
        binary {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            means: &mut io.means,
            width: WIDTH,
            count: COPIES,
        },
    );
    in_ranges![];
    // It takes two numbers at once, and has its three layers in its text.
    checks![WIDTH % PAIR == 0];
    means_of_copies(io);
}

/// The norm of one layer's row out of the three that one product makes, by FlashInfer's norm, whose
/// distance from row to row is an argument. `err` is the step's error word, as in
/// `rows::norm::norm_by_width`.
#[kernel_contract(
    { binary: FI_RMSNORM_BF16_V8, WIDTH: 512, FUSED: 1536, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED },
)]
pub fn kept_row_norm<
    const WIDTH: usize,
    const FUSED: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    tokens: Live<ROWS>,
>(
    io: norm_beside::Buffers<bf16, WIDTH, FUSED, EPS_NUM, EPS_DEN, tokens>,
    err: Flag![u32],
) {
    let l = launch(
        [ROWS],
        binary {
            input: &io.x,
            weight: &flat(io.w, ROWS),
            output: &mut io.y,
            err: both(err),
            d: WIDTH,
            stride_input: FUSED,
            stride_output: WIDTH,
            weight_bias: bits(0),
            eps: bits(EPS_BITS),
        },
    );
    // `fi_norm_nf.cu`, lines 69 and 165: the one access is `atomicOr(err, 16u)`, whose old value it
    // drops.
    changes_nothing![at l: all_of(err)];
    in_ranges![];
    norm_beside(io);
}

/// A kept row without a query, by vLLM's kernel for both with no head of its own: it fills the
/// `FILLED` heads that it is built for with zeros, which nobody reads, and loads no query. vLLM
/// gives it queries of zeros instead.
#[kernel_contract(
    { binary: V4_QUERY_AND_ROW_BF16_H64, S: V4_ROWS, FILLED: 64, HEAD: 512, BITS: 8, LEAST: 22, LANES: 32, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
)]
pub fn kept_row_alone<
    const S: PagedRows,
    const FILLED: usize,
    const HEAD: usize,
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
    io: keep_row::Buffers<bf16, S, BITS, LEAST, tokens, requests, pages, slots>,
    empty: Unread![bf16; ROWS, FILLED * HEAD],
) {
    let only = launch(
        [div_ceil(ROWS * (FILLED + 1), THREADS / LANES)],
        binary {
            q_in: NULL,
            q_out: &mut empty,
            kv_in: &io.row,
            k_cache: io.pool as u8,
            slot_mapping: &io.slots,
            position_ids: &io.pos,
            cos_sin_cache: &io.turns,
            eps: bits(0),
            num_tokens_full: ROWS,
            num_tokens_insert: ROWS,
            num_heads_q: 0,
            cache_block_size: S.PAGE,
            kv_block_stride: S.PAGE_BYTES,
            kv_mxfp8: false,
            apply_q_rope: false,
        },
    );
    in_ranges![];
    requires![at only: ROWS <= MOST];
    keep_row(only, io);
}

/// [`super::kept_rows::query_and_kept_row`] for a word of the block. The rows of the block are kept
/// like any other, and the model's next step writes over them.
#[kernel_contract(
    { binary: V4_QUERY_AND_ROW_BF16_H64, S: V4_ROWS, HEADS: 16, FILLED: 64, HEAD: 512, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), BITS: 8, LEAST: 22, LANES: 32, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
)]
pub fn query_and_block<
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
    io: query_and_block_row::Buffers<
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
    query_and_block_row(only, io);
}

/// [`super::window_attention::window_attention`] for a block of `EACH` words, over the `WINDOW`
/// rows in front of it, from the request's first token on, and the whole block. The kernel takes
/// lists of whole blocks of `BLOCK` rows, so they are `COLUMNS` wide. The list and the plan are
/// made once for all layers of the drafter; the copy of the rows that the list names, a run of
/// `COLUMNS` rows a request, in each.
#[kernel_contract(
    { list: V4_BLOCK_ROWS_I32, plan: FLASHMLA_V4_SCHED_WINDOW, copy: V4_BLOCK_COPY_FP8, attend: FLASHMLA_V4_SPARSE_H64, join: FLASHMLA_COMBINE_BF16_S160, S: V4_ROWS, HEADS: 16, FILLED: 64, LEN: 512, WINDOW: 128, EACH: 6, COLUMNS: 192, BLOCK: 64, SMS: 132, FIXED: 5, META: 8, FROM: 2, SUMS: 4, FLAGS: 2, COLS: 64, MOST: 4096, MODEL: 1, SCALE: kept_scale(&V4_ROWS).to_bits(), SCALE_LOG2: kept_scale_log2(&V4_ROWS).to_bits(), LANES: 32, NUMBERS: crate::pools::LIST_NUMBERS, LINES: 32, WORD: 2, on: UNSERVED },
)]
pub fn block_attention<
    const S: PagedRows,
    const HEADS: usize,
    const FILLED: usize,
    const LEN: usize,
    const WINDOW: usize,
    const EACH: usize,
    const COLUMNS: usize,
    const BLOCK: usize,
    const SMS: usize,
    const FIXED: usize,
    const META: usize,
    const FROM: usize,
    const SUMS: usize,
    const FLAGS: usize,
    const COLS: usize,
    const MOST: usize,
    const MODEL: usize,
    const SCALE: u32,
    const SCALE_LOG2: u32,
    const LANES: usize,
    const NUMBERS: usize,
    const LINES: usize,
    const WORD: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    THREADS: Of<join, block>,
>(
    io: attend_own_block::Buffers<
        bf16,
        S,
        HEADS,
        { FILLED - HEADS },
        WINDOW,
        EACH,
        COLUMNS,
        COLS,
        tokens,
        requests,
        pages,
        slots,
    >,
    counts: Scratch![i32; ROWS],
    kept: Scratch![bf16; REQS * COLUMNS, div_ceil(S.ROW + S.SCALES, WORD)],
    parts: Scratch![i32; SMS, META],
    splits: Scratch![i32; ROWS + 1],
    lse: Unread![f32; ROWS, FILLED],
    part_lse: Scratch![f32; ROWS + SMS, FILLED],
    part_out: Scratch![f32; ROWS + SMS, FILLED * LEN],
) {
    built(plan { REQUESTS_MAX: MOST });
    built(attend {
        HEADS: FILLED,
        WIDTH: LEN,
        LIST_BLOCK: BLOCK,
    });
    let listed = launch(
        [ROWS],
        list {
            starts: &io.starts,
            lens: &io.lens,
            first_row: &io.first_row,
            list: &mut io.list,
            counts: &mut counts,
            requests: REQS,
            before: WINDOW,
            columns: COLUMNS,
        },
    );
    let planned = launch(
        [1],
        plan {
            params: fields {
                b: ROWS,
                s_q: 1,
                block_size_topk: BLOCK,
                fixed_overhead_num_blocks: FIXED,
                num_sm_parts: SMS,
                topk: COLUMNS,
                extra_topk: 0,
                topk_length: &counts,
                extra_topk_length: NULL,
                seqlens_k_ptr: NULL,
                tile_scheduler_metadata_ptr: &mut parts,
                num_splits_ptr: &mut splits,
            },
        },
    )
    .after(listed);
    // FlashMLA is given neither the pages nor the first rows, so it reads no byte of the store:
    // this one does, and is given all that says which rows.
    let copied = launch(
        [REQS, div_ceil(COLUMNS, LINES)],
        copy {
            pool: io.pool as u8,
            table: &io.table,
            starts: &io.starts,
            lens: &io.lens,
            first_row: &io.first_row,
            out: &mut kept,
            table_row: S.TABLE_ROW,
            page: S.PAGE,
            before: WINDOW,
            columns: COLUMNS,
            page_bytes: S.PAGE_BYTES,
        },
    )
    .after(planned);
    let attended = launch(
        [1, 1, SMS],
        attend {
            params: fields {
                b: ROWS,
                s_q: 1,
                h_q: FILLED,
                h_kv: 1,
                d_qk: LEN,
                d_v: LEN,
                sm_scale: bits(SCALE),
                sm_scale_div_log2: bits(SCALE_LOG2),
                num_blocks: REQS,
                page_block_size: COLUMNS,
                topk: COLUMNS,
                model_type: MODEL,
                extra_model_type: MODEL,
                q: &io.q,
                kv: &kept,
                indices: &io.list,
                topk_length: &counts,
                attn_sink: &flat(io.sink, 1),
                lse: &mut lse,
                out: &mut io.out,
                extra_num_blocks: 0,
                extra_page_block_size: 0,
                extra_topk: 0,
                extra_kv: NULL,
                extra_indices: NULL,
                extra_topk_length: NULL,
                stride_q_b: FILLED * LEN,
                stride_q_s_q: FILLED * LEN,
                stride_q_h_q: LEN,
                stride_kv_block: COLUMNS * (S.ROW + S.SCALES),
                stride_kv_row: S.ROW + S.SCALES,
                stride_indices_b: COLUMNS,
                stride_indices_s_q: COLUMNS,
                stride_lse_b: FILLED,
                stride_lse_s_q: FILLED,
                stride_o_b: FILLED * LEN,
                stride_o_s_q: FILLED * LEN,
                stride_o_h_q: LEN,
                stride_extra_kv_block: 0,
                stride_extra_kv_row: 0,
                stride_extra_indices_b: 0,
                stride_extra_indices_s_q: 0,
                num_sm: SMS,
                enable_split_kv: true,
                lse_accum: &mut part_lse,
                o_accum: &mut part_out,
                stride_lse_accum_split: FILLED,
                stride_lse_accum_s_q: FILLED,
                stride_o_accum_split: FILLED * LEN,
                stride_o_accum_s_q: FILLED * LEN,
                stride_o_accum_h_q: LEN,
                tile_scheduler_metadata_ptr: &parts,
                num_splits_ptr: &splits,
                num_sm_parts: SMS,
            },
            tma_params: fields {
                shape_Q: fields {
                    0: FILLED,
                    1: LEN,
                    2: 1,
                    3: ROWS,
                },
                tma_Q: fields {
                    tma_desc: tmap(io.q, [LEN, 0, 0, 0]),
                },
                tensor_map_o: tmap(io.out, [COLS, 0, LEN / COLS, 0, 0]),
            },
        },
    )
    .after(copied);
    let last = launch(
        [ROWS, 1, div_ceil(FILLED, THREADS / LANES)],
        join {
            params: fields {
                b: ROWS,
                s_q: 1,
                h_q: FILLED,
                d_v: LEN,
                lse: &mut lse,
                out: &mut io.out,
                stride_lse_b: FILLED,
                stride_lse_s_q: FILLED,
                stride_o_b: FILLED * LEN,
                stride_o_s_q: FILLED * LEN,
                stride_o_h_q: LEN,
                lse_accum: &part_lse,
                o_accum: &part_out,
                stride_lse_accum_split: FILLED,
                stride_lse_accum_s_q: FILLED,
                stride_o_accum_split: FILLED * LEN,
                stride_o_accum_s_q: FILLED * LEN,
                stride_o_accum_h_q: LEN,
                tile_scheduler_metadata_ptr: &parts,
                num_splits_ptr: &splits,
                num_sm_parts: SMS,
                attn_sink: &flat(io.sink, 1),
            },
        },
    )
    .after(attended);
    in_ranges![];
    // A step has a row: without one its lists are no buffers, and none of the launches has anything
    // to do.
    checks![1 <= ROWS];
    // The join stores to the results and loads none; this read keeps a row that no part of the plan
    // has split as it stands.
    reads![at last: io.out[size(bf16) * (FILLED * LEN * t + e)][t < ROWS, _ < 1, e < HEADS * LEN]];
    // A list is read in whole blocks, and a row of it is a number of 32 bits.
    // The copy finds the rows by the pages, so their range holds from the start.
    checks![LEN == S.STAYS + S.PAIRS + S.PAIRS, COLUMNS % BLOCK == 0];
    requires![at [listed, planned, copied, attended, last]:
        ROWS <= MOST,
        COLUMNS * REQS <= NUMBERS,
    ];
    requires![at [listed, copied]:
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    requires![at listed: forall |x < slots * S.TABLE_ROW| 0 <= io.table[x] && io.table[x] < pages];
    once![at listed:
        forall |t < ROWS| 0 <= counts[t] && counts[t] <= COLUMNS,
        listed_block::<WINDOW, EACH, COLUMNS, tokens, requests>(io.list, counts, io.lens, io.starts, io.first_row),
    ];
    requires![at planned: forall |t < ROWS| 0 <= counts[t] && counts[t] <= COLUMNS];
    once![at planned:
        splits[0] == 0,
        forall |t < ROWS| splits[t] + 1 <= splits[t + 1],
        splits[ROWS] <= ROWS + SMS,
        forall |i < SMS| 0 <= parts[i * META] && parts[i * META] <= ROWS,
        forall |i < SMS| -1 <= parts[i * META + 1] && parts[i * META + 1] < ROWS,
        forall |i < SMS| 0 <= parts[i * META + FROM] && BLOCK * parts[i * META + FROM] <= COLUMNS,
        forall |i < SMS| 0 <= parts[i * META + FROM + 1] && BLOCK * parts[i * META + FROM + 1] <= COLUMNS,
        forall |i < SMS| 0 <= parts[i * META + SUMS] && parts[i * META + SUMS] < SMS,
        forall |i < SMS, c < FLAGS| 0 <= parts[i * META + SUMS + 1 + c] && parts[i * META + SUMS + 1 + c] <= 1,
    ];
    attend_own_block([listed, copied], copied, [attended, last], io);
}

/// One step of the chain behind the block's logits: the row that this draft token takes, and what
/// the token before adds. A small kernel of this project; vLLM takes torch's sum, which rounds to
/// 16 bits too. A row is cut over `PIECES` blocks, 2,020 words each: on one block it took 63 us of
/// an H100.
#[kernel_contract({ binary: V4_PICKED_SUM_BF16, VOCAB: 129_280, TERMS: 2, PAIR: 2, PIECES: 64, on: UNSERVED })]
pub fn drafter_chain<
    const VOCAB: usize,
    const TERMS: usize,
    const PAIR: usize,
    const PIECES: usize,
    draft_tokens: Live<PICKS>,
    tokens: Live<ROWS>,
>(
    io: picked_sum::Buffers<bf16, VOCAB, TERMS, draft_tokens, tokens>,
) {
    let only = launch(
        [PICKS, PIECES],
        binary {
            x: &io.x,
            pick: &io.pick_rows,
            b: &io.more,
            y: &mut io.y,
            x_rows: ROWS,
            width: VOCAB,
        },
    );
    in_ranges![];
    // It adds two numbers at once.
    checks![VOCAB % PAIR == 0];
    picked_sum(only, io);
}
