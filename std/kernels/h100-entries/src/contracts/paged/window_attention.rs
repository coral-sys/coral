//! DeepSeek-V4-Flash's attention on FlashMLA, over the window alone, as its first two layers have
//! it, and over the window and every entry of 128 positions: the lists of what is read and a plan
//! of parts, the attention, and the join of its parts.
use crate::binaries::code::*;
use crate::pools::{kept_scale, kept_scale_log2, V4_ENTRIES_128, V4_ENTRIES_4, V4_ROWS};
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::entries::listed_entries;
use coral_kernel_contract_parts::kept::{attend_kept, attend_kept_and_entries, listed_rows, PagedRows};

/// What FlashMLA's plan says of the work that it cut into `SMS` parts, `META` words each (the
/// words: [`window_attention`]), over lists of `LISTED` tokens in blocks of `BLOCK`. `splits[t]` is
/// where the sums of row `t` begin among those of all rows, one or more a row, and `splits` ends
/// with their number.
#[part]
pub fn shares_of_work<
    const SMS: usize,
    const META: usize,
    const FROM: usize,
    const SUMS: usize,
    const FLAGS: usize,
    const BLOCK: usize,
    const LISTED: usize,
    n: Live<ROWS>,
>(
    parts: In![i32; SMS, META],
    splits: In![i32; ROWS + 1],
) {
    facts![
        splits[0] == 0,
        forall |t < ROWS| splits[t] + 1 <= splits[t + 1],
        forall |t < ROWS + 1| 0 <= splits[t] && splits[t] <= ROWS + SMS,
        forall |i < SMS| 0 <= parts[i * META] && parts[i * META] <= ROWS,
        forall |i < SMS| -1 <= parts[i * META + 1] && parts[i * META + 1] < ROWS,
        forall |i < SMS| 0 <= parts[i * META + FROM] && BLOCK * parts[i * META + FROM] <= LISTED,
        forall |i < SMS| 0 <= parts[i * META + FROM + 1] && BLOCK * parts[i * META + FROM + 1] <= LISTED,
        forall |i < SMS| 0 <= parts[i * META + SUMS] && parts[i * META + SUMS] < SMS,
        forall |i < SMS, c < FLAGS| 0 <= parts[i * META + SUMS + 1 + c] && parts[i * META + SUMS + 1 + c] <= 1,
    ];
}

/// vLLM's launches for a step of words, after a small one of ours that makes the list, from each
/// token's first position and what its request lists. The attention reads the kept rows that this
/// list names, and is given no table. `plan` cuts the work of the step into `SMS` parts, one for
/// each processor, by the counts alone, in blocks of `BLOCK` listed tokens and `FIXED` more for
/// each token of the step. The attention writes a token that lies in one part itself; of the others
/// it leaves in scratch each part's sum and the logarithm of its weights, which the join puts
/// together with the sink. It writes over the logarithms, `lse`, which nobody reads.
///
/// The attention's kernel checks no number of a list and no count. **At a place that names no row,
/// -1 or behind the count, it loads row `(2^32 - 1) % PAGE` of page 0** and sets it to zero
/// (`splitkv_mla.cuh:538-539`, `:577-581`, `:594`): the last row, for pages of a power of two rows,
/// so the reads say that row. Whoever has page 0, its numbers reach no result.
///
/// `FILLED` heads are what the kernel is built for: those behind the GPU's own have queries of 0
/// and results that nobody reads. Their sinks are read. `META` words say a part's share: its first
/// and its last token, from `FROM` on the first block of the one and the end in the other, at
/// `SUMS` where its sums go, and behind it `FLAGS` words that say whether another part has some of
/// its first and of its last token. The planner leaves the word behind them as it was, so no fact
/// speaks of it. A result is written in boxes of `COLS` numbers.
///
/// The plan keeps four words a token in its block's shared memory, which bounds the tokens. It
/// reads no second list and no length of a request.
#[kernel_contract(
    { list: V4_BLOCK_LIST_I32, plan: FLASHMLA_V4_SCHED_WINDOW, attend: FLASHMLA_V4_SPARSE_H64, join: FLASHMLA_COMBINE_BF16_S160, S: V4_ROWS, HEADS: 16, FILLED: 64, LEN: 512, WINDOW: 128, BLOCK: 64, SMS: 132, FIXED: 5, META: 8, FROM: 2, SUMS: 4, FLAGS: 2, COLS: 64, MOST: 4096, MODEL: 1, SCALE: kept_scale(&V4_ROWS).to_bits(), SCALE_LOG2: kept_scale_log2(&V4_ROWS).to_bits(), LANES: 32, NUMBERS: crate::pools::LIST_NUMBERS, on: UNSERVED },
)]
pub fn window_attention<
    const S: PagedRows,
    const HEADS: usize,
    const FILLED: usize,
    const LEN: usize,
    const WINDOW: usize,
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
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    THREADS: Of<join, block>,
>(
    io: attend_kept::Buffers<
        bf16,
        S,
        HEADS,
        { FILLED - HEADS },
        WINDOW,
        COLS,
        tokens,
        requests,
        pages,
        slots,
    >,
    counts: Scratch![i32; ROWS],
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
            table: &io.table,
            list: &mut io.list,
            counts: &mut counts,
            ends: NULL,
            cells: NULL,
            first: &io.first,
            slots: NULL,
            low: &io.low,
            listed: &io.listed,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: 1,
            each: S.PAGE,
            columns: WINDOW,
            cells_row: 0,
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
                topk: WINDOW,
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
                num_blocks: PAGES,
                page_block_size: S.PAGE,
                topk: WINDOW,
                model_type: MODEL,
                extra_model_type: MODEL,
                q: &io.q,
                kv: io.pool,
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
                stride_kv_block: S.PAGE_BYTES,
                stride_kv_row: S.ROW + S.SCALES,
                stride_indices_b: WINDOW,
                stride_indices_s_q: WINDOW,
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
    .after(planned);
    let joined = launch(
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
    reads![at joined: io.out[size(bf16) * (FILLED * LEN * t + e)][t < ROWS, _ < 1, e < HEADS * LEN]];
    // A list is read in whole blocks, and a row of it is a number of 32 bits.
    // The attention finds the kept rows by the list, so it asks that each word of it is written.
    // It writes the sums of each part where the plan says, and the join reads them there: both ask
    // the plan's numbers in range.
    checks![LEN == S.STAYS + S.PAIRS + S.PAIRS, WINDOW % BLOCK == 0];
    requires![at [listed, planned, attended, joined]:
        ROWS <= MOST,
        S.PAGE * PAGES <= NUMBERS,
    ];
    requires![at listed:
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    ensures![at listed:
        forall |t < ROWS| 0 <= counts[t] && counts[t] <= WINDOW,
        forall |x < ROWS * WINDOW| -1 <= io.list[x] && io.list[x] < S.PAGE * pages,
        listed_rows::<S, WINDOW, tokens, requests, pages>(io.list, counts, io.table, io.lens, io.starts, io.first),
    ];
    requires![at [planned, attended]: forall |t < ROWS| 0 <= counts[t] && counts[t] <= WINDOW];
    ensures![at planned: shares_of_work::<SMS, META, FROM, SUMS, FLAGS, BLOCK, WINDOW, tokens>(parts, splits)];
    requires![at attended: forall |x < ROWS * WINDOW| -1 <= io.list[x] && io.list[x] < S.PAGE * pages];
    requires![at [attended, joined]: shares_of_work::<SMS, META, FROM, SUMS, FLAGS, BLOCK, WINDOW, tokens>(parts, splits)];
    attend_kept(listed, attended, [attended, joined], io);
}

/// [`window_attention`], and beside the window's rows every entry of a closed block of `BLOCK`
/// positions, in the kernel's second list: `BLOCKS` columns, the most entries that a request can
/// have. Their number `closed` is that list's count, so the plan and the attention take one word
/// for it. The kernel turns to the second pool for them, with pages of `E.PAGE` rows, and loads its
/// page 0 as it does the first one's.
#[kernel_contract(
    { list: V4_BLOCK_LIST_I32, blocks: V4_BLOCK_LIST_I32, plan: FLASHMLA_V4_SCHED_BOTH, attend: FLASHMLA_V4_SPARSE_H64, join: FLASHMLA_COMBINE_BF16_S160, S: V4_ROWS, E: V4_ENTRIES_4, BLOCK: 4, BLOCKS: 131_072, HEADS: 16, FILLED: 64, LEN: 512, WINDOW: 128, STEP: 64, SMS: 132, FIXED: 5, META: 8, FROM: 2, SUMS: 4, FLAGS: 2, COLS: 64, MOST: 4096, MODEL: 1, SCALE: kept_scale(&V4_ROWS).to_bits(), SCALE_LOG2: kept_scale_log2(&V4_ROWS).to_bits(), LANES: 32, NUMBERS: crate::pools::LIST_NUMBERS, on: UNSERVED },
    { list: V4_BLOCK_LIST_I32, blocks: V4_BLOCK_LIST_I32, plan: FLASHMLA_V4_SCHED_BOTH, attend: FLASHMLA_V4_SPARSE_H64, join: FLASHMLA_COMBINE_BF16_S160, S: V4_ROWS, E: V4_ENTRIES_128, BLOCK: 128, BLOCKS: 4096, HEADS: 16, FILLED: 64, LEN: 512, WINDOW: 128, STEP: 64, SMS: 132, FIXED: 5, META: 8, FROM: 2, SUMS: 4, FLAGS: 2, COLS: 64, MOST: 4096, MODEL: 1, SCALE: kept_scale(&V4_ROWS).to_bits(), SCALE_LOG2: kept_scale_log2(&V4_ROWS).to_bits(), LANES: 32, NUMBERS: crate::pools::LIST_NUMBERS, on: UNSERVED },
)]
pub fn entries_attention<
    const S: PagedRows,
    const E: PagedRows,
    const BLOCK: usize,
    const BLOCKS: usize,
    const HEADS: usize,
    const FILLED: usize,
    const LEN: usize,
    const WINDOW: usize,
    const STEP: usize,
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
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    entry_pages: Live<ENTRY_PAGES, 1>,
    slots: Param,
    THREADS: Of<join, block>,
>(
    io: attend_kept_and_entries::Buffers<
        bf16,
        S,
        E,
        HEADS,
        { FILLED - HEADS },
        WINDOW,
        COLS,
        BLOCK,
        BLOCKS,
        tokens,
        requests,
        pages,
        entry_pages,
        slots,
    >,
    counts: Scratch![i32; ROWS],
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
        LIST_BLOCK: STEP,
    });
    let listed = launch(
        [ROWS],
        list {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            list: &mut io.list,
            counts: &mut counts,
            ends: NULL,
            cells: NULL,
            first: &io.first,
            slots: NULL,
            low: &io.low,
            listed: &io.listed,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: 1,
            each: S.PAGE,
            columns: WINDOW,
            cells_row: 0,
        },
    );
    let blocked = launch(
        [ROWS],
        blocks {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table_2,
            list: &mut io.list_2,
            counts: &mut io.closed,
            ends: NULL,
            cells: NULL,
            first: NULL,
            slots: NULL,
            low: NULL,
            listed: NULL,
            requests: REQS,
            table_row: E.TABLE_ROW,
            every: BLOCK,
            each: E.PAGE,
            columns: BLOCKS,
            cells_row: 0,
        },
    )
    .after(listed);
    let planned = launch(
        [1],
        plan {
            params: fields {
                b: ROWS,
                s_q: 1,
                block_size_topk: STEP,
                fixed_overhead_num_blocks: FIXED,
                num_sm_parts: SMS,
                topk: WINDOW,
                extra_topk: BLOCKS,
                topk_length: &counts,
                extra_topk_length: &rows(io.closed, ROWS),
                seqlens_k_ptr: NULL,
                tile_scheduler_metadata_ptr: &mut parts,
                num_splits_ptr: &mut splits,
            },
        },
    )
    .after(blocked);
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
                num_blocks: PAGES,
                page_block_size: S.PAGE,
                topk: WINDOW,
                model_type: MODEL,
                extra_model_type: MODEL,
                q: &io.q,
                kv: io.pool,
                indices: &io.list,
                topk_length: &counts,
                attn_sink: &flat(io.sink, 1),
                lse: &mut lse,
                out: &mut io.out,
                extra_num_blocks: ENTRY_PAGES,
                extra_page_block_size: E.PAGE,
                extra_topk: BLOCKS,
                extra_kv: io.pool_2,
                extra_indices: &io.list_2,
                extra_topk_length: &rows(io.closed, ROWS),
                stride_q_b: FILLED * LEN,
                stride_q_s_q: FILLED * LEN,
                stride_q_h_q: LEN,
                stride_kv_block: S.PAGE_BYTES,
                stride_kv_row: S.ROW + S.SCALES,
                stride_indices_b: WINDOW,
                stride_indices_s_q: WINDOW,
                stride_lse_b: FILLED,
                stride_lse_s_q: FILLED,
                stride_o_b: FILLED * LEN,
                stride_o_s_q: FILLED * LEN,
                stride_o_h_q: LEN,
                stride_extra_kv_block: E.PAGE_BYTES,
                stride_extra_kv_row: E.ROW + E.SCALES,
                stride_extra_indices_b: BLOCKS,
                stride_extra_indices_s_q: BLOCKS,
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
    .after(planned);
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
    // Each list is read in whole blocks, and a row of it is a number of 32 bits.
    // The entries find their page by the second store's table, so its range holds from the start,
    // though the first launch is not given it, and the second asks it again: it is the one that
    // reads there.
    checks![
        LEN == S.STAYS + S.PAIRS + S.PAIRS,
        WINDOW % STEP == 0,
        BLOCKS % STEP == 0
    ];
    requires![at [listed, blocked, planned, attended, last]:
        ROWS <= MOST,
        S.PAGE * PAGES <= NUMBERS,
        E.PAGE * ENTRY_PAGES <= NUMBERS,
    ];
    requires![at [listed, blocked]:
        REQS <= slots,
        forall |x < slots * E.TABLE_ROW| 0 <= io.table_2[x] && io.table_2[x] < entry_pages,
    ];
    requires![at listed: slots <= S.MAX_SLOTS];
    once![at listed:
        forall |t < ROWS| 0 <= counts[t] && counts[t] <= WINDOW,
        listed_rows::<S, WINDOW, tokens, requests, pages>(io.list, counts, io.table, io.lens, io.starts, io.first),
    ];
    requires![at blocked: slots <= E.MAX_SLOTS];
    once![at blocked:
        forall |t < ROWS| 0 <= io.closed[t] && io.closed[t] <= BLOCKS,
        listed_entries::<E, BLOCK, BLOCKS, tokens, requests, entry_pages>(io.list_2, io.closed, io.table_2, io.lens, io.starts),
    ];
    requires![at planned:
        forall |t < ROWS| 0 <= counts[t] && counts[t] <= WINDOW,
        forall |t < ROWS| 0 <= io.closed[t] && io.closed[t] <= BLOCKS,
    ];
    once![at planned:
        splits[0] == 0,
        forall |t < ROWS| splits[t] + 1 <= splits[t + 1],
        splits[ROWS] <= ROWS + SMS,
        forall |i < SMS| 0 <= parts[i * META] && parts[i * META] <= ROWS,
        forall |i < SMS| -1 <= parts[i * META + 1] && parts[i * META + 1] < ROWS,
        forall |i < SMS| 0 <= parts[i * META + FROM] && STEP * parts[i * META + FROM] <= WINDOW + BLOCKS,
        forall |i < SMS| 0 <= parts[i * META + FROM + 1] && STEP * parts[i * META + FROM + 1] <= WINDOW + BLOCKS,
        forall |i < SMS| 0 <= parts[i * META + SUMS] && parts[i * META + SUMS] < SMS,
        forall |i < SMS, c < FLAGS| 0 <= parts[i * META + SUMS + 1 + c] && parts[i * META + SUMS + 1 + c] <= 1,
    ];
    attend_kept_and_entries(listed, blocked, attended, [attended, last], io);
}
