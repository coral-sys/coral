//! DeepSeek-V4-Flash's attention on FlashMLA over the window and over the best 512 entries of 4
//! positions, which an index chose: for texts whose closed blocks are more than that.
use crate::binaries::code::*;
use crate::pools::{kept_scale, kept_scale_log2, V4_ENTRIES_4, V4_ROWS};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::index::{chosen_rows, counted_blocks};
use coral_kernel_contract_parts::kept::{attend_kept_and_chosen, listed_rows, PagedRows};

/// The five launches of [`entries_attention`](super::window_attention::entries_attention), whose
/// second list has the entries that `choice` names in place of all, and one of ours more for that
/// list:
/// - `rows`, once a step: `closed`, the closed blocks of each token, and `counts_2`, how many
///   places of its choice count, `CHOSEN` at the most. The attention's plan goes by the second, so
///   it too is made once a step;
/// - `named`, in each layer: the rows of the pool for the numbers of the choice. A number that
///   names no closed block of the token's request gives -1, so a choice from another GPU needs no
///   bound of its own.
///
/// The kernel loads the words of the list in blocks of 64, up to the count rounded up, and forms
/// addresses of kept rows from the first `counts_2[t]` places alone; for a place of -1, or one
/// behind the count, it loads row `(2^32 - 1) % PAGE` of page 0 (`splitkv_mla.cuh:171-176`,
/// `:533-539`).
#[kernel_contract(
    { list: V4_BLOCK_LIST_I32, rows: V4_INDEX_ROWS_I32, plan: FLASHMLA_V4_SCHED_BOTH, named: V4_CHOSEN_ROWS_I32, attend: FLASHMLA_V4_SPARSE_H64, join: FLASHMLA_COMBINE_BF16_S160, S: V4_ROWS, E: V4_ENTRIES_4, BLOCK: 4, BLOCKS: 131_072, CHOSEN: 512, HEADS: 16, FILLED: 64, LEN: 512, WINDOW: 128, STEP: 64, SMS: 132, FIXED: 5, META: 8, FROM: 2, SUMS: 4, FLAGS: 2, COLS: 64, MOST: 4096, MODEL: 1, SCALE: kept_scale(&V4_ROWS).to_bits(), SCALE_LOG2: kept_scale_log2(&V4_ROWS).to_bits(), LANES: 32, NUMBERS: crate::pools::LIST_NUMBERS, on: UNSERVED },
)]
pub fn chosen_attention<
    const S: PagedRows,
    const E: PagedRows,
    const BLOCK: usize,
    const BLOCKS: usize,
    const CHOSEN: usize,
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
    io: attend_kept_and_chosen::Buffers<
        bf16,
        S,
        E,
        HEADS,
        { FILLED - HEADS },
        WINDOW,
        COLS,
        BLOCK,
        BLOCKS,
        CHOSEN,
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
    let counted = launch(
        [ROWS],
        rows {
            starts: &io.starts,
            lens: &io.lens,
            table: NULL,
            closed: &mut io.closed,
            counts: &mut io.counts_2,
            pages: NULL,
            requests: REQS,
            table_row: E.TABLE_ROW,
            every: BLOCK,
            columns: CHOSEN,
            each: E.PAGE,
            parts: 1,
            part: 0,
            least: 0,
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
                extra_topk: CHOSEN,
                topk_length: &counts,
                extra_topk_length: &rows(io.counts_2, ROWS),
                seqlens_k_ptr: NULL,
                tile_scheduler_metadata_ptr: &mut parts,
                num_splits_ptr: &mut splits,
            },
        },
    )
    .after(counted);
    let found = launch(
        [ROWS],
        named {
            choice: &io.choice,
            starts: &io.starts,
            closed: &rows(io.closed, ROWS),
            table: &io.table_2,
            list: &mut io.list_2,
            requests: REQS,
            table_row: E.TABLE_ROW,
            each: E.PAGE,
            columns: CHOSEN,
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
                extra_topk: CHOSEN,
                extra_kv: io.pool_2,
                extra_indices: &io.list_2,
                extra_topk_length: &rows(io.counts_2, ROWS),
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
                stride_extra_indices_b: CHOSEN,
                stride_extra_indices_s_q: CHOSEN,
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
    .after(found);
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
    // though the first launch is not given it. A number of the choice goes into the table's row
    // only below this count. The attention finds the entries by the list, so it asks that each word
    // of it is written. The bounds stand here by themselves, since a launch asks for what one
    // before it leaves by the same words alone.
    checks![
        LEN == S.STAYS + S.PAIRS + S.PAIRS,
        WINDOW % STEP == 0,
        CHOSEN % STEP == 0
    ];
    requires![at [listed, counted, planned, found, attended, last]:
        ROWS <= MOST,
        S.PAGE * PAGES <= NUMBERS,
        E.PAGE * ENTRY_PAGES <= NUMBERS,
    ];
    requires![at [listed, counted, found]: REQS <= slots];
    requires![at listed:
        slots <= S.MAX_SLOTS,
        forall |x < slots * E.TABLE_ROW| 0 <= io.table_2[x] && io.table_2[x] < entry_pages,
    ];
    once![at listed:
        forall |t < ROWS| 0 <= counts[t] && counts[t] <= WINDOW,
        listed_rows::<S, WINDOW, tokens, requests, pages>(io.list, counts, io.table, io.lens, io.starts, io.first),
    ];
    requires![at [counted, found]: slots <= E.MAX_SLOTS];
    once![at counted:
        forall |t < ROWS| 0 <= io.closed[t] && io.closed[t] <= BLOCKS,
        forall |t < ROWS| 0 <= io.counts_2[t] && io.counts_2[t] <= CHOSEN,
        counted_blocks::<BLOCK, CHOSEN, tokens, requests>(io.closed, io.counts_2, io.lens, io.starts),
    ];
    requires![at planned:
        forall |t < ROWS| 0 <= counts[t] && counts[t] <= WINDOW,
        forall |t < ROWS| 0 <= io.counts_2[t] && io.counts_2[t] <= CHOSEN,
    ];
    once![at planned:
        splits[0] == 0,
        forall |t < ROWS| splits[t] + 1 <= splits[t + 1],
        splits[ROWS] <= ROWS + SMS,
        forall |i < SMS| 0 <= parts[i * META] && parts[i * META] <= ROWS,
        forall |i < SMS| -1 <= parts[i * META + 1] && parts[i * META + 1] < ROWS,
        forall |i < SMS| 0 <= parts[i * META + FROM] && STEP * parts[i * META + FROM] <= WINDOW + CHOSEN,
        forall |i < SMS| 0 <= parts[i * META + FROM + 1] && STEP * parts[i * META + FROM + 1] <= WINDOW + CHOSEN,
        forall |i < SMS| 0 <= parts[i * META + SUMS] && parts[i * META + SUMS] < SMS,
        forall |i < SMS, c < FLAGS| 0 <= parts[i * META + SUMS + 1 + c] && parts[i * META + SUMS + 1 + c] <= 1,
    ];
    requires![at found: forall |t < ROWS| 0 <= io.closed[t] && io.closed[t] <= BLOCKS];
    ensures![at found:
        forall |x < ROWS * CHOSEN| -1 <= io.list_2[x] && io.list_2[x] < E.PAGE * entry_pages,
        chosen_rows::<{ E.PAGE }, { E.TABLE_ROW }, CHOSEN, tokens, requests, entry_pages>(io.list_2, io.choice, io.closed, io.table_2, io.starts),
    ];
    requires![at attended: forall |x < ROWS * CHOSEN| -1 <= io.list_2[x] && io.list_2[x] < E.PAGE * entry_pages];
    attend_kept_and_chosen(listed, counted, found, attended, [attended, last], io);
}
