//! The entries of DeepSeek-V4-Flash, one for a block of 4 or of 128 positions: the rows that they
//! are made of, kept in pages, and an entry made of them and kept in a page of another pool.
use crate::binaries::code::*;
use crate::pools::{V4_ENTRIES_128, V4_ENTRIES_4, V4_INDEX_RAW, V4_RAW_128, V4_RAW_4};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::entries::{ends_and_cells, entry_of_rows, keep_raw, RawRows};
use coral_kernel_contract_parts::kept::PagedRows;
use coral_kernel_contract_parts::paged::slots_apart;

/// vLLM's store of a token's values and gates, each gate with the weight of its place added. A
/// token whose slot is below 0 is skipped. The kernel takes the place from the token's position and
/// checks no slot. The values and the gates are a part of a row of `ROW` numbers, which one product
/// gives.
#[kernel_contract(
    { binary: V4_PARTIAL_ROWS_R4_H1024, S: V4_RAW_4, BLOCK: 4, HIDDEN: 4096, TERMS: 2, ROW: 2048, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
    { binary: V4_PARTIAL_ROWS_R128_H512, S: V4_RAW_128, BLOCK: 128, HIDDEN: 4096, TERMS: 2, ROW: 1024, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
    { binary: V4_PARTIAL_ROWS_R4_H256, S: V4_INDEX_RAW, BLOCK: 4, HIDDEN: 4096, TERMS: 2, ROW: crate::pools::V4_JOINED_ROW, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
    { binary: V4_PARTIAL_ROWS_R4_H1024, S: V4_RAW_4, BLOCK: 4, HIDDEN: 4096, TERMS: 2, ROW: crate::pools::V4_JOINED_ROW, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
)]
pub fn keep_raw_rows<
    const S: RawRows,
    const BLOCK: usize,
    const HIDDEN: usize,
    const TERMS: usize,
    const ROW: usize,
    const MOST: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: keep_raw::Buffers<S, BLOCK, HIDDEN, TERMS, ROW, tokens, requests, pages, slots>,
) {
    built(binary {
        HEAD_SIZE: S.WIDTH,
        TRITON_BLOCK_SIZE: S.WIDTH,
        STATE_WIDTH: S.WIDTH,
        COMPRESS_RATIO: BLOCK,
    });
    let only = launch(
        [ROWS],
        binary {
            kv_ptr: io.made,
            kv_stride: ROW,
            score_ptr: io.made + S.WIDTH * size(f32),
            score_stride: ROW,
            ape_ptr: &io.weights,
            ape_stride: S.WIDTH,
            positions_ptr: &io.pos,
            state_cache_ptr: io.pool,
            state_cache_stride0: S.PAGE_BYTES / size(f32),
            state_cache_stride1: S.WIDTH + S.WIDTH,
            slot_mapping_ptr: &io.slots,
            block_size: S.PAGE,
        },
    );
    in_ranges![];
    requires![at only: ROWS <= MOST];
    keep_raw(only, io);
}

/// vLLM's kernel that makes an entry in one launch, in the token that ends its block, behind a
/// small launch of ours: `ends` says which rows those are and where each keeps its entry, `cells`
/// at which place of the table of kept rows the pages of a token's request begin, so the host sends
/// neither. That launch makes no list here; it holds a token's place against the lengths and the
/// listed counts that it is given, and names no cell for one that they do not allow. The kernel
/// takes the token's slot itself, as vLLM gives it, and does nothing where that is below 0. It is
/// the kernel that vLLM runs on every GPU but this one, whose own has another least scale
/// (`kernels/sm90-v4-attention/README.md`).
///
/// The kernel finds the kept rows of a block by the row's position alone,
/// `cells[t] + position / R.PAGE`, and checks nothing. It loads the places before a request's first
/// none. The byte behind an entry's seven scales is written as 0.
#[kernel_contract(
    { list: V4_BLOCK_LIST_I32, make: V4_ENTRY_R4_P32_S18688, R: V4_RAW_4, S: V4_ENTRIES_4, BLOCK: 4, BEFORE: 1, WINDOW: 8, HEAD: 512, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), BITS: 8, LEAST: 22, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
)]
pub fn entry_row<
    const R: RawRows,
    const S: PagedRows,
    const BLOCK: usize,
    const BEFORE: usize,
    const WINDOW: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    const BITS: usize,
    const LEAST: usize,
    const MOST: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    raw_pages: Live<PAGES, 1>,
    pages: Live<ENTRY_PAGES, 1>,
    slots: Param,
>(
    io: entry_of_rows::Buffers<
        bf16,
        R,
        S,
        BLOCK,
        BEFORE,
        WINDOW,
        EPS_NUM,
        EPS_DEN,
        BITS,
        LEAST,
        tokens,
        requests,
        raw_pages,
        pages,
        slots,
    >,
    ends: Scratch![i64; ROWS],
    cells: Scratch![i32; ROWS],
) {
    built(make {
        HEAD_SIZE: HEAD,
        TRITON_BLOCK_SIZE: HEAD,
        STATE_WIDTH: R.WIDTH,
        COMPRESS_RATIO: BLOCK,
        OVERLAP: BEFORE,
        ROPE_HEAD_DIM: S.PAIRS + S.PAIRS,
        FP8_MAX: "448.0",
        QUANT_BLOCK: S.SCALE,
        TOKEN_STRIDE: S.ROW,
        SCALE_DIM: S.SCALES,
        KV_BLOCK_STRIDE: S.PAGE_BYTES,
        SANITIZE_CACHE_NANS: 0,
        block_table_stride: 1,
    });
    let placed = launch(
        [ROWS],
        list {
            starts: &io.starts,
            lens: &io.lens,
            table: NULL,
            list: NULL,
            counts: NULL,
            ends: &mut ends,
            cells: &mut cells,
            first: &io.first,
            slots: &io.slots_2,
            low: &io.low,
            listed: &io.listed,
            requests: REQS,
            table_row: 0,
            every: BLOCK,
            each: 0,
            columns: 0,
            cells_row: R.TABLE_ROW,
        },
    );
    let made = launch(
        [ROWS],
        make {
            state_cache_ptr: io.raw,
            state_cache_stride0: R.PAGE_BYTES / size(f32),
            state_cache_stride1: R.WIDTH + R.WIDTH,
            token_to_req_indices_ptr: &cells,
            positions_ptr: &io.pos,
            slot_mapping_ptr: &io.slots_2,
            block_table_ptr: &io.table,
            block_size: R.PAGE,
            rms_norm_weight_ptr: &flat(io.weight, ROWS),
            rms_norm_eps: bits(EPS_BITS),
            cos_sin_cache_ptr: &io.turns,
            cos_sin_stride: S.PAIRS + S.PAIRS,
            k_cache_ptr: io.pool as u8,
            kv_slot_mapping_ptr: &ends,
            kv_cache_block_size: S.PAGE,
        },
    )
    .after(placed);
    in_ranges![];
    checks![
        HEAD == S.STAYS + S.PAIRS + S.PAIRS,
        R.WIDTH == (1 + BEFORE) * HEAD
    ];
    requires![at [placed, made]: ROWS <= MOST];
    // The kept rows find their page by the first table, so its range holds from the start, though
    // the launch in front is not given it.
    requires![at placed:
        REQS <= slots,
        slots <= R.MAX_SLOTS,
        forall |x < slots * R.TABLE_ROW| 0 <= io.table[x] && io.table[x] < raw_pages,
    ];
    // The same tokens end a block in each layer of a kind, so the launch in front runs once a step.
    once![at placed: ends_and_cells::<{ S.PAGE }, { R.PAGE }, { R.TABLE_ROW }, BLOCK, tokens, requests, pages>(ends, cells, io.slots_2, io.starts, io.first, io.lens, io.low, io.listed)];
    // A token's position is its place by the length of its request.
    // And the launch that writes the entry asks by itself that no token in use is written: the plan
    // verifier asks it of that launch, and it is given neither starts nor lengths.
    requires![at made:
        forall |t < tokens, r < requests| io.starts[r] <= t && t < io.starts[r + 1] ==> io.lens[r] - io.starts[r + 1] + t <= io.pos[t] && io.pos[t] <= io.lens[r] - io.starts[r + 1] + t,
        slots_apart::<{ S.PAGE * BLOCK }, { S.TABLE_ROW }, tokens, requests>(io.slots_2, io.table_2, io.lens, io.starts),
    ];
    entry_of_rows(placed, made, made, [placed, made], [made], [made], io);
}

/// [`entry_row`] for a block of 128 words by vLLM's two launches: `sum` makes the mean, `SPLITS`
/// programs a token, each `TILE` of its numbers; `keep` does the rest. In one launch a program
/// holds all 128 rows of 512 values and as many gates, far more than its registers, and an entry
/// took 190 us on an H100.
///
/// Of a token that ends no block neither launch writes a thing, so `block_means` has old numbers
/// there, which nobody reads.
#[kernel_contract(
    { list: V4_BLOCK_LIST_I32, sum: V4_ENTRY_SUMS_R128_S16, keep: V4_ENTRY_STORE_R128_P1_S640, R: V4_RAW_128, S: V4_ENTRIES_128, BLOCK: 128, BEFORE: 0, WINDOW: 128, HEAD: 512, SPLITS: 16, TILE: 32, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), BITS: 8, LEAST: 22, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
)]
pub fn split_entry_row<
    const R: RawRows,
    const S: PagedRows,
    const BLOCK: usize,
    const BEFORE: usize,
    const WINDOW: usize,
    const HEAD: usize,
    const SPLITS: usize,
    const TILE: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    const BITS: usize,
    const LEAST: usize,
    const MOST: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    raw_pages: Live<PAGES, 1>,
    pages: Live<ENTRY_PAGES, 1>,
    slots: Param,
>(
    io: entry_of_rows::Buffers<
        bf16,
        R,
        S,
        BLOCK,
        BEFORE,
        WINDOW,
        EPS_NUM,
        EPS_DEN,
        BITS,
        LEAST,
        tokens,
        requests,
        raw_pages,
        pages,
        slots,
    >,
    ends: Scratch![i64; ROWS],
    cells: Scratch![i32; ROWS],
    block_means: Scratch![f32; ROWS, HEAD],
) {
    built(sum {
        HEAD_SIZE: HEAD,
        STATE_WIDTH: R.WIDTH,
        COMPRESS_RATIO: BLOCK,
        NUM_SPLITS: SPLITS,
        HEAD_TILE: TILE,
        block_table_stride: 1,
    });
    built(keep {
        HEAD_SIZE: HEAD,
        TRITON_BLOCK_SIZE: HEAD,
        COMPRESS_RATIO: BLOCK,
        ROPE_HEAD_DIM: S.PAIRS + S.PAIRS,
        FP8_MAX: "448.0",
        QUANT_BLOCK: S.SCALE,
        TOKEN_STRIDE: S.ROW,
        SCALE_DIM: S.SCALES,
        KV_BLOCK_STRIDE: S.PAGE_BYTES,
        SANITIZE_CACHE_NANS: 0,
    });
    let placed = launch(
        [ROWS],
        list {
            starts: &io.starts,
            lens: &io.lens,
            table: NULL,
            list: NULL,
            counts: NULL,
            ends: &mut ends,
            cells: &mut cells,
            first: &io.first,
            slots: &io.slots_2,
            low: &io.low,
            listed: &io.listed,
            requests: REQS,
            table_row: 0,
            every: BLOCK,
            each: 0,
            columns: 0,
            cells_row: R.TABLE_ROW,
        },
    );
    let summed = launch(
        [ROWS * SPLITS],
        sum {
            state_cache_ptr: io.raw,
            state_cache_stride0: R.PAGE_BYTES / size(f32),
            state_cache_stride1: R.WIDTH + R.WIDTH,
            positions_ptr: &io.pos,
            slot_mapping_ptr: &io.slots_2,
            token_to_req_indices_ptr: &cells,
            block_table_ptr: &io.table,
            block_size: R.PAGE,
            scratch_ptr: &mut block_means,
            scratch_stride: HEAD,
        },
    )
    .after(placed);
    let stored = launch(
        [ROWS],
        keep {
            scratch_ptr: &block_means,
            scratch_stride: HEAD,
            positions_ptr: &io.pos,
            slot_mapping_ptr: &io.slots_2,
            rms_norm_weight_ptr: &flat(io.weight, ROWS),
            rms_norm_eps: bits(EPS_BITS),
            cos_sin_cache_ptr: &io.turns,
            cos_sin_stride: S.PAIRS + S.PAIRS,
            k_cache_ptr: io.pool as u8,
            kv_slot_mapping_ptr: &ends,
            kv_cache_block_size: S.PAGE,
        },
    )
    .after(summed);
    in_ranges![];
    checks![
        HEAD == S.STAYS + S.PAIRS + S.PAIRS,
        R.WIDTH == HEAD,
        BEFORE == 0,
        SPLITS * TILE == HEAD
    ];
    requires![at [placed, summed, stored]: ROWS <= MOST];
    // The kept rows find their page by the first table, so its range holds from the start, though
    // the launch in front is not given it.
    requires![at placed:
        REQS <= slots,
        slots <= R.MAX_SLOTS,
        forall |x < slots * R.TABLE_ROW| 0 <= io.table[x] && io.table[x] < raw_pages,
    ];
    // The same tokens end a block in each layer of a kind, so the launch in front runs once a step.
    once![at placed: ends_and_cells::<{ S.PAGE }, { R.PAGE }, { R.TABLE_ROW }, BLOCK, tokens, requests, pages>(ends, cells, io.slots_2, io.starts, io.first, io.lens, io.low, io.listed)];
    // A token's position is its place by the length of its request.
    requires![at summed: forall |t < tokens, r < requests| io.starts[r] <= t && t < io.starts[r + 1] ==> io.lens[r] - io.starts[r + 1] + t <= io.pos[t] && io.pos[t] <= io.lens[r] - io.starts[r + 1] + t];
    // The launch that writes the entry asks by itself that no token in use is written: the plan
    // verifier asks it of that launch, and it is given neither starts nor lengths.
    requires![at stored: slots_apart::<{ S.PAGE * BLOCK }, { S.TABLE_ROW }, tokens, requests>(io.slots_2, io.table_2, io.lens, io.starts)];
    entry_of_rows(
        placed,
        summed,
        stored,
        [placed, summed, stored],
        [summed, stored],
        [summed, stored],
        io,
    );
}
