//! The entry of DeepSeek-V4-Flash's index, one for a block of 4 positions, made of kept rows and
//! kept in a page of another pool. The kept rows are a variant of
//! [`keep_raw_rows`](super::entry_rows::keep_raw_rows).
use crate::binaries::code::*;
use crate::pools::{V4_INDEX, V4_INDEX_RAW};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::entries::{ends_and_cells, RawRows};
use coral_kernel_contract_parts::index::IndexRows;
use coral_kernel_contract_parts::index_entry::index_entry;
use coral_kernel_contract_parts::paged::slots_apart;

/// vLLM's kernel that makes the index's entry in one launch, in the token that ends its block,
/// behind the small launch of ours that [`entry_row`](super::entry_rows::entry_row) has too: `ends`
/// says which rows those are and where each keeps its entry, `cells` at which place of the table of
/// kept rows the pages of a token's request begin. vLLM runs this kernel on an H100 as well.
///
/// The kernel finds the kept rows of a block by the row's position alone,
/// `cells[t] + position / R.PAGE`, and checks nothing. It loads no place before a request's first.
/// Of the first list of slots it reads the sign alone, so it gets the tokens' own, as vLLM gives
/// them. The launch in front holds a token's place against the lengths and the listed counts that
/// it is given, as in that contract. It writes nothing beside an entry: 128 codes, and the scale
/// behind the page's codes.
///
/// It brings the numbers to bf16 before it takes the scale and rounds them, as vLLM does for every
/// entry; the operators `mx-codes` and `mx-scales` round once. That is the kernel tester's to
/// allow.
#[kernel_contract(
    { list: V4_BLOCK_LIST_I32, make: V4_INDEX_ENTRY_R4_P32_S4224, R: V4_INDEX_RAW, S: V4_INDEX, BEFORE: 1, WINDOW: 8, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), BITS: 8, LEAST: 22, MOST: crate::pools::MOST_STEP_ROWS, on: UNSERVED },
)]
pub fn index_entry_row<
    const R: RawRows,
    const S: IndexRows,
    const BEFORE: usize,
    const WINDOW: usize,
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
    io: index_entry::Buffers<
        bf16,
        R,
        S,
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
        HEAD_SIZE: S.WIDTH,
        TRITON_BLOCK_SIZE: S.WIDTH,
        STATE_WIDTH: R.WIDTH,
        COMPRESS_RATIO: S.BLOCK,
        OVERLAP: BEFORE,
        ROPE_HEAD_DIM: S.PAIRS + S.PAIRS,
        FP8_MAX: "448.0",
        QUANT_BLOCK: S.WIDTH,
        TOKEN_STRIDE: S.WIDTH,
        SCALE_DIM: size(f32),
        KV_BLOCK_STRIDE: S.PAGE_BYTES,
        MX_SCALE: 0,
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
            every: S.BLOCK,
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
            kv_cache_block_size: S.EACH,
        },
    )
    .after(placed);
    in_ranges![];
    // No step has more tokens; from a million on a token's place passes 32 bits.
    requires![at [placed, made]: ROWS <= MOST];
    // The kept rows find their page by the first table, so its range holds from the start, though
    // the launch in front is not given it.
    requires![at placed:
        REQS <= slots,
        slots <= R.MAX_SLOTS,
        forall |x < slots * R.TABLE_ROW| 0 <= io.table[x] && io.table[x] < raw_pages,
    ];
    // The same tokens end a block in each layer of a kind, so the launch in front runs once a step.
    once![at placed: ends_and_cells::<{ S.EACH }, { R.PAGE }, { R.TABLE_ROW }, { S.BLOCK }, tokens, requests, pages>(ends, cells, io.slots_2, io.starts, io.first, io.lens, io.low, io.listed)];
    // A token's position is its place by the length of its request.
    // And the launch that writes the entry asks by itself that no token in use is written: the plan
    // verifier asks it of that launch, and it is given neither starts nor lengths.
    requires![at made:
        forall |t < tokens, r < requests| io.starts[r] <= t && t < io.starts[r + 1] ==> io.lens[r] - io.starts[r + 1] + t <= io.pos[t] && io.pos[t] <= io.lens[r] - io.starts[r + 1] + t,
        slots_apart::<{ S.EACH * S.BLOCK }, { S.TABLE_ROW }, tokens, requests>(io.slots_2, io.table_2, io.lens, io.starts),
    ];
    index_entry(placed, made, made, [placed, made], [made], io);
}
