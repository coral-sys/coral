//! **The attention of a network that may not look at all of a request's kept rows**: [`fa3_split`]
//! with a request's first row beside it (`attend_from`). The code objects, the numbers and the
//! order of the launches are the same; what differs is `leftpad_k`, which there is `NULL`.
//!
//! FlashAttention-3 adds it to the number of each key row before it finds the row's page
//! (`paged_kv.h:145`) and takes it from the request's length (`seqlen.h:95`), so a tile begins at
//! the first row wherever it stands, inside a page too. The schedule counts a request's work by the
//! same length (`flash_prepare_scheduler.cu:118`), so both launches get the one table.
//!
//! vLLM passes `NULL` here, so vLLM's use of the kernel is no evidence for this argument. What an
//! H100 showed stands in `docs/guarantee/05k-target-h100-qwen36-fp8-mtp.md`.
use super::attention::{forward_slots, prepare_slots, FlashTiles, M64_OWN_KEYS};
use super::flash_rows::M128;
use super::flash_split::*;
use crate::binaries::code::*;
use crate::pools::{HEADS_16_16, HEADS_16_2};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::paged::{attend_from, paged, PagedKv};

/// [`fa3_split`] from each request's first row on. What is said there of the parts, the schedule
/// and the join holds here. The last twelve rows are for DeepSeek-V2-Lite's drafter: a row of each
/// of so many requests, in one layer, which makes its own schedule.
///
/// That drafter looks back over 512 positions, its own among them (`WINDOW`). It is trained on
/// short texts: with the whole text its draft tokens are accepted less often, and beside a search
/// of the request's own text 512 positions give as many tokens a step as 2,048 (counted with the
/// exact model on recorded answers).
#[kernel_contract(
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: TOKENS_1, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: TOKENS_2, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: TOKENS_3, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: TOKENS_4, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: TOKENS_7, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: TOKENS_8, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: TOKENS_16, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: TOKENS_24, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: TOKENS_32, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: PROMPT_PIECES_64, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: PROMPT_PIECES_96, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: PROMPT_PIECES_512, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: DRAFTS_OF_1, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: DRAFTS_OF_2, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: DRAFTS_OF_4, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: DRAFTS_OF_8, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: DRAFTS_OF_16, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: DRAFTS_OF_24, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, WINDOWED: false, WINDOW: 0, P: DRAFTS_OF_32, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_1, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_2, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_3, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_4, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_8, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_16, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_24, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_32, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_7, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_15, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_23, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_16, T: M64_OWN_KEYS, WINDOWED: true, WINDOW: 512, P: TOKENS_31, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: UNSERVED },
)]
pub fn fa3_split_from<
    const S: PagedKv,
    const T: FlashTiles,
    const WINDOWED: bool,
    const WINDOW: usize,
    const P: FlashParts,
    const SCALE_LOG2: u32,
    const ONCE: bool,
    PREPARE_THREADS: Of<prepare, block>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_from::Buffers<bf16, S, WINDOWED, WINDOW, tokens, requests, pages, slots>,
    lengths: Scratch![i32; REQS],
    splits: Scratch![i32; REQS],
    near: Scratch![i32; REQS],
    counter: Scratch![i32; 1],
    partial: Scratch![f32; P.SPLITS, S.HEADS, ROWS, S.HEAD],
    sums: Scratch![f32; P.SPLITS, S.HEADS, ROWS],
    lse: Unread![f32; S.HEADS, ROWS],
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * i + el)][t < tokens, j < S.MAX_LEN, el < S.KV, r < requests, (p, i) = split(j, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && io.first_row[r] <= j && last(t, r) < j && j < last(t, r) + T.BEHIND && j < io.lens[r]
    ];
    let planned = launch(
        [1],
        prepare {
            leftpad_k_ptr: &io.first_row,
            num_splits_static: P.SPLITS,
            num_splits_dynamic_ptr: &mut splits,
            ..prepare_slots::<S, T, requests, tokens>(io.lens, io.starts, lengths, near, counter)
        },
    );
    let parts = launch(
        [T.CORES],
        forward {
            params: fields {
                mainloop: fields {
                    ptr_K: io.kv + S.K_AT,
                    ptr_V: io.kv + S.V_AT,
                    leftpad_k: &io.first_row,
                },
                ..split_slots::<S, T, P, tokens, requests>(splits, partial, sums)
            },
            ..forward_slots::<S, T, SCALE_LOG2, tokens, requests, pages, slots>(
                io.out, io.q, io.table, io.lens, io.starts, lengths, near, counter, lse,
            )
        },
    )
    .after(planned);
    let joined = launch(
        [
            div_ceil(ROWS * S.HEADS, P.JOIN_ROWS) + P.BY_REQUEST * REQS,
            div_ceil(S.HEAD, P.JOIN_VALUES),
            P.LAYERS,
        ],
        join {
            ..join_slots::<S, T, P, tokens, requests>(
                io.out, io.starts, lengths, splits, counter, partial, sums, lse,
            )
        },
    )
    .after(parts);
    // The schedule is the same for every layer, so the first makes it and all take it. What it
    // wrote is asked of each request that the launch has room for, live or not: the kernels read
    // all of them. A request that is not live has no row, so its length is 0.
    if ONCE {
        once![at planned:
            counter[0] == 0,
            forall |r < REQS| lengths[r] == T.SHARE * io.starts[r + 1] - T.SHARE * io.starts[r],
            forall |r < REQS| 1 <= splits[r] && splits[r] <= P.SPLITS,
            forall |r < REQS| 1 <= near[r] && near[r] <= S.KV_HEADS,
        ];
    }
    // The keys and values find their page by the table, so its range holds from the start, though
    // the first launch is not given it.
    requires![at planned:
        REQS <= slots,
        slots <= S.MAX_SLOTS,
        forall |x < slots * S.TABLE_ROW| 0 <= io.table[x] && io.table[x] < pages,
    ];
    // `P` is made for one number of rows, and for so many requests; of each `LANES` threads of
    // `prepare` the last serves none.
    requires![at [planned, parts, joined]:
        ROWS == P.ROWS,
        P.LEAST <= REQS,
        REQS <= P.MOST,
        REQS + PREPARE_THREADS / T.LANES <= PREPARE_THREADS,
        PAGES <= S.MAX_PAGES,
    ];
    in_ranges![];
    attend_from([planned, parts, joined], [planned, parts], parts, io);
}
