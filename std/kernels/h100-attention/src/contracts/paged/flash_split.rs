//! FlashAttention-3 with the keys of a request in several parts: vLLM's own form for a step of few
//! tokens.
use super::attention::{division, forward_slots, prepare_slots, shift, FlashTiles, M64};
use super::flash_rows::M128;
use crate::binaries::code::*;
use crate::pools::{HEADS_16_2, HEADS_32_8};
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::paged::{attend, paged, PagedKv};

/// How the parts of a request are counted and joined, and the words by which the host code divides
/// (`FlashTiles`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_snake_case, reason = "a contract reads these as constants")]
pub struct FlashParts {
    /// The rows of the step that these numbers are for: no other step divides by them.
    pub ROWS: usize,
    /// The fewest requests that they are for.
    pub LEAST: usize,
    /// The most: how the join finds a request, and its grid, go by it. How many the schedule's
    /// build serves is that build's to say.
    pub MOST: usize,
    /// The most parts of a request: vLLM passes 32 where it captures its steps
    /// (`kernels/sm90-fa3/README.md`), and the join's build has room for so many.
    pub SPLITS: usize,
    /// The shift of `SPLITS`.
    pub SPLITS_SHIFT: usize,
    /// Rows of a tile of the join. A row of the step gives one for each query head.
    pub JOIN_ROWS: usize,
    /// Values of a tile of the join. A head with more takes several tiles beside each other.
    pub JOIN_VALUES: usize,
    /// How the join finds a tile's request: 0 by its place in the grid, 1 by counting through the
    /// requests, with a tile to spare for each. The host code takes 1 from 3 requests on
    /// (`flash_fwd_combine_kernel.h`, `choose_scheduling_algo`, where the longest request is told
    /// as all rows).
    pub BY_REQUEST: usize,
    /// The third number of the join's grid. Where a tile's request is its place there, the grid has
    /// a layer for each request: without the second one, the second request's rows are never
    /// joined, and hold whatever stood there. Where the join counts, it is 1.
    pub LAYERS: usize,
    /// The multiplier of the step's rows.
    pub ROWS_MUL: usize,
    /// The shift of the step's rows.
    pub ROWS_SHIFT: usize,
    /// The shift of the query heads.
    pub HEADS_SHIFT: usize,
}

/// The numbers of a step of `rows` rows for `requests` requests over `heads` query heads. **A new
/// row of the contract takes its numbers from here alone**: `std/kernels/h100/tests/flash_split.rs`
/// holds them against the host code for every number of requests that a step can have.
#[must_use]
pub const fn parts(rows: usize, requests: usize, heads: usize) -> FlashParts {
    let [rows_mul, rows_shift] = division(rows);
    let (least, most) = if requests > 2 {
        (3, i32::MAX as usize)
    } else {
        (requests, requests)
    };
    FlashParts {
        ROWS: rows,
        LEAST: least,
        MOST: most,
        SPLITS: 32,
        SPLITS_SHIFT: shift(32),
        JOIN_ROWS: 8,
        JOIN_VALUES: 128,
        BY_REQUEST: (requests > 2) as usize,
        LAYERS: if requests > 2 { 1 } else { requests },
        ROWS_MUL: rows_mul,
        ROWS_SHIFT: rows_shift,
        HEADS_SHIFT: shift(heads),
    }
}

/// The numbers of a step of one row.
pub const ONE: FlashParts = parts(1, 1, HEADS_32_8.HEADS);
/// Those of a step of 8 requests with a row each.
pub const EIGHT: FlashParts = parts(8, 8, HEADS_32_8.HEADS);
/// Those of a step of 32 requests with a row each.
pub const MANY: FlashParts = parts(32, 32, HEADS_32_8.HEADS);

// Over heads of 256 numbers, by the rows of a step: a token of as many requests, or 32 requests
// with prompts in pieces.
/// A token of one request.
pub const TOKENS_1: FlashParts = parts(1, 1, HEADS_16_2.HEADS);
/// A token of each of 2 requests.
pub const TOKENS_2: FlashParts = parts(2, 2, HEADS_16_2.HEADS);
/// A token of each of 3 requests.
pub const TOKENS_3: FlashParts = parts(3, 3, HEADS_16_2.HEADS);
/// A token of each of 4 requests.
pub const TOKENS_4: FlashParts = parts(4, 4, HEADS_16_2.HEADS);
/// A token of each of 7 requests.
pub const TOKENS_7: FlashParts = parts(7, 7, HEADS_16_2.HEADS);
/// A token of each of 8 requests.
pub const TOKENS_8: FlashParts = parts(8, 8, HEADS_16_2.HEADS);
/// A token of each of 15 requests.
pub const TOKENS_15: FlashParts = parts(15, 15, HEADS_16_2.HEADS);
/// A token of each of 16 requests.
pub const TOKENS_16: FlashParts = parts(16, 16, HEADS_16_2.HEADS);
/// A token of each of 23 requests.
pub const TOKENS_23: FlashParts = parts(23, 23, HEADS_16_2.HEADS);
/// A token of each of 24 requests.
pub const TOKENS_24: FlashParts = parts(24, 24, HEADS_16_2.HEADS);
/// A token of each of 31 requests.
pub const TOKENS_31: FlashParts = parts(31, 31, HEADS_16_2.HEADS);
/// A token of each of 32 requests.
pub const TOKENS_32: FlashParts = parts(32, 32, HEADS_16_2.HEADS);
/// The last token of one request and three draft tokens.
pub const DRAFTS_OF_1: FlashParts = parts(4, 1, HEADS_16_2.HEADS);
/// The same of each of 2 requests.
pub const DRAFTS_OF_2: FlashParts = parts(8, 2, HEADS_16_2.HEADS);
/// The same of each of 4 requests.
pub const DRAFTS_OF_4: FlashParts = parts(16, 4, HEADS_16_2.HEADS);
/// The same of each of 8 requests.
pub const DRAFTS_OF_8: FlashParts = parts(32, 8, HEADS_16_2.HEADS);
/// The same of each of 16 requests.
pub const DRAFTS_OF_16: FlashParts = parts(64, 16, HEADS_16_2.HEADS);
/// The same of each of 24 requests.
pub const DRAFTS_OF_24: FlashParts = parts(96, 24, HEADS_16_2.HEADS);
/// The same of each of 32 requests.
pub const DRAFTS_OF_32: FlashParts = parts(128, 32, HEADS_16_2.HEADS);
/// 64 rows of 32 requests.
pub const PROMPT_PIECES_64: FlashParts = parts(64, 32, HEADS_16_2.HEADS);
/// 96 rows of 32 requests.
pub const PROMPT_PIECES_96: FlashParts = parts(96, 32, HEADS_16_2.HEADS);
/// 512 rows of 32 requests, the most for which vLLM passes 32 parts. The parts take 268 MB.
pub const PROMPT_PIECES_512: FlashParts = parts(512, 32, HEADS_16_2.HEADS);

/// What the attention gives of its splits: the partial outputs and their sums, one behind the
/// other.
#[part]
pub fn split_slots<
    const S: PagedKv,
    const T: FlashTiles,
    const P: FlashParts,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    splits: Scratch![i32; REQS],
    partial: Scratch![f32; P.SPLITS, S.HEADS, ROWS, S.HEAD],
    sums: Scratch![f32; P.SPLITS, S.HEADS, ROWS],
) -> SlotSet {
    SlotSet {
        mainloop: fields {
            num_splits: P.SPLITS,
        },
        epilogue: fields {
            shape_O: fields { 4: P.SPLITS },
            shape_O_packed: fields { 4: P.SPLITS },
            shape_LSE_packed: fields { 3: P.SPLITS },
            ptr_O_partial: &mut partial,
            stride_O_partial: fields {
                0: S.HEAD,
                2: ROWS * S.HEAD,
                4: S.HEADS * ROWS * S.HEAD,
            },
            stride_O_partial_packed: fields {
                0: fields {
                    0: ROWS * S.HEAD,
                    1: S.HEAD,
                },
                2: T.SHARE * ROWS * S.HEAD,
                4: S.HEADS * ROWS * S.HEAD,
            },
            ptr_LSE_partial: &mut sums,
        },
        scheduler: fields {
            nsplits_divmod: fields {
                divisor: P.SPLITS,
                multiplier: T.MUL,
                shift_right: P.SPLITS_SHIFT,
            },
            num_splits_dynamic_ptr: &splits,
        },
    }
}

/// What the launch gives that joins the splits.
#[part]
pub fn join_slots<
    const S: PagedKv,
    const T: FlashTiles,
    const P: FlashParts,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    out: Out![bf16; n, S.Q],
    starts: In![i32; REQS + 1],
    lengths: Scratch![i32; REQS],
    splits: Scratch![i32; REQS],
    counter: Scratch![i32; 1],
    partial: Scratch![f32; P.SPLITS, S.HEADS, ROWS, S.HEAD],
    sums: Scratch![f32; P.SPLITS, S.HEADS, ROWS],
    lse: Unread![f32; S.HEADS, ROWS],
) -> SlotSet {
    SlotSet {
        params: fields {
            b: REQS,
            ptr_O_partial: &partial,
            shape_O_partial: fields {
                0: ROWS,
                1: S.HEAD,
                2: P.SPLITS,
                3: S.HEADS,
                4: 1,
            },
            stride_O_partial: fields {
                0: S.HEAD,
                2: S.HEADS * ROWS * S.HEAD,
                3: ROWS * S.HEAD,
                4: 0,
            },
            ptr_LSE_partial: &sums,
            shape_LSE_partial: fields {
                0: ROWS,
                1: P.SPLITS,
                2: S.HEADS,
                3: 1,
            },
            stride_LSE_partial: fields {
                1: S.HEADS * ROWS,
                2: ROWS,
                3: 0,
            },
            ptr_O: both(out),
            stride_O: fields {
                0: S.Q,
                2: S.HEAD,
                3: 0,
            },
            ptr_LSE: &mut lse,
            stride_LSE: fields { 1: ROWS, 2: 0 },
            seqlen_divmod: fields {
                divisor: ROWS,
                multiplier: P.ROWS_MUL,
                shift_right: P.ROWS_SHIFT,
            },
            head_divmod: fields {
                divisor: S.HEADS,
                multiplier: T.MUL,
                shift_right: P.HEADS_SHIFT,
            },
            cu_seqlens: &starts,
            seqused: NULL,
            num_splits_dynamic_ptr: &splits,
            varlen_batch_idx_ptr: NULL,
            semaphore_to_reset: &mut counter,
            scheduler_params: fields {
                b: REQS,
                num_heads: S.HEADS,
                num_heads_kv: S.KV_HEADS,
                pack_gqa: true,
                cu_seqlens_q: starts,
                seqused_q: NULL,
                prepare_seqlen_q_ptr: &lengths,
                algo: P.BY_REQUEST,
            },
        },
    }
}

/// **vLLM's split attention**: a request with a long text has its keys in up to 32 parts, which
/// different cores take at the same time, so that one token after a long text does not wait for a
/// few cores alone. `prepare` writes for each request how many parts it has, from the work of the
/// whole step. The forward writes the result of a request with one part itself; of the others it
/// leaves in scratch each part's mean of the values and the logarithm of the sum of its weights.
/// The join puts these together and leaves the tokens of a request with one part as they are, so it
/// is given the result as something it reads too. It also sets the counter of tiles back to 0,
/// first of all, whatever number of parts there is.
///
/// **One schedule a step where a variant says `ONCE`**, as vLLM has it: `prepare` runs once in a
/// step, in front of the first layer (`once!` below), and each layer's forward and join rest on
/// what it wrote. They are right for every schedule of 1 to 32 parts a request, and not for the one
/// alone that `prepare` picks. The forward counts its tiles up from 0, and the join leaves the
/// counter at 0 for the next layer. The other variants make the schedule in every layer.
///
/// A part without keys has the logarithm minus infinity, and the join does not take its values,
/// which nothing wrote. What `fa3` says of the tiles, the masked keys and `lse` holds here too. The
/// parts take 128 numbers of 4 bytes for each part, head and token, half a megabyte a token: that
/// is why the plans of more tokens keep `fa3`.
#[kernel_contract(
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_32_8, T: M64, P: ONE, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: AT_1_ROW },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_32_8, T: M64, P: MANY, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: AT_32_ROWS },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_SPLIT_CAUSAL_M64, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_32_8, T: M64, P: EIGHT, SCALE_LOG2: 0x3E02_93EE, ONCE: false, on: AT_8_ROWS },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: TOKENS_1, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: TOKENS_2, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: TOKENS_3, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: TOKENS_4, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: TOKENS_7, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: TOKENS_8, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: TOKENS_16, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: TOKENS_24, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: TOKENS_32, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: PROMPT_PIECES_64, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: PROMPT_PIECES_96, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: PROMPT_PIECES_512, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: DRAFTS_OF_1, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: DRAFTS_OF_2, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: DRAFTS_OF_4, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: DRAFTS_OF_8, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: DRAFTS_OF_16, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: DRAFTS_OF_24, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, S: HEADS_16_2, T: M128, P: DRAFTS_OF_32, SCALE_LOG2: 0x3DB8_AA3B, ONCE: true, on: UNSERVED },
)]
pub fn fa3_split<
    const S: PagedKv,
    const T: FlashTiles,
    const P: FlashParts,
    const SCALE_LOG2: u32,
    const ONCE: bool,
    PREPARE_THREADS: Of<prepare, block>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend::Buffers<bf16, S, tokens, requests, pages, slots>,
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
            && last(t, r) < j && j < last(t, r) + T.BEHIND && j < io.lens[r]
    ];
    let planned = launch(
        [1],
        prepare {
            leftpad_k_ptr: NULL,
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
                    leftpad_k: NULL,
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
    // all of them. A request that is not live has no token, so its length is 0.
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
    // `P` is made for one number of tokens, and for so many requests; of each `LANES` threads of
    // `prepare` the last serves none.
    requires![at [planned, parts, joined]:
        ROWS == P.ROWS,
        P.LEAST <= REQS,
        REQS <= P.MOST,
        REQS + PREPARE_THREADS / T.LANES <= PREPARE_THREADS,
        PAGES <= S.MAX_PAGES,
    ];
    in_ranges![];
    attend([planned, parts, joined], [planned, parts], parts, io);
}
