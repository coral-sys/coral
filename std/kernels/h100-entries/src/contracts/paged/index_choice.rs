//! The choice of a long text's entries for DeepSeek-V4-Flash's attention: each of four GPUs finds
//! the best of a quarter of the pages. The last choice among them is `rows/collective.rs`.
//!
//! **Why a score may move by `2^-10` of the largest size of one** (`BLOCK_CHOICE_SLACK_BITS` of the
//! operator `coral/block-choice`): the H100's own sums of FP8 numbers, which `score` makes, were
//! seen off by `2^-12` to `2^-11` of it, on rows that were made up. On 8,185 tokens of real text
//! the size is 5.7 in the middle and 13.5 at the most, where the scores around the last one taken
//! are near 0.9.
//!
//! **What that leaves open**, counted in one layer on real text: the entries left out that lie near
//! enough under the last one taken to stand in its place are 9 in the middle and 39 at the most at
//! texts of up to 8,192 tokens (2,048 entries, of which 512 are taken), and 1 and 8 at 2,304
//! tokens. Nobody has counted longer texts.
use crate::binaries::code::*;
use crate::pools::{V4_INDEX, V4_INDEX_SCALE};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::index::{
    choose_of_part, closed_rows, part_asked, part_counted, part_rows, IndexRows,
};

/// Seven launches in a chain:
/// - `rows`, ours, twice once a step: `closed`, as [`closed_rows`] says; then of the part's pages
///   `held` and `pages_of`, as [`part_rows`] says, and `asked`, `held` with 1 in place of 0 for a
///   token in use;
/// - `plan`, DeepGEMM's, once a step: grid (1); `SMS + 1` pairs of a row and a part of `SPLIT`
///   entries, where each processor begins, by `asked` alone, as `score` has it;
/// - `query`, vLLM's for an NVIDIA GPU: a thread takes `LANES` numbers of `AT_ONCE` heads; `codes`
///   of the queries, and `folded`, each head's weight times its scale, times `SCALE`, one over the
///   root of all numbers of a query. The build was made for steps from row to row and from head to
///   head that are multiples of `LANES`, 8 for the weights; they come in f32, `ROW` numbers apart,
///   for one product makes them behind the raw rows of the entries;
/// - `score`, DeepGEMM's: grid (`SMS`); for each token and entry the sum over the heads of `folded`
///   times the product where that is positive, times the entry's scale; it reads the pool through
///   two maps, codes and scales;
/// - `best`, vLLM's: grid (rows, `CLUSTER`), or (rows) in the build for many tokens; it takes
///   `held` numbers of a row of `scores`, and gives their places, 0, 1, .. and then -1 where there
///   are `CHOSEN` or fewer;
/// - `named`, ours: grid (rows); each place turned into the entry's number in the whole row, and
///   its score, read from `scores` once more, beside it.
///
/// The scores behind a token's held entries are written, up to a whole part, and read by nobody.
/// `ties` is room for equal scores in the last bin, `TIES` pairs of a number and a score a token.
///
/// **The pool has exactly `POOL` pages.** The scorer's two maps over it end at a page, and no
/// argument says at which: a page behind would be read as zeros without a word. So the number
/// stands in the maps' lines beside the object. A pool with fewer pages is refused when the server
/// opens, since a map has to lie in its buffer; one with more by this contract.
///
/// `best` runs a cluster of `CLUSTER` blocks for each token: 8 for up to 8 tokens, 4 for up to 33,
/// 2 for up to 64, as vLLM picks them (`csrc/cooperative_topk.cu:94`). Above that vLLM has another
/// kernel with arguments of its own: [`index_choice_many`].
#[kernel_contract(
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R32, query: V4_INDEX_QUERY_H64_D128_C1_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_CS8_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 0, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, CLUSTER: 8, MOST: 8, PLANNED: 32, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, TIES: 2048, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 1, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R32, query: V4_INDEX_QUERY_H64_D128_C1_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_CS8_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 1, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, CLUSTER: 8, MOST: 8, PLANNED: 32, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, TIES: 2048, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 1, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R32, query: V4_INDEX_QUERY_H64_D128_C1_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_CS8_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 2, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, CLUSTER: 8, MOST: 8, PLANNED: 32, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, TIES: 2048, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 1, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R32, query: V4_INDEX_QUERY_H64_D128_C1_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_CS8_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 3, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, CLUSTER: 8, MOST: 8, PLANNED: 32, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, TIES: 2048, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 1, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R32, query: V4_INDEX_QUERY_H64_D128_C1_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_CS4_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 0, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, CLUSTER: 4, MOST: 32, PLANNED: 32, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, TIES: 2048, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 1, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R32, query: V4_INDEX_QUERY_H64_D128_C1_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_CS4_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 1, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, CLUSTER: 4, MOST: 32, PLANNED: 32, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, TIES: 2048, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 1, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R32, query: V4_INDEX_QUERY_H64_D128_C1_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_CS4_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 2, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, CLUSTER: 4, MOST: 32, PLANNED: 32, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, TIES: 2048, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 1, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R32, query: V4_INDEX_QUERY_H64_D128_C1_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_CS4_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 3, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, CLUSTER: 4, MOST: 32, PLANNED: 32, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, TIES: 2048, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 1, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
)]
pub fn index_choice<
    const S: IndexRows,
    const PARTS: usize,
    const NTH: usize,
    const SHARE: usize,
    const CHOSEN: usize,
    const EXACT: usize,
    const CLUSTER: usize,
    const MOST: usize,
    const PLANNED: usize,
    const SPLIT: usize,
    const SMS: usize,
    const PAIR: usize,
    const POOL: usize,
    const TIES: usize,
    const BITS: usize,
    const LEAST: usize,
    const ROW: usize,
    const AT_ONCE: usize,
    const LANES: usize,
    const SCALE: u32,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    THREADS: Of<query, block>,
>(
    io: choose_of_part::Buffers<
        bf16,
        S,
        PARTS,
        NTH,
        SHARE,
        CHOSEN,
        EXACT,
        BITS,
        LEAST,
        ROW,
        tokens,
        requests,
        pages,
        slots,
    >,
    asked: Scratch![i32; ROWS],
    parts: Scratch![i32; SMS + 1, PAIR],
    codes: Scratch![fp8_e4m3; ROWS, S.HEADS * S.WIDTH],
    folded: Scratch![f32; ROWS, S.HEADS],
    scores: Scratch![f32; ROWS, S.EACH * SHARE],
    places: Scratch![i32; ROWS, CHOSEN],
    ties: Unread![i32; ROWS, TIES * PAIR],
) {
    built(plan {
        ROWS_MAX: PLANNED,
        SPLIT: SPLIT,
        SMS: SMS,
    });
    built(score {
        HEADS: S.HEADS,
        WIDTH: S.WIDTH,
        EACH: S.EACH,
        SPLIT: SPLIT,
    });
    built(best {
        TOP_K: CHOSEN,
        CLUSTER: CLUSTER,
    });
    built(query {
        num_heads: S.HEADS,
        head_dim: S.WIDTH,
        rope_dim: S.PAIRS + S.PAIRS,
        coarsen: AT_ONCE,
    });
    let counted = launch(
        [ROWS],
        rows {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            closed: &mut io.closed,
            counts: NULL,
            pages: NULL,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: S.BLOCK,
            columns: 0,
            each: S.EACH,
            parts: 1,
            part: 0,
            least: 0,
        },
    );
    let shared = launch(
        [ROWS],
        rows {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            closed: &mut asked,
            counts: &mut io.held,
            pages: &mut io.pages_of,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: S.BLOCK,
            columns: S.EACH * SHARE,
            each: S.EACH,
            parts: PARTS,
            part: NTH,
            least: 1,
        },
    )
    .after(counted);
    let planned = launch(
        [1],
        plan {
            batch_size: ROWS,
            next_n: 1,
            is_context_lens_2d: true,
            num_next_n_atoms: 1,
            context_lens: &asked as u32,
            schedule_metadata: &mut parts as u32,
        },
    )
    .after(shared);
    let turned = launch(
        [div_ceil(
            ROWS * S.HEADS * S.WIDTH,
            THREADS * LANES * AT_ONCE,
        )],
        query {
            positions: fields { ptr: &io.pos },
            q: fields {
                ptr: &io.q,
                stride0: S.HEADS * S.WIDTH,
                stride1: S.WIDTH,
            },
            cos_sin_cache: fields {
                ptr: &io.turns,
                stride0: S.PAIRS + S.PAIRS,
            },
            weights: fields {
                ptr: &io.weight,
                stride0: ROW,
            },
            q_fp8: fields {
                ptr: &mut codes,
                stride0: S.HEADS * S.WIDTH,
                stride1: S.WIDTH,
            },
            weights_out: fields {
                ptr: &mut folded,
                stride0: S.HEADS,
            },
            scale: bits(SCALE),
        },
    )
    .after(planned);
    let scored = launch(
        [SMS],
        score {
            batch_size: ROWS,
            logits_stride: S.EACH * SHARE,
            block_table_stride: SHARE,
            context_lens: &asked,
            logits: &mut scores,
            block_table: &io.pages_of,
            schedule_meta: &parts,
            tensor_map_q: tmap(both(codes), [S.WIDTH, 0]),
            tensor_map_kv: tmap(io.pool as fp8_e4m3, [S.WIDTH, S.EACH, POOL]),
            tensor_map_kv_scales: tmap(
                plus_bytes(shown_as(io.pool, f32), S.EACH * S.WIDTH),
                [S.EACH, POOL],
            ),
            tensor_map_weights: tmap(both(folded), [S.HEADS, 0]),
        },
    )
    .after(turned);
    let chosen = launch(
        [ROWS, CLUSTER],
        best {
            params: fields {
                input: &scores,
                output: &mut places,
                lengths: &io.held,
                tie_ws: &mut ties,
                num_rows: ROWS,
                stride: S.EACH * SHARE,
            },
        },
    )
    .after(scored);
    let last = launch(
        [ROWS],
        named {
            choice: &places,
            scores: &scores,
            closed: &rows(io.closed, ROWS),
            out: &mut io.told,
            stride: S.EACH * SHARE,
            each: S.EACH,
            parts: PARTS,
            part: NTH,
            columns: CHOSEN,
        },
    )
    .after(chosen);
    in_ranges![];
    // A token's position is its place by the length of its request: the queries are turned by the
    // one, the closed blocks are counted by the other. What `once!` says of the closed blocks is
    // said here again, at the first launch of each layer, since the plan verifier looks there for
    // what the ports are counted by. Beside `once!`: nobody asks for them again. The first is said
    // at `shared`; the second speaks of what the launch before wrote too, and stands at `planned`,
    // the last that writes a word of it. Behind the part's tokens, what the scorer and its plan are
    // told: the part's own count, but 1 for a token in use that has none here, or the token behind
    // it is scored by its query (`v4_index_rows.cu`). The best 512 go by `held`. Part `i` begins at
    // token `parts[i][0]`, run `parts[i][1]` of `SPLIT` entries, a run that has a closed entry
    // (`ensures!` below); the pair behind the last part names no row.
    requires![at [counted, shared, planned, turned, scored, chosen, last]:
        ROWS <= MOST,
        ROWS <= PLANNED,
        PAGES == POOL,
    ];
    once![at counted: closed_rows::<S, tokens, requests>(io.closed, io.lens, io.starts)];
    once![at shared:
        part_counted::<S, PARTS, NTH, SHARE, tokens, requests>(io.held, io.lens, io.starts),
        part_asked::<S, PARTS, NTH, SHARE, tokens, requests>(asked, io.lens, io.starts),
        part_rows::<S, PARTS, NTH, SHARE, tokens, requests, pages>(io.held, io.pages_of, io.table, io.starts),
        forall |t < ROWS| 0 <= asked[t] && asked[t] <= S.EACH * SHARE,
        forall |t < tokens| 1 <= asked[t],
        forall |t < ROWS - tokens| asked[t + tokens] <= 0,
    ];
    once![at planned:
        forall |i < SMS + 1, t < ROWS| parts[i * PAIR] <= t && t <= parts[i * PAIR] && 1 <= parts[i * PAIR + 1] ==> SPLIT * parts[i * PAIR + 1] + 1 <= asked[t],
        forall |i < SMS + 1| 0 <= parts[i * PAIR] && parts[i * PAIR] <= ROWS && 0 <= parts[i * PAIR + 1],
        parts[SMS * PAIR] == ROWS,
        parts[SMS * PAIR + 1] == 0,
    ];
    requires![at turned:
        forall |t < tokens, r < requests| io.starts[r] <= t && t < io.starts[r + 1] ==> io.lens[r] - io.starts[r + 1] + t <= io.pos[t] && io.pos[t] <= io.lens[r] - io.starts[r + 1] + t,
        closed_rows::<S, tokens, requests>(io.closed, io.lens, io.starts),
        part_rows::<S, PARTS, NTH, SHARE, tokens, requests, pages>(io.held, io.pages_of, io.table, io.starts),
    ];
    choose_of_part([counted, shared], turned, scored, io);
}

/// [`index_choice`] for the tokens of a prompt: the same launches, but for the plan's build, which
/// takes up to 2,048 tokens or up to 4,096, for the query's, which takes four heads at once as
/// vLLM's does from 512 tokens on (it is right at any number), and for the choice, vLLM's kernel of
/// one block a token (`best`: grid (rows)). vLLM takes that one above 64 tokens, as long as no
/// token has 98,304 scores or more; from there on it takes a third kernel, which samples and is not
/// here. This one takes a token of any length that the buffer has.
#[kernel_contract(
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R2048, query: V4_INDEX_QUERY_H64_D128_C4_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_ROWS_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 0, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, MOST: 2048, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 4, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R2048, query: V4_INDEX_QUERY_H64_D128_C4_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_ROWS_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 1, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, MOST: 2048, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 4, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R2048, query: V4_INDEX_QUERY_H64_D128_C4_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_ROWS_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 2, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, MOST: 2048, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 4, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R2048, query: V4_INDEX_QUERY_H64_D128_C4_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_ROWS_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 3, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, MOST: 2048, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 4, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R4096, query: V4_INDEX_QUERY_H64_D128_C4_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_ROWS_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 0, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, MOST: 4096, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 4, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R4096, query: V4_INDEX_QUERY_H64_D128_C4_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_ROWS_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 1, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, MOST: 4096, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 4, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R4096, query: V4_INDEX_QUERY_H64_D128_C4_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_ROWS_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 2, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, MOST: 4096, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 4, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
    { rows: V4_INDEX_ROWS_I32, plan: V4_INDEX_PLAN_R4096, query: V4_INDEX_QUERY_H64_D128_C4_F32, score: V4_INDEX_SCORE_H64_P32, named: V4_PART_ENTRIES_F32, best: TOPK_ROWS_K512_F32, S: V4_INDEX, PARTS: 4, NTH: 3, SHARE: 1024, CHOSEN: 512, EXACT: 16_777_216, MOST: 4096, SPLIT: 256, SMS: 132, PAIR: 2, POOL: crate::pools::V4_INDEX_PAGES, BITS: 8, LEAST: 22, ROW: crate::pools::V4_JOINED_ROW, AT_ONCE: 4, LANES: 16, SCALE: V4_INDEX_SCALE, on: UNSERVED },
)]
pub fn index_choice_many<
    const S: IndexRows,
    const PARTS: usize,
    const NTH: usize,
    const SHARE: usize,
    const CHOSEN: usize,
    const EXACT: usize,
    const MOST: usize,
    const SPLIT: usize,
    const SMS: usize,
    const PAIR: usize,
    const POOL: usize,
    const BITS: usize,
    const LEAST: usize,
    const ROW: usize,
    const AT_ONCE: usize,
    const LANES: usize,
    const SCALE: u32,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    THREADS: Of<query, block>,
>(
    io: choose_of_part::Buffers<
        bf16,
        S,
        PARTS,
        NTH,
        SHARE,
        CHOSEN,
        EXACT,
        BITS,
        LEAST,
        ROW,
        tokens,
        requests,
        pages,
        slots,
    >,
    asked: Scratch![i32; ROWS],
    parts: Scratch![i32; SMS + 1, PAIR],
    codes: Scratch![fp8_e4m3; ROWS, S.HEADS * S.WIDTH],
    folded: Scratch![f32; ROWS, S.HEADS],
    scores: Scratch![f32; ROWS, S.EACH * SHARE],
    places: Scratch![i32; ROWS, CHOSEN],
) {
    built(plan {
        ROWS_MAX: MOST,
        SPLIT: SPLIT,
        SMS: SMS,
    });
    built(score {
        HEADS: S.HEADS,
        WIDTH: S.WIDTH,
        EACH: S.EACH,
        SPLIT: SPLIT,
    });
    built(best { TOP_K: CHOSEN });
    built(query {
        num_heads: S.HEADS,
        head_dim: S.WIDTH,
        rope_dim: S.PAIRS + S.PAIRS,
        coarsen: AT_ONCE,
    });
    let counted = launch(
        [ROWS],
        rows {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            closed: &mut io.closed,
            counts: NULL,
            pages: NULL,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: S.BLOCK,
            columns: 0,
            each: S.EACH,
            parts: 1,
            part: 0,
            least: 0,
        },
    );
    let shared = launch(
        [ROWS],
        rows {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            closed: &mut asked,
            counts: &mut io.held,
            pages: &mut io.pages_of,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: S.BLOCK,
            columns: S.EACH * SHARE,
            each: S.EACH,
            parts: PARTS,
            part: NTH,
            least: 1,
        },
    )
    .after(counted);
    let planned = launch(
        [1],
        plan {
            batch_size: ROWS,
            next_n: 1,
            is_context_lens_2d: true,
            num_next_n_atoms: 1,
            context_lens: &asked as u32,
            schedule_metadata: &mut parts as u32,
        },
    )
    .after(shared);
    let turned = launch(
        [div_ceil(
            ROWS * S.HEADS * S.WIDTH,
            THREADS * LANES * AT_ONCE,
        )],
        query {
            positions: fields { ptr: &io.pos },
            q: fields {
                ptr: &io.q,
                stride0: S.HEADS * S.WIDTH,
                stride1: S.WIDTH,
            },
            cos_sin_cache: fields {
                ptr: &io.turns,
                stride0: S.PAIRS + S.PAIRS,
            },
            weights: fields {
                ptr: &io.weight,
                stride0: ROW,
            },
            q_fp8: fields {
                ptr: &mut codes,
                stride0: S.HEADS * S.WIDTH,
                stride1: S.WIDTH,
            },
            weights_out: fields {
                ptr: &mut folded,
                stride0: S.HEADS,
            },
            scale: bits(SCALE),
        },
    )
    .after(planned);
    let scored = launch(
        [SMS],
        score {
            batch_size: ROWS,
            logits_stride: S.EACH * SHARE,
            block_table_stride: SHARE,
            context_lens: &asked,
            logits: &mut scores,
            block_table: &io.pages_of,
            schedule_meta: &parts,
            tensor_map_q: tmap(both(codes), [S.WIDTH, 0]),
            tensor_map_kv: tmap(io.pool as fp8_e4m3, [S.WIDTH, S.EACH, POOL]),
            tensor_map_kv_scales: tmap(
                plus_bytes(shown_as(io.pool, f32), S.EACH * S.WIDTH),
                [S.EACH, POOL],
            ),
            tensor_map_weights: tmap(both(folded), [S.HEADS, 0]),
        },
    )
    .after(turned);
    let chosen = launch(
        [ROWS],
        best {
            input: &scores,
            output: &mut places,
            lengths: &io.held,
            num_rows: ROWS,
            top_k: CHOSEN,
            max_len: S.EACH * SHARE,
        },
    )
    .after(scored);
    let last = launch(
        [ROWS],
        named {
            choice: &places,
            scores: &scores,
            closed: &rows(io.closed, ROWS),
            out: &mut io.told,
            stride: S.EACH * SHARE,
            each: S.EACH,
            parts: PARTS,
            part: NTH,
            columns: CHOSEN,
        },
    )
    .after(chosen);
    in_ranges![];
    // A token's position is its place by the length of its request: the queries are turned by the
    // one, the closed blocks are counted by the other. What `once!` says of the closed blocks is
    // said here again, at the first launch of each layer, since the plan verifier looks there for
    // what the ports are counted by. Beside `once!`: nobody asks for them again. The first is said
    // at `shared`; the second speaks of what the launch before wrote too, and stands at `planned`,
    // the last that writes a word of it. Behind the part's tokens, what the scorer and its plan are
    // told: the part's own count, but 1 for a token in use that has none here, or the token behind
    // it is scored by its query (`v4_index_rows.cu`). The best 512 go by `held`. Part `i` begins at
    // token `parts[i][0]`, run `parts[i][1]` of `SPLIT` entries, a run that has a closed entry
    // (`ensures!` below); the pair behind the last part names no row.
    requires![at [counted, shared, planned, turned, scored, chosen, last]:
        ROWS <= MOST,
        PAGES == POOL,
    ];
    once![at counted: closed_rows::<S, tokens, requests>(io.closed, io.lens, io.starts)];
    once![at shared:
        part_counted::<S, PARTS, NTH, SHARE, tokens, requests>(io.held, io.lens, io.starts),
        part_asked::<S, PARTS, NTH, SHARE, tokens, requests>(asked, io.lens, io.starts),
        part_rows::<S, PARTS, NTH, SHARE, tokens, requests, pages>(io.held, io.pages_of, io.table, io.starts),
        forall |t < ROWS| 0 <= asked[t] && asked[t] <= S.EACH * SHARE,
        forall |t < tokens| 1 <= asked[t],
        forall |t < ROWS - tokens| asked[t + tokens] <= 0,
    ];
    once![at planned:
        forall |i < SMS + 1, t < ROWS| parts[i * PAIR] <= t && t <= parts[i * PAIR] && 1 <= parts[i * PAIR + 1] ==> SPLIT * parts[i * PAIR + 1] + 1 <= asked[t],
        forall |i < SMS + 1| 0 <= parts[i * PAIR] && parts[i * PAIR] <= ROWS && 0 <= parts[i * PAIR + 1],
        parts[SMS * PAIR] == ROWS,
        parts[SMS * PAIR + 1] == 0,
    ];
    requires![at turned:
        forall |t < tokens, r < requests| io.starts[r] <= t && t < io.starts[r + 1] ==> io.lens[r] - io.starts[r + 1] + t <= io.pos[t] && io.pos[t] <= io.lens[r] - io.starts[r + 1] + t,
        closed_rows::<S, tokens, requests>(io.closed, io.lens, io.starts),
        part_rows::<S, PARTS, NTH, SHARE, tokens, requests, pages>(io.held, io.pages_of, io.table, io.starts),
    ];
    choose_of_part([counted, shared], turned, scored, io);
}
