//! DeepSeek's latent attention with a request's keys in several parts, for a token of each request
//! and for steps in which a request has draft tokens: vLLM's own form for both.
use super::attention::shift;
use super::flash_split::{parts, FlashParts};
use crate::binaries::code::*;
use crate::picks::{LT_DSV2_MLA_UK, LT_DSV2_MLA_UV};
use crate::pools::{latent_scale_log2, LATENT_16};
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::latent::{attend_latent, cell_byte, PagedLatent};

/// The bits of the f32 by which the latent attention multiplies its scores before it takes powers
/// of two.
const LATENT_SCALE: u32 = latent_scale_log2(&LATENT_16).to_bits();

/// How the build cuts its work, and the words by which its code divides without a division
/// (`cutlass::FastDivmod`): a power of two `d` above 1 has the multiplier `MUL`, 2^31, and the
/// shift `log2(d) - 1`; 1 has 0 and 0.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_snake_case, reason = "a contract reads these as constants")]
pub struct LatentTiles {
    /// Rows of a tile, and its keys. A row of the step gives one row for each head.
    pub SIDE: usize,
    /// Threads that run as one.
    pub LANES: usize,
    /// Blocks of the attention: one for each core of the GPU. Any number gives the same values.
    pub CORES: usize,
    /// Tiles of keys and latents that vLLM counts on in the cache. It sets the order of the work
    /// alone.
    pub CACHED: usize,
    /// The multiplier of a power of two above 1.
    pub MUL: usize,
    /// The shift of `SIDE`.
    pub SIDE_SHIFT: usize,
    /// The shift of the positions of a page.
    pub PAGE_SHIFT: usize,
    /// The shift of the heads.
    pub HEADS_SHIFT: usize,
}

/// The largest scaled score up to which the builds for DeepSeek's latent attention are taken to be
/// right, for the reason at [`super::attention::MOST_SCORE`]: the size for which their error is
/// derived (`kernels/sm90-fa3/README.md`, "What the declaration asks of its inputs"). It goes by
/// the size of a head, so it holds for the build with a mask and for the one without.
pub const MOST_SCORE: u32 = 7_256;

/// The tiles of the build: 64 rows by 64 keys. `CACHED` is vLLM's 32 MiB over the 16 heads that
/// share a key, in tiles of 64 cells.
pub const TILES: LatentTiles = tiles(64, &LATENT_16);

const fn tiles(side: usize, s: &PagedLatent) -> LatentTiles {
    LatentTiles {
        SIDE: side,
        LANES: 32,
        CORES: 132,
        CACHED: (32 << 20) / s.HEADS / (side * s.CELL * 2),
        MUL: 1 << 31,
        SIDE_SHIFT: shift(side),
        PAGE_SHIFT: shift(s.PAGE),
        HEADS_SHIFT: shift(s.HEADS),
    }
}

/// How far behind a row's own position its tile can load, and one more. A tile has 64 rows, one for
/// each of the 16 heads of 4 rows of the step, so its last row can be 3 behind; and it loads its
/// keys up to the end of their tile, 63 more (`block.h`, `get_n_block_min_max`).
const FROM_THE_NEXT: usize = TILES.SIDE / LATENT_16.HEADS + TILES.SIDE - 1;
// A contract's row takes a number and no name of this file.
const _: () = assert!(FROM_THE_NEXT == 67);

/// What the first launch gives, which makes the schedule: the step's requests, the tile's rows as
/// vLLM passes them, and where the schedule goes. Which rows of a request are here, on how many
/// cores, and whether a row attends to its own past alone, each contract says itself.
#[part]
pub fn latent_prepare<
    const S: PagedLatent,
    const T: LatentTiles,
    const P: FlashParts,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lengths: Scratch![i32; REQS],
    splits: Scratch![i32; REQS],
    near: Scratch![i32; REQS],
    counter: Scratch![i32; 1],
) -> SlotSet {
    SlotSet {
        seqlen_q_static: ROWS,
        seqlen_k_static: S.MAX_LEN,
        seqlen_k_new_static: 0,
        cu_seqlens_q: &starts,
        cu_seqlens_k: NULL,
        cu_seqlens_k_new: NULL,
        seqused_k: &lens,
        leftpad_k_ptr: NULL,
        num_batch: REQS,
        num_head: 1,
        qhead_per_khead: S.HEADS,
        num_splits_static: P.SPLITS,
        blockm_divmod: fields {
            divisor: T.SIDE,
            multiplier: T.MUL,
            shift_right: T.SIDE_SHIFT,
        },
        blockn_divmod: fields {
            divisor: T.SIDE,
            multiplier: T.MUL,
            shift_right: T.SIDE_SHIFT,
        },
        tile_count_semaphore: &mut counter,
        prepare_seqlen_q_ptr: &mut lengths,
        num_splits_dynamic_ptr: &mut splits,
        varlen_batch_idx_ptr: NULL,
        num_nheads_in_l2_ptr: &mut near,
        enable_pdl: false,
        packgqa: true,
        max_kvblocks_in_l2: T.CACHED,
    }
}

/// What the attention itself gives: the step, the pages, the splits, the schedule. The features
/// that its build or these contracts leave off stand here too, with the numbers that vLLM passes
/// for them: new keys beside the cache, rotary tables, FP8 scales, a cap of the scores, sorted
/// requests, several GPUs. The pointers into the pool, and which rows of a request are here, each
/// contract says itself.
#[part]
pub fn latent_forward<
    const S: PagedLatent,
    const T: LatentTiles,
    const P: FlashParts,
    const SCALE_LOG2: u32,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    absorbed: Scratch![bf16; ROWS, S.HEADS * S.LATENT],
    mixed: Scratch![bf16; ROWS, S.HEADS * S.LATENT],
    q: In![bf16; n, S.HEADS * (S.NOPE + S.ROPE)],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lengths: Scratch![i32; REQS],
    splits: Scratch![i32; REQS],
    near: Scratch![i32; REQS],
    counter: Scratch![i32; 1],
    partial: Scratch![f32; P.SPLITS, S.HEADS, ROWS, S.LATENT],
    sums: Scratch![f32; P.SPLITS, S.HEADS, ROWS],
    lse: Unread![f32; S.HEADS, ROWS],
) -> SlotSet {
    SlotSet {
        params: fields {
            mainloop: fields {
                ptr_Q: &q + S.NOPE * size(bf16),
                shape_Q: fields {
                    0: ROWS,
                    1: S.ROPE,
                    2: S.HEADS,
                    3: 1,
                },
                stride_Q: fields {
                    0: S.HEADS * (S.NOPE + S.ROPE),
                    2: S.NOPE + S.ROPE,
                    3: 0,
                },
                shape_Q_packed: fields {
                    0: fields {
                        0: S.HEADS,
                        1: ROWS,
                    },
                    1: S.ROPE,
                    2: 1,
                    3: 1,
                },
                stride_Q_packed: fields {
                    0: fields {
                        0: S.NOPE + S.ROPE,
                        1: S.HEADS * (S.NOPE + S.ROPE),
                    },
                    2: S.HEADS * (S.NOPE + S.ROPE),
                    3: 0,
                },
                shape_K: fields {
                    0: S.PAGE,
                    1: S.ROPE,
                    2: 1,
                    3: PAGES,
                },
                stride_K: fields {
                    0: S.CELL,
                    2: S.CELL,
                    3: S.PAGE_BYTES / size(bf16),
                },
                headdim_v: S.LATENT,
                stride_V: fields {
                    0: S.CELL,
                    2: S.CELL,
                    3: S.PAGE_BYTES / size(bf16),
                },
                shape_K_new: fields {
                    3: REQS,
                    0: 0,
                    1: S.ROPE,
                    2: 1,
                },
                ptr_Qv: &absorbed,
                stride_Qv: fields {
                    0: S.HEADS * S.LATENT,
                    2: S.LATENT,
                    3: 0,
                },
                shape_Qv_packed: fields {
                    0: fields {
                        0: S.HEADS,
                        1: ROWS,
                    },
                    1: S.LATENT,
                    2: 1,
                    3: 1,
                },
                stride_Qv_packed: fields {
                    0: fields {
                        0: S.LATENT,
                        1: S.HEADS * S.LATENT,
                    },
                    2: S.HEADS * S.LATENT,
                    3: 0,
                },
                ptr_pagetable: &table,
                shape_pagetable: fields {
                    0: REQS,
                    1: S.TABLE_ROW,
                },
                stride_pagetable: fields { 0: S.TABLE_ROW },
                page_size_divmod: fields {
                    divisor: S.PAGE,
                    multiplier: T.MUL,
                    shift_right: T.PAGE_SHIFT,
                },
                qhead_per_khead_divmod: fields {
                    divisor: S.HEADS,
                    multiplier: T.MUL,
                    shift_right: T.HEADS_SHIFT,
                },
                softmax_scale_log2: bits(SCALE_LOG2),
                window_size_left: S.MAX_LEN - 1,
                window_size_right: 0,
                num_splits: P.SPLITS,
                cu_seqlens_q: &starts,
                seqused_k: &lens,
                cp_world_size: 1,
                cp_rank: 0,
                ptr_K_new: NULL,
                stride_K_new: fields { 0: 0, 2: 0, 3: 0 },
                ptr_V_new: NULL,
                stride_V_new: fields { 0: 0, 2: 0, 3: 0 },
                ptr_rotary_cos: NULL,
                shape_rotary: fields { 0: S.MAX_LEN, 1: 0 },
                stride_rotary_cos: fields { 0: 0 },
                ptr_rotary_sin: NULL,
                stride_rotary_sin: fields { 0: 0 },
                is_rotary_interleaved: false,
                blockN_per_page_size_divmod: fields {
                    divisor: 1,
                    multiplier: 0,
                    shift_right: 0,
                },
                ptr_q_descale: NULL,
                ptr_k_descale: NULL,
                ptr_v_descale: NULL,
                stride_q_descale: fields { 0: 0, 1: 0 },
                stride_k_descale: fields { 0: 0, 1: 0 },
                stride_v_descale: fields { 0: 0, 1: 0 },
                softcap_val: bits(0),
                kv_batch_idx: NULL,
                cu_seqlens_k: NULL,
                cu_seqlens_k_new: NULL,
                leftpad_k: NULL,
                seqlens_rotary: NULL,
                ptr_S_aux: NULL,
                cp_tot_seqused_k: NULL,
            },
            epilogue: fields {
                ptr_O: &mut mixed,
                shape_O: fields {
                    0: ROWS,
                    1: S.LATENT,
                    2: S.HEADS,
                    3: 1,
                    4: P.SPLITS,
                },
                stride_O: fields {
                    0: S.HEADS * S.LATENT,
                    2: S.LATENT,
                    3: 0,
                    4: 0,
                },
                shape_O_packed: fields {
                    0: fields {
                        0: S.HEADS,
                        1: ROWS,
                    },
                    1: S.LATENT,
                    2: 1,
                    3: 1,
                    4: P.SPLITS,
                },
                stride_O_packed: fields {
                    0: fields {
                        0: S.LATENT,
                        1: S.HEADS * S.LATENT,
                    },
                    2: S.HEADS * S.LATENT,
                    3: 0,
                    4: 0,
                },
                ptr_O_partial: &mut partial,
                stride_O_partial: fields {
                    0: S.LATENT,
                    2: ROWS * S.LATENT,
                    3: 0,
                    4: S.HEADS * ROWS * S.LATENT,
                },
                stride_O_partial_packed: fields {
                    0: fields {
                        0: ROWS * S.LATENT,
                        1: S.LATENT,
                    },
                    2: S.HEADS * ROWS * S.LATENT,
                    3: 0,
                    4: S.HEADS * ROWS * S.LATENT,
                },
                ptr_LSE: &mut lse,
                stride_LSE: fields {
                    1: ROWS,
                    2: 0,
                    3: 0,
                },
                shape_LSE_packed: fields {
                    0: fields {
                        0: S.HEADS,
                        1: ROWS,
                    },
                    1: 1,
                    2: 1,
                    3: P.SPLITS,
                },
                stride_LSE_packed: fields {
                    0: fields { 0: ROWS },
                    1: S.HEADS * ROWS,
                    2: 0,
                    3: 0,
                },
                ptr_LSE_partial: &mut sums,
                stride_LSE_partial: fields {
                    1: ROWS,
                    3: S.HEADS * ROWS,
                    2: 0,
                },
                stride_LSE_partial_packed: fields {
                    0: fields { 0: ROWS },
                    1: S.HEADS * ROWS,
                    3: S.HEADS * ROWS,
                    2: 0,
                },
                qhead_per_khead_divmod: fields {
                    divisor: S.HEADS,
                    multiplier: T.MUL,
                    shift_right: T.HEADS_SHIFT,
                },
                cu_seqlens: starts,
            },
            hw_info: fields {
                sm_count: T.CORES,
                device_id: 0,
                max_active_clusters: 0,
                cluster_shape: fields { x: 0, y: 0, z: 0 },
                cluster_shape_fallback: fields { x: 0, y: 0, z: 0 },
            },
            scheduler: fields {
                num_head: 1,
                num_batch: REQS,
                qhead_per_khead: S.HEADS,
                seqlen: ROWS,
                head_divmod: fields {
                    divisor: 1,
                    multiplier: 0,
                    shift_right: 0,
                },
                nsplits_divmod: fields {
                    divisor: P.SPLITS,
                    multiplier: T.MUL,
                    shift_right: P.SPLITS_SHIFT,
                },
                tile_count_semaphore: both(counter),
                cu_seqlens: starts,
                num_splits_dynamic_ptr: &splits,
                prepare_seqlen_q_ptr: &lengths,
                num_nheads_in_l2_ptr: &near,
                varlen_batch_idx_ptr: NULL,
            },
        },
    }
}

/// What the launch gives that joins the splits.
#[part]
pub fn latent_join<
    const S: PagedLatent,
    const T: LatentTiles,
    const P: FlashParts,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    mixed: Scratch![bf16; ROWS, S.HEADS * S.LATENT],
    starts: In![i32; REQS + 1],
    lengths: Scratch![i32; REQS],
    splits: Scratch![i32; REQS],
    counter: Scratch![i32; 1],
    partial: Scratch![f32; P.SPLITS, S.HEADS, ROWS, S.LATENT],
    sums: Scratch![f32; P.SPLITS, S.HEADS, ROWS],
    lse: Unread![f32; S.HEADS, ROWS],
) -> SlotSet {
    SlotSet {
        params: fields {
            b: REQS,
            ptr_O_partial: &partial,
            shape_O_partial: fields {
                0: ROWS,
                1: S.LATENT,
                2: P.SPLITS,
                3: S.HEADS,
                4: 1,
            },
            stride_O_partial: fields {
                0: S.LATENT,
                2: S.HEADS * ROWS * S.LATENT,
                3: ROWS * S.LATENT,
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
            ptr_O: both(mixed),
            stride_O: fields {
                0: S.HEADS * S.LATENT,
                2: S.LATENT,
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
            num_splits_dynamic_ptr: &splits,
            varlen_batch_idx_ptr: NULL,
            semaphore_to_reset: &mut counter,
            scheduler_params: fields {
                b: REQS,
                num_heads: S.HEADS,
                num_heads_kv: 1,
                pack_gqa: true,
                cu_seqlens_q: starts,
                prepare_seqlen_q_ptr: &lengths,
                algo: P.BY_REQUEST,
            },
        },
    }
}

/// The parts of a step of 1 row and 1 request. Each of the constants below is the same for its own
/// number of rows, with as many requests.
pub const ONE: FlashParts = parts(1, 1, LATENT_16.HEADS);
/// Those of 2 rows.
pub const TWO: FlashParts = parts(2, 2, LATENT_16.HEADS);
/// Those of 4 rows.
pub const FOUR: FlashParts = parts(4, 4, LATENT_16.HEADS);
/// Those of 16 rows.
pub const SIXTEEN: FlashParts = parts(16, 16, LATENT_16.HEADS);
/// Those of 3 rows.
pub const THREE: FlashParts = parts(3, 3, LATENT_16.HEADS);
/// Those of 24 rows.
pub const TWENTY_FOUR: FlashParts = parts(24, 24, LATENT_16.HEADS);
/// Those of 8 rows.
pub const EIGHT: FlashParts = parts(8, 8, LATENT_16.HEADS);
/// Those of 32 rows.
pub const MANY: FlashParts = parts(32, 32, LATENT_16.HEADS);

/// Those of 2 rows of one request: its last token and a draft token.
pub const DRAFTS_2: FlashParts = parts(2, 1, LATENT_16.HEADS);
/// Those of 4 rows of up to 3 requests, with draft tokens among them.
pub const DRAFTS_4: FlashParts = parts(4, 3, LATENT_16.HEADS);
/// Those of 8 rows of up to 7 requests, with draft tokens among them.
pub const DRAFTS_8: FlashParts = parts(8, 7, LATENT_16.HEADS);
/// Those of 16 rows of up to 15 requests, with draft tokens among them.
pub const DRAFTS_16: FlashParts = parts(16, 15, LATENT_16.HEADS);
/// Those of 24 rows of up to 23 requests, with draft tokens among them.
pub const DRAFTS_24: FlashParts = parts(24, 23, LATENT_16.HEADS);
/// Those of 32 rows of up to 31 requests, with draft tokens among them.
pub const DRAFTS_32: FlashParts = parts(32, 31, LATENT_16.HEADS);
/// Those of 48 rows of up to 32 requests, with draft tokens among them.
pub const DRAFTS_48: FlashParts = parts(48, 32, LATENT_16.HEADS);
/// Those of 64 rows of up to 32 requests, with draft tokens among them.
pub const DRAFTS_64: FlashParts = parts(64, 32, LATENT_16.HEADS);
/// Those of 96 rows of up to 32 requests, with draft tokens among them.
pub const DRAFTS_96: FlashParts = parts(96, 32, LATENT_16.HEADS);
/// Those of 128 rows of up to 32 requests, with draft tokens among them.
pub const DRAFTS_128: FlashParts = parts(128, 32, LATENT_16.HEADS);

/// Five launches: a schedule, the key weight onto the query, the attention with a request's keys in
/// up to 32 parts, the join of the parts, and the value weight onto the result. `keys` multiplies
/// each query head's first `NOPE` values by that head's key rows of the weight, `values` each
/// head's result by its value rows: both are one library product for all heads, `HEADS` in one
/// call, whose distances are the build's (`*_STEP` from head to head, `*_ROW` from row to row). The
/// attention takes the query's two halves apart, so nothing joins them: `absorbed` meets the
/// latents, the turned values meet the keys, and one softmax goes over the sum of both scores. All
/// heads share one set of keys, so in one part a single core reads a request's whole text, however
/// long; in parts, up to 32 cores read it.
///
/// The queries, the results and the schedule count tokens from the table of the tokens' starts; the
/// page table and the lengths go by request.
///
/// A tile loads whole tiles of keys and latents, those past a token's own position too, and masks
/// them; none past the request's length. A masked latent is multiplied by the weight 0, so it must
/// be finite; a masked key meets no weight. A request without tokens in the step has no tile,
/// wherever it stands.
///
/// Rows of the class past the live ones belong to no request: the attention writes none of them,
/// and `values` multiplies what the scratch held there. Those results mean nothing, and no live
/// token's result depends on them. `lse` is each token's logarithm of the sum of its weights, head
/// by head, which nothing reads.
///
/// Of each `LANES` threads of `prepare` the last serves no request: its builds of 32 and of 64
/// threads take up to 31 and 62. The bytes from the queries, the starts and the result count in 32
/// bits and those from the pool in 64 (`index64` in the build's spec).
///
/// The error of the builds is derived for scaled scores up to [`MOST_SCORE`].
///
/// `prepare` writes for each request how many parts it has, from the work of the whole step: one
/// for a text of one tile of keys. The attention writes the latents of a request with one part
/// itself; of the others it leaves in scratch each part's mean and the logarithm of the sum of its
/// weights. The join puts these together and leaves the tokens of a request with one part as they
/// are, so it is given `mixed` as something that it reads too. It also sets the counter of tiles
/// back to 0, first of all, whatever number of parts there is. A part without keys has the
/// logarithm minus infinity, and the join does not take its values, which nothing wrote.
///
/// **One schedule a step**, as vLLM has it: `prepare` runs once in a step, in front of the first
/// layer (`once!` below), and each layer rests on what it wrote, whatever number of parts from 1 to
/// 32 a request has there. The join leaves the counter at 0 for the next layer.
///
/// **Where a variant says `PIECES: false` the build has no causal mask**, as vLLM's for such a
/// step: each token sees every cached position of its request, right only because it is the last
/// one. So the contract asks that `starts` counts up by one for each live token. A step with two
/// tokens of one request, or with a request without a token before one that has a token, is refused
/// by that before anything runs, never answered wrongly. The build with the mask would be right
/// too, and is slower.
///
/// **`PIECES: true` is for steps with several tokens of a request**, its last one and its draft
/// tokens: a request may have any number of tokens, none among them, and the build has the mask. In
/// one part a single core would read a request's whole text for its few tokens, and the step would
/// wait for it.
///
/// **`PARTS_PER_CORE` parts of a step's work are made for each core:** `prepare` is told so many
/// times the card's cores, which changes the parts' number and length alone. It gives each part a
/// tenth more than an even share and rounds up. With one part a core, as vLLM has it, steps of some
/// 20 requests with draft tokens get 136 to 140 parts for 132 cores by that, and the last few run
/// alone after all others. Steps of 96 and 128 rows have two, half as long.
///
/// The parts take `SPLITS * HEADS * LATENT` numbers of 4 bytes a token, one megabyte: that is why a
/// step of 512 tokens has one part.
///
/// The join's build takes tiles of `JOIN_ROWS` rows by `JOIN_VALUES` values, so its grid has a
/// second number, one for each tile of a latent. Of up to 2 requests it finds the request by the
/// third.
#[kernel_contract(
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_FULL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: ONE, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: false, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_FULL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: TWO, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: false, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_FULL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: EIGHT, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: false, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_FULL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: MANY, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: false, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_FULL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: FOUR, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: false, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_FULL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: SIXTEEN, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: false, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_FULL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: TWENTY_FOUR, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: false, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_FULL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: THREE, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: false, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_2, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_4, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_8, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_16, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_24, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W1, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_32, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_48, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_64, PARTS_PER_CORE: 1, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_96, PARTS_PER_CORE: 2, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
    { keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: DRAFTS_128, PARTS_PER_CORE: 2, SCALE_LOG2: LATENT_SCALE, PIECES: true, BEHIND: 67, on: UNSERVED },
)]
pub fn latent_split<
    const S: PagedLatent,
    const T: LatentTiles,
    const P: FlashParts,
    const PARTS_PER_CORE: usize,
    const SCALE_LOG2: u32,
    const PIECES: bool,
    const BEHIND: usize,
    keys: Each<ROWS>,
    values: Each<ROWS>,
    KEYS_WORKSPACE_MAX: Of<keys, WORKSPACE_MAX>,
    VALUES_WORKSPACE_MAX: Of<values, WORKSPACE_MAX>,
    PREPARE_THREADS: Of<prepare, block>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_latent::Buffers<bf16, S, tokens, requests, pages, slots>,
    absorbed: Scratch![bf16; ROWS, S.HEADS * S.LATENT],
    mixed: Scratch![bf16; ROWS, S.HEADS * S.LATENT],
    lengths: Scratch![i32; REQS],
    splits: Scratch![i32; REQS],
    near: Scratch![i32; REQS],
    counter: Scratch![i32; 1],
    partial: Scratch![f32; P.SPLITS, S.HEADS, ROWS, S.LATENT],
    sums: Scratch![f32; P.SPLITS, S.HEADS, ROWS],
    lse: Unread![f32; S.HEADS, ROWS],
    keys_space: Scratch![f32; KEYS_WORKSPACE_MAX / size(f32)],
    values_space: Scratch![f32; VALUES_WORKSPACE_MAX / size(f32)],
) {
    built(keys {
        K: S.NOPE,
        N: S.LATENT,
        WEIGHT_TRANSPOSED: 0,
        BATCH: S.HEADS,
        W_STEP: (S.NOPE + S.VALUE) * S.LATENT,
        X_STEP: S.NOPE + S.ROPE,
        X_ROW: S.HEADS * (S.NOPE + S.ROPE),
        D_STEP: S.LATENT,
        D_ROW: S.HEADS * S.LATENT,
    });
    built(values {
        K: S.LATENT,
        N: S.VALUE,
        BATCH: S.HEADS,
        W_STEP: (S.NOPE + S.VALUE) * S.LATENT,
        X_STEP: S.LATENT,
        X_ROW: S.HEADS * S.LATENT,
        D_STEP: S.VALUE,
        D_ROW: S.HEADS * S.VALUE,
    });
    let planned = launch(
        [1],
        prepare {
            seqused_q: NULL,
            num_sm: T.CORES * PARTS_PER_CORE,
            is_causal: PIECES,
            ..latent_prepare::<S, T, P, tokens, requests>(
                io.lens, io.starts, lengths, splits, near, counter,
            )
        },
    );
    let turned = call(keys {
        weight: &flat(io.w, ROWS),
        x: &io.q,
        d: &mut absorbed,
        rows: ROWS,
        workspace: keys_space,
        workspace_bytes: KEYS_WORKSPACE_MAX,
    })
    .after(planned);
    let attended = launch(
        [T.CORES],
        attend {
            params: fields {
                mainloop: fields {
                    ptr_K: io.pool + S.LATENT * size(bf16),
                    ptr_V: io.pool,
                    seqused_q: NULL,
                },
                epilogue: fields { seqused: NULL },
                scheduler: fields { seqused: NULL },
            },
            ..latent_forward::<S, T, P, SCALE_LOG2, tokens, requests, pages, slots>(
                absorbed, mixed, io.q, io.table, io.lens, io.starts, lengths, splits, near,
                counter, partial, sums, lse,
            )
        },
    )
    .after(turned);
    let joined = launch(
        [
            div_ceil(ROWS * S.HEADS, P.JOIN_ROWS) + P.BY_REQUEST * REQS,
            div_ceil(S.LATENT, P.JOIN_VALUES),
            P.LAYERS,
        ],
        join {
            params: fields {
                seqused: NULL,
                scheduler_params: fields { seqused_q: NULL },
            },
            ..latent_join::<S, T, P, tokens, requests>(
                mixed, io.starts, lengths, splits, counter, partial, sums, lse,
            )
        },
    )
    .after(attended);
    let valued = call(values {
        weight: &flat(io.w, ROWS) + S.NOPE * S.LATENT * size(bf16),
        x: &mixed,
        d: &mut io.out,
        rows: ROWS,
        workspace: values_space,
        workspace_bytes: VALUES_WORKSPACE_MAX,
    })
    .after(joined);
    // The schedule is the same for every layer, so the first makes it and all take it. What it
    // wrote is asked of each request that the launch has room for, live or not: the kernels read
    // all of them. A request that is not live has no token, so its length is 0. There is one head
    // of keys, so none are taken together.
    once![at planned:
        counter[0] == 0,
        forall |r < REQS| lengths[r] == S.HEADS * io.starts[r + 1] - S.HEADS * io.starts[r],
        forall |r < REQS| 1 <= splits[r] && splits[r] <= P.SPLITS,
        forall |r < REQS| near[r] == 1,
    ];
    // The keys and latents find their page by the table, so its range holds from the start, though
    // the first launch is not given it.
    requires![at planned:
        REQS <= slots,
        slots <= S.MAX_SLOTS,
        forall |x < slots * S.TABLE_ROW| 0 <= io.table[x] && io.table[x] < pages,
    ];
    if PIECES {
        let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
        masked![
            io.pool[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.LATENT, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1]
                && last(t, r) < j && j < last(t, r) + BEHIND && j < io.lens[r]
        ];
    } else {
        requires![at [planned, turned, attended, joined, valued]:
            // Token `t` is request `t`'s, and no request has another. So there are no more tokens
            // than requests, whose table is read below by the token.
            ROWS <= REQS,
        ];
        requires![at [planned, attended, joined]:
            forall |t < tokens + 1| t <= io.starts[t] && io.starts[t] <= t,
        ];
    }
    requires![at [planned, turned, attended, joined, valued]:
        // `P` is made for one number of tokens, and for so many requests.
        ROWS == P.ROWS,
        P.LEAST <= REQS,
        REQS <= P.MOST,
        REQS + PREPARE_THREADS / T.LANES <= PREPARE_THREADS,
        PAGES <= S.MAX_PAGES,
    ];
    in_ranges![];
    attend_latent(
        [planned, attended, joined],
        [planned, attended],
        [attended],
        io,
    );
}
