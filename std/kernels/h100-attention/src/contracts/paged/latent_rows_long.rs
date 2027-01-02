//! DeepSeek's latent attention for a step with prompts in pieces, each request by the form that
//! vLLM takes for it: one with more than `OVER` rows in the step by its compute friendly form,
//! which multiplies the cached latents out to the keys and values of every head first, all others
//! in the packed form of [`super::latent_split`].
use super::flash_split::{parts, FlashParts};
use super::latent_split::{latent_forward, latent_join, latent_prepare, LatentTiles, TILES};
use crate::binaries::code::*;
use crate::picks::{LT_DSV2_MLA_UK, LT_DSV2_MLA_UV};
use crate::pools::{latent_scale_log2, LATENT_16};
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::latent::{attend_latent, cell_byte, PagedLatent};

/// The bits of the f32 by which the latent attention multiplies its scores before it takes powers
/// of two.
const LATENT_SCALE: u32 = latent_scale_log2(&LATENT_16).to_bits();

/// What FlashAttention-3 passes for the features that its build for keys of 192 leaves off, as its
/// host code does.
#[part]
pub fn unpacked_off<const S: PagedLatent>() -> SlotSet {
    SlotSet {
        params: fields {
            mainloop: fields {
                ptr_K_new: NULL,
                shape_K_new: fields {
                    0: 0,
                    1: S.NOPE + S.ROPE,
                    2: S.HEADS,
                    3: 1,
                },
                stride_K_new: fields { 0: 0, 2: 0, 3: 0 },
                ptr_V_new: NULL,
                stride_V_new: fields { 0: 0, 2: 0, 3: 0 },
                ptr_Qv: NULL,
                stride_Qv: fields { 0: 0, 2: 0, 3: 0 },
                shape_Qv_packed: fields {
                    0: 0,
                    1: 0,
                    2: 0,
                    3: 0,
                },
                stride_Qv_packed: fields { 0: 0, 2: 0, 3: 0 },
                ptr_rotary_cos: NULL,
                shape_rotary: fields { 0: S.MAX_LEN, 1: 0 },
                stride_rotary_cos: fields { 0: 0 },
                ptr_rotary_sin: NULL,
                stride_rotary_sin: fields { 0: 0 },
                is_rotary_interleaved: false,
                ptr_pagetable: NULL,
                shape_pagetable: fields { 0: 0, 1: 0 },
                stride_pagetable: fields { 0: 0 },
                page_size_divmod: fields {
                    divisor: 1,
                    multiplier: 0,
                    shift_right: 0,
                },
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
                cu_seqlens_k_new: NULL,
                leftpad_k: NULL,
                seqlens_rotary: NULL,
                ptr_S_aux: NULL,
                cp_tot_seqused_k: NULL,
            },
            epilogue: fields {
                ptr_O_partial: NULL,
                stride_O_partial: fields {
                    0: 0,
                    2: 0,
                    3: 0,
                    4: 0,
                },
                stride_O_partial_packed: fields {
                    0: 0,
                    2: 0,
                    3: 0,
                    4: 0,
                },
                ptr_LSE_partial: NULL,
                stride_LSE_partial: fields { 1: 0, 2: 0, 3: 0 },
                stride_LSE_partial_packed: fields { 1: 0, 2: 0, 3: 0 },
            },
            hw_info: fields {
                device_id: 0,
                max_active_clusters: 0,
                cluster_shape: fields { x: 0, y: 0, z: 0 },
                cluster_shape_fallback: fields { x: 0, y: 0, z: 0 },
            },
            scheduler: fields {
                varlen_batch_idx_ptr: NULL,
            },
        },
    }
}

/// What the experts' product was compiled for that multiplies the latents out here: bf16 without
/// scales or bias, blocks of `BLOCK` lanes, the lanes by a list.
#[part]
pub fn up_build<const BLOCK: usize>() -> BuildSet {
    BuildSet {
        group_n: 0,
        group_k: 0,
        HAS_BIAS: 0,
        SWAP_AB: 0,
        USE_TD: 0,
        naive_block_assignment: 0,
        BLOCK_SIZE_M: BLOCK,
        per_channel_quant: 0,
        use_fp8_w8a8: 0,
        use_int8_w8a16: 0,
        use_int8_w8a8: 0,
        stride_ak: 1,
        stride_bk: 1,
        stride_cn: 1,
        compute_type: "bf16",
    }
}

/// The sizes of that product, from `K` to `N` numbers for `ROOM` lanes, a lane a row. It has one
/// matrix, so its strides are in elements of that one; those of the scales, which bf16 has none of,
/// are 0.
#[part]
pub fn up_sizes<const K: usize, const N: usize, const ROOM: usize>() -> SlotSet {
    SlotSet {
        N,
        K,
        EM: ROOM,
        num_valid_tokens: ROOM,
        stride_am: K,
        stride_be: N * K,
        stride_bn: K,
        stride_cm: N,
        stride_asm: 0,
        stride_ask: 0,
        stride_bse: 0,
        stride_bsk: 0,
        stride_bsn: 0,
        stride_bbe: 0,
        stride_bbn: 0,
    }
}

/// Those of a step of `rows` rows with prompts in pieces. The parts take 32 KB for each part and
/// row, so there are as many as one gigabyte holds, 32 at the most.
const fn prompts(rows: usize) -> FlashParts {
    let splits = if rows <= 1024 {
        32
    } else if rows <= 2048 {
        16
    } else if rows <= 4096 {
        8
    } else if rows <= 8192 {
        4
    } else {
        2
    };
    FlashParts {
        SPLITS: splits,
        SPLITS_SHIFT: super::attention::shift(splits),
        ..parts(rows, 32, LATENT_16.HEADS)
    }
}
/// 256 rows.
pub const PROMPTS_256: FlashParts = prompts(256);
/// 512 rows.
pub const PROMPTS_512: FlashParts = prompts(512);
/// 768 rows.
pub const PROMPTS_768: FlashParts = prompts(768);
/// 1,024 rows.
pub const PROMPTS_1024: FlashParts = prompts(1024);
/// 1,536 rows.
pub const PROMPTS_1536: FlashParts = prompts(1536);
/// 2,048 rows.
pub const PROMPTS_2048: FlashParts = prompts(2048);
/// 4,096 rows.
pub const PROMPTS_4096: FlashParts = prompts(4096);
/// 8,192 rows.
pub const PROMPTS_8192: FlashParts = prompts(8192);
/// 16,384 rows.
pub const PROMPTS_16384: FlashParts = prompts(16_384);

/// Eleven launches. `sides` says for each request which way it goes, and lays the keys of the
/// unpacked ones side by side while there is room for them; what finds none stays packed, so
/// nothing is asked of the step. Then the five of [`super::latent_split::latent_split`] with the
/// mask, told by `seqused_q` to leave the unpacked requests out. Then `gather`, the cached latents
/// and the turned part of the keys; `up`, vLLM's experts' product with one matrix for one expert,
/// since it leaves out the tiles without keys, where the library's product would compute them;
/// `nope`, the rest of the keys; and the attention over keys of 192 and values of 128, which writes
/// the rows of these requests behind the packed launch.
///
/// `BEHIND`, how far behind its own last key a row may read keys that get the weight 0, is of the
/// attention with the larger tiles: 128 rows and 128 keys each, 128 + 128 - 1. The packed one has
/// 64 of each and four threads to a row: 67.
#[kernel_contract(
    { sides: LATENT_SIDES_T128, gather: LATENT_GATHER_P16, up: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, nope: LATENT_KEYS_D192, long: FA3_FWD_HD192_VD128_BF16_CAUSAL, keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: PROMPTS_256, BEHIND: 255, SCALE_LOG2: LATENT_SCALE, OVER: 512, ROOM: 40_960, TILE: 128, NEAR: 409, SIDE: 128, SIDE_SHIFT: 6, on: UNSERVED },
    { sides: LATENT_SIDES_T128, gather: LATENT_GATHER_P16, up: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, nope: LATENT_KEYS_D192, long: FA3_FWD_HD192_VD128_BF16_CAUSAL, keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: PROMPTS_512, BEHIND: 255, SCALE_LOG2: LATENT_SCALE, OVER: 512, ROOM: 40_960, TILE: 128, NEAR: 409, SIDE: 128, SIDE_SHIFT: 6, on: UNSERVED },
    { sides: LATENT_SIDES_T128, gather: LATENT_GATHER_P16, up: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, nope: LATENT_KEYS_D192, long: FA3_FWD_HD192_VD128_BF16_CAUSAL, keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: PROMPTS_768, BEHIND: 255, SCALE_LOG2: LATENT_SCALE, OVER: 512, ROOM: 40_960, TILE: 128, NEAR: 409, SIDE: 128, SIDE_SHIFT: 6, on: UNSERVED },
    { sides: LATENT_SIDES_T128, gather: LATENT_GATHER_P16, up: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, nope: LATENT_KEYS_D192, long: FA3_FWD_HD192_VD128_BF16_CAUSAL, keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: PROMPTS_1024, BEHIND: 255, SCALE_LOG2: LATENT_SCALE, OVER: 512, ROOM: 40_960, TILE: 128, NEAR: 409, SIDE: 128, SIDE_SHIFT: 6, on: UNSERVED },
    { sides: LATENT_SIDES_T128, gather: LATENT_GATHER_P16, up: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, nope: LATENT_KEYS_D192, long: FA3_FWD_HD192_VD128_BF16_CAUSAL, keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: PROMPTS_1536, BEHIND: 255, SCALE_LOG2: LATENT_SCALE, OVER: 512, ROOM: 40_960, TILE: 128, NEAR: 409, SIDE: 128, SIDE_SHIFT: 6, on: UNSERVED },
    { sides: LATENT_SIDES_T128, gather: LATENT_GATHER_P16, up: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, nope: LATENT_KEYS_D192, long: FA3_FWD_HD192_VD128_BF16_CAUSAL, keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: PROMPTS_2048, BEHIND: 255, SCALE_LOG2: LATENT_SCALE, OVER: 512, ROOM: 40_960, TILE: 128, NEAR: 409, SIDE: 128, SIDE_SHIFT: 6, on: UNSERVED },
    { sides: LATENT_SIDES_T128, gather: LATENT_GATHER_P16, up: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, nope: LATENT_KEYS_D192, long: FA3_FWD_HD192_VD128_BF16_CAUSAL, keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: PROMPTS_4096, BEHIND: 255, SCALE_LOG2: LATENT_SCALE, OVER: 512, ROOM: 40_960, TILE: 128, NEAR: 409, SIDE: 128, SIDE_SHIFT: 6, on: UNSERVED },
    { sides: LATENT_SIDES_T128, gather: LATENT_GATHER_P16, up: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, nope: LATENT_KEYS_D192, long: FA3_FWD_HD192_VD128_BF16_CAUSAL, keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: PROMPTS_8192, BEHIND: 255, SCALE_LOG2: LATENT_SCALE, OVER: 512, ROOM: 40_960, TILE: 128, NEAR: 409, SIDE: 128, SIDE_SHIFT: 6, on: UNSERVED },
    { sides: LATENT_SIDES_T128, gather: LATENT_GATHER_P16, up: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, nope: LATENT_KEYS_D192, long: FA3_FWD_HD192_VD128_BF16_CAUSAL, keys: each LT_DSV2_MLA_UK, prepare: FA3_PREPARE_VARLEN_W2, attend: FA3_FWD_HD64_VD512_BF16_PAGED_SPLIT_CAUSAL, join: FA3_COMBINE_BF16_K128_S32, values: each LT_DSV2_MLA_UV, S: LATENT_16, T: TILES, P: PROMPTS_16384, BEHIND: 255, SCALE_LOG2: LATENT_SCALE, OVER: 512, ROOM: 40_960, TILE: 128, NEAR: 409, SIDE: 128, SIDE_SHIFT: 6, on: UNSERVED },
)]
pub fn latent_rows_long<
    const S: PagedLatent,
    const T: LatentTiles,
    const P: FlashParts,
    const BEHIND: usize,
    const SCALE_LOG2: u32,
    const OVER: usize,
    const ROOM: usize,
    const TILE: usize,
    const NEAR: usize,
    const SIDE: usize,
    const SIDE_SHIFT: usize,
    keys: Each<ROWS>,
    values: Each<ROWS>,
    KEYS_WORKSPACE_MAX: Of<keys, WORKSPACE_MAX>,
    VALUES_WORKSPACE_MAX: Of<values, WORKSPACE_MAX>,
    SIDES_THREADS: Of<sides, block>,
    UP_BLOCK_SIZE_N: Of<up, BLOCK_SIZE_N>,
    PREPARE_THREADS: Of<prepare, block>,
    rows: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_latent::Buffers<bf16, S, rows, requests, pages, slots>,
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
    packed: Scratch![i32; REQS],
    unpacked: Scratch![i32; REQS],
    ends: Scratch![i32; REQS + 1],
    used: Scratch![i32; REQS],
    filled: Scratch![i32; 1],
    lanes: Scratch![i32; ROOM],
    expert: Scratch![i32; ROOM / TILE],
    weight: Scratch![f32; ROOM],
    latent: Scratch![bf16; ROOM, S.LATENT],
    halves: Scratch![bf16; ROOM, S.HEADS * (S.NOPE + S.VALUE)],
    key: Scratch![bf16; ROOM, S.HEADS * (S.NOPE + S.ROPE)],
    lengths2: Scratch![i32; REQS],
    splits2: Unread![i32; REQS],
    near2: Scratch![i32; REQS],
    counter2: Scratch![i32; 1],
    lse2: Unread![f32; S.HEADS, ROWS],
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.pool[cell_byte(bf16, S, io.table, r, p, i, el)][t < rows, j < S.MAX_LEN, el < S.LATENT, r < requests, (p, i) = split(j, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && last(t, r) < j && j < last(t, r) + BEHIND && j < io.lens[r]
    ];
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
    built(sides { CORAL_TILE: TILE });
    let sided = launch(
        [1 + ROOM / SIDES_THREADS],
        sides {
            starts: &io.starts,
            lens: &io.lens,
            packed: &mut packed,
            unpacked: &mut unpacked,
            ends: &mut ends,
            keys: &mut used,
            filled: &mut filled,
            order: &mut lanes,
            expert: &mut expert,
            weight: &mut weight,
            requests: REQS,
            over: OVER,
            room: ROOM,
        },
    );
    let planned = launch(
        [1],
        prepare {
            seqused_q: &packed,
            num_sm: T.CORES,
            is_causal: true,
            ..latent_prepare::<S, T, P, rows, requests>(
                io.lens, io.starts, lengths, splits, near, counter,
            )
        },
    )
    .after(sided);
    let turned = call(keys {
        weight: &flat(io.w, ROWS),
        x: &io.q,
        d: &mut absorbed,
        rows: ROWS,
        workspace: both(keys_space),
        workspace_bytes: KEYS_WORKSPACE_MAX,
    })
    .after(planned);
    // a library's work area. No source that we have shows that what stood there before changes no
    // result, and we found no sentence of the vendor that says so; it is believed.
    changes_nothing![at turned: all_of(keys_space)];
    let attended = launch(
        [T.CORES],
        attend {
            params: fields {
                mainloop: fields {
                    ptr_K: io.pool + S.LATENT * size(bf16),
                    ptr_V: io.pool,
                    seqused_q: &packed,
                },
                epilogue: fields { seqused: packed },
                scheduler: fields { seqused: packed },
            },
            ..latent_forward::<S, T, P, SCALE_LOG2, rows, requests, pages, slots>(
                absorbed, mixed, io.q, io.table, io.lens, io.starts, lengths, splits, near,
                counter, partial, sums, lse,
            )
        },
    )
    .after(turned);
    let whole = launch(
        [
            div_ceil(ROWS * S.HEADS, P.JOIN_ROWS) + P.BY_REQUEST * REQS,
            div_ceil(S.LATENT, P.JOIN_VALUES),
            P.LAYERS,
        ],
        join {
            params: fields {
                seqused: &packed,
                scheduler_params: fields { seqused_q: packed },
            },
            ..latent_join::<S, T, P, rows, requests>(
                mixed, io.starts, lengths, splits, counter, partial, sums, lse,
            )
        },
    )
    .after(attended);
    let short = call(values {
        weight: &flat(io.w, ROWS) + S.NOPE * S.LATENT * size(bf16),
        x: &mixed,
        d: &mut io.out,
        rows: ROWS,
        workspace: both(values_space),
        workspace_bytes: VALUES_WORKSPACE_MAX,
    })
    .after(whole);
    // The same.
    changes_nothing![at short: all_of(values_space)];
    let gathered = launch(
        [ROOM],
        gather {
            cache: io.pool,
            table: &io.table,
            starts: &io.starts,
            lens: &io.lens,
            ends: &ends,
            latent: &mut latent,
            key: &mut key,
            requests: REQS,
            table_row: S.TABLE_ROW,
            stride: S.PAGE_BYTES / size(bf16),
            heads: S.HEADS,
        },
    )
    .after(short);
    built(up {
        top_k: 1,
        MUL_ROUTED_WEIGHT: 1,
        ..up_build::<TILE>()
    });
    let multiplied = launch(
        [ROOM / TILE * div_ceil(S.HEADS * (S.NOPE + S.VALUE), UP_BLOCK_SIZE_N)],
        up {
            a_ptr: &latent,
            b_ptr: &flat(io.w, ROWS),
            c_ptr: &mut halves,
            topk_weights_ptr: &weight,
            sorted_token_ids_ptr: &lanes,
            expert_ids_ptr: &expert,
            num_tokens_post_padded_ptr: &filled,
            ..up_sizes::<{ S.LATENT }, { S.HEADS * (S.NOPE + S.VALUE) }, ROOM>()
        },
    )
    .after(gathered);
    let joined = launch(
        [ROOM],
        nope {
            halves: both(halves),
            key: both(key),
            ends: &ends,
            keys: &used,
            requests: REQS,
            heads: S.HEADS,
            value: S.VALUE,
        },
    )
    .after(multiplied);
    let planned2 = launch(
        [1],
        prepare {
            seqlen_q_static: ROWS,
            seqlen_k_static: ROOM,
            seqlen_k_new_static: 0,
            cu_seqlens_q: &io.starts,
            cu_seqlens_k: &ends,
            cu_seqlens_k_new: NULL,
            seqused_q: &unpacked,
            seqused_k: &used,
            leftpad_k_ptr: NULL,
            num_batch: REQS,
            num_head: S.HEADS,
            qhead_per_khead: 1,
            num_sm: T.CORES,
            num_splits_static: 1,
            blockm_divmod: fields {
                divisor: SIDE,
                multiplier: T.MUL,
                shift_right: SIDE_SHIFT,
            },
            blockn_divmod: fields {
                divisor: SIDE,
                multiplier: T.MUL,
                shift_right: SIDE_SHIFT,
            },
            tile_count_semaphore: &mut counter2,
            prepare_seqlen_q_ptr: &mut lengths2,
            num_splits_dynamic_ptr: &mut splits2,
            varlen_batch_idx_ptr: NULL,
            num_nheads_in_l2_ptr: &mut near2,
            enable_pdl: false,
            is_causal: true,
            packgqa: false,
            max_kvblocks_in_l2: NEAR,
        },
    )
    .after(joined);
    let attended2 = launch(
        [T.CORES],
        long {
            params: fields {
                mainloop: fields {
                    ptr_Q: &io.q,
                    shape_Q: fields {
                        0: ROWS,
                        1: S.NOPE + S.ROPE,
                        2: S.HEADS,
                        3: 1,
                    },
                    stride_Q: fields {
                        0: S.HEADS * (S.NOPE + S.ROPE),
                        2: S.NOPE + S.ROPE,
                        3: 0,
                    },
                    shape_Q_packed: fields {
                        0: ROWS,
                        1: S.NOPE + S.ROPE,
                        2: S.HEADS,
                        3: 1,
                    },
                    stride_Q_packed: fields {
                        0: S.HEADS * (S.NOPE + S.ROPE),
                        2: S.NOPE + S.ROPE,
                        3: 0,
                    },
                    ptr_K: &key,
                    shape_K: fields {
                        0: ROOM,
                        1: S.NOPE + S.ROPE,
                        2: S.HEADS,
                        3: 1,
                    },
                    stride_K: fields {
                        0: S.HEADS * (S.NOPE + S.ROPE),
                        2: S.NOPE + S.ROPE,
                        3: 0,
                    },
                    ptr_V: &halves + S.NOPE * size(bf16),
                    headdim_v: S.VALUE,
                    stride_V: fields {
                        0: S.HEADS * (S.NOPE + S.VALUE),
                        2: S.NOPE + S.VALUE,
                        3: 0,
                    },
                    qhead_per_khead_divmod: fields {
                        divisor: 1,
                        multiplier: 0,
                        shift_right: 0,
                    },
                    tma_load_Q: fields {
                        tma_desc: tmap(io.q, [S.NOPE + S.ROPE, 0, 0, 1]),
                    },
                    tma_load_K: fields {
                        tma_desc: tmap(key, [S.NOPE + S.ROPE, 0, 0, 1]),
                    },
                    tma_load_V: fields {
                        tma_desc: tmap(plus_bytes(halves, S.NOPE * size(bf16)), [S.VALUE, 0, 0, 1]),
                    },
                    tma_load_K_new: fields {
                        tma_desc: tmap(key, [S.NOPE + S.ROPE, 0, 0, 1]),
                    },
                    tma_load_V_new: fields {
                        tma_desc: tmap(plus_bytes(halves, S.NOPE * size(bf16)), [S.VALUE, 0, 0, 1]),
                    },
                    softmax_scale_log2: bits(SCALE_LOG2),
                    window_size_left: S.MAX_LEN - 1,
                    window_size_right: 0,
                    num_splits: 1,
                    cu_seqlens_q: &io.starts,
                    cu_seqlens_k: &ends,
                    seqused_q: &unpacked,
                    seqused_k: &used,
                    cp_world_size: 1,
                    cp_rank: 0,
                },
                epilogue: fields {
                    ptr_O: both(io.out),
                    shape_O: fields {
                        0: ROWS,
                        1: S.VALUE,
                        2: S.HEADS,
                        3: 1,
                        4: 1,
                    },
                    stride_O: fields {
                        0: S.HEADS * S.VALUE,
                        2: S.VALUE,
                        3: 0,
                        4: 0,
                    },
                    shape_O_packed: fields {
                        0: ROWS,
                        1: S.VALUE,
                        2: S.HEADS,
                        3: 1,
                        4: 1,
                    },
                    stride_O_packed: fields {
                        0: S.HEADS * S.VALUE,
                        2: S.VALUE,
                        3: 0,
                        4: 0,
                    },
                    ptr_LSE: &mut lse2,
                    stride_LSE: fields {
                        1: ROWS,
                        2: 0,
                        3: 0,
                    },
                    shape_LSE_packed: fields {
                        0: ROWS,
                        1: S.HEADS,
                        2: 1,
                        3: 1,
                    },
                    stride_LSE_packed: fields {
                        1: ROWS,
                        2: 0,
                        3: 0,
                    },
                    qhead_per_khead_divmod: fields {
                        divisor: 1,
                        multiplier: 0,
                        shift_right: 0,
                    },
                    cu_seqlens: io.starts,
                    seqused: unpacked,
                },
                hw_info: fields { sm_count: T.CORES },
                scheduler: fields {
                    num_head: S.HEADS,
                    num_batch: REQS,
                    qhead_per_khead: 1,
                    seqlen: ROWS,
                    head_divmod: fields {
                        divisor: S.HEADS,
                        multiplier: T.MUL,
                        shift_right: T.HEADS_SHIFT,
                    },
                    nsplits_divmod: fields {
                        divisor: 1,
                        multiplier: 0,
                        shift_right: 0,
                    },
                    tile_count_semaphore: both(counter2),
                    cu_seqlens: io.starts,
                    seqused: unpacked,
                    num_splits_dynamic_ptr: NULL,
                    prepare_seqlen_q_ptr: &lengths2,
                    num_nheads_in_l2_ptr: &near2,
                },
            },
            ..unpacked_off::<S>()
        },
    )
    .after(planned2);
    // The keys and latents find their page by the table, so its range holds from the start, though
    // the first launch is not given it.
    requires![at sided:
        REQS <= slots,
        slots <= S.MAX_SLOTS,
        forall |x < slots * S.TABLE_ROW| 0 <= io.table[x] && io.table[x] < pages,
    ];
    requires![at [sided, planned, turned, attended, whole, short, gathered, multiplied, joined, planned2, attended2]:
        ROWS == P.ROWS,
        P.LEAST <= REQS,
        REQS <= P.MOST,
        REQS + PREPARE_THREADS / T.LANES <= PREPARE_THREADS,
        PAGES <= S.MAX_PAGES,
    ];
    in_ranges![];
    attend_latent(
        [
            sided, planned, attended, whole, gathered, planned2, attended2,
        ],
        [sided, planned, attended, gathered],
        [attended, gathered],
        io,
    );
}
