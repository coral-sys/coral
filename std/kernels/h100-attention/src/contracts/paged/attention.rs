//! Attention over the paged pool: FlashAttention-3, whose arguments go in as one struct.
use crate::binaries::code::*;
use crate::pools::{HEADS_16_16, HEADS_16_4, HEADS_32_8};
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::paged::{attend, paged, PagedKv};

/// How a build cuts its work, and the words by which its code divides without a division
/// (`cutlass::FastDivmod`): a power of two `d` above 1 has the multiplier `MUL`, 2^31, and the
/// shift `log2(d) - 1`; 1 has 0 and 0; any other has a multiplier of its own ([`division`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_snake_case, reason = "a contract reads these as constants")]
pub struct FlashTiles {
    /// Query heads of a key head.
    pub SHARE: usize,
    /// Rows of a tile. A row of the step gives one for each query head of a key head.
    pub QUERIES: usize,
    /// Keys of a tile.
    pub KEYS: usize,
    /// How far behind a row's own position its tile can load, and one more: the tile's last token,
    /// then the end of its keys' tile.
    pub BEHIND: usize,
    /// Threads that run as one.
    pub LANES: usize,
    /// Blocks of the forward launch: one for each core of the GPU. Any number gives the same
    /// values.
    pub CORES: usize,
    /// Tiles of keys and values that vLLM counts on in the cache. It sets the order of the work
    /// alone.
    pub CACHED: usize,
    /// The multiplier of a power of two above 1.
    pub MUL: usize,
    /// The shift of `QUERIES`.
    pub QUERIES_SHIFT: usize,
    /// The multiplier of `KEYS`, which need not be a power of two.
    pub KEYS_MUL: usize,
    /// The shift of `KEYS`.
    pub KEYS_SHIFT: usize,
    /// The shift of the positions of a page.
    pub PAGE_SHIFT: usize,
    /// The multiplier of `SHARE`, which is 1 where each query head has a key head of its own.
    pub SHARE_MUL: usize,
    /// The shift of `SHARE`.
    pub SHARE_SHIFT: usize,
    /// The multiplier of the key heads, of which there may be one.
    pub HEADS_MUL: usize,
    /// The shift of the key heads.
    pub HEADS_SHIFT: usize,
}

/// The tiles of the build `*_m64`: 64 rows by 128 keys. `CACHED` is vLLM's 32 MiB over the query
/// heads of a key head, in tiles of 128 keys and values of 128 bf16.
pub const M64: FlashTiles = tiles(64, 128, &HEADS_32_8);
/// The same tiles where a card has 4 of the 8 key heads. The build reads the numbers of heads at
/// launch.
pub const M64_HALF: FlashTiles = tiles(64, 128, &HEADS_16_4);
/// The same tiles where each query head has a key head of its own. vLLM's host code takes the
/// packed build for such a model too: a step has queries of several requests
/// (`flash-attention/hopper/heuristics.h`, `should_pack_gqa`), whatever the number of query heads
/// of a key head.
pub const M64_OWN_KEYS: FlashTiles = tiles(64, 128, &HEADS_16_16);

pub(super) const fn tiles(queries: usize, keys: usize, s: &PagedKv) -> FlashTiles {
    let share = s.HEADS / s.KV_HEADS;
    let ([keys_mul, keys_shift], [heads_mul, heads_shift]) = (division(keys), division(s.KV_HEADS));
    let [share_mul, share_shift] = division(share);
    FlashTiles {
        SHARE: share,
        QUERIES: queries,
        KEYS: keys,
        BEHIND: queries / share + keys - 1,
        LANES: 32,
        CORES: 132,
        CACHED: (32 << 20) / share / (keys * 2 * s.HEAD * 2),
        MUL: 1 << 31,
        QUERIES_SHIFT: shift(queries),
        KEYS_MUL: keys_mul,
        KEYS_SHIFT: keys_shift,
        PAGE_SHIFT: shift(s.PAGE),
        SHARE_MUL: share_mul,
        SHARE_SHIFT: share_shift,
        HEADS_MUL: heads_mul,
        HEADS_SHIFT: heads_shift,
    }
}

/// The multiplier and the shift by which the kernels divide by `d`, as their host code works them
/// out (`cutlass/fast_math.h`, `FastDivmod`): 2^(31 + l) over `d`, rounded up, and `l - 1`, for `l`
/// the logarithm of `d`, rounded up.
pub const fn division(d: usize) -> [usize; 2] {
    if d == 1 {
        return [0, 0];
    }
    let log = (d - 1).ilog2() as usize + 1;
    [(1usize << (31 + log)).div_ceil(d), log - 1]
}

pub(super) const fn shift(d: usize) -> usize {
    assert!(
        d.is_power_of_two() && d > 1,
        "a divisor of these builds is a power of two above 1"
    );
    d.trailing_zeros() as usize - 1
}

/// What the first launch gives, which makes the schedule: the step's requests, the tile's rows as
/// vLLM passes them, and where the schedule goes. Splits and where a request's first row is given,
/// each contract says itself.
#[part]
pub fn prepare_slots<const S: PagedKv, const T: FlashTiles, s: Live<REQS>, n: Live<ROWS>>(
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lengths: Scratch![i32; REQS],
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
        seqused_q: NULL,
        seqused_k: &lens,
        num_batch: REQS,
        num_head: S.KV_HEADS,
        qhead_per_khead: T.SHARE,
        num_sm: T.CORES,
        blockm_divmod: fields {
            divisor: T.QUERIES,
            multiplier: T.MUL,
            shift_right: T.QUERIES_SHIFT,
        },
        blockn_divmod: fields {
            divisor: T.KEYS,
            multiplier: T.KEYS_MUL,
            shift_right: T.KEYS_SHIFT,
        },
        tile_count_semaphore: &mut counter,
        prepare_seqlen_q_ptr: &mut lengths,
        varlen_batch_idx_ptr: NULL,
        num_nheads_in_l2_ptr: &mut near,
        enable_pdl: false,
        is_causal: true,
        packgqa: true,
        max_kvblocks_in_l2: T.CACHED,
    }
}

/// What the attention itself gives, whatever its splits are: the step, the pages, the output, the
/// schedule. The features that its build or its contract leaves off stand here too, with the
/// numbers that vLLM passes for them: new keys beside the cache, separate query values, rotary
/// tables, FP8 scales, a cap of the scores, sorted requests, several GPUs. The two pointers into
/// the pool, all of splits, and a request's first row each contract says itself.
#[part]
pub fn forward_slots<
    const S: PagedKv,
    const T: FlashTiles,
    const SCALE_LOG2: u32,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    out: Out![bf16; n, S.Q],
    q: In![bf16; n, S.Q],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lengths: Scratch![i32; REQS],
    near: Scratch![i32; REQS],
    counter: Scratch![i32; 1],
    lse: Unread![f32; S.HEADS, ROWS],
) -> SlotSet {
    SlotSet {
        params: fields {
            mainloop: fields {
                ptr_Q: &q,
                shape_Q: fields {
                    0: ROWS,
                    1: S.HEAD,
                    2: S.HEADS,
                    3: 1,
                },
                stride_Q: fields {
                    0: S.Q,
                    2: S.HEAD,
                    3: 0,
                },
                shape_Q_packed: fields {
                    0: fields {
                        0: T.SHARE,
                        1: ROWS,
                    },
                    1: S.HEAD,
                    2: S.KV_HEADS,
                    3: 1,
                },
                stride_Q_packed: fields {
                    0: fields { 0: S.HEAD, 1: S.Q },
                    2: T.SHARE * S.HEAD,
                    3: 0,
                },
                shape_K: fields {
                    0: S.PAGE,
                    1: S.HEAD,
                    2: S.KV_HEADS,
                    3: PAGES,
                },
                stride_K: fields {
                    0: S.KV,
                    2: S.HEAD,
                    3: S.PAGE_BYTES / size(bf16),
                },
                headdim_v: S.HEAD,
                stride_V: fields {
                    0: S.KV,
                    2: S.HEAD,
                    3: S.PAGE_BYTES / size(bf16),
                },
                shape_K_new: fields {
                    3: REQS,
                    0: 0,
                    1: S.HEAD,
                    2: S.KV_HEADS,
                },
                shape_Qv_packed: fields {
                    0: fields {
                        1: ROWS,
                        0: T.SHARE,
                    },
                    1: S.HEAD,
                    2: S.KV_HEADS,
                    3: 1,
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
                    divisor: T.SHARE,
                    multiplier: T.SHARE_MUL,
                    shift_right: T.SHARE_SHIFT,
                },
                softmax_scale_log2: bits(SCALE_LOG2),
                window_size_left: S.MAX_LEN - 1,
                window_size_right: 0,
                cp_world_size: 1,
                cp_rank: 0,
                cu_seqlens_q: &starts,
                seqused_k: &lens,
                ptr_K_new: NULL,
                stride_K_new: fields { 0: 0, 2: 0, 3: 0 },
                ptr_V_new: NULL,
                stride_V_new: fields { 0: 0, 2: 0, 3: 0 },
                ptr_Qv: NULL,
                stride_Qv: fields { 0: 0, 2: 0, 3: 0 },
                stride_Qv_packed: fields {
                    0: fields { 0: 0, 1: 0 },
                    2: 0,
                    3: 0,
                },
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
                seqused_q: NULL,
                seqlens_rotary: NULL,
                ptr_S_aux: NULL,
                cp_tot_seqused_k: NULL,
            },
            epilogue: fields {
                ptr_O: &mut out,
                shape_O: fields {
                    0: ROWS,
                    1: S.HEAD,
                    2: S.HEADS,
                    3: 1,
                },
                stride_O: fields {
                    0: S.Q,
                    2: S.HEAD,
                    3: 0,
                    4: 0,
                },
                shape_O_packed: fields {
                    0: fields {
                        0: T.SHARE,
                        1: ROWS,
                    },
                    1: S.HEAD,
                    2: S.KV_HEADS,
                    3: 1,
                },
                stride_O_packed: fields {
                    0: fields { 0: S.HEAD, 1: S.Q },
                    2: T.SHARE * S.HEAD,
                    3: 0,
                    4: 0,
                },
                ptr_LSE: &mut lse,
                stride_LSE: fields {
                    1: ROWS,
                    2: 0,
                    3: 0,
                },
                shape_LSE_packed: fields {
                    0: fields {
                        0: T.SHARE,
                        1: ROWS,
                    },
                    1: S.KV_HEADS,
                    2: 1,
                },
                stride_LSE_packed: fields {
                    0: fields { 0: ROWS },
                    1: T.SHARE * ROWS,
                    2: 0,
                    3: 0,
                },
                stride_O_partial: fields { 3: 0 },
                stride_O_partial_packed: fields { 3: 0 },
                stride_LSE_partial: fields {
                    1: ROWS,
                    3: S.HEADS * ROWS,
                    2: 0,
                },
                stride_LSE_partial_packed: fields {
                    0: fields { 0: ROWS },
                    1: T.SHARE * ROWS,
                    3: S.HEADS * ROWS,
                    2: 0,
                },
                qhead_per_khead_divmod: fields {
                    divisor: T.SHARE,
                    multiplier: T.SHARE_MUL,
                    shift_right: T.SHARE_SHIFT,
                },
                cu_seqlens: starts,
                seqused: NULL,
            },
            hw_info: fields {
                sm_count: T.CORES,
                device_id: 0,
                max_active_clusters: 0,
                cluster_shape: fields { x: 0, y: 0, z: 0 },
                cluster_shape_fallback: fields { x: 0, y: 0, z: 0 },
            },
            scheduler: fields {
                num_head: S.KV_HEADS,
                num_batch: REQS,
                qhead_per_khead: T.SHARE,
                seqlen: ROWS,
                head_divmod: fields {
                    divisor: S.KV_HEADS,
                    multiplier: T.HEADS_MUL,
                    shift_right: T.HEADS_SHIFT,
                },
                tile_count_semaphore: both(counter),
                cu_seqlens: starts,
                prepare_seqlen_q_ptr: &lengths,
                num_nheads_in_l2_ptr: &near,
                seqused: NULL,
                varlen_batch_idx_ptr: NULL,
            },
        },
    }
}

/// What it gives of splits where no request has more than one, `SPLITS`: no partial output, and
/// nothing to divide by. The builds that can split read it all the same.
#[part]
pub fn no_split<const SPLITS: usize>() -> SlotSet {
    SlotSet {
        mainloop: fields { num_splits: SPLITS },
        epilogue: fields {
            shape_O: fields { 4: SPLITS },
            shape_O_packed: fields { 4: SPLITS },
            shape_LSE_packed: fields { 3: SPLITS },
            ptr_O_partial: NULL,
            stride_O_partial: fields { 0: 0, 2: 0, 4: 0 },
            stride_O_partial_packed: fields {
                0: fields { 0: 0, 1: 0 },
                2: 0,
                4: 0,
            },
            ptr_LSE_partial: NULL,
        },
        scheduler: fields {
            nsplits_divmod: fields {
                divisor: SPLITS,
                multiplier: 0,
                shift_right: 0,
            },
        },
    }
}

/// **The largest scaled score, `q.k / sqrt(HEAD)`, up to which the build for heads of 128 is taken
/// to be right.** `softmax.h:79-85` rounds the largest score times the scale to f32 and then
/// subtracts it in one fused step, so each weight is off by that rounding: a thousandth at this
/// score, and far beyond it every weight is 0 or no number, which `softmax.h:144` stores as a row
/// of 0. No bound of an attention operator speaks of the scores' size. Llama 3.1 8B stays below,
/// whatever the prompt: a test holds its largest score, calculated from its weights, to this number
/// (`tests/plans/tests/llama/attention_scores.rs`). A model for which nobody has done so must not
/// be served with this kernel.
pub const MOST_SCORE: u32 = 16_384;

/// FlashAttention-3 with one split a request, on the build with tiles of 64 rows: it is right for a
/// request of any length. The first launch writes the schedule and sets the counter of tiles to 0;
/// in the second the blocks take their tiles from that counter. The first gets the tile's rows as
/// vLLM passes them; it needs them only to choose a number of splits, and here it is told one.
///
/// A tile loads whole tiles of keys and values, those past a token's own position too, and masks
/// them. A request without tokens in the step has no tile. `lse` is each token's logarithm of the
/// sum of its weights, which nothing reads. `SCALE_LOG2` are the bits of the f32
/// `log2(e) / sqrt(HEAD)`.
#[kernel_contract(
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_CAUSAL_M64, S: HEADS_32_8, T: M64, SCALE_LOG2: 0x3E02_93EE, on: ONE_GPU_BELOW_32 },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD128_BF16_PAGED_CAUSAL_M64, S: HEADS_32_8, T: M64, SCALE_LOG2: 0x3E02_93EE, on: ONE_GPU_32 },
    { prepare: FA3_PREPARE_VARLEN_W1, forward: FA3_FWD_HD128_BF16_PAGED_CAUSAL_M64, S: HEADS_16_4, T: M64_HALF, SCALE_LOG2: 0x3E02_93EE, on: TWO_GPU_BELOW_32_HALF },
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD128_BF16_PAGED_CAUSAL_M64, S: HEADS_16_4, T: M64_HALF, SCALE_LOG2: 0x3E02_93EE, on: TWO_GPU_32_HALF },
)]
pub fn fa3<
    const S: PagedKv,
    const T: FlashTiles,
    const SCALE_LOG2: u32,
    PREPARE_THREADS: Of<prepare, block>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend::Buffers<bf16, S, tokens, requests, pages, slots>,
    lengths: Scratch![i32; REQS],
    near: Scratch![i32; REQS],
    counter: Scratch![i32; 1],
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
            num_splits_static: 1,
            num_splits_dynamic_ptr: NULL,
            ..prepare_slots::<S, T, requests, tokens>(io.lens, io.starts, lengths, near, counter)
        },
    );
    let attended = launch(
        [T.CORES],
        forward {
            params: fields {
                mainloop: fields {
                    ptr_K: io.kv + S.K_AT,
                    ptr_V: io.kv + S.V_AT,
                    leftpad_k: NULL,
                },
                scheduler: fields {
                    num_splits_dynamic_ptr: NULL,
                },
                ..no_split::<1>()
            },
            ..forward_slots::<S, T, SCALE_LOG2, tokens, requests, pages, slots>(
                io.out, io.q, io.table, io.lens, io.starts, lengths, near, counter, lse,
            )
        },
    )
    .after(planned);
    // The keys and values find their page by the table, so its range holds from the start, though
    // the first launch is not given it.
    requires![at planned:
        REQS <= slots,
        slots <= S.MAX_SLOTS,
        forall |x < slots * S.TABLE_ROW| 0 <= io.table[x] && io.table[x] < pages,
    ];
    // Of each `LANES` threads of `prepare` the last serves no request, so its build of 32 threads
    // takes up to 31 and that of 64 up to 62.
    requires![at [planned, attended]:
        REQS + PREPARE_THREADS / T.LANES <= PREPARE_THREADS,
        PAGES <= S.MAX_PAGES,
    ];
    in_ranges![];
    attend([planned, attended], [planned, attended], attended, io);
}
