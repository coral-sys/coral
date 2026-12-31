//! Mixture of experts on block-scaled FP8 weights with the shared expert as one more of the routed
//! ones, its two products by two launches of our own: for steps of many tokens, Qwen3.6's sizes,
//! 256 experts and 8 a token, and the shared one as number 256.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::expert_sums::rounded_folded_sum;

/// [`folded_many_experts_fp8`](super::experts_folded_many_fp8::folded_many_experts_fp8) with two
/// kernels of this project where that has three of vLLM's, six launches: our kernel that writes the
/// choices, vLLM's count and order in tiles of `BLOCK` places, `up`, `down`, and vLLM's sum. The
/// row comes rounded, and what is said there of the choices, of the weights and of a token without
/// a request holds here.
///
/// `up` takes 128 rows of one expert by `GROUP` of its `INNER` middle numbers a piece: gate and up,
/// `silu(gate) * up`, and its rounding. `down` takes 128 rows of one expert by half of the `HIDDEN`
/// results: the product, times the choice's weight, rounded to 16 bits at the choice's own row of
/// `each`. Between them stand `middle` and `middle_scales` in the order of the tiles and not of the
/// tokens: a tile's codes in `INNER / GROUP` planes, the 16 bytes of a line exchanged as the
/// multiplier reads them. Nothing else reads them.
///
/// **A token without a request has no result**: its entries stand in no tile, so `down` leaves its
/// nine rows of `each` as an earlier launch left them. The sum adds them all the same, for it is
/// given no choices, and its row of `out` means nothing. No row of a token in use reads them. Of a
/// token in use all nine are written: its eight choices are experts' numbers, which is asked of
/// `ids`, the ninth is the shared one's, which the first launch says, and the count and the sort
/// put each such entry at a place.
///
/// `down` has multiplied by the weights, so the sum behind it is the one that takes none.
///
/// Each result has a place of its own and the sum its fixed order, so the same step gives the same
/// bits. Gate and up are not rounded to 16 bits before the activation: what stands between is any
/// that its operator accepts.
///
/// **What a launch leaves for a later one's addresses has a range, said where it is made and asked
/// where it is read.** `up` and `down` read an entry below `ROWS * PICKS` alone, take no tile
/// behind `most`, and leave out a tile whose expert is not one of `MATRICES`: vLLM's count writes
/// -1 behind the last tile in use.
///
/// The lists' order is trusted, and only values hang on it: an entry that stood twice would be
/// written twice, and one in another expert's tile would take that expert's weights. A number of
/// the middle that is no number stays in its own token.
///
/// Both copy 16 bytes and more at a time, so their buffers begin at multiples of 16. The builds'
/// tables say so of each pointer, and the plan check holds it: every buffer of a plan begins at a
/// multiple of 256.
///
/// No block of either waits for another. The waits inside a block end by a trap after 2,000,000,000
/// cycles, which the driver tells as a failed launch.
///
/// **Each sum is taken out of the multiplier behind `GROUP` numbers of its depth**: a block of
/// `GROUP`, for which the row and the weight have one scale each, begins at 0, and its result times
/// the two scales is added in 32 bits, as the trust row `h100-fp8-sums` says of every kernel of FP8
/// products.
#[kernel_contract(
    { pick: MOE_PICK9_LIVE_BF16_H2048_E256_K8, align: VLLM034_MOE_ALIGN_I32_E288, sort: VLLM034_MOE_SORT_I32, up: EXPERTS_UP_FP8_H2048_I512_T128, down: EXPERTS_DOWN_FP8_H2048_I512_T128, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, MATRICES: EXPERTS + 1, TOP_K: 8, PICKS: TOP_K + 1, HIDDEN: 2048, INNER: 512, GROUP: 128, SCALE_FORM: 2, TERMS: 2, BLOCK: 128, REST: MATRICES * (BLOCK - 1), WARP: 32, SPARE: 0, IDLE: 766, COUNT_AND_FILL: 2, VEC: 8, SMS: 132, on: UNSERVED },
)]
pub fn experts_in_two_fp8<
    const EXPERTS: usize,
    const MATRICES: usize,
    const TOP_K: usize,
    const PICKS: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const GROUP: usize,
    const SCALE_FORM: usize,
    const TERMS: usize,
    const BLOCK: usize,
    const REST: usize,
    const WARP: usize,
    const SPARE: usize,
    const IDLE: usize,
    const COUNT_AND_FILL: usize,
    const VEC: usize,
    const SMS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    SORT_BLOCK: Of<sort, block>,
    SUM_BLOCK: Of<sum, block>,
>(
    io: rounded_folded_sum::Buffers<
        bf16,
        fp8_e4m3,
        f32,
        EXPERTS,
        TOP_K,
        HIDDEN,
        INNER,
        GROUP,
        SCALE_FORM,
        TERMS,
        tokens,
    >,
    starts: In![i32; REQS + 1],
    picks: Scratch![i32; ROWS * PICKS],
    shares: Scratch![f32; ROWS * PICKS],
    order: Scratch![i32; round_up(ROWS * PICKS + REST, BLOCK)],
    block_expert: Scratch![i32; order.rows.most() / BLOCK],
    padded: Scratch![i32; 1],
    ends: Scratch![i32; MATRICES + 1],
    middle: Scratch![fp8_e4m3; order.rows.most(), INNER],
    middle_scales: Scratch![f32; order.rows.most(), INNER / GROUP],
    each: Scratch![bf16; ROWS * PICKS, HIDDEN],
) {
    let PLACES = order.rows.most();
    built(pick {
        CORAL_HIDDEN: HIDDEN,
        CORAL_EXPERTS: EXPERTS,
        CORAL_TOP_K: TOP_K,
        CORAL_SHARED_KEPT: 0,
    });
    built(align {
        EXPERTS_MAX: round_up(MATRICES, WARP) + SPARE,
        EXPERT_THREADS: MATRICES + IDLE,
    });
    built(up {
        CORAL_HIDDEN: HIDDEN,
        CORAL_INNER: INNER,
        CORAL_TILE: BLOCK,
    });
    built(down {
        CORAL_HIDDEN: HIDDEN,
        CORAL_INNER: INNER,
        CORAL_TILE: BLOCK,
    });
    let picked = launch(
        [ROWS],
        pick {
            x: &io.x,
            gate: &flat(io.share, ROWS),
            ids: &io.ids,
            weights: &io.weights,
            live: &starts + REQS * size(i32),
            picks: &mut picks,
            weights9: &mut shares,
            rows: ROWS,
        },
    );
    let counted = launch(
        [COUNT_AND_FILL],
        align {
            topk_ids: &picks,
            sorted_token_ids: &mut order,
            expert_ids: &mut block_expert,
            total_tokens_post_pad: &mut padded,
            expert_map: NULL,
            num_experts: MATRICES,
            padded_num_experts: round_up(MATRICES, WARP),
            experts_per_warp: WARP,
            block_size: BLOCK,
            numel: ROWS * PICKS,
            cumsum: &mut ends,
            max_num_tokens_padded: PLACES,
            topk_num: PICKS,
            has_expert_map: false,
        },
    )
    .after(picked);
    let ordered = launch(
        [1, div_ceil(ROWS * PICKS, SORT_BLOCK)],
        sort {
            topk_ids: &picks,
            sorted_token_ids: both(order),
            cumsum_buffer: both(ends),
            expert_map: NULL,
            numel: ROWS * PICKS,
            num_experts: MATRICES,
            max_num_tokens_padded: PLACES,
            topk_num: PICKS,
            has_expert_map: false,
            scatter_idx: NULL,
        },
    )
    .after(counted);
    let raised = launch(
        [SMS],
        up {
            q: &by_row(io.codes, io.scales, ROWS, GROUP),
            qs: &io.scales,
            m1: tmap(
                &by_blocks(io.gate_up, io.gate_up_scales, GROUP, GROUP),
                [HIDDEN, MATRICES * (INNER + INNER)],
            ),
            s1: &io.gate_up_scales,
            places: &order,
            experts: &block_expert,
            tiles: &padded,
            mid: &mut middle,
            mids: &mut middle_scales,
            rows: ROWS,
            per: PICKS,
            n_experts: MATRICES,
            most: PLACES / BLOCK,
        },
    )
    .after(ordered);
    let lowered = launch(
        [SMS],
        down {
            mid: &middle,
            mids: &middle_scales,
            m2: tmap(
                &by_blocks(io.down, io.down_scales, GROUP, GROUP),
                [INNER, MATRICES * HIDDEN],
            ),
            s2: &io.down_scales,
            weight: &shares,
            places: &order,
            experts: &block_expert,
            tiles: &padded,
            each: &mut each,
            rows: ROWS,
            per: PICKS,
            n_experts: MATRICES,
            most: PLACES / BLOCK,
        },
    )
    .after(raised);
    launch(
        [div_ceil(ROWS * (HIDDEN / VEC), SUM_BLOCK)],
        sum {
            out: &mut io.out,
            input: &each,
            num_tokens: ROWS,
            d: HIDDEN,
            stride_token: PICKS * HIDDEN,
            stride_topk: HIDDEN,
            topk_ids: NULL,
            expert_map: NULL,
            stride_tk_token: 0,
            stride_tk_k: 0,
        },
    )
    .after(lowered);
    in_ranges![];
    // The last tile of an expert may have one entry alone: the lists have room for that of each
    // expert.
    checks![MATRICES * (BLOCK - 1) <= REST];
    requires![at picked: tokens <= starts[REQS]];
    ensures![at picked:
        forall |r < tokens| EXPERTS <= picks[PICKS * r + TOP_K],
        forall |e < ROWS * PICKS| -1 <= picks[e] && picks[e] < MATRICES,
    ];
    requires![at [counted, ordered]:
        forall |r < tokens| EXPERTS <= picks[PICKS * r + TOP_K],
        forall |e < ROWS * PICKS| -1 <= picks[e] && picks[e] < MATRICES,
    ];
    ensures![at counted:
        forall |e < MATRICES + 1| 0 <= ends[e] && ends[e] <= PLACES,
        forall |b < PLACES / BLOCK| -1 <= block_expert[b] && block_expert[b] < MATRICES,
        0 <= padded[0],
        padded[0] <= PLACES,
    ];
    ensures![at [counted, ordered]: forall |i < PLACES| 0 <= order[i] && order[i] <= ROWS * PICKS];
    requires![at ordered: forall |e < MATRICES + 1| 0 <= ends[e] && ends[e] <= PLACES];
    requires![at [ordered, raised, lowered]: forall |i < PLACES| 0 <= order[i] && order[i] <= ROWS * PICKS];
    requires![at [raised, lowered]:
        forall |b < PLACES / BLOCK| -1 <= block_expert[b] && block_expert[b] < MATRICES,
        0 <= padded[0],
        padded[0] <= PLACES,
    ];
    // The sort writes an entry at the place that the count left for its expert.
    rounded_folded_sum(picked, io);
    // The sort puts the tokens of the call together by expert, so what one token chose moves the
    // place of another.
    places![io.ids];
}
