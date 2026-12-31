//! Mixture of experts on block-scaled FP8 weights with the shared expert as one more of the routed
//! product, in vLLM's order by expert, for steps of 8 to 64 tokens: Qwen3.6's sizes, 256 experts
//! and 8 a token, and the shared one as number 256.
use super::experts_fp8::{expert_build_fp8, sizes_fp8};
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::expert_sums::rounded_folded_sum;

/// `folded_sorted_experts` on FP8 weights, seven launches: this project's kernel that writes the
/// choices, the count and the blocks, the order, the product with gate and up, `silu(gate) * up`
/// rounded, the product with down, which also takes the choice's weight, and the sum. The row comes
/// rounded, by the kernel of its norm.
///
/// What is said there of the order, of its room and of a token without a request holds here, and
/// what [`folded_experts_fp8`](super::experts_fp8::folded_experts_fp8) says of the weights and of
/// the rounded row.
///
/// Its variants are vLLM's tiles for 5 to 8 tokens of a step and for 17 to 64; each of them is
/// right at every size. From 65 tokens on it is
/// [`folded_many_experts_fp8`](super::experts_folded_many_fp8::folded_many_experts_fp8).
#[kernel_contract(
    { pick: MOE_PICK9_LIVE_BF16_H2048_E256_K8, align: VLLM034_MOE_ALIGN_I32_E288, sort: VLLM034_MOE_SORT_I32, up: Q36_FP8_UP_K9_M16_N64_K128_G1_W4_S3_SWAP_TMA, silu_round: VLLM034_SILU_MUL_FP8_BF16_G128_FEW, down: Q36_FP8_DN_M16_N64_K128_G1_W4_S3_SWAP_TMA_SF32, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, MATRICES: EXPERTS + 1, TOP_K: 8, PICKS: TOP_K + 1, HIDDEN: 2048, INNER: 512, GROUP: 128, SCALE_FORM: 2, TERMS: 2, BLOCK: 16, EXCHANGED: 1, PER_ENTRY: BLOCK, REST: 0, WARP: 32, SPARE: 0, IDLE: 766, COUNT_AND_FILL: 2, VEC: 8, on: UNSERVED },
    { pick: MOE_PICK9_LIVE_BF16_H2048_E256_K8, align: VLLM034_MOE_ALIGN_I32_E288, sort: VLLM034_MOE_SORT_I32, up: Q36_FP8_UP_K9_M16_N128_K128_G32_W4_S3_SWAP_TMA, silu_round: VLLM034_SILU_MUL_FP8_BF16_G128_FEW, down: Q36_FP8_DN_M16_N128_K128_G32_W4_S3_SWAP_TMA, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, MATRICES: EXPERTS + 1, TOP_K: 8, PICKS: TOP_K + 1, HIDDEN: 2048, INNER: 512, GROUP: 128, SCALE_FORM: 2, TERMS: 2, BLOCK: 16, EXCHANGED: 1, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), WARP: 32, SPARE: 0, IDLE: 766, COUNT_AND_FILL: 2, VEC: 8, on: UNSERVED },
)]
pub fn folded_sorted_experts_fp8<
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
    const EXCHANGED: usize,
    const PER_ENTRY: usize,
    const REST: usize,
    const WARP: usize,
    const SPARE: usize,
    const IDLE: usize,
    const COUNT_AND_FILL: usize,
    const VEC: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    UP_BLOCK_SIZE_N: Of<up, BLOCK_SIZE_N>,
    DOWN_BLOCK_SIZE_N: Of<down, BLOCK_SIZE_N>,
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
    order: Scratch![i32; round_up(PER_ENTRY * ROWS * PICKS + REST, BLOCK)],
    block_expert: Scratch![i32; order.rows.most() / BLOCK],
    padded: Scratch![i32; 1],
    ends: Scratch![i32; MATRICES + 1],
    halves: Scratch![bf16; ROWS * PICKS, INNER + INNER],
    inner_codes: Scratch![fp8_e4m3; ROWS * PICKS, INNER],
    inner_scales: Scratch![f32; ROWS * PICKS, INNER / GROUP],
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
        top_k: PICKS,
        MUL_ROUTED_WEIGHT: 0,
        ..expert_build_fp8::<BLOCK, GROUP, 0, EXCHANGED>()
    });
    built(down {
        MUL_ROUTED_WEIGHT: 1,
        top_k: 1,
        ..expert_build_fp8::<BLOCK, GROUP, 0, EXCHANGED>()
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
    let gated = launch(
        [PLACES / BLOCK * div_ceil(INNER + INNER, UP_BLOCK_SIZE_N)],
        up {
            a_ptr: &by_row(io.codes, io.scales, ROWS, GROUP),
            b_ptr: &by_blocks(io.gate_up, io.gate_up_scales, GROUP, GROUP),
            b_desc: tmap(io.gate_up, [HIDDEN, INNER + INNER, 0]),
            c_ptr: &mut halves,
            a_scale_ptr: &io.scales,
            b_scale_ptr: &io.gate_up_scales,
            topk_weights_ptr: NULL,
            sorted_token_ids_ptr: &order,
            expert_ids_ptr: &block_expert,
            num_tokens_post_padded_ptr: &padded,
            ..sizes_fp8::<MATRICES, HIDDEN, { INNER + INNER }, GROUP, PLACES, { ROWS * PICKS }>()
        },
    )
    .after(ordered);
    let rounded_again = launch(
        [ROWS * PICKS, INNER / GROUP],
        silu_round {
            out: &mut inner_codes,
            scales: &mut inner_scales,
            input: &halves,
            scale_ub: NULL,
            hidden_size: INNER,
        },
    )
    .after(gated);
    let lowered = launch(
        [PLACES / BLOCK * div_ceil(HIDDEN, DOWN_BLOCK_SIZE_N)],
        down {
            a_ptr: &inner_codes,
            b_ptr: &by_blocks(io.down, io.down_scales, GROUP, GROUP),
            b_desc: tmap(io.down, [INNER, HIDDEN, 0]),
            c_ptr: &mut each,
            a_scale_ptr: &inner_scales,
            b_scale_ptr: &io.down_scales,
            topk_weights_ptr: &shares,
            sorted_token_ids_ptr: &order,
            expert_ids_ptr: &block_expert,
            num_tokens_post_padded_ptr: &padded,
            ..sizes_fp8::<MATRICES, INNER, HIDDEN, GROUP, PLACES, { ROWS * PICKS }>()
        },
    )
    .after(rounded_again);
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
    checks![MATRICES * (BLOCK - 1) <= MATRICES * (PER_ENTRY - 1) + REST];
    requires![at picked: tokens <= starts[REQS]];
    ensures![at picked: forall |r < tokens| EXPERTS <= picks[PICKS * r + TOP_K]];
    requires![at [counted, ordered]: forall |r < tokens| EXPERTS <= picks[PICKS * r + TOP_K]];
    rounded_folded_sum(picked, io);
    // The sort puts the tokens of the call together by expert, so what one token chose moves the
    // place of another.
    places![io.ids];
}
