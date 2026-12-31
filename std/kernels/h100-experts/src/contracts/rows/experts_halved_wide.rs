//! [`super::experts_halved_live::halved_sorted_experts_live`] on tiles of 128 rows by 256 columns,
//! for steps of 1,024 rows and more. On an NVIDIA H100 80GB HBM3 the two products and the gate of
//! 26 layers took 20.34 ms for 23.80 with tiles of 128 by 128 and the gate apart, at 2,048 rows,
//! and 33.73 for 39.89 at 4,096.
//!
//! vLLM 0.34 has no tuned sizes for 64 experts of width 1,408 on an H100, so it runs its default,
//! 128 by 128. Its table for the nearest shape on this card, 64 experts of width 1,536, takes these
//! from 1,024 rows on. The build of the second product is Qwen3.6's: the experts' number and widths
//! are arguments of it.
use super::experts::{expert_build, expert_sizes, gated_sizes};
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::expert_sums::halved_sum;

/// The launches of the narrow one, the same but for the two products' builds: the first is vLLM
/// 0.34's text with the gate taken at its end, the second vLLM's own.
#[kernel_contract(
    { pick: MOE_PICK8_LIVE_E64_K6, align: VLLM034_MOE_ALIGN_I32, sort: VLLM034_MOE_SORT_I32, up: MOE_GATED_UP_BF16_M128_N256_K64_W8_S4, down: Q36_BF16_DN_M128_N256_K64_G1_W8_S4, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 64, SHARED: 2, MATRICES: EXPERTS + SHARED, TOP_K: 6, PICKS: TOP_K + SHARED, HIDDEN: 2048, INNER: 1408, TERMS: 2, BLOCK: 128, DEEP: 64, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), WARP: 32, SPARE: 160, IDLE: 957, COUNT_AND_FILL: 2, VEC: 8, on: UNSERVED },
)]
pub fn halved_wide_experts_live<
    const EXPERTS: usize,
    const SHARED: usize,
    const MATRICES: usize,
    const TOP_K: usize,
    const PICKS: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    const BLOCK: usize,
    const DEEP: usize,
    const PER_ENTRY: usize,
    const REST: usize,
    const WARP: usize,
    const SPARE: usize,
    const IDLE: usize,
    const COUNT_AND_FILL: usize,
    const VEC: usize,
    rows: Live<ROWS>,
    requests: Live<REQS>,
    UP_BLOCK_SIZE_N: Of<up, BLOCK_SIZE_N>,
    DOWN_BLOCK_SIZE_N: Of<down, BLOCK_SIZE_N>,
    SORT_BLOCK: Of<sort, block>,
    SUM_BLOCK: Of<sum, block>,
>(
    io: halved_sum::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, TERMS, rows>,
    starts: In![i32; REQS + 1],
    picks: Scratch![i32; ROWS * PICKS],
    shares: Scratch![f32; ROWS * PICKS],
    order: Scratch![i32; round_up(PER_ENTRY * ROWS * PICKS + REST, BLOCK)],
    block_expert: Scratch![i32; order.rows.most() / BLOCK],
    padded: Scratch![i32; 1],
    ends: Scratch![i32; MATRICES + 1],
    inner: Scratch![bf16; ROWS * PICKS, INNER],
    each: Scratch![bf16; ROWS * PICKS, HIDDEN],
) {
    let PLACES = order.rows.most();
    built(pick {
        CORAL_EXPERTS: EXPERTS,
        CORAL_TOP_K: TOP_K,
        CORAL_SHARED: SHARED,
    });
    built(align {
        EXPERTS_MAX: round_up(MATRICES, WARP) + SPARE,
        EXPERT_THREADS: MATRICES + IDLE,
    });
    built(up {
        top_k: PICKS,
        MUL_ROUTED_WEIGHT: 0,
        GATED: 1,
        BLOCK_SIZE_K: DEEP,
        GROUP_SIZE_M: 1,
        SPLIT_K: 1,
        C_IS_SORTED: 0,
        USE_TMA_A: 0,
        USE_TMA_B: 0,
        ..expert_build::<BLOCK, 0>()
    });
    built(down {
        top_k: 1,
        MUL_ROUTED_WEIGHT: 1,
        C_IS_SORTED: 0,
        USE_TMA_A: 0,
        USE_TMA_B: 0,
        ..expert_build::<BLOCK, 0>()
    });
    let picked = launch(
        [ROWS],
        pick {
            ids: &io.ids,
            weights: &io.weights,
            live: &starts + REQS * size(i32),
            picks: &mut picks,
            shares: &mut shares,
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
            a_ptr: &io.x,
            b_ptr: io.gate_up,
            c_ptr: &mut inner,
            topk_weights_ptr: NULL,
            sorted_token_ids_ptr: &order,
            expert_ids_ptr: &block_expert,
            num_tokens_post_padded_ptr: &padded,
            ..gated_sizes::<HIDDEN, INNER, PLACES, { ROWS * PICKS }>()
        },
    )
    .after(ordered);
    let lowered = launch(
        [PLACES / BLOCK * div_ceil(HIDDEN, DOWN_BLOCK_SIZE_N)],
        down {
            a_ptr: &inner,
            b_ptr: io.down,
            c_ptr: &mut each,
            topk_weights_ptr: &shares,
            sorted_token_ids_ptr: &order,
            expert_ids_ptr: &block_expert,
            num_tokens_post_padded_ptr: &padded,
            ..expert_sizes::<INNER, HIDDEN, PLACES, { ROWS * PICKS }>()
        },
    )
    .after(gated);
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
    requires![at picked: rows <= starts[REQS]];
    halved_sum(picked, gated, lowered, io);
    // The sort puts the rows of the call together by expert, so what one row chose moves the place
    // of another.
    places![io.ids];
}
