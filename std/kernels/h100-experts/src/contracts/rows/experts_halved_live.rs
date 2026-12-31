//! Mixture of experts with an expert that every token takes without a gate, twice as wide as the
//! routed ones, as two more of the routed product: DeepSeek-V2-Lite's sizes, 64 experts and 6 a
//! token, and the wide one as numbers 64 and 65. A token that no request has gets no expert. The
//! launch that writes the choices is a kernel of this project, `moe_pick8_live`; all behind it are
//! vLLM's.
use super::experts::{expert_build, expert_sizes, gated_sizes};
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::expert_sums::halved_sum;

/// The experts of [`few_rows_experts_034`](super::experts::few_rows_experts_034) and the wide one,
/// five launches, without an order by expert. What is said there of `filled` and of the limit of
/// rows holds here, by `MATRICES` and `PICKS`.
///
/// `PICKS` choices a token: the router's `TOP_K`, and behind them the numbers of the wide expert's
/// two halves with weight 1. One launch writes both lists, one row a token, and gives every token
/// past the live ones no expert at all (-1). It reads how many tokens are live behind the last
/// request's start, where the host writes it; the contract asks that this is no fewer than the step
/// has.
#[kernel_contract(
    { pick: MOE_PICK8_LIVE_E64_K6, up: Q36TP2_BF16_UP_NAIVE_M16_N64_K128_G1_W4_S4, silu: VLLM034_SILU_AND_MUL_BF16_V8_B176, down: FMOE_EP_BF16_E64_K6_DOWN_M16_N64_K128_G1_W4_S4_NAIVE, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 64, SHARED: 2, MATRICES: EXPERTS + SHARED, TOP_K: 6, PICKS: TOP_K + SHARED, HIDDEN: 2048, INNER: 1408, TERMS: 2, BLOCK: 16, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
)]
pub fn halved_experts_live<
    const EXPERTS: usize,
    const SHARED: usize,
    const MATRICES: usize,
    const TOP_K: usize,
    const PICKS: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    const BLOCK: usize,
    const VEC: usize,
    const ONE_BITS: u32,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    UP_BLOCK_SIZE_N: Of<up, BLOCK_SIZE_N>,
    DOWN_BLOCK_SIZE_N: Of<down, BLOCK_SIZE_N>,
    SUM_BLOCK: Of<sum, block>,
>(
    io: halved_sum::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, TERMS, tokens>,
    starts: In![i32; REQS + 1],
    filled: In![i32; 1],
    picks: Scratch![i32; ROWS * PICKS],
    shares: Scratch![f32; ROWS * PICKS],
    halves: Scratch![bf16; ROWS * PICKS, INNER + INNER],
    inner: Scratch![bf16; ROWS * PICKS, INNER],
    each: Scratch![bf16; ROWS * PICKS, HIDDEN],
) {
    built(pick {
        CORAL_EXPERTS: EXPERTS,
        CORAL_TOP_K: TOP_K,
        CORAL_SHARED: SHARED,
    });
    built(up {
        top_k: PICKS,
        MUL_ROUTED_WEIGHT: 0,
        C_IS_SORTED: 0,
        USE_TMA_A: 0,
        USE_TMA_B: 0,
        ..expert_build::<BLOCK, 1>()
    });
    built(down {
        top_k: 1,
        MUL_ROUTED_WEIGHT: 1,
        ..expert_build::<BLOCK, 1>()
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
    let gated = launch(
        [ROWS * PICKS * div_ceil(INNER + INNER, UP_BLOCK_SIZE_N)],
        up {
            a_ptr: &io.x,
            b_ptr: io.gate_up,
            c_ptr: &mut halves,
            topk_weights_ptr: NULL,
            expert_ids_ptr: &picks,
            num_tokens_post_padded_ptr: &filled,
            ..expert_sizes::<HIDDEN, { INNER + INNER }, { BLOCK * ROWS * PICKS }, { ROWS * PICKS }>(
            )
        },
    )
    .after(picked);
    let joined = launch(
        [ROWS * PICKS],
        silu {
            out: &mut inner,
            input: &halves,
            d: INNER,
            limit: bits(0),
            alpha: bits(ONE_BITS),
            beta: bits(0),
        },
    )
    .after(gated);
    let lowered = launch(
        [ROWS * PICKS * div_ceil(HIDDEN, DOWN_BLOCK_SIZE_N)],
        down {
            a_ptr: &inner,
            b_ptr: io.down,
            c_ptr: &mut each,
            topk_weights_ptr: &shares,
            expert_ids_ptr: &picks,
            num_tokens_post_padded_ptr: &filled,
            ..expert_sizes::<INNER, HIDDEN, { BLOCK * ROWS * PICKS }, { ROWS * PICKS }>()
        },
    )
    .after(joined);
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
    checks![4 * ROWS * PICKS <= MATRICES];
    requires![at picked: tokens <= starts[REQS]];
    ensures![at picked:
        forall |e < ROWS * PICKS| -1 <= picks[e] && picks[e] < MATRICES,
        forall |r < tokens| MATRICES - 1 <= picks[PICKS * r + PICKS - 1],
    ];
    requires![at [gated, lowered]:
        BLOCK * ROWS * PICKS <= filled[0],
        forall |e < ROWS * PICKS| -1 <= picks[e] && picks[e] < MATRICES,
        forall |r < tokens| MATRICES - 1 <= picks[PICKS * r + PICKS - 1],
    ];
    halved_sum(picked, gated, lowered, io);
}

/// The same in vLLM's order by expert, seven launches: the choices and their weights, then the six
/// of [`folded_sorted_experts`](super::experts_folded_sorted::folded_sorted_experts). What is said
/// there of the order and of the room for it holds here too: each half of the wide expert has an
/// entry in every token.
///
/// The product with down is vLLM 0.33's build, which has no switches for results in the order of
/// the entries and for tensor maps; in the other they are off. The count's build is Qwen3.6's too:
/// its shared memory has room for `SPARE` experts more than are here, and more of its threads are
/// `IDLE`.
#[kernel_contract(
    { pick: MOE_PICK8_LIVE_E64_K6, align: VLLM034_MOE_ALIGN_I32, sort: VLLM034_MOE_SORT_I32, up: MOE_GATED_UP_BF16_M16_N64_K128_W4_S4, down: FMOE_EP_BF16_E64_K6_DOWN_M16_N64_K128_G1_W4_S4, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 64, SHARED: 2, MATRICES: EXPERTS + SHARED, TOP_K: 6, PICKS: TOP_K + SHARED, HIDDEN: 2048, INNER: 1408, TERMS: 2, BLOCK: 16, DEEP: 128, PER_ENTRY: BLOCK, REST: 0, WARP: 32, SPARE: 160, IDLE: 957, COUNT_AND_FILL: 2, VEC: 8, on: UNSERVED },
    { pick: MOE_PICK8_LIVE_E64_K6, align: VLLM034_MOE_ALIGN_I32, sort: VLLM034_MOE_SORT_I32, up: MOE_GATED_UP_BF16_M16_N64_K128_W4_S4, down: FMOE_EP_BF16_E64_K6_DOWN_M16_N64_K128_G1_W4_S4, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 64, SHARED: 2, MATRICES: EXPERTS + SHARED, TOP_K: 6, PICKS: TOP_K + SHARED, HIDDEN: 2048, INNER: 1408, TERMS: 2, BLOCK: 16, DEEP: 128, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), WARP: 32, SPARE: 160, IDLE: 957, COUNT_AND_FILL: 2, VEC: 8, on: UNSERVED },
    { pick: MOE_PICK8_LIVE_E64_K6, align: VLLM034_MOE_ALIGN_I32, sort: VLLM034_MOE_SORT_I32, up: MOE_GATED_UP_BF16_M64_N128_K64_W8_S3, down: FMOE_EP_BF16_E64_K6_DOWN_M64_N128_K64_G1_W8_S3, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 64, SHARED: 2, MATRICES: EXPERTS + SHARED, TOP_K: 6, PICKS: TOP_K + SHARED, HIDDEN: 2048, INNER: 1408, TERMS: 2, BLOCK: 64, DEEP: 64, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), WARP: 32, SPARE: 160, IDLE: 957, COUNT_AND_FILL: 2, VEC: 8, on: UNSERVED },
    { pick: MOE_PICK8_LIVE_E64_K6, align: VLLM034_MOE_ALIGN_I32, sort: VLLM034_MOE_SORT_I32, up: MOE_GATED_UP_BF16_M128_N128_K64_W8_S3, down: FMOE_EP_BF16_E64_K6_DOWN_M128_N128_K64_G1_W8_S3, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 64, SHARED: 2, MATRICES: EXPERTS + SHARED, TOP_K: 6, PICKS: TOP_K + SHARED, HIDDEN: 2048, INNER: 1408, TERMS: 2, BLOCK: 128, DEEP: 64, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), WARP: 32, SPARE: 160, IDLE: 957, COUNT_AND_FILL: 2, VEC: 8, on: UNSERVED },
)]
pub fn halved_sorted_experts_live<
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
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    UP_BLOCK_SIZE_N: Of<up, BLOCK_SIZE_N>,
    DOWN_BLOCK_SIZE_N: Of<down, BLOCK_SIZE_N>,
    SORT_BLOCK: Of<sort, block>,
    SUM_BLOCK: Of<sum, block>,
>(
    io: halved_sum::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, TERMS, tokens>,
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
    requires![at picked: tokens <= starts[REQS]];
    halved_sum(picked, gated, lowered, io);
    // The sort puts the tokens of the call together by expert, so what one token chose moves the
    // place of another.
    places![io.ids];
}
