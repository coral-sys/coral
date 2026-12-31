//! The choice of a row's experts and the experts as one unit, for a step of answers:
//! DeepSeek-V2-Lite's sizes, 64 experts and 6 a token, and the one that every token takes, twice as
//! wide, as numbers 64 and 65. A kernel of this project chooses and orders; the products and the
//! sum behind it are vLLM's, the router's product in front of it is the library's and no part of
//! the unit.
use super::experts::{expert_build, expert_sizes, gated_sizes};
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::expert_sums::routed_halved_sum;

/// Four launches where [`router`](super::experts::router) and
/// [`halved_sorted_experts_live`](super::experts_halved_live::halved_sorted_experts_live) have
/// seven. `lay` takes a token's `TOP_K` experts by their scores, with their shares of the softmax
/// over all, and the two halves of the wide expert, and lays the entries out by expert. It is one
/// block for the whole step, so a step has at most `MOST` tokens.
///
/// Entry `e` is choice `e % PICKS` of token `e / PICKS`. A place of `order` holds an entry, or
/// `ROWS * PICKS` where none is; the products take that number for no entry. Inside an expert the
/// entries stand by token, so the order is the same at every run. A token that no request has gets
/// no entry.
///
/// Of equal scores the expert with the smaller number goes first. A score that is no finite number
/// is taken last, has the share 0 and adds nothing to the sum of the softmax, where vLLM's choice
/// makes each share of the token no number. A token that is itself no finite number still shows in
/// the result, by the expert that every token takes. The six are different and in range whatever
/// the scores are. They are an output, for a plan shows each choice that it makes; no launch behind
/// reads them. The kernel is right for scores up to `2^63`, as in
/// [`route`](coral_kernel_contract_parts::expert_sums::route).
#[kernel_contract(
    { lay: CHOSEN_ORDER_E64_K6_S2, up: MOE_GATED_UP_BF16_M16_N64_K128_W4_S4, down: FMOE_EP_BF16_E64_K6_DOWN_M16_N64_K128_G1_W4_S4, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 64, SHARED: 2, MATRICES: EXPERTS + SHARED, TOP_K: 6, PICKS: TOP_K + SHARED, HIDDEN: 2048, INNER: 1408, TERMS: 2, MOST: 128, WHOLE: 256, BLOCK: 16, DEEP: 128, PER_ENTRY: BLOCK, REST: 0, VEC: 8, on: UNSERVED },
    { lay: CHOSEN_ORDER_E64_K6_S2, up: MOE_GATED_UP_BF16_M16_N64_K128_W4_S4, down: FMOE_EP_BF16_E64_K6_DOWN_M16_N64_K128_G1_W4_S4, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 64, SHARED: 2, MATRICES: EXPERTS + SHARED, TOP_K: 6, PICKS: TOP_K + SHARED, HIDDEN: 2048, INNER: 1408, TERMS: 2, MOST: 128, WHOLE: 256, BLOCK: 16, DEEP: 128, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), VEC: 8, on: UNSERVED },
    { lay: CHOSEN_ORDER_E64_K6_S2, up: MOE_GATED_UP_BF16_M64_N128_K64_W8_S3, down: FMOE_EP_BF16_E64_K6_DOWN_M64_N128_K64_G1_W8_S3, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 64, SHARED: 2, MATRICES: EXPERTS + SHARED, TOP_K: 6, PICKS: TOP_K + SHARED, HIDDEN: 2048, INNER: 1408, TERMS: 2, MOST: 128, WHOLE: 256, BLOCK: 64, DEEP: 64, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), VEC: 8, on: UNSERVED },
)]
pub fn routed_experts_live<
    const EXPERTS: usize,
    const SHARED: usize,
    const MATRICES: usize,
    const TOP_K: usize,
    const PICKS: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    const MOST: usize,
    const WHOLE: usize,
    const BLOCK: usize,
    const DEEP: usize,
    const PER_ENTRY: usize,
    const REST: usize,
    const VEC: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    UP_BLOCK_SIZE_N: Of<up, BLOCK_SIZE_N>,
    DOWN_BLOCK_SIZE_N: Of<down, BLOCK_SIZE_N>,
    SUM_BLOCK: Of<sum, block>,
>(
    io: routed_halved_sum::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, TERMS, tokens>,
    starts: In![i32; REQS + 1],
    shares: Scratch![f32; ROWS * PICKS],
    order: Scratch![i32; round_up(PER_ENTRY * ROWS * PICKS + REST, BLOCK)],
    block_expert: Scratch![i32; order.rows.most() / BLOCK],
    padded: Scratch![i32; 1],
    inner: Scratch![bf16; ROWS * PICKS, INNER],
    each: Scratch![bf16; ROWS * PICKS, HIDDEN],
) {
    let PLACES = order.rows.most();
    built(lay {
        CORAL_EXPERTS: EXPERTS,
        CORAL_SHARED: SHARED,
        CORAL_TOP_K: TOP_K,
        CORAL_MOST_ROWS: MOST,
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
    let ordered = launch(
        [1],
        lay {
            scores: &io.logits,
            live: &starts + REQS * size(i32),
            ids: &mut io.chosen,
            shares: &mut shares,
            order: &mut order,
            block_expert: &mut block_expert,
            padded: &mut padded,
            rows: ROWS,
            block: BLOCK,
            places: PLACES,
        },
    );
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
    let last = launch(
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
    // `order` lays out each expert's last tile whole, and looks at the room behind the last tile
    // alone. So the constants have to leave it. It divides by the size of a tile with a shift, so
    // that is a power of two: a part of `WHOLE` without a rest.
    in_ranges![];
    checks![
        MATRICES * (BLOCK - 1) <= MATRICES * (PER_ENTRY - 1) + REST,
        BLOCK * (WHOLE / BLOCK) == WHOLE
    ];
    requires![at [ordered, gated, lowered, last]: ROWS <= MOST];
    requires![at ordered: tokens <= starts[REQS]];
    ensures![at ordered:
        forall |p < PLACES| 0 <= order[p] && order[p] <= ROWS * PICKS,
        forall |b < PLACES / BLOCK| 0 <= block_expert[b] && block_expert[b] < MATRICES,
        0 <= padded[0],
        padded[0] <= PLACES,
    ];
    requires![at [gated, lowered]:
        forall |p < PLACES| 0 <= order[p] && order[p] <= ROWS * PICKS,
        forall |b < PLACES / BLOCK| 0 <= block_expert[b] && block_expert[b] < MATRICES,
        0 <= padded[0],
        padded[0] <= PLACES,
    ];
    routed_halved_sum(gated, lowered, io);
    // The entries of the call stand by expert, so the scores of one token move the place of
    // another.
    places![io.logits];
}
