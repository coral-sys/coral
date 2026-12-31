//! Mixture of experts with the shared expert as one more of the routed product, in vLLM's order by
//! expert, for steps from 8 tokens on: Qwen3.6's sizes, 256 experts and 8 a token, and the shared
//! one as number 256.
use super::experts::{expert_build, expert_sizes};
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::expert_sums::folded_sum;

/// The experts of [`folded_experts`](super::experts::folded_experts) in vLLM's order by expert,
/// seven launches: this project's kernel that writes the choices, then vLLM's six, the count and
/// the blocks, the order, the product with gate and up, `silu(gate) * up`, the product with down,
/// which also takes the choice's weight, and the sum. There are `PICKS` choices a token in place of
/// `TOP_K`, and `MATRICES` experts in place of `EXPERTS`.
///
/// What `folded_experts` says of `picks`, `shares`, `each` and the rounding holds here.
///
/// **The order.** The launch that counts gives each expert whole blocks of `BLOCK` places, and
/// names every block's expert in `block_expert`; its second block fills `order` with the number of
/// entries, which names none. The next launch gives each entry one place of its expert's, by an
/// atomic add on `ends`: so an entry stands once, one block holds one expert, and the order inside
/// an expert is another at each run. A product skips a place without an entry and a block from
/// `padded` on, and writes the result of entry `e` to row `e`: choice `e % PICKS` of token
/// `e / PICKS`. The sum sees nothing of the order. All of it is scratch of the unit, so no plan
/// sees it.
///
/// **The launch that counts does not look at `PLACES`**: with too few of them it writes past the
/// buffers without a word. An expert with entries needs `BLOCK - 1` places more than it has entries
/// at most, and the shared one has an entry in every live token. So `PER_ENTRY` places an entry and
/// `REST` more are enough at every number of rows if they are for one entry of each expert:
/// `checks![MATRICES * (BLOCK - 1) <= ..]` below says that of the constants, and a row that has
/// less is refused. `PLACES` is that number rounded up to whole blocks. vLLM takes the less of a
/// block an entry and `MATRICES * (BLOCK - 1)` more than the entries; the last block is whole here,
/// since its builds take `EM` for a multiple of 16.
///
/// The launch that counts has one block that counts and one that fills, `COUNT_AND_FILL`. Its
/// shared memory has room for `SPARE` experts more, and `IDLE` of its threads have no expert; one
/// of them writes the end of all.
///
/// **A token without a request names no expert**, so it costs no product: the first launch writes
/// -1 for each of its choices. The live tokens are the first ones, and the host's table of where
/// each request's tokens start has their number behind the last request, `starts[REQS]`. It is
/// asked to be no less than they are, so that each live token has its choices. Were it more, a
/// token without a request would keep choices that the router made of old memory: right, since
/// nobody reads its result, and slower.
///
/// The count and the order read the choices, and take any number: what is below 0 or no matrix's
/// gets no place (`get_local_expert_id`, `moe_align_sum_kernels.cu`). The products read the order
/// and no choice. So no launch asks for a bound from above. Both ask that a live token's last
/// choice is the largest, so each run has the last matrix, whatever the inputs are. The room is for
/// every captured token.
///
/// The count goes by expert, so its shared memory is for `MATRICES` rounded up to a warp: a build
/// of its own beside the one for `EXPERTS`.
///
/// Its variants are vLLM's tiles for 29 to 40, 385 to 768 and 1,793 to 2,560 tokens of a step, and
/// for 7 to 12, tuned for the routed experts alone; each of them is right at every size. At 8
/// tokens `folded_experts` is right too, and slower.
#[kernel_contract(
    { pick: MOE_PICK9_LIVE_BF16_H2048_E256_K8, align: VLLM034_MOE_ALIGN_I32_E288, sort: VLLM034_MOE_SORT_I32, up: Q36_BF16_UP_K9_M16_N32_K128_G1_W4_S2, silu: VLLM034_SILU_AND_MUL_BF16_V8_B64, down: Q36_BF16_DN_M16_N32_K128_G1_W4_S2, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, MATRICES: EXPERTS + 1, TOP_K: 8, PICKS: TOP_K + 1, HIDDEN: 2048, INNER: 512, TERMS: 2, BLOCK: 16, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), WARP: 32, SPARE: 0, IDLE: 766, COUNT_AND_FILL: 2, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
    { pick: MOE_PICK9_LIVE_BF16_H2048_E256_K8, align: VLLM034_MOE_ALIGN_I32_E288, sort: VLLM034_MOE_SORT_I32, up: Q36_BF16_UP_K9_M32_N128_K128_G1_W8_S3, silu: VLLM034_SILU_AND_MUL_BF16_V8_B64, down: Q36_BF16_DN_M32_N128_K128_G1_W8_S3, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, MATRICES: EXPERTS + 1, TOP_K: 8, PICKS: TOP_K + 1, HIDDEN: 2048, INNER: 512, TERMS: 2, BLOCK: 32, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), WARP: 32, SPARE: 0, IDLE: 766, COUNT_AND_FILL: 2, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
    { pick: MOE_PICK9_LIVE_BF16_H2048_E256_K8, align: VLLM034_MOE_ALIGN_I32_E288, sort: VLLM034_MOE_SORT_I32, up: Q36_BF16_UP_K9_M128_N128_K64_G16_W8_S3, silu: VLLM034_SILU_AND_MUL_BF16_V8_B64, down: Q36_BF16_DN_M128_N128_K64_G16_W8_S3, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, MATRICES: EXPERTS + 1, TOP_K: 8, PICKS: TOP_K + 1, HIDDEN: 2048, INNER: 512, TERMS: 2, BLOCK: 128, PER_ENTRY: 1, REST: MATRICES * (BLOCK - 1), WARP: 32, SPARE: 0, IDLE: 766, COUNT_AND_FILL: 2, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
    { pick: MOE_PICK9_LIVE_BF16_H2048_E256_K8, align: VLLM034_MOE_ALIGN_I32_E288, sort: VLLM034_MOE_SORT_I32, up: Q36_BF16_UP_K9_M16_N128_K128_G1_W8_S3, silu: VLLM034_SILU_AND_MUL_BF16_V8_B64, down: Q36_BF16_DN_M16_N128_K128_G1_W8_S3, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, MATRICES: EXPERTS + 1, TOP_K: 8, PICKS: TOP_K + 1, HIDDEN: 2048, INNER: 512, TERMS: 2, BLOCK: 16, PER_ENTRY: BLOCK, REST: 0, WARP: 32, SPARE: 0, IDLE: 766, COUNT_AND_FILL: 2, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
)]
pub fn folded_sorted_experts<
    const EXPERTS: usize,
    const MATRICES: usize,
    const TOP_K: usize,
    const PICKS: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    const BLOCK: usize,
    const PER_ENTRY: usize,
    const REST: usize,
    const WARP: usize,
    const SPARE: usize,
    const IDLE: usize,
    const COUNT_AND_FILL: usize,
    const VEC: usize,
    const ONE_BITS: u32,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    UP_BLOCK_SIZE_N: Of<up, BLOCK_SIZE_N>,
    DOWN_BLOCK_SIZE_N: Of<down, BLOCK_SIZE_N>,
    SORT_BLOCK: Of<sort, block>,
    SUM_BLOCK: Of<sum, block>,
>(
    io: folded_sum::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, TERMS, tokens>,
    starts: In![i32; REQS + 1],
    picks: Scratch![i32; ROWS * PICKS],
    shares: Scratch![f32; ROWS * PICKS],
    order: Scratch![i32; round_up(PER_ENTRY * ROWS * PICKS + REST, BLOCK)],
    block_expert: Scratch![i32; order.rows.most() / BLOCK],
    padded: Scratch![i32; 1],
    ends: Scratch![i32; MATRICES + 1],
    halves: Scratch![bf16; ROWS * PICKS, INNER + INNER],
    inner: Scratch![bf16; ROWS * PICKS, INNER],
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
        C_IS_SORTED: 0,
        USE_TMA_A: 0,
        USE_TMA_B: 0,
        ..expert_build::<BLOCK, 0>()
    });
    built(down {
        MUL_ROUTED_WEIGHT: 1,
        top_k: 1,
        C_IS_SORTED: 0,
        USE_TMA_A: 0,
        USE_TMA_B: 0,
        ..expert_build::<BLOCK, 0>()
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
            a_ptr: &io.x,
            b_ptr: io.gate_up,
            c_ptr: &mut halves,
            topk_weights_ptr: NULL,
            sorted_token_ids_ptr: &order,
            expert_ids_ptr: &block_expert,
            num_tokens_post_padded_ptr: &padded,
            ..expert_sizes::<HIDDEN, { INNER + INNER }, PLACES, { ROWS * PICKS }>()
        },
    )
    .after(ordered);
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
    checks![MATRICES * (BLOCK - 1) <= MATRICES * (PER_ENTRY - 1) + REST];
    requires![at picked: tokens <= starts[REQS]];
    ensures![at picked: forall |r < tokens| EXPERTS <= picks[PICKS * r + TOP_K]];
    requires![at [counted, ordered]: forall |r < tokens| EXPERTS <= picks[PICKS * r + TOP_K]];
    folded_sum(picked, gated, lowered, io);
    // The sort puts the tokens of the call together by expert, so what one token chose moves the
    // place of another.
    places![io.ids];
}
