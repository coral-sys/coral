//! Mixture of experts for a few rows: DeepSeek-V2-Lite's sizes, 64 experts and 6 a row, and
//! Qwen3.6's, 256 and 8.
use crate::binaries::code::*;
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::expert_sums::{expert_sum, folded_sum, route};

/// vLLM's router; a block takes `LANES` rows. The kernel multiplies every weight by
/// `routed_scaling_factor`, an f64: `ONE_BITS` are the bits of 1.0. It also writes each choice's
/// row, which nobody reads. It leaves no trace of a logit that is no finite number. This build
/// takes the logits in f32, as the model's authors compute them; vLLM hands its bf16 build bf16
/// ones here.
#[kernel_contract(
    { binary: VLLM034_TOPK_SOFTMAX_F32_E64, EXPERTS: 64, TOP_K: 6, NORMALIZED: 0, RENORMALIZE: false, LANES: 8, ONE_BITS: 0x3FF0_0000_0000_0000, on: UNSERVED },
)]
pub fn router<
    const EXPERTS: usize,
    const TOP_K: usize,
    const NORMALIZED: usize,
    const RENORMALIZE: bool,
    const LANES: usize,
    const ONE_BITS: u64,
    rows: Live<ROWS>,
>(
    io: route::Buffers<f32, EXPERTS, TOP_K, NORMALIZED, rows>,
    source: Unread![i32; ROWS, TOP_K],
) {
    let only = launch(
        [div_ceil(ROWS, LANES)],
        binary {
            input: &io.logits,
            finished: NULL,
            output: &mut io.weights,
            num_rows: ROWS,
            indices: &mut io.ids,
            source_rows: &mut source,
            k: TOP_K,
            start_expert: 0,
            end_expert: EXPERTS,
            renormalize: RENORMALIZE,
            bias: NULL,
            routed_scaling_factor: bits64(ONE_BITS),
            is_padding: NULL,
        },
    );
    in_ranges![];
    route(only, io);
}

/// The router on logits in bf16, as Qwen3.6's authors compute them; the shares are divided by their
/// sum. What [`router`] says holds here too.
#[kernel_contract(
    { binary: VLLM034_TOPK_SOFTMAX_BF16_E256, EXPERTS: 256, TOP_K: 8, NORMALIZED: 1, RENORMALIZE: true, LANES: 4, ONE_BITS: 0x3FF0_0000_0000_0000, on: UNSERVED },
)]
pub fn router_bf16<
    const EXPERTS: usize,
    const TOP_K: usize,
    const NORMALIZED: usize,
    const RENORMALIZE: bool,
    const LANES: usize,
    const ONE_BITS: u64,
    rows: Live<ROWS>,
>(
    io: route::Buffers<bf16, EXPERTS, TOP_K, NORMALIZED, rows>,
    source: Unread![i32; ROWS, TOP_K],
) {
    let only = launch(
        [div_ceil(ROWS, LANES)],
        binary {
            input: &io.logits,
            finished: NULL,
            output: &mut io.weights,
            num_rows: ROWS,
            indices: &mut io.ids,
            source_rows: &mut source,
            k: TOP_K,
            start_expert: 0,
            end_expert: EXPERTS,
            renormalize: RENORMALIZE,
            bias: NULL,
            routed_scaling_factor: bits64(ONE_BITS),
            is_padding: NULL,
        },
    );
    in_ranges![];
    route(only, io);
}

/// What every build of an expert's product was compiled for: bf16 without scales or bias, in blocks
/// of `BLOCK` lanes. With `ALONE` 1 there is no order by expert, so that a block has one entry.
#[part]
pub fn expert_build<const BLOCK: usize, const ALONE: usize>() -> BuildSet {
    BuildSet {
        group_n: 0,
        group_k: 0,
        HAS_BIAS: 0,
        SWAP_AB: 0,
        USE_TD: 0,
        naive_block_assignment: ALONE,
        BLOCK_SIZE_M: BLOCK,
        per_channel_quant: 0,
        use_fp8_w8a8: 0,
        use_int8_w8a16: 0,
        use_int8_w8a8: 0,
        compute_type: "bf16",
    }
}

/// The sizes of an expert's product from `K` to `N` numbers for `CHOICES` entries, which lie in
/// `LANES` lanes. The matrices of the experts lie one behind the other; every stride is in
/// elements, and those of the scales, which bf16 has none of, are 0.
#[part]
pub fn expert_sizes<const K: usize, const N: usize, const LANES: usize, const CHOICES: usize>(
) -> SlotSet {
    SlotSet {
        N,
        K,
        EM: LANES,
        num_valid_tokens: CHOICES,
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

/// The sizes of the product that takes the gate itself: it reads the two halves of `2 INNER` rows
/// of a weight and writes `INNER` numbers an entry. Else as [`expert_sizes`].
#[part]
pub fn gated_sizes<const K: usize, const INNER: usize, const LANES: usize, const CHOICES: usize>(
) -> SlotSet {
    SlotSet {
        N: INNER + INNER,
        K,
        EM: LANES,
        num_valid_tokens: CHOICES,
        stride_am: K,
        stride_be: (INNER + INNER) * K,
        stride_bn: K,
        stride_cm: INNER,
        stride_asm: 0,
        stride_ask: 0,
        stride_bse: 0,
        stride_bsk: 0,
        stride_bsn: 0,
        stride_bbe: 0,
        stride_bbn: 0,
    }
}

/// vLLM's experts for a few rows, four launches: the product with gate and up, `silu(gate) * up`,
/// the product with down, which also takes the routing weight, and the sum. No order by expert:
/// block `b` of a product is entry `b`, choice `b % TOP_K` of row `b / TOP_K`, alone in the first
/// of `BLOCK` lanes, and its expert is `ids[b]`. The other lanes read and store nothing.
///
/// `filled` is a word that none of these kernels writes, so the plan has to say who does: the lanes
/// in use, which a block compares its first lane with. A block past it does nothing and says
/// nothing, and the sum then takes what an earlier step left; so it is at least the lanes of all
/// captured rows. A larger number is right too: one can serve every class.
///
/// vLLM takes these builds for at most `EXPERTS / 4` entries: with more rows the contract is
/// refused.
///
/// The build of the product has three switches: results in the order of the entries, and two ways
/// to load a tile through a tensor map. All are off. Its rows are vLLM's tiles for 1 to 3, 4 to 6,
/// and 7 and 8 rows of a step; each of them is right at every size.
#[kernel_contract(
    { up: Q36_BF16_UP_NAIVE_M16_N32_K64_G1_W4_S4, silu: VLLM034_SILU_AND_MUL_BF16_V8_B64, down: Q36_BF16_DN_NAIVE_M16_N32_K64_G1_W4_S4, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 256, TOP_K: 8, HIDDEN: 2048, INNER: 512, BLOCK: 16, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
    { up: Q36_BF16_UP_NAIVE_M16_N32_K64_G1_W4_S3, silu: VLLM034_SILU_AND_MUL_BF16_V8_B64, down: Q36_BF16_DN_NAIVE_M16_N32_K64_G1_W4_S3, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 256, TOP_K: 8, HIDDEN: 2048, INNER: 512, BLOCK: 16, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
    { up: Q36_BF16_UP_NAIVE_M16_N128_K128_G1_W8_S3, silu: VLLM034_SILU_AND_MUL_BF16_V8_B64, down: Q36_BF16_DN_NAIVE_M16_N128_K128_G1_W8_S3, sum: VLLM034_MOE_SUM_BF16_K8, EXPERTS: 256, TOP_K: 8, HIDDEN: 2048, INNER: 512, BLOCK: 16, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
)]
pub fn few_rows_experts_034<
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const BLOCK: usize,
    const VEC: usize,
    const ONE_BITS: u32,
    rows: Live<ROWS>,
    UP_BLOCK_SIZE_N: Of<up, BLOCK_SIZE_N>,
    DOWN_BLOCK_SIZE_N: Of<down, BLOCK_SIZE_N>,
    SUM_BLOCK: Of<sum, block>,
>(
    io: expert_sum::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, rows>,
    filled: In![i32; 1],
    halves: Scratch![bf16; ROWS * TOP_K, INNER + INNER],
    inner: Scratch![bf16; ROWS * TOP_K, INNER],
    each: Scratch![bf16; ROWS * TOP_K, HIDDEN],
) {
    built(up {
        top_k: TOP_K,
        MUL_ROUTED_WEIGHT: 0,
        C_IS_SORTED: 0,
        USE_TMA_A: 0,
        USE_TMA_B: 0,
        ..expert_build::<BLOCK, 1>()
    });
    built(down {
        top_k: 1,
        MUL_ROUTED_WEIGHT: 1,
        C_IS_SORTED: 0,
        USE_TMA_A: 0,
        USE_TMA_B: 0,
        ..expert_build::<BLOCK, 1>()
    });
    let gated = launch(
        [ROWS * TOP_K * div_ceil(INNER + INNER, UP_BLOCK_SIZE_N)],
        up {
            a_ptr: &io.x,
            b_ptr: &flat(io.gate_up, ROWS),
            c_ptr: &mut halves,
            topk_weights_ptr: NULL,
            expert_ids_ptr: &io.ids,
            num_tokens_post_padded_ptr: &filled,
            ..expert_sizes::<HIDDEN, { INNER + INNER }, { BLOCK * ROWS * TOP_K }, { ROWS * TOP_K }>(
            )
        },
    );
    let joined = launch(
        [ROWS * TOP_K],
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
        [ROWS * TOP_K * div_ceil(HIDDEN, DOWN_BLOCK_SIZE_N)],
        down {
            a_ptr: &inner,
            b_ptr: &flat(io.down, ROWS),
            c_ptr: &mut each,
            topk_weights_ptr: &io.weights,
            expert_ids_ptr: &io.ids,
            num_tokens_post_padded_ptr: &filled,
            ..expert_sizes::<INNER, HIDDEN, { BLOCK * ROWS * TOP_K }, { ROWS * TOP_K }>()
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
            stride_token: TOP_K * HIDDEN,
            stride_topk: HIDDEN,
            topk_ids: NULL,
            expert_map: NULL,
            stride_tk_token: 0,
            stride_tk_k: 0,
        },
    )
    .after(lowered);
    in_ranges![];
    checks![4 * ROWS * TOP_K <= EXPERTS];
    requires![at [gated, lowered]: BLOCK * ROWS * TOP_K <= filled[0]];
    expert_sum([gated, lowered], io);
}

/// The experts of a few tokens with the shared expert as number `EXPERTS` of the routed product,
/// five launches: this project's kernel that writes the choices, and vLLM's four as in
/// [`few_rows_experts_034`], with one choice a token more. What is said there of `filled` and of
/// the order holds here too.
///
/// `picks` and `shares` are a token's `TOP_K` experts and their weights as the router left them,
/// and behind them the shared expert with the sigmoid of its gate. One launch writes the whole of
/// both, for every captured token, so one fact covers every entry: it names one of the
/// `EXPERTS + 1` matrices, or is -1. Both products ask for it. -1 is vLLM's word for no expert: a
/// product reads no weight for it and writes zeros.
///
/// **A token without a request names no routed expert**, so it costs one product of nine: its
/// choices are -1 but for the last one. The live tokens are the first ones, and the host's table of
/// where each request's tokens start has their number behind the last request, `starts[REQS]`. It
/// is asked to be no less than they are. What `out` holds in a row past them is unknown, and nobody
/// reads it.
///
/// A second fact says that the last choice of every captured token is `EXPERTS`, the shared expert
/// and the largest of all choices, and both products ask for it too. So each run has them at their
/// largest index, whatever the inputs are: no port shows `picks`, and no case could ask for it.
/// That the others are the router's no fact says: a wrong one gives another `out`, so a comparison
/// of `out` on a card shows it and no proof does.
///
/// The gate's number, its sigmoid and the weight stay in f32. The product with the down weights is
/// multiplied by it before the result is rounded, once.
///
/// The kernel that writes the choices takes its buffers as apart (`__restrict__`). A plan that laid
/// one over another is refused before a launch: no buffer that a unit writes shares a byte with
/// another one of the unit, scratch included (`writes_apart` in
/// `core/spec/src/execution/plan_verifier.rs`).
///
/// `each` holds a token's results one after another, already times their weights: those of the
/// routed experts, and last the shared one's times its sigmoid.
///
/// The limit of rows is vLLM's rule for these builds by the router's own numbers, `EXPERTS` and
/// `TOP_K`. By those of the products, one more each, the eighth token would be refused, for which
/// these builds are as right as for one.
#[kernel_contract(
    { pick: MOE_PICK9_KEPT_BF16_H2048_E256_K8, up: Q36_BF16_UP_NAIVE_K9_M16_N32_K64_G1_W4_S4, silu: VLLM034_SILU_AND_MUL_BF16_V8_B64, down: Q36_BF16_DN_NAIVE_M16_N32_K64_G1_W4_S4, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, TOP_K: 8, PICKS: TOP_K + 1, HIDDEN: 2048, INNER: 512, TERMS: 2, BLOCK: 16, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
    { pick: MOE_PICK9_KEPT_BF16_H2048_E256_K8, up: Q36_BF16_UP_NAIVE_K9_M16_N32_K64_G1_W4_S3, silu: VLLM034_SILU_AND_MUL_BF16_V8_B64, down: Q36_BF16_DN_NAIVE_M16_N32_K64_G1_W4_S3, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, TOP_K: 8, PICKS: TOP_K + 1, HIDDEN: 2048, INNER: 512, TERMS: 2, BLOCK: 16, VEC: 8, ONE_BITS: 0x3F80_0000, on: UNSERVED },
)]
pub fn folded_experts<
    const EXPERTS: usize,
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
    io: folded_sum::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, TERMS, tokens>,
    filled: In![i32; 1],
    starts: In![i32; REQS + 1],
    picks: Scratch![i32; ROWS * PICKS],
    shares: Scratch![f32; ROWS * PICKS],
    halves: Scratch![bf16; ROWS * PICKS, INNER + INNER],
    inner: Scratch![bf16; ROWS * PICKS, INNER],
    each: Scratch![bf16; ROWS * PICKS, HIDDEN],
) {
    built(pick {
        CORAL_HIDDEN: HIDDEN,
        CORAL_EXPERTS: EXPERTS,
        CORAL_TOP_K: TOP_K,
        CORAL_SHARED_KEPT: 1,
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
        MUL_ROUTED_WEIGHT: 1,
        top_k: 1,
        C_IS_SORTED: 0,
        USE_TMA_A: 0,
        USE_TMA_B: 0,
        ..expert_build::<BLOCK, 1>()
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
    checks![4 * ROWS * TOP_K <= EXPERTS];
    requires![at picked: tokens <= starts[REQS]];
    ensures![at picked:
        forall |e < ROWS * PICKS| -1 <= picks[e] && picks[e] <= EXPERTS,
        forall |r < ROWS| EXPERTS <= picks[PICKS * r + TOP_K],
    ];
    requires![at [gated, lowered]:
        BLOCK * ROWS * PICKS <= filled[0],
        forall |e < ROWS * PICKS| -1 <= picks[e] && picks[e] <= EXPERTS,
        forall |r < ROWS| EXPERTS <= picks[PICKS * r + TOP_K],
    ];
    folded_sum(picked, gated, lowered, io);
}
