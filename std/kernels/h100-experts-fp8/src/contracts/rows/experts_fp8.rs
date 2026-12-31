//! Mixture of experts for a few rows on block-scaled FP8 weights: Qwen3.6's sizes, 256 experts and
//! 8 a row.
use crate::binaries::code::*;
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::expert_sums::rounded_folded_sum;

/// What every build of an expert's product was compiled for: FP8 codes with a scale for each block
/// of `GROUP` by `GROUP`, the weights through a tensor map whose box is one block of codes deep, in
/// blocks of `BLOCK` lanes. With `ALONE` 1 there is no order by expert, so a block has one entry;
/// with `EXCHANGED` 1 the operands of the product are exchanged.
#[part]
pub fn expert_build_fp8<
    const BLOCK: usize,
    const GROUP: usize,
    const ALONE: usize,
    const EXCHANGED: usize,
>() -> BuildSet {
    BuildSet {
        group_n: GROUP,
        group_k: GROUP,
        HAS_BIAS: 0,
        SWAP_AB: EXCHANGED,
        USE_TD: 0,
        USE_TMA_A: 0,
        USE_TMA_B: 1,
        C_IS_SORTED: 0,
        naive_block_assignment: ALONE,
        BLOCK_SIZE_M: BLOCK,
        BLOCK_SIZE_K: GROUP,
        per_channel_quant: 0,
        use_fp8_w8a8: 1,
        use_int8_w8a16: 0,
        use_int8_w8a8: 0,
        compute_type: "bf16",
    }
}

/// The sizes of an expert's product from `K` to `N` numbers for `CHOICES` entries, which lie in
/// `LANES` lanes. The matrices of the experts lie one behind the other, and so do their tables of
/// scales; every stride is in elements.
#[part]
pub fn sizes_fp8<
    const EXPERTS: usize,
    const K: usize,
    const N: usize,
    const GROUP: usize,
    const LANES: usize,
    const CHOICES: usize,
>() -> SlotSet {
    SlotSet {
        b_desc_shape_0: EXPERTS,
        b_desc_shape_1: N,
        b_desc_shape_2: K,
        b_desc_stride_0: N * K,
        b_desc_stride_1: K,
        b_desc_stride_2: 1,
        N,
        K,
        EM: LANES,
        num_valid_tokens: CHOICES,
        stride_am: K,
        stride_be: N * K,
        stride_bn: K,
        stride_cm: N,
        stride_asm: K / GROUP,
        stride_bse: N / GROUP * (K / GROUP),
        stride_bsn: K / GROUP,
        stride_bbe: 0,
        stride_bbn: 0,
    }
}

/// The numbers of vLLM's rounding, for `COUNT` numbers in rows of `WIDTH`: one scale for each
/// `GROUP` of a row, stored row by row. `EPS` are the bits of the least magnitude that a scale is
/// made from, `LEAST` and `MOST` those of the end codes.
#[part]
pub fn rounding<
    const WIDTH: usize,
    const GROUP: usize,
    const COUNT: usize,
    const EPS: u32,
    const LEAST: u32,
    const MOST: u32,
>() -> SlotSet {
    SlotSet {
        num_groups: COUNT / GROUP,
        eps: bits(EPS),
        min_8bit: bits(LEAST),
        max_8bit: bits(MOST),
        scale_num_rows: WIDTH / GROUP,
        scale_stride: 1,
    }
}

/// vLLM's experts for a few rows on FP8 weights with the shared expert as number `EXPERTS` of the
/// routed product, five launches: this project's kernel that writes the choices, as in
/// `folded_experts`, and four of vLLM's with one choice a token more, of which one takes
/// `silu(gate) * up` and its rounding together (`fused_silu_mul_block_quant.cu`): that product is
/// not rounded to 16 bits before its codes are made, and a group's scale is at least
/// `1 / (448 * 512)`, so its magnitude at least `1/512` (`SCALE_FORM` 2). What is said there of
/// blocks, lanes and `filled`, of `picks`, of the last choice, of a token without a request and of
/// `shares` holds here too. The limit of tokens is vLLM's rule by nine choices a token: from 8
/// tokens on it runs its experts in their order.
///
/// The codes of the weights go in as a tensor map, whose third size is the number of matrices that
/// stands beside it (`b_desc_shape_0`), and their scales as a pointer to f32: a checkpoint's bf16
/// scales are widened when they are loaded.
///
/// The sum is the one value that a plan has of this. Each value before it, stored in scratch, is
/// any that its own operator accepts for the values before it: a rounded row for the row that the
/// kernel stored, and not for the exact one.
///
/// The product takes the `MATRICES` matrices of one weight, the routed experts' and behind them the
/// shared one's: all codes, then all scales. The row comes rounded, by the kernel of its norm
/// (`add_norm_rounded_by_row`), and that one rounding serves all nine choices. Every captured row
/// is rounded, also that of a token without a request: that token's last choice, the shared expert,
/// reads it, and nobody reads the row's result.
///
/// vLLM itself runs the shared expert's own products, on a second stream. The kernels are vLLM's,
/// and that they run it as one more expert is this project's.
#[kernel_contract(
    { pick: MOE_PICK9_KEPT_BF16_H2048_E256_K8, up: Q36_FP8_UP_NAIVE_K9_M16_N64_K128_G1_W4_S4_SWAP_TMA, silu_round: VLLM034_SILU_MUL_FP8_BF16_G128_FEW, down: Q36_FP8_DN_NAIVE_M16_N64_K128_G1_W4_S4_SWAP_TMA, sum: VLLM034_MOE_SUM_BF16_K9, EXPERTS: 256, TOP_K: 8, PICKS: TOP_K + 1, MATRICES: EXPERTS + 1, HIDDEN: 2048, INNER: 512, GROUP: 128, SCALE_FORM: 2, TERMS: 2, BLOCK: 16, VEC: 8, on: UNSERVED },
)]
pub fn folded_experts_fp8<
    const EXPERTS: usize,
    const TOP_K: usize,
    const PICKS: usize,
    const MATRICES: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const GROUP: usize,
    const SCALE_FORM: usize,
    const TERMS: usize,
    const BLOCK: usize,
    const VEC: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    UP_BLOCK_SIZE_N: Of<up, BLOCK_SIZE_N>,
    DOWN_BLOCK_SIZE_N: Of<down, BLOCK_SIZE_N>,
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
    filled: In![i32; 1],
    starts: In![i32; REQS + 1],
    picks: Scratch![i32; ROWS * PICKS],
    shares: Scratch![f32; ROWS * PICKS],
    halves: Scratch![bf16; ROWS * PICKS, INNER + INNER],
    inner_codes: Scratch![fp8_e4m3; ROWS * PICKS, INNER],
    inner_scales: Scratch![f32; ROWS * PICKS, INNER / GROUP],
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
        ..expert_build_fp8::<BLOCK, GROUP, 1, 1>()
    });
    built(down {
        MUL_ROUTED_WEIGHT: 1,
        top_k: 1,
        ..expert_build_fp8::<BLOCK, GROUP, 1, 1>()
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
            a_ptr: &by_row(io.codes, io.scales, ROWS, GROUP),
            b_ptr: &by_blocks(io.gate_up, io.gate_up_scales, GROUP, GROUP),
            b_desc: tmap(io.gate_up, [HIDDEN, INNER + INNER, 0]),
            c_ptr: &mut halves,
            a_scale_ptr: &io.scales,
            b_scale_ptr: &io.gate_up_scales,
            topk_weights_ptr: NULL,
            expert_ids_ptr: &picks,
            num_tokens_post_padded_ptr: &filled,
            ..sizes_fp8::<
                MATRICES,
                HIDDEN,
                { INNER + INNER },
                GROUP,
                { BLOCK * ROWS * PICKS },
                { ROWS * PICKS },
            >()
        },
    )
    .after(picked);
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
    let lowered =
        launch(
            [ROWS * PICKS * div_ceil(HIDDEN, DOWN_BLOCK_SIZE_N)],
            down {
                a_ptr: &inner_codes,
                b_ptr: &by_blocks(io.down, io.down_scales, GROUP, GROUP),
                b_desc: tmap(io.down, [INNER, HIDDEN, 0]),
                c_ptr: &mut each,
                a_scale_ptr: &inner_scales,
                b_scale_ptr: &io.down_scales,
                topk_weights_ptr: &shares,
                expert_ids_ptr: &picks,
                num_tokens_post_padded_ptr: &filled,
                ..sizes_fp8::<
                    MATRICES,
                    INNER,
                    HIDDEN,
                    GROUP,
                    { BLOCK * ROWS * PICKS },
                    { ROWS * PICKS },
                >()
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
    checks![4 * ROWS * PICKS <= EXPERTS];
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
    rounded_folded_sum(picked, io);
}
