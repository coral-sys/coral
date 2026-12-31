//! The router of DeepSeek-V4-Flash: six of 256 experts a row, with `sqrt(softplus(logit))` as an
//! expert's score. In the first layers a table names the six for each token.
//!
//! Both kernels take the softplus as `log(1 + exp(x))` in 32 bits: a score lies up to `2^-12` off
//! and is 0 below -16.6. What that does to the shares `coral/routed-weights` says; six scores of 0
//! give six shares of 0.
use crate::binaries::code::*;
use coral_plan_contract_builders::{formats, NumFormat};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::experts::{
    choose_biased, route_biased, route_biased_on_each, route_named, weigh_chosen,
};
use coral_plan_schema::binary::{BinaryFormat, BinaryTensorElem};

/// vLLM's choice by score and bias, one block a row; of equal experts the lower number. `FACTOR`
/// are the bits of the f32 `UP / UNDER`. A logit that is no number ranks behind every other, and is
/// not reported. The build has no mask for padding and no images.
#[kernel_contract(
    { binary: V4_TOPK6_F32_E256, EXPERTS: 256, TOP_K: 6, UP: 15, UNDER: 10, FACTOR: bits_of(15, 10), on: UNSERVED },
)]
pub fn router_root_softplus<
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    const FACTOR: u32,
    rows: Live<ROWS>,
>(
    io: route_biased::Buffers<f32, EXPERTS, TOP_K, UP, UNDER, rows>,
) {
    built(binary {
        NUM_EXPERTS: EXPERTS,
        BLOCK_N: EXPERTS,
        HAS_PADDING: 0,
        HAS_VL: 0,
        launch_pdl: 1,
        TOP_K,
    });
    let l = launch(
        [ROWS],
        binary {
            gating_output_ptr: &io.logits,
            correction_bias_ptr: &flat(io.bias, ROWS),
            topk_weights_ptr: &mut io.weights,
            topk_ids_ptr: &mut io.ids,
            routed_scaling_factor: bits(FACTOR),
            image_sentinel_lo: 0,
        },
    );
    route_biased(l, io);
    in_ranges![];
}

/// [`router_root_softplus`]'s launch where the first of several cards chooses for all: each card
/// makes the weights of its own scores ([`router_weights`]), so those written here are nobody's.
#[kernel_contract(
    { binary: V4_TOPK6_F32_E256, EXPERTS: 256, TOP_K: 6, FACTOR: bits_of(15, 10), on: UNSERVED },
)]
pub fn router_choice<
    const EXPERTS: usize,
    const TOP_K: usize,
    const FACTOR: u32,
    rows: Live<ROWS>,
>(
    io: choose_biased::Buffers<f32, EXPERTS, TOP_K, rows>,
    unused: Unread![f32; ROWS, TOP_K],
) {
    built(binary {
        NUM_EXPERTS: EXPERTS,
        BLOCK_N: EXPERTS,
        HAS_PADDING: 0,
        HAS_VL: 0,
        launch_pdl: 1,
        TOP_K,
    });
    let l = launch(
        [ROWS],
        binary {
            gating_output_ptr: &io.logits,
            correction_bias_ptr: &flat(io.bias, ROWS),
            topk_weights_ptr: &mut unused,
            topk_ids_ptr: &mut io.ids,
            routed_scaling_factor: bits(FACTOR),
            image_sentinel_lo: 0,
        },
    );
    choose_biased(l, io);
    in_ranges![];
}

/// [`router_root_softplus`]'s launch on each of four cards, as one unit: no card waits for another,
/// nothing is sent, and each has its list, in range, and its weights from the one launch. That the
/// cards' lists are the same is what [`route_biased_on_each`] says and no card knows: a step's plan
/// ends with [`lists_alike`](super::lists_alike::lists_alike), which counts where they differ.
#[kernel_contract(
    ranks = WORLD,
    { binary: V4_TOPK6_F32_E256, WORLD: 4, EXPERTS: 256, TOP_K: 6, UP: 15, UNDER: 10, FACTOR: bits_of(15, 10), on: UNSERVED },
)]
pub fn router_on_each<
    const WORLD: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    const FACTOR: u32,
    rows: Live<ROWS>,
>(
    io: route_biased_on_each::Buffers<f32, WORLD, EXPERTS, TOP_K, UP, UNDER, rows>,
) {
    built(binary {
        NUM_EXPERTS: EXPERTS,
        BLOCK_N: EXPERTS,
        HAS_PADDING: 0,
        HAS_VL: 0,
        launch_pdl: 1,
        TOP_K,
    });
    let each_l = each![q < WORLD: launch_on(
        q,
        [ROWS],
        binary {
            gating_output_ptr: &io.logits.on(q),
            correction_bias_ptr: &flat(io.bias.on(q), ROWS),
            topk_weights_ptr: &mut io.weights.on(q),
            topk_ids_ptr: &mut io.ids.on(q),
            routed_scaling_factor: bits(FACTOR),
            image_sentinel_lo: 0,
        },
    )];
    route_biased_on_each(each_l, io);
    in_ranges![];
}

/// The weights of experts that another card chose, by vLLM's kernel for the experts that a table
/// names: the numbers that came are the table, and row `t` of them is row `t`'s. The kernel reads a
/// score where a number says and checks none, so the kernel that feeds words goes first, with every
/// row as one that the host feeds: it copies each number and makes one outside of `EXPERTS` 0. The
/// zeros that say so, and the rows' own numbers, are written by the launch in front. A step's plan
/// gives scratch and tables of one name one buffer, so these are not called `own`, as the experts'
/// table of places is.
#[kernel_contract(
    { constants: V4_EXPERT_CONSTANTS_I32, keep: IND_2E3EC014_SM90, binary: V4_TABLE_TOPK6_F32_E256, EXPERTS: 256, TOP_K: 6, UP: 15, UNDER: 10, FACTOR: bits_of(15, 10), LANES: 4, on: UNSERVED },
)]
pub fn router_weights<
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    const FACTOR: u32,
    const LANES: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<keep>,
>(
    io: weigh_chosen::Buffers<f32, EXPERTS, TOP_K, UP, UNDER, rows>,
    zeros: Scratch![i32; ROWS * TOP_K + ROWS],
    row_numbers: Scratch![i32; ROWS],
    chosen: Scratch![i32; ROWS, TOP_K],
    again: Unread![i32; ROWS, TOP_K],
) {
    // With another `LANES` than the rows that a block does, rows would be left out, and nothing
    // would say so.
    built(binary { TOP_K, LANES });
    let made = launch(
        [1],
        constants {
            locks: zeros,
            own: &mut row_numbers,
            factors: &mut zeros + size(i32) * ROWS * TOP_K,
            num_locks: ROWS * TOP_K,
            experts: ROWS,
            from: 0,
            count: ROWS,
            factor: 0,
        },
    );
    let kept = launch(
        [div_ceil(ROWS * TOP_K, XBLOCK)],
        keep {
            in_ptr0: &zeros,
            in_ptr1: zeros,
            in_ptr2: zeros as i64,
            in_ptr3: &io.ids,
            out_ptr0: &mut chosen,
            ks0: 1,
            ks1: EXPERTS,
            xnumel: ROWS * TOP_K,
        },
    )
    .after(made);
    let weighed = launch(
        [div_ceil(ROWS, LANES)],
        binary {
            input: &io.logits,
            output: &mut io.weights,
            indices: &mut again,
            num_rows: ROWS,
            num_experts: EXPERTS,
            routed_scaling_factor: bits(FACTOR),
            input_ids: &row_numbers,
            tid2eid: &chosen,
            is_padding: NULL,
            bias_vl: NULL,
            image_sentinel_lo: 0,
        },
    )
    .after(kept);
    // No layer changes the zeros and the row numbers, so the first makes them and all take them.
    // The launch also writes a table of factors, 0 here, which goes behind the zeros.
    once![
        at made: forall |e < ROWS * TOP_K + ROWS| zeros[e] == 0,
        forall |t < ROWS| t <= row_numbers[t] && row_numbers[t] <= t,
    ];
    ensures![at kept: forall |e < ROWS * TOP_K| 0 <= chosen[e] && chosen[e] < EXPERTS];
    requires![at kept: forall |e < ROWS * TOP_K + ROWS| zeros[e] == 0];
    requires![
        at weighed: forall |e < ROWS * TOP_K| 0 <= chosen[e] && chosen[e] < EXPERTS,
        forall |t < ROWS| t <= row_numbers[t] && row_numbers[t] <= t,
    ];
    weigh_chosen(io);
    in_ranges![];
}

/// An expert of 256 as the checkpoint has it, a 64-bit whole number: 0 to 255, and nothing else is
/// one.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const expert_to_255: BinaryFormat = BinaryFormat::new(
    "expert_to_255",
    64,
    Some(BinaryTensorElem::I64),
    Some("coral/i64-within"),
    None,
)
.with_words(&[0, 255]);

/// [`expert_to_255`] as the format of a contract's buffer.
const NAMED: NumFormat = formats::format(expert_to_255, formats::i64.word);

/// vLLM's kernel for the experts that a table names, behind a small launch of ours; a block takes
/// `LANES` rows. It checks neither a token nor a number of the table, and reads where they say. So
/// it is given no table of the checkpoint: ours copies each row's numbers, `chosen`, keeps each in
/// 0 to `MASK`, and names row `t` of them for row `t`. A weight whose logit is no number becomes 0.
///
/// **The table holds experts alone**: its numbers are read in a format that has none outside of 0
/// to `MASK` ([`expert_to_255`]), so a file with another one is refused where it is read, and the
/// low bits that the small launch takes are the number itself.
#[kernel_contract(
    { copy: V4_TABLE_ROWS_I32, binary: V4_TABLE_TOPK6_F32_E256, VOCAB: 129_280, EXPERTS: 256, MASK: 255, TOP_K: 6, UP: 15, UNDER: 10, FACTOR: bits_of(15, 10), LANES: 4, on: UNSERVED },
)]
pub fn router_by_token<
    const VOCAB: usize,
    const EXPERTS: usize,
    const MASK: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    const FACTOR: u32,
    const LANES: usize,
    rows: Live<ROWS>,
>(
    io: route_named::Buffers<f32, NAMED, VOCAB, EXPERTS, TOP_K, UP, UNDER, rows>,
    chosen: Scratch![i32; ROWS, TOP_K],
    row_numbers: Scratch![i32; ROWS],
) {
    checks![MASK + 1 == EXPERTS];
    built(binary { TOP_K, LANES });
    let copied = launch(
        [ROWS],
        copy {
            tok: &io.tok,
            table: &io.table as i64,
            chosen: &mut chosen,
            rows: &mut row_numbers,
            width: TOP_K,
            mask: MASK,
        },
    );
    let routed = launch(
        [div_ceil(ROWS, LANES)],
        binary {
            input: &io.logits,
            output: &mut io.weights,
            indices: &mut io.ids,
            num_rows: ROWS,
            num_experts: EXPERTS,
            routed_scaling_factor: bits(FACTOR),
            input_ids: &row_numbers,
            tid2eid: &chosen,
            is_padding: NULL,
            bias_vl: NULL,
            image_sentinel_lo: 0,
        },
    )
    .after(copied);
    ensures![at copied:
        forall |e < ROWS * TOP_K| 0 <= chosen[e] && chosen[e] < EXPERTS,
        forall |t < ROWS| t <= row_numbers[t] && row_numbers[t] <= t,
    ];
    requires![
        at routed: forall |e < ROWS * TOP_K| 0 <= chosen[e] && chosen[e] < EXPERTS,
        forall |t < ROWS| t <= row_numbers[t] && row_numbers[t] <= t,
    ];
    route_named(copied, routed, io);
    in_ranges![];
}
