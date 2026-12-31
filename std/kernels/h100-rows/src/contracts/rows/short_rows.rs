//! The rows before and behind DeepSeek-V4-Flash's attention.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::turned::{two_norms, unturned_rounded};

/// vLLM's norms of the short query and of the row that is every head's key and value: a block a row
/// and norm. Both come from one row, which the product before them writes.
#[kernel_contract(
    { binary: V4_TWO_NORMS_BF16_Q1024_KV512, LEFT: 1024, RIGHT: 512, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), TASKS: 2, on: UNSERVED },
)]
pub fn short_norms<
    const LEFT: usize,
    const RIGHT: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    const TASKS: usize,
    rows: Live<ROWS>,
>(
    io: two_norms::Buffers<bf16, LEFT, RIGHT, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary {
        Q_SIZE: LEFT,
        KV_SIZE: RIGHT,
        BLOCK_SIZE: LEFT,
        launch_pdl: 1,
    });
    let l = launch(
        [ROWS, TASKS],
        binary {
            q_ptr: io.x,
            q_out_ptr: &mut io.left_y,
            q_weight_ptr: &flat(io.left_w, ROWS),
            q_in_stride: LEFT + RIGHT,
            q_out_stride: LEFT,
            kv_ptr: io.x + LEFT * size(bf16),
            kv_out_ptr: &mut io.right_y,
            kv_weight_ptr: &flat(io.right_w, ROWS),
            kv_in_stride: LEFT + RIGHT,
            kv_out_stride: RIGHT,
            eps: bits(EPS_BITS),
        },
    );
    two_norms(l, io);
    in_ranges![];
}

/// vLLM's last step of attention: the 16 heads of a GPU of four turned back and rounded for the
/// product in groups, `binary.BLOCK_H` heads a block. It reads the first 16 of the 64 heads that
/// the attention gives; the others are its filling.
///
/// It checks no position: each captured row's has to lie in the table.
#[kernel_contract(
    { binary: V4_UNTURN_QUANT_H8_D512, GROUPS: 2, HEADS: 8, STAYS: 448, PAIRS: 32, LINE: 8 * 512, EMPTY: 48 * 512, POSITIONS: 524_288, SCALE: 128, BITS: 8, FLOOR: 42, ALIGN: 4, on: UNSERVED },
)]
pub fn unturn_and_round<
    const GROUPS: usize,
    const HEADS: usize,
    const STAYS: usize,
    const PAIRS: usize,
    const LINE: usize,
    const EMPTY: usize,
    const POSITIONS: usize,
    const SCALE: usize,
    const BITS: usize,
    const FLOOR: usize,
    const ALIGN: usize,
    rows: Live<ROWS>,
    BLOCK_H: Of<binary>,
>(
    io: unturned_rounded::Buffers<
        bf16,
        fp8_e4m3,
        GROUPS,
        HEADS,
        STAYS,
        PAIRS,
        LINE,
        EMPTY,
        POSITIONS,
        SCALE,
        BITS,
        FLOOR,
        { round_up(ROWS, ALIGN) },
        rows,
    >,
) {
    built(binary {
        heads_per_group: HEADS,
        QUANT_GROUP_SIZE: SCALE,
        CHUNKS_PER_HEAD: (STAYS + PAIRS + PAIRS) / SCALE,
        NOPE_DIM: STAYS,
        HALF_ROPE: PAIRS,
        QUANTIZE: 1,
        TMA_ALIGNED_SCALES: 0,
        fp8_max: "448.0",
        eps: "1e-10",
        launch_pdl: 1,
    });
    checks![1 <= ROWS];
    let l = launch(
        [round_up(ROWS, ALIGN), GROUPS * HEADS / BLOCK_H],
        binary {
            o_ptr: io.x,
            positions_ptr: &io.pos,
            cos_sin_cache_ptr: &io.turns,
            out_ptr: io.codes,
            scale_ptr: &mut io.scales,
            num_tokens: ROWS,
            o_stride_token: GROUPS * HEADS * (STAYS + PAIRS + PAIRS) + EMPTY,
            o_stride_head: STAYS + PAIRS + PAIRS,
            cache_stride_pos: PAIRS + PAIRS,
            out_stride_group: ROWS * HEADS * (STAYS + PAIRS + PAIRS),
            out_stride_token: HEADS * (STAYS + PAIRS + PAIRS),
            scale_stride_group: HEADS * (STAYS + PAIRS + PAIRS) / SCALE * round_up(ROWS, ALIGN),
            scale_stride_k: round_up(ROWS, ALIGN),
        },
    );
    unturned_rounded(l, io);
    in_ranges![];
}
