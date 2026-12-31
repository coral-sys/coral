//! The output matrix of a drafter in FP8: its own copy, over the whole vocabulary, with the
//! rounding of its row before it.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::product_codes::rounded_times_one_weight;

/// Qwen3.6's: the row rounded as `quantize_by_group` does it, then DeepGEMM's product as
/// [`fp8_matmul1`](super::fp8_matmul::fp8_matmul1) has it; what is said there of the codes, the
/// scales, the tensor maps and the rounding holds here. No checkpoint has this weight: it is made
/// out of the 16-bit one that the model itself reads, and the model has no use of it.
///
/// The tile is the widest that DeepGEMM's rule picks below 32 rows, and it is right at every size.
/// Measured on an H100, three such heads one after another take 523 to 550 us at 1 to 32 rows,
/// where the matrix in 16 bits takes 1,063 to 1,104; the tiles that the rule picks for up to 16 and
/// 24 rows are at most 5 us quicker. With `PICKED` the rows are those that give a token, gathered
/// before.
#[kernel_contract(
    { round: ACT8_MN_BF16_E4M3_G128, product: DGSWAB_N248320_K2048_B128X32_S8_C1, K: 2048, N0: 248_320, GROUP: 128, ALIGN: 4, SMS: 132, EPS: 0x2EDB_E6FF, LEAST: 0xC3E0_0000, MOST: 0x43E0_0000, PER_BLOCK: 4096, PICKED: true, on: UNSERVED },
    { round: ACT8_MN_BF16_E4M3_G128, product: DGSWAB_N248320_K2048_B128X32_S8_C1, K: 2048, N0: 248_320, GROUP: 128, ALIGN: 4, SMS: 132, EPS: 0x2EDB_E6FF, LEAST: 0xC3E0_0000, MOST: 0x43E0_0000, PER_BLOCK: 4096, PICKED: false, on: UNSERVED },
)]
pub fn fp8_head<
    const K: usize,
    const N0: usize,
    const GROUP: usize,
    const ALIGN: usize,
    const SMS: usize,
    const EPS: u32,
    const LEAST: u32,
    const MOST: u32,
    const PER_BLOCK: usize,
    const PICKED: bool,
    emitted: Live<ROWS>,
    rows: Param,
>(
    io: rounded_times_one_weight::Buffers<bf16, fp8_e4m3, f32, K, N0, GROUP, GROUP, emitted>,
    codes: Scratch![fp8_e4m3; ROWS, K],
    scales: Scratch![f32; K / GROUP, round_up(ROWS, ALIGN)],
) {
    let rounded = launch(
        [div_ceil(ROWS * K, PER_BLOCK)],
        round {
            input: io.x,
            output_q: &mut codes,
            output_s: &mut scales,
            num_groups: ROWS * K / GROUP,
            eps: bits(EPS),
            min_8bit: bits(LEAST),
            max_8bit: bits(MOST),
            scale_num_rows: K / GROUP,
            scale_stride: round_up(ROWS, ALIGN),
        },
    );
    let second = launch(
        [SMS],
        product {
            gmem_d: io.d,
            scales_a: io.w_scale,
            problem_input: fields {
                shape_n: ROWS,
                grouped_layout: NULL,
            },
            tensor_map_a: tmap(io.w, [K, N0]),
            tensor_map_b: tmap(&codes, [K, 0]),
            tensor_map_scales_b: tmap(&scales, [0, K / GROUP]),
            tensor_map_d: tmap(io.d, [N0, 0]),
        },
    )
    .after(rounded);
    if PICKED {
        let pick_rows = facts![i32; emitted];
        requires![at [rounded, second]: picks::<emitted, rows>(pick_rows)];
    }
    rounded_times_one_weight(rounded, second, io);
}
