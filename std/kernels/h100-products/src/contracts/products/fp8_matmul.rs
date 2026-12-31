//! The matrix products on FP8 codes for a few rows: DeepGEMM's kernel with its two operands
//! exchanged, as FlashInfer has it and vLLM runs it below 32 rows. The weight's codes lie in tiles
//! of 128 outputs, the rows' in tiles of 16; each build is right for any number of rows, and vLLM
//! takes these up to 16.
//!
//! The rows and their scales are those of `quantize_by_group`: a scale a row and `GROUP` inputs. A
//! weight has a factor for each block of `GROUP` outputs and `GROUP` inputs, in f32; a file that
//! stores it in bf16 is widened before.
//!
//! The codes, the rows' scales and the result go in as tensor maps. A size 0 of a map is one that
//! depends on the rows: the build does not fix it, so nothing compares it here. `SMS` blocks share
//! the tiles, one a core of the H100. A struct holds the rows; its pointer is not read, and vLLM
//! passes null there.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::product_codes::{
    block_times_one_weight, block_times_two_weights, block_times_three_weights,
};

/// One weight: Qwen3.6's output projections.
/// The next two are DeepSeek-V4-Flash's on one of four GPUs: the queries' second product and the
/// output's last. Its shared expert's way down stands with the chosen experts
/// (`sorted_fp4_experts`). The last is its drafter's first product, whole.
#[kernel_contract(
    { binary: DGSWAB_N2048_K4096_B128X16_S8_C1, K: 4096, N0: 2048, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DGSWAB_N8192_K1024_B128X16_S8_C1, K: 1024, N0: 8192, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DGSWAB_N4096_K2048_B128X16_S8_C1, K: 2048, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DGSWAB_N4096_K12288_B128X16_S8_C1, K: 12288, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
)]
pub fn fp8_matmul1<
    const K: usize,
    const N0: usize,
    const GROUP: usize,
    const ALIGN: usize,
    const SMS: usize,
    rows: Live<ROWS>,
>(
    io: block_times_one_weight::Buffers<
        bf16,
        fp8_e4m3,
        f32,
        K,
        N0,
        GROUP,
        GROUP,
        { round_up(ROWS, ALIGN) },
        rows,
    >,
) {
    let l = launch(
        [SMS],
        binary {
            gmem_d: io.d,
            scales_a: io.w_scale,
            problem_input: fields {
                shape_n: ROWS,
                grouped_layout: NULL,
            },
            tensor_map_a: tmap(io.w, [K, N0]),
            tensor_map_b: tmap(io.a, [K, 0]),
            tensor_map_scales_b: tmap(io.a_scale, [0, K / GROUP]),
            tensor_map_d: tmap(io.d, [N0, 0]),
        },
    );
    block_times_one_weight(l, io);
}

/// Two weights in one: the queries, keys and values of Qwen3.6's recurrent layers, then `z`.
/// The last two are DeepSeek-V4-Flash's: the queries' first product with the keys and values, and
/// gate and up of its shared expert on one of four GPUs.
#[kernel_contract(
    { binary: DGSWAB_N12288_K2048_B128X16_S8_C1, K: 2048, N0: 8192, N1: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DGSWAB_N1536_K4096_B128X16_S8_C1, K: 4096, N0: 1024, N1: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DGSWAB_N1024_K4096_B128X16_S8_C1, K: 4096, N0: 2048 / 4, N1: 2048 / 4, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
)]
pub fn fp8_matmul2<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const GROUP: usize,
    const ALIGN: usize,
    const SMS: usize,
    rows: Live<ROWS>,
>(
    io: block_times_two_weights::Buffers<
        bf16,
        fp8_e4m3,
        f32,
        K,
        N0,
        N1,
        GROUP,
        GROUP,
        { round_up(ROWS, ALIGN) },
        rows,
    >,
) {
    let l = launch(
        [SMS],
        binary {
            gmem_d: io.d,
            scales_a: io.w_scale,
            problem_input: fields {
                shape_n: ROWS,
                grouped_layout: NULL,
            },
            tensor_map_a: tmap(io.w, [K, N0 + N1]),
            tensor_map_b: tmap(io.a, [K, 0]),
            tensor_map_scales_b: tmap(io.a_scale, [0, K / GROUP]),
            tensor_map_d: tmap(io.d, [N0 + N1, 0]),
        },
    );
    block_times_two_weights(l, io);
}

/// Three weights in one: q, k and v. In Qwen3.6's q each head is followed by its gate. The second
/// row is the kept rows of the three layers of DeepSeek-V4-Flash's drafter, all made of one row.
#[kernel_contract(
    { binary: DGSWAB_N9216_K2048_B128X16_S8_C1, K: 2048, N0: 8192, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DGSWAB_N1536_K4096_B128X16_S8_C1, K: 4096, N0: 512, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
)]
pub fn fp8_matmul3<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    const GROUP: usize,
    const ALIGN: usize,
    const SMS: usize,
    rows: Live<ROWS>,
>(
    io: block_times_three_weights::Buffers<
        bf16,
        fp8_e4m3,
        f32,
        K,
        N0,
        N1,
        N2,
        GROUP,
        GROUP,
        { round_up(ROWS, ALIGN) },
        rows,
    >,
) {
    let l = launch(
        [SMS],
        binary {
            gmem_d: io.d,
            scales_a: io.w_scale,
            problem_input: fields {
                shape_n: ROWS,
                grouped_layout: NULL,
            },
            tensor_map_a: tmap(io.w, [K, N0 + N1 + N2]),
            tensor_map_b: tmap(io.a, [K, 0]),
            tensor_map_scales_b: tmap(io.a_scale, [0, K / GROUP]),
            tensor_map_d: tmap(io.d, [N0 + N1 + N2, 0]),
        },
    );
    block_times_three_weights(l, io);
}
