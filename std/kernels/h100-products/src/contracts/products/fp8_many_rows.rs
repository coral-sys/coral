//! The matrix products on FP8 codes for 32 rows and more: DeepGEMM's kernel with the rows as its
//! left operand, which vLLM runs from 32 rows on. Below that it runs the one of
//! [`fp8_matmul`](super::fp8_matmul), whose operands are exchanged; the numbers are the same, and
//! what is said there of codes, scales and tensor maps holds here.
//!
//! The rows' codes lie in tiles of 32 to 256 rows and the weight's in tiles of 16 to 192 outputs.
//! Each build is right for any number of rows; DeepGEMM's own rule names the one that is taken for
//! a count of rows (`kernels/sm90-fp8-linear/picks.txt`).
//!
//! **Builds in clusters.** For prompts that rule takes builds in which two blocks work together.
//! They take the same arguments, and the cluster of 2 blocks, of which the grid of 132 is a
//! multiple, stands in their manifests and so in their launch digests.
//!
//! **The rows' codes and the weight's exchanged** would compile: both have one format, and where a
//! buffer has as many rows as the weight has outputs one shape. The server refuses a map that ends
//! past its buffer; a plan cannot exchange them, for each is an input of the graph; and that this
//! text does not is held by a test, against the kernels' own order (`tests/declared.rs`,
//! `an_fp8_product_has_its_rows_and_its_weight_in_their_places`).
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::product_codes::{
    block_times_one_weight, block_times_two_weights, block_times_three_weights,
};

/// One weight: Qwen3.6's output projections, with the builds for 32, for 257 to 512 and for 1,025
/// to 2,048 rows, then those for 33 to 64, 65 to 128, 129 to 256 and 513 to 1,024, and the one in
/// clusters for 2,049 to 8,192.
///
/// The next thirteen are DeepSeek-V4-Flash's on one of four GPUs: the queries' second product (16
/// heads of 512) and the output's last, each with the builds for 32, for 512 and for 2,048 rows,
/// which DeepGEMM's rule takes at 4,096 too; then both with those that DeepGEMM's rule takes for 33
/// to 64 rows and for 192, the steps over draft tokens, and with its own for pieces of prompts of
/// 128 rows and of 1,024. The last five are its drafter's first product, whole, for 32, 48, 192,
/// 512 and 2,048 rows.
#[kernel_contract(
    { binary: DG1D2D_N2048_K4096_B32X16_S16_C1, K: 4096, N0: 2048, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N2048_K4096_B64X128_S8_C1, K: 4096, N0: 2048, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N2048_K4096_B256X128_S3_C1, K: 4096, N0: 2048, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N2048_K4096_B64X16_S16_C1, K: 4096, N0: 2048, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N2048_K4096_B64X32_S16_C1, K: 4096, N0: 2048, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N2048_K4096_B128X128_S5_C1, K: 4096, N0: 2048, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N2048_K4096_B256X128_S3_C2A, K: 4096, N0: 2048, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N8192_K1024_B32X64_S16_C1, K: 1024, N0: 16 * 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N8192_K1024_B256X128_S3_C1, K: 1024, N0: 16 * 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N8192_K1024_B256X128_S3_C2A, K: 1024, N0: 16 * 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K2048_B32X32_S16_C1, K: 2048, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K2048_B128X128_S5_C1, K: 2048, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K2048_B256X128_S3_C2A, K: 2048, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N8192_K1024_B64X64_S13_C1, K: 1024, N0: 16 * 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N8192_K1024_B64X96_S10_C2B, K: 1024, N0: 16 * 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K2048_B64X32_S16_C1, K: 2048, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K2048_B64X96_S10_C1, K: 2048, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N8192_K1024_B64X128_S8_C1, K: 1024, N0: 16 * 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K2048_B64X64_S13_C1, K: 2048, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K2048_B256X128_S3_C1, K: 2048, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K12288_B32X32_S16_C1, K: 12288, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K12288_B64X32_S16_C1, K: 12288, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K12288_B64X96_S10_C1, K: 12288, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K12288_B128X128_S5_C1, K: 12288, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N4096_K12288_B256X128_S3_C2A, K: 12288, N0: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
)]
pub fn fp8_many1<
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
            sfb: io.w_scale,
            shape_m: ROWS,
            shape_n: N0,
            shape_k: K,
            tensor_map_a: tmap(io.a, [K, 0]),
            tensor_map_b: tmap(io.w, [K, N0]),
            tensor_map_d: tmap(io.d, [N0, 0]),
            tensor_map_sfa: tmap(io.a_scale, [0, K / GROUP]),
        },
    );
    block_times_one_weight(l, io);
}

/// Two weights in one: the queries, keys and values of Qwen3.6's recurrent layers, then `z`. The
/// build for 32 rows, then those in clusters for 257 to 512 and for 513 to 8,192, then those for 33
/// to 64 and 65 to 128.
///
/// The rest are DeepSeek-V4-Flash's on one of four GPUs: the short query with the row that is key
/// and value, and a quarter of the shared expert's gate and up, each with the builds for 32, for
/// 512 and for 2,048 rows, then with those for the steps over drafted tokens and for pieces of
/// prompts of 128 rows and of 1,024, and the last two with those for 2,049 to 4,096.
#[kernel_contract(
    { binary: DG1D2D_N12288_K2048_B32X96_S13_C1, K: 2048, N0: 8192, N1: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N12288_K2048_B128X192_S4_C2B, K: 2048, N0: 8192, N1: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N12288_K2048_B256X128_S3_C2A, K: 2048, N0: 8192, N1: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N12288_K2048_B64X96_S10_C1, K: 2048, N0: 8192, N1: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N12288_K2048_B128X96_S7_C1, K: 2048, N0: 8192, N1: 4096, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B32X16_S16_C1, K: 4096, N0: 1024, N1: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B64X96_S10_C1, K: 4096, N0: 1024, N1: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B128X192_S4_C1, K: 4096, N0: 1024, N1: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1024_K4096_B32X16_S16_C1, K: 4096, N0: 2048 / 4, N1: 2048 / 4, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1024_K4096_B64X64_S13_C1, K: 4096, N0: 2048 / 4, N1: 2048 / 4, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1024_K4096_B128X128_S5_C1, K: 4096, N0: 2048 / 4, N1: 2048 / 4, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B64X16_S16_C1, K: 4096, N0: 1024, N1: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B64X48_S15_C1, K: 4096, N0: 1024, N1: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1024_K4096_B64X16_S16_C1, K: 4096, N0: 2048 / 4, N1: 2048 / 4, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1024_K4096_B64X32_S16_C1, K: 4096, N0: 2048 / 4, N1: 2048 / 4, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B64X32_S16_C1, K: 4096, N0: 1024, N1: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B128X96_S7_C1, K: 4096, N0: 1024, N1: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1024_K4096_B64X128_S8_C1, K: 4096, N0: 2048 / 4, N1: 2048 / 4, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B128X192_S4_C2B, K: 4096, N0: 1024, N1: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1024_K4096_B256X128_S3_C1, K: 4096, N0: 2048 / 4, N1: 2048 / 4, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
)]
pub fn fp8_many2<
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
            sfb: io.w_scale,
            shape_m: ROWS,
            shape_n: N0 + N1,
            shape_k: K,
            tensor_map_a: tmap(io.a, [K, 0]),
            tensor_map_b: tmap(io.w, [K, N0 + N1]),
            tensor_map_d: tmap(io.d, [N0 + N1, 0]),
            tensor_map_sfa: tmap(io.a_scale, [0, K / GROUP]),
        },
    );
    block_times_two_weights(l, io);
}

/// Three weights in one: q, k and v. In Qwen3.6's q each head is followed by its gate. The build
/// for 32 rows, then those in clusters for 257 to 512 and for 513 to 2,048, then those for 33 to 64
/// and 65 to 128, and the one in clusters for 2,049 to 8,192. The last six are the kept rows of the
/// three layers of DeepSeek-V4-Flash's drafter, for 32, 48, 192, 512, 2,048 and 4,096 rows.
#[kernel_contract(
    { binary: DG1D2D_N9216_K2048_B32X80_S15_C1, K: 2048, N0: 8192, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N9216_K2048_B128X144_S5_C2B, K: 2048, N0: 8192, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N9216_K2048_B128X192_S4_C2B, K: 2048, N0: 8192, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N9216_K2048_B64X80_S11_C1, K: 2048, N0: 8192, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N9216_K2048_B64X144_S7_C1, K: 2048, N0: 8192, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N9216_K2048_B256X128_S3_C2A, K: 2048, N0: 8192, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B32X16_S16_C1, K: 4096, N0: 512, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B64X16_S16_C1, K: 4096, N0: 512, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B64X48_S15_C1, K: 4096, N0: 512, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B64X96_S10_C1, K: 4096, N0: 512, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B128X192_S4_C1, K: 4096, N0: 512, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_N1536_K4096_B128X192_S4_C2B, K: 4096, N0: 512, N1: 512, N2: 512, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
)]
pub fn fp8_many3<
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
            sfb: io.w_scale,
            shape_m: ROWS,
            shape_n: N0 + N1 + N2,
            shape_k: K,
            tensor_map_a: tmap(io.a, [K, 0]),
            tensor_map_b: tmap(io.w, [K, N0 + N1 + N2]),
            tensor_map_d: tmap(io.d, [N0 + N1 + N2, 0]),
            tensor_map_sfa: tmap(io.a_scale, [0, K / GROUP]),
        },
    );
    block_times_three_weights(l, io);
}
