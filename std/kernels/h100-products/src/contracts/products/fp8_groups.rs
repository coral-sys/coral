//! The product in groups on FP8 codes: DeepSeek-V4-Flash's attention gives each group of heads a
//! weight of its own.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::product_codes::grouped_product;

/// DeepGEMM's kernel of `fp8_many_rows` with a number of groups, which vLLM runs here at every
/// number of rows. The codes of rows and weights and the result go in as maps with the group
/// outermost; the scales of all groups stand one behind the other. What `fp8_matmul` says of maps
/// and scales holds here. The rows are the builds that DeepGEMM's own rule takes for up to 16, to
/// 32 and to 64 rows, then for 512, for 2,048, for 192, for 128 and for 1,024; each is right for
/// any number of them.
#[kernel_contract(
    { binary: DG1D2D_G2_N1024_K4096_B16X16_S16_C1, GROUPS: 2, K: 4096, N0: 1024, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_G2_N1024_K4096_B32X16_S16_C1, GROUPS: 2, K: 4096, N0: 1024, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_G2_N1024_K4096_B64X16_S16_C1, GROUPS: 2, K: 4096, N0: 1024, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_G2_N1024_K4096_B64X128_S8_C1, GROUPS: 2, K: 4096, N0: 1024, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_G2_N1024_K4096_B256X128_S3_C1, GROUPS: 2, K: 4096, N0: 1024, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_G2_N1024_K4096_B64X48_S15_C1, GROUPS: 2, K: 4096, N0: 1024, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_G2_N1024_K4096_B64X32_S16_C1, GROUPS: 2, K: 4096, N0: 1024, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
    { binary: DG1D2D_G2_N1024_K4096_B128X128_S5_C1, GROUPS: 2, K: 4096, N0: 1024, GROUP: 128, ALIGN: 4, SMS: 132, on: UNSERVED },
)]
pub fn fp8_groups<
    const GROUPS: usize,
    const K: usize,
    const N0: usize,
    const GROUP: usize,
    const ALIGN: usize,
    const SMS: usize,
    rows: Live<ROWS>,
>(
    io: grouped_product::Buffers<
        bf16,
        fp8_e4m3,
        f32,
        GROUPS,
        N0,
        K,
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
            tensor_map_a: tmap(io.a, [K, 0, GROUPS]),
            tensor_map_b: tmap(io.w, [K, N0, GROUPS]),
            tensor_map_d: tmap(io.d, [N0, 0, GROUPS]),
            tensor_map_sfa: tmap(io.a_scale, [0, GROUPS * K / GROUP]),
        },
    );
    grouped_product(l, io);
}
