//! The matrix products on the pinned library, one build a bucket of rows. The `G3_TP2` lists are
//! the products at hidden width 5,376 on each of two GPUs.
use crate::picks::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::product::{
    times_one_weight, product1_by_input, times_two_weights, product2_by_input, times_three_weights,
    product3_by_input,
};

/// The product with one weight. With `PICKED`, the rows are the gathered ones and row `p` is token
/// row `pick_rows[p]`.
#[kernel_contract(
    { binary: each LT_L31_TP1_O, K: 4096, N0: 4096, PICKED: false, on: ONE_GPU_ROWS_8_2048 },
    { binary: each LT_L31_TP1_DOWN, K: 14336, N0: 4096, PICKED: false, on: ONE_GPU_ROWS_4_2048 },
    { binary: each LT_L31_TP1_HEAD, K: 4096, N0: 128_256, PICKED: false, on: ONE_GPU_ROWS_8_32 },
    { binary: each LT_L31_TP1_HEAD, K: 4096, N0: 128_256, PICKED: true, on: ONE_GPU_REQUESTS },
    { binary: each LT_L31_TP2_HEAD, K: 4096, N0: 64_128, PICKED: false, on: TWO_GPU_ROWS_8_32_HALF },
    { binary: each LT_L31_TP2_HEAD, K: 4096, N0: 64_128, PICKED: true, on: TWO_GPU_MIXED_HALF },
    { binary: each LT_G3_TP2_HEAD, K: 5376, N0: 131_104, PICKED: false, on: UNSERVED },
    { binary: each LT_G3_TP2_HEAD, K: 5376, N0: 131_104, PICKED: true, on: UNSERVED },
)]
pub fn matmul1<
    const K: usize,
    const N0: usize,
    const PICKED: bool,
    emitted: Live<ROWS>,
    rows: Param,
    binary: Each<ROWS, WORKSPACE_MAX>,
>(
    io: times_one_weight::Buffers<bf16, K, N0, emitted>,
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    built(binary { K: K, N: N0 });
    let l = call(binary {
        weight: io.w,
        x: io.x,
        d: io.d,
        rows: ROWS,
        workspace: both(workspace),
        workspace_bytes: WORKSPACE_MAX,
    });
    // a library's work area. No source that we have shows that what stood there before changes no
    // result, and we found no sentence of the vendor that says so; it is believed.
    changes_nothing![at l: all_of(workspace)];
    if PICKED {
        let pick_rows = facts![i32; emitted];
        requires![at l: picks::<emitted, rows>(pick_rows)];
    }
    times_one_weight(l, io);
}

/// The product with two weights: gate and up.
#[kernel_contract(
    { binary: each LT_L31_TP1_GATE_UP, K: 4096, N0: 14336, N1: 14336, on: ONE_GPU_ROWS_8_2048 },
    { binary: each LT_L31_DRAFT_TP2_KV, K: 8192, N0: 512, N1: 512, on: UNSERVED },
)]
pub fn matmul2<
    const K: usize,
    const N0: usize,
    const N1: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WORKSPACE_MAX>,
>(
    io: times_two_weights::Buffers<bf16, K, N0, N1, rows>,
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    let l = call(binary {
        weight: io.w,
        x: io.x,
        d: io.d,
        rows: ROWS,
        workspace: both(workspace),
        workspace_bytes: WORKSPACE_MAX,
    });
    // a library's work area. No source that we have shows that what stood there before changes no
    // result, and we found no sentence of the vendor that says so; it is believed.
    changes_nothing![at l: all_of(workspace)];
    built(binary { K: K, N: N0 + N1 });
    times_two_weights(l, io);
}

/// The product with three weights: q, k and v.
#[kernel_contract(
    { binary: each LT_L31_TP1_QKV, K: 4096, N0: 4096, N1: 1024, N2: 1024, on: ONE_GPU_ROWS_8_2048 },
)]
pub fn matmul3<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WORKSPACE_MAX>,
>(
    io: times_three_weights::Buffers<bf16, K, N0, N1, N2, rows>,
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    let l = call(binary {
        weight: io.w,
        x: io.x,
        d: io.d,
        rows: ROWS,
        workspace: both(workspace),
        workspace_bytes: WORKSPACE_MAX,
    });
    // a library's work area. No source that we have shows that what stood there before changes no
    // result, and we found no sentence of the vendor that says so; it is believed.
    changes_nothing![at l: all_of(workspace)];
    built(binary {
        K: K,
        N: N0 + N1 + N2,
    });
    times_three_weights(l, io);
}

/// The product with one weight that is stored a row for each input.
#[kernel_contract(
    { binary: each LT_G3_TP2_O, K: 2048, N0: 5376, on: UNSERVED },
    { binary: each LT_G3_TP2_DOWN, K: 10752, N0: 5376, on: UNSERVED },
    { binary: each LT_L31_TP2_O, K: 2048, N0: 4096, on: TWO_GPU_REDUCE_HALF },
    { binary: each LT_L31_TP2_DOWN, K: 7168, N0: 4096, on: TWO_GPU_REDUCE_HALF },
    { binary: each LT_L31_DRAFT_START, K: 12288, N0: 4096, on: UNSERVED },
    { binary: each LT_L31_DRAFT_TP2_HEAD, K: 4096, N0: 16000, on: UNSERVED },
)]
pub fn matmul1_by_input<
    const K: usize,
    const N0: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WORKSPACE_MAX>,
>(
    io: product1_by_input::Buffers<bf16, K, N0, rows>,
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    let l = call(binary {
        weight: io.w,
        x: io.x,
        d: io.d,
        rows: ROWS,
        workspace: both(workspace),
        workspace_bytes: WORKSPACE_MAX,
    });
    // a library's work area. No source that we have shows that what stood there before changes no
    // result, and we found no sentence of the vendor that says so; it is believed.
    changes_nothing![at l: all_of(workspace)];
    built(binary {
        K: K,
        N: N0,
        WEIGHT_TRANSPOSED: 0,
    });
    product1_by_input(l, l, io);
}

/// The product with two weights, gate and up, stored a row for each input, the two side by side.
#[kernel_contract(
    { binary: each LT_G3_TP2_GATE_UP, K: 5376, N0: 10752, N1: 10752, on: UNSERVED },
    { binary: each LT_L31_TP2_GATE_UP, K: 4096, N0: 7168, N1: 7168, on: TWO_GPU_HALF },
)]
pub fn matmul2_by_input<
    const K: usize,
    const N0: usize,
    const N1: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WORKSPACE_MAX>,
>(
    io: product2_by_input::Buffers<bf16, K, N0, N1, rows>,
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    let l = call(binary {
        weight: io.w,
        x: io.x,
        d: io.d,
        rows: ROWS,
        workspace: both(workspace),
        workspace_bytes: WORKSPACE_MAX,
    });
    // a library's work area. No source that we have shows that what stood there before changes no
    // result, and we found no sentence of the vendor that says so; it is believed.
    changes_nothing![at l: all_of(workspace)];
    built(binary {
        K: K,
        N: N0 + N1,
        WEIGHT_TRANSPOSED: 0,
    });
    product2_by_input(l, l, io);
}

/// The product with three weights, q, k and v, stored a row for each input, the three side by side.
#[kernel_contract(
    { binary: each LT_G3_TP2_QKV, K: 5376, N0: 2048, N1: 1024, N2: 1024, on: UNSERVED },
    { binary: each LT_L31_TP2_QKV, K: 4096, N0: 2048, N1: 512, N2: 512, on: TWO_GPU_HALF },
    { binary: each LT_L31_DRAFT_TP2_QKV, K: 8192, N0: 2048, N1: 512, N2: 512, on: UNSERVED },
)]
pub fn matmul3_by_input<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WORKSPACE_MAX>,
>(
    io: product3_by_input::Buffers<bf16, K, N0, N1, N2, rows>,
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    let l = call(binary {
        weight: io.w,
        x: io.x,
        d: io.d,
        rows: ROWS,
        workspace: both(workspace),
        workspace_bytes: WORKSPACE_MAX,
    });
    // a library's work area. No source that we have shows that what stood there before changes no
    // result, and we found no sentence of the vendor that says so; it is believed.
    changes_nothing![at l: all_of(workspace)];
    built(binary {
        K: K,
        N: N0 + N1 + N2,
        WEIGHT_TRANSPOSED: 0,
    });
    product3_by_input(l, l, io);
}
