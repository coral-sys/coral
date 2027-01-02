//! The matrix products on cuBLASLt, one build a bucket of rows. The library is given the bucket's
//! rows, never the live ones. A build has the workspace that it was recorded with, none where that
//! is 0; it is written and read in the same call.
use crate::picks::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::product::{
    halves_halves_and_one, times_one_weight, product1_stored, times_two_weights, product2_stored,
    times_three_weights,
};

/// The product with one weight. With `PICKED`, the rows are the gathered ones and row `p` is token
/// row `pick_rows[p]`. The rows of `TP2` are one of two GPUs' half: of the inputs for `o` and
/// `down`, whose result is then a part of a sum, of the outputs for the head.
#[kernel_contract(
    { binary: each LT_L31_O, K: 4096, N0: 4096, PICKED: false, on: ONE_GPU },
    { binary: each LT_L31_DOWN, K: 14336, N0: 4096, PICKED: false, on: ONE_GPU },
    { binary: each LT_L31_HEAD, K: 4096, N0: 128_256, PICKED: false, on: ONE_GPU_DECODE },
    { binary: each LT_L31_HEAD, K: 4096, N0: 128_256, PICKED: true, on: ONE_GPU_MIXED },
    { binary: each LT_Q36_OUT, K: 4096, N0: 2048, PICKED: false, on: UNSERVED },
    { binary: each LT_Q36_ROUTER, K: 2048, N0: 256, PICKED: false, on: UNSERVED },
    { binary: each LT_Q36_SHARED_DOWN, K: 512, N0: 2048, PICKED: false, on: UNSERVED },
    { binary: each LT_Q36_HEAD, K: 2048, N0: 248_320, PICKED: false, on: UNSERVED },
    { binary: each LT_Q36_HEAD, K: 2048, N0: 248_320, PICKED: true, on: UNSERVED },
    { binary: each LT_DSV2_Q, K: 2048, N0: 3072, PICKED: false, on: UNSERVED },
    { binary: each LT_DSV2_KV_A, K: 2048, N0: 576, PICKED: false, on: UNSERVED },
    { binary: each LT_DSV2_O, K: 2048, N0: 2048, PICKED: false, on: UNSERVED },
    { binary: each LT_DSV2_DOWN, K: 10_944, N0: 2048, PICKED: false, on: UNSERVED },
    { binary: each LT_DSV2_HEAD, K: 2048, N0: 102_400, PICKED: false, on: UNSERVED },
    { binary: each LT_DSV2_HEAD, K: 2048, N0: 102_400, PICKED: true, on: UNSERVED },
    { binary: each LT_L31_TP2_O, K: 2048, N0: 4096, PICKED: false, on: TWO_GPU_REDUCE_HALF },
    { binary: each LT_L31_TP2_DOWN, K: 7168, N0: 4096, PICKED: false, on: TWO_GPU_REDUCE_HALF },
    { binary: each LT_L31_TP2_HEAD, K: 4096, N0: 64_128, PICKED: false, on: TWO_GPU_DECODE_HALF },
    { binary: each LT_L31_TP2_HEAD, K: 4096, N0: 64_128, PICKED: true, on: TWO_GPU_MIXED_HALF },
    { binary: each LT_Q36FP8_ROUTER, K: 2048, N0: 256, PICKED: false, on: UNSERVED },
    { binary: each LT_Q36FP8_HEAD, K: 2048, N0: 248_320, PICKED: false, on: UNSERVED },
    { binary: each LT_Q36FP8_HEAD, K: 2048, N0: 248_320, PICKED: true, on: UNSERVED },
    { binary: each LT_V4_HEAD, K: 4096, N0: 32_320, PICKED: false, on: UNSERVED },
    { binary: each LT_V4_HEAD, K: 4096, N0: 32_320, PICKED: true, on: UNSERVED },
    { binary: each LT_V4_HEAD_WHOLE, K: 4096, N0: 129_280, PICKED: false, on: UNSERVED },
    { binary: each LT_V4_HEAD_WHOLE, K: 4096, N0: 129_280, PICKED: true, on: UNSERVED },
    { binary: each LT_V4_MARKOV, K: 256, N0: 129_280, PICKED: false, on: UNSERVED },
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

/// The product with one weight, the result in f32: the logit of the gate of Qwen3.6's shared
/// expert, the 64 of DeepSeek-V2-Lite's router and the 256 of DeepSeek-V4-Flash's. A build's
/// workspace need not be a whole number of words, so the buffer ends up to 3 bytes behind it; the
/// library is told the exact size.
#[kernel_contract(
    { binary: each LT_Q36_SHARED_GATE, K: 2048, N0: 1, BITS: 32, on: UNSERVED },
    { binary: each LT_DSV2_ROUTER_F32, K: 2048, N0: 64, BITS: 32, on: UNSERVED },
    { binary: each LT_V4_ROUTER_F32, K: 4096, N0: 256, BITS: 32, on: UNSERVED },
)]
pub fn matmul1_f32<
    const K: usize,
    const N0: usize,
    const BITS: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WORKSPACE_MAX>,
>(
    io: product1_stored::Buffers<bf16, f32, K, N0, rows>,
    workspace: Scratch![f32; div_ceil(WORKSPACE_MAX, size(f32))],
) {
    built(binary {
        K: K,
        N: N0,
        D_BITS: BITS,
    });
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
    product1_stored(l, io);
}

/// Five weights of one row in one product, the results in f32: the values and the gates of
/// DeepSeek-V4-Flash's compressor, those of the index's, and a weight for each of the index's 64
/// heads. A row of the result is `2 * N0 + 2 * N1 + N2` numbers: `keep_raw_rows` takes the first
/// four parts, `index_choice` the last. The last is asked no nearer than bf16, in which vLLM has
/// it. What [`matmul1_f32`] says of the workspace holds here.
#[kernel_contract({ binary: each LT_V4_THREE_OF_A_ROW_F32, K: 4096, N0: 1024, N1: 256, N2: 64, BITS: 32, on: UNSERVED })]
pub fn matmul5_f32<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    const BITS: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WORKSPACE_MAX>,
>(
    io: halves_halves_and_one::Buffers<bf16, f32, K, N0, N1, N2, rows>,
    workspace: Scratch![f32; div_ceil(WORKSPACE_MAX, size(f32))],
) {
    built(binary {
        K: K,
        N: N0 + N0 + N1 + N1 + N2,
        D_BITS: BITS,
    });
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
    halves_halves_and_one(l, io);
}

/// The product with two weights, the results in f32: the value and the gate of DeepSeek-V4-Flash's
/// compressor, for entries of 4 and of 128 positions. A row of the result
/// is the values and then the gates, as `keep_raw_rows` takes it. What [`matmul1_f32`] says of the
/// workspace holds here.
#[kernel_contract(
    { binary: each LT_V4_BLOCKS4_F32, K: 4096, N0: 1024, N1: 1024, BITS: 32, on: UNSERVED },
    { binary: each LT_V4_BLOCKS128_F32, K: 4096, N0: 512, N1: 512, BITS: 32, on: UNSERVED },
)]
pub fn matmul2_f32<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const BITS: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WORKSPACE_MAX>,
>(
    io: product2_stored::Buffers<bf16, f32, K, N0, N1, rows>,
    workspace: Scratch![f32; div_ceil(WORKSPACE_MAX, size(f32))],
) {
    built(binary {
        K: K,
        N: N0 + N1,
        D_BITS: BITS,
    });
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
    product2_stored(l, io);
}

/// The product with two weights: gate and up. In Qwen3.6's recurrent layers the queries, keys and
/// values are one weight, beside `z`, and `b` is one beside `a`.
#[kernel_contract(
    { binary: each LT_L31_GATE_UP, K: 4096, N0: 14336, N1: 14336, on: ONE_GPU },
    { binary: each LT_Q36_QKVZ, K: 2048, N0: 8192, N1: 4096, on: UNSERVED },
    { binary: each LT_Q36_BA_DENSE, K: 2048, N0: 32, N1: 32, on: UNSERVED },
    { binary: each LT_Q36_SHARED_GU, K: 2048, N0: 512, N1: 512, on: UNSERVED },
    { binary: each LT_DSV2_GATE_UP_CAT, K: 2048, N0: 10_944, N1: 10_944, on: UNSERVED },
    { binary: each LT_L31_TP2_GATE_UP, K: 4096, N0: 7168, N1: 7168, on: TWO_GPU_HALF },
    { binary: each LT_Q36FP8_BA_DENSE, K: 2048, N0: 32, N1: 32, on: UNSERVED },
    { binary: each LT_DSV2_Q_KV_CAT, K: 2048, N0: 3072, N1: 576, on: UNSERVED },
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
    built(binary { K: K, N: N0 + N1 });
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
    times_two_weights(l, io);
}

/// The product with three weights: q, k and v. In Qwen3.6's q each head is followed by its gate.
#[kernel_contract(
    { binary: each LT_L31_QKV, K: 4096, N0: 4096, N1: 1024, N2: 1024, on: ONE_GPU },
    { binary: each LT_Q36_QKV, K: 2048, N0: 8192, N1: 512, N2: 512, on: UNSERVED },
    { binary: each LT_L31_TP2_QKV, K: 4096, N0: 2048, N1: 512, N2: 512, on: TWO_GPU_HALF },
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
    built(binary {
        K: K,
        N: N0 + N1 + N2,
    });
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
    times_three_weights(l, io);
}
