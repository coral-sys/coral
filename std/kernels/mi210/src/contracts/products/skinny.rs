//! vLLM's matmul for one to four rows, where its local memory holds the inputs of all of them. The
//! rows that say `on: UNSERVED` are Gemma 3 27B's and Llama 3.1 8B's products on each of two GPUs.
//! The word means that no place of the text's own list has them, not that nobody runs them:
//! `catalog/h5376.rs` and `catalog/products.rs` serve them.
use crate::binaries::code::{
    WVSPLITK_BF16_K2048_Y2_U2_N1, WVSPLITK_BF16_K2048_Y4_U1_N4, WVSPLITK_BF16_MF_Y2_U1_N3,
    WVSPLITK_BF16_MF_Y2_U1_N4, WVSPLITK_BF16_Y2_U1_N1, WVSPLITK_BF16_Y2_U1_N2,
    WVSPLITK_BF16_Y2_U1_N3,
};
use crate::picks::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::product::{times_one_weight, times_two_weights, times_three_weights};
use coral_plan_schema::binary::Binary;

/// The builds for one and two rows, and the one for one row: what a row of a contract may take,
/// where not all three.
pub(crate) const WV_BY_ROWS_1_2: &[&Binary] = WV_BY_ROWS.split_at(2).0;
pub(crate) const WV_BY_ROWS_1: &[&Binary] = WV_BY_ROWS.split_at(1).0;
/// The builds for one to four rows of a layer's products whose weights stand twice on a card, read
/// from the copy that is laid out as in the model's file: Gemma 3 27B's narrow products, and all
/// four of Llama 3.1 8B's. The builds for three and four rows turn on the source's switch for the
/// matrix instructions, which vLLM sets for the MI300 alone. They made a step of Gemma's 0.7 and
/// 1.3 ms shorter, those for one and two rows 0.1 and 0.2. Llama's products of 32 layers at four
/// rows took 5.7 ms by them, and 6.6 by the library on weights stored by input.
pub(crate) const WV_1_TO_4: &[&Binary] = &[
    &WVSPLITK_BF16_Y2_U1_N1,
    &WVSPLITK_BF16_Y2_U1_N2,
    &WVSPLITK_BF16_MF_Y2_U1_N3,
    &WVSPLITK_BF16_MF_Y2_U1_N4,
];
/// The builds of Gemma 3 27B's head, which has a plan of three rows too. For one row it has vLLM's
/// own build, which takes two words of the weight a turn: the quicker one at so wide a product.
pub(crate) const WV_WIDE: &[&Binary] = &[
    &WVSPLITK_BF16_K2048_Y2_U2_N1,
    &WVSPLITK_BF16_Y2_U1_N2,
    &WVSPLITK_BF16_Y2_U1_N3,
    &WVSPLITK_BF16_K2048_Y4_U1_N4,
];

/// The product with one weight. `CUS` is the device's compute units, one group each; `WAVES` the
/// waves a group, vLLM's `mindiv` of the passes over the outputs, which are a whole number of the
/// build's tile. With `PICKED`, the row is a gathered one, one and no more, and row `p` is token
/// row `pick_rows[p]`.
///
/// The kernel keeps the inputs of all its rows in local memory, an array of 32,768 numbers. `SPARE`
/// is what they leave of it: a row of the contract with a build that needs more does not compile,
/// and nothing else would say so, since the kernel writes past the array without an error.
///
/// It loads `LOADED` inputs at once, so `K` is a multiple, and counts the numbers of a weight, and
/// their bytes, in 32 bits (`wvsplitk.family`).
///
/// `workspace` is empty: a product's entry has one, for the library's builds. Given as the bias, an
/// empty buffer is a null pointer, of whatever format.
#[kernel_contract(
    { binary: each WV_BY_ROWS, K: 4096, N0: 4096, CUS: 104, PICKED: false, on: ONE_GPU_ROWS_1_4 },
    { binary: each WV_BY_ROWS_1_2, K: 14336, N0: 4096, CUS: 104, PICKED: false, on: ONE_GPU_ROWS_1_2 },
    { binary: each WV_BY_ROWS, K: 4096, N0: 128_256, CUS: 104, PICKED: false, on: ONE_GPU_ROWS_1_4 },
    { binary: each WV_BY_ROWS_1, K: 4096, N0: 128_256, CUS: 104, PICKED: true, on: ONE_GPU_PROMPT },
    { binary: each WV_BY_ROWS, K: 4096, N0: 64_128, CUS: 104, PICKED: false, on: TWO_GPU_ROWS_1_4_HALF },
    { binary: each WV_1_TO_4, K: 2048, N0: 5376, CUS: 104, PICKED: false, on: UNSERVED },
    { binary: each WV_WIDE, K: 5376, N0: 131_104, CUS: 104, PICKED: false, on: UNSERVED },
    { binary: each WV_BY_ROWS_1, K: 5376, N0: 131_104, CUS: 104, PICKED: true, on: UNSERVED },
    { binary: each WV_1_TO_4, K: 2048, N0: 4096, CUS: 104, PICKED: false, on: UNSERVED },
    { binary: each WV_1_TO_4, K: 7168, N0: 4096, CUS: 104, PICKED: false, on: UNSERVED },
)]
pub fn skinny1<
    const K: usize,
    const N0: usize,
    const CUS: usize,
    const PICKED: bool,
    emitted: Live<ROWS>,
    rows: Param,
    binary: Each<ROWS, WV_YTILE, WV_N, LOADED, NUMBERS_MOST>,
>(
    io: times_one_weight::Buffers<bf16, K, N0, emitted>,
    workspace: Scratch![f32; 0],
) {
    let WAVES = mindiv(N0 / WV_YTILE, CUS, 16);
    checks![K % LOADED == 0, K * N0 <= NUMBERS_MOST, K * WV_N <= 32_768];
    let l = launch(
        [CUS],
        binary {
            K: K,
            Kbp: K,
            Kap: K,
            M: N0,
            Bx: 1,
            By: 1,
            B: io.w,
            A: io.x,
            BIAS: NULL,
            C: io.d,
            _WvPrGrp: WAVES,
            CuCount: CUS,
        },
    );
    if PICKED {
        let pick_rows = facts![i32; emitted];
        requires![at l: picks::<emitted, rows>(pick_rows)];
    }
    times_one_weight(l, io);
}

/// The product with two weights, stored one after the other: the kernel sees one matrix of
/// `N0 + N1` outputs.
#[kernel_contract(
    { binary: each WV_BY_ROWS, K: 4096, N0: 14336, N1: 14336, CUS: 104, on: ONE_GPU_ROWS_1_4 },
    { binary: each WV_1_TO_4, K: 4096, N0: 7168, N1: 7168, CUS: 104, on: UNSERVED },
    { binary: each WV_1_TO_4, K: 8192, N0: 512, N1: 512, CUS: 104, on: UNSERVED },
)]
pub fn skinny2<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const CUS: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WV_YTILE, WV_N, LOADED, NUMBERS_MOST>,
>(
    io: times_two_weights::Buffers<bf16, K, N0, N1, rows>,
    workspace: Scratch![f32; 0],
) {
    let WAVES = mindiv((N0 + N1) / WV_YTILE, CUS, 16);
    checks![
        K % LOADED == 0,
        K * (N0 + N1) <= NUMBERS_MOST,
        K * WV_N <= 32_768
    ];
    let l = launch(
        [CUS],
        binary {
            K: K,
            Kbp: K,
            Kap: K,
            M: N0 + N1,
            Bx: 1,
            By: 1,
            B: io.w,
            A: io.x,
            BIAS: NULL,
            C: io.d,
            _WvPrGrp: WAVES,
            CuCount: CUS,
        },
    );
    times_two_weights(l, io);
}

/// The product with three weights, stored so too: `N0 + N1 + N2` outputs.
#[kernel_contract(
    { binary: each WV_BY_ROWS, K: 4096, N0: 4096, N1: 1024, N2: 1024, CUS: 104, on: ONE_GPU_ROWS_1_4 },
    { binary: each WV_1_TO_4, K: 5376, N0: 2048, N1: 1024, N2: 1024, CUS: 104, on: UNSERVED },
    { binary: each WV_1_TO_4, K: 4096, N0: 2048, N1: 512, N2: 512, CUS: 104, on: UNSERVED },
)]
pub fn skinny3<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    const CUS: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, WV_YTILE, WV_N, LOADED, NUMBERS_MOST>,
>(
    io: times_three_weights::Buffers<bf16, K, N0, N1, N2, rows>,
    workspace: Scratch![f32; 0],
) {
    let WAVES = mindiv((N0 + N1 + N2) / WV_YTILE, CUS, 16);
    checks![
        K % LOADED == 0,
        K * (N0 + N1 + N2) <= NUMBERS_MOST,
        K * WV_N <= 32_768
    ];
    let l = launch(
        [CUS],
        binary {
            K: K,
            Kbp: K,
            Kap: K,
            M: N0 + N1 + N2,
            Bx: 1,
            By: 1,
            B: io.w,
            A: io.x,
            BIAS: NULL,
            C: io.d,
            _WvPrGrp: WAVES,
            CuCount: CUS,
        },
    );
    times_three_weights(l, io);
}
