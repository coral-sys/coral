//! The weights of a product stored a row for each input, once at the load, for the products that
//! read them so (`matmul1_by_input` and its two neighbours), and the products of few rows that read
//! them.
use crate::binaries::code::{
    FEW_ROWS_BY_INPUT_N12, FEW_ROWS_BY_INPUT_N16, FEW_ROWS_BY_INPUT_N4, FEW_ROWS_BY_INPUT_N8,
    RANGES_ADDED, STORE_BY_INPUT_BF16,
};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::product::{
    product1_by_input, product3_by_input, stored1_by_input, stored2_by_input, stored3_by_input,
};
use coral_plan_schema::binary::Binary;

/// One weight. `THREADS` is the most that a launch may have along one axis (HIP: below 2^32): one a
/// number here.
#[kernel_contract(
    { binary: STORE_BY_INPUT_BF16, K: 2048, N0: 5376, THREADS: 4_294_967_295, on: UNSERVED },
    { binary: STORE_BY_INPUT_BF16, K: 10752, N0: 5376, THREADS: 4_294_967_295, on: UNSERVED },
    { binary: STORE_BY_INPUT_BF16, K: 2048, N0: 4096, THREADS: 4_294_967_295, on: UNSERVED },
    { binary: STORE_BY_INPUT_BF16, K: 7168, N0: 4096, THREADS: 4_294_967_295, on: UNSERVED },
    { binary: STORE_BY_INPUT_BF16, K: 12288, N0: 4096, THREADS: 4_294_967_295, on: UNSERVED },
    { binary: STORE_BY_INPUT_BF16, K: 4096, N0: 16000, THREADS: 4_294_967_295, on: UNSERVED },
)]
pub fn store1_by_input<const K: usize, const N0: usize, const THREADS: usize, BLOCK: Of<binary>>(
    io: stored1_by_input::Buffers<bf16, K, N0>,
) {
    checks![round_up(N0 * K, BLOCK) <= THREADS];
    let l = launch(
        [div_ceil(N0 * K, BLOCK)],
        binary {
            from: io.from,
            to: io.to,
            outputs: N0,
            inputs: K,
        },
    );
    stored1_by_input(l, io);
}

/// Two weights, one behind the other: the kernel takes them as one with the outputs of both.
#[kernel_contract(
    { binary: STORE_BY_INPUT_BF16, K: 5376, N0: 10752, N1: 10752, THREADS: 4_294_967_295, on: UNSERVED },
    { binary: STORE_BY_INPUT_BF16, K: 4096, N0: 7168, N1: 7168, THREADS: 4_294_967_295, on: UNSERVED },
)]
pub fn store2_by_input<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const THREADS: usize,
    BLOCK: Of<binary>,
>(
    io: stored2_by_input::Buffers<bf16, K, N0, N1>,
) {
    checks![round_up((N0 + N1) * K, BLOCK) <= THREADS];
    let l = launch(
        [div_ceil((N0 + N1) * K, BLOCK)],
        binary {
            from: io.from,
            to: io.to,
            outputs: N0 + N1,
            inputs: K,
        },
    );
    stored2_by_input(l, io);
}

/// Three weights, as two.
#[kernel_contract(
    { binary: STORE_BY_INPUT_BF16, K: 5376, N0: 2048, N1: 1024, N2: 1024, THREADS: 4_294_967_295, on: UNSERVED },
    { binary: STORE_BY_INPUT_BF16, K: 4096, N0: 2048, N1: 512, N2: 512, THREADS: 4_294_967_295, on: UNSERVED },
    { binary: STORE_BY_INPUT_BF16, K: 8192, N0: 2048, N1: 512, N2: 512, THREADS: 4_294_967_295, on: UNSERVED },
)]
pub fn store3_by_input<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    const THREADS: usize,
    BLOCK: Of<binary>,
>(
    io: stored3_by_input::Buffers<bf16, K, N0, N1, N2>,
) {
    checks![round_up((N0 + N1 + N2) * K, BLOCK) <= THREADS];
    let l = launch(
        [div_ceil((N0 + N1 + N2) * K, BLOCK)],
        binary {
            from: io.from,
            to: io.to,
            outputs: N0 + N1 + N2,
            inputs: K,
        },
    );
    stored3_by_input(l, io);
}

/// This project's kernel for few rows and weights by input, one build for up to so many rows.
/// **Measured** (one MI210, the products of 62 layers of Gemma 3 27B in the step's order, with the
/// norms and the activation between them): q, k and v, o and down by it 20.8, 21.3 and 22.1 ms at
/// 1, 4 and 8 rows for 24.6, 24.9 and 25.1 by the library, and 22.3 and 22.6 at 12 and 16 for 23.9
/// and 24.1. From 24 rows on, and for gate and up, the best of the library's builds is as quick or
/// quicker.
pub(crate) const FEW_ROWS: &[&Binary] = &[
    &FEW_ROWS_BY_INPUT_N4,
    &FEW_ROWS_BY_INPUT_N8,
    &FEW_ROWS_BY_INPUT_N12,
    &FEW_ROWS_BY_INPUT_N16,
];

/// One weight and few rows. The first launch leaves for each of `PARTS` ranges of the inputs the
/// sums over that range, 128 outputs a group; the second adds the ranges in their order and rounds
/// once. `PARTS` is as many as give each of the card's 104 compute units a group at the most. A
/// lane takes `AT_ONCE` inputs into one instruction.
#[kernel_contract(
    { added: RANGES_ADDED, binary: each FEW_ROWS, K: 2048, N0: 5376, PARTS: 2, AT_ONCE: 4, on: UNSERVED },
    { added: RANGES_ADDED, binary: each FEW_ROWS, K: 10752, N0: 5376, PARTS: 2, AT_ONCE: 4, on: UNSERVED },
)]
pub fn few_rows1_by_input<
    const K: usize,
    const N0: usize,
    const PARTS: usize,
    const AT_ONCE: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, ROWS_HI, OUTPUTS>,
    ADDED_BLOCK: Of<added, BLOCK>,
>(
    io: product1_by_input::Buffers<bf16, K, N0, rows>,
    shares: Scratch![f32; PARTS, ROWS_HI * N0],
) {
    checks![K % AT_ONCE == 0, N0 % OUTPUTS == 0];
    let ranges = launch(
        [N0 / OUTPUTS * PARTS],
        binary {
            w: io.w,
            x: io.x,
            shares: &mut shares,
            rows: ROWS,
            K: K,
            M: N0,
            parts: PARTS,
        },
    );
    let second = launch(
        [div_ceil(ROWS * N0, ADDED_BLOCK)],
        added {
            shares: &shares,
            y: io.d,
            rows: ROWS,
            held: ROWS_HI,
            M: N0,
            parts: PARTS,
        },
    )
    .after(ranges);
    requires![at [ranges, second]: ROWS <= ROWS_HI];
    product1_by_input(ranges, second, io);
}

/// Three weights, q, k and v, stored side by side: the kernel takes them as one with the outputs of
/// all.
#[kernel_contract(
    { added: RANGES_ADDED, binary: each FEW_ROWS, K: 5376, N0: 2048, N1: 1024, N2: 1024, PARTS: 3, AT_ONCE: 4, on: UNSERVED },
)]
pub fn few_rows3_by_input<
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    const PARTS: usize,
    const AT_ONCE: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS, ROWS_HI, OUTPUTS>,
    ADDED_BLOCK: Of<added, BLOCK>,
>(
    io: product3_by_input::Buffers<bf16, K, N0, N1, N2, rows>,
    shares: Scratch![f32; PARTS, ROWS_HI * (N0 + N1 + N2)],
) {
    checks![K % AT_ONCE == 0, (N0 + N1 + N2) % OUTPUTS == 0];
    let ranges = launch(
        [(N0 + N1 + N2) / OUTPUTS * PARTS],
        binary {
            w: io.w,
            x: io.x,
            shares: &mut shares,
            rows: ROWS,
            K: K,
            M: N0 + N1 + N2,
            parts: PARTS,
        },
    );
    let second = launch(
        [div_ceil(ROWS * (N0 + N1 + N2), ADDED_BLOCK)],
        added {
            shares: &shares,
            y: io.d,
            rows: ROWS,
            held: ROWS_HI,
            M: N0 + N1 + N2,
            parts: PARTS,
        },
    )
    .after(ranges);
    requires![at [ranges, second]: ROWS <= ROWS_HI];
    product3_by_input(ranges, second, io);
}
