//! **The dense contracts over all ranks of models that norm by `1 + w`**, Qwen3.6 and Gemma 3: that
//! norm, and the head with the sampler over picked rows, which are values of it. A name's number is
//! the rank that has the value. Each rank does the whole of the norm, a copy each.
use crate::binaries::width_2048::{
    NORMS_PLUS_ONE_1_2048, NORMS_PLUS_ONE_2_256, PICKED_HEADS_GREEDY_OF_1024,
    PICKED_HEADS_GREEDY_OF_2048, PICKED_HEADS_GREEDY_OF_256, PICKED_HEADS_GREEDY_OF_512,
    PICKED_HEADS_ONCE_OF_1024, PICKED_HEADS_ONCE_OF_2048, PICKED_HEADS_ONCE_OF_256,
    PICKED_HEADS_ONCE_OF_512,
};
use crate::binaries::ranks::width_5376::{
    PICKED_HEADS_GREEDY_262208_OF_128, PICKED_HEADS_GREEDY_262208_OF_256,
    PICKED_HEADS_GREEDY_262208_OF_512, PICKED_HEADS_GREEDY_262208_OF_1024,
    PICKED_HEADS_ONCE_262208_OF_128, PICKED_HEADS_ONCE_262208_OF_256,
    PICKED_HEADS_ONCE_262208_OF_512, PICKED_HEADS_ONCE_262208_OF_1024, NORMS_PLUS_ONE_1_5376,
    PICKED_HEADS_SAMPLED_262208_OF_128, PICKED_HEADS_SAMPLED_262208_OF_256,
    PICKED_HEADS_SAMPLED_262208_OF_512, PICKED_HEADS_SAMPLED_262208_OF_1024,
};
use super::V6E_KEPT;
use crate::pools::SLOTS_4_2;
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::facts::picks;

/// Each of `HEADS` heads normed for itself, all by the same weight, a copy on each rank.
#[part]
pub fn norms_plus_one<
    F: Format,
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, HEADS * HEAD],
    x1: In![F; n, HEADS * HEAD],
    x2: In![F; n, HEADS * HEAD],
    x3: In![F; n, HEADS * HEAD],
    x4: In![F; n, HEADS * HEAD],
    x5: In![F; n, HEADS * HEAD],
    x6: In![F; n, HEADS * HEAD],
    x7: In![F; n, HEADS * HEAD],
    w0: In![F; HEAD],
    w1: In![F; HEAD],
    w2: In![F; HEAD],
    w3: In![F; HEAD],
    w4: In![F; HEAD],
    w5: In![F; HEAD],
    w6: In![F; HEAD],
    w7: In![F; HEAD],
    y0: Out![F; n, HEADS * HEAD],
    y1: Out![F; n, HEADS * HEAD],
    y2: Out![F; n, HEADS * HEAD],
    y3: Out![F; n, HEADS * HEAD],
    y4: Out![F; n, HEADS * HEAD],
    y5: Out![F; n, HEADS * HEAD],
    y6: Out![F; n, HEADS * HEAD],
    y7: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    y0 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x0, w0],
    );
    let [x1, w1] = ports![x1, flat(w1, n)];
    y1 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x1, w1],
    );
    let [x2, w2] = ports![x2, flat(w2, n)];
    y2 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x2, w2],
    );
    let [x3, w3] = ports![x3, flat(w3, n)];
    y3 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x3, w3],
    );
    let [x4, w4] = ports![x4, flat(w4, n)];
    y4 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x4, w4],
    );
    let [x5, w5] = ports![x5, flat(w5, n)];
    y5 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x5, w5],
    );
    let [x6, w6] = ports![x6, flat(w6, n)];
    y6 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x6, w6],
    );
    let [x7, w7] = ports![x7, flat(w7, n)];
    y7 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x7, w7],
    );
}

/// The norm of a row by `1 + w`, and that of the key heads.
#[kernel_contract(
    { build: each NORMS_PLUS_ONE_1_2048, HEADS: 1, HEAD: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
    { build: each NORMS_PLUS_ONE_2_256, HEADS: 2, HEAD: 256, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
    { build: each NORMS_PLUS_ONE_1_5376, HEADS: 1, HEAD: 5376, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn all_norms_plus_one<
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: norms_plus_one::Buffers<bf16, HEADS, HEAD, EPS_NUM, EPS_DEN, rows>,
) {
    built(build {
        HEADS,
        HEAD,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    norms_plus_one(io);
    in_ranges![];
}

/// [`super::parts::heads::picked_heads_sampled`], where the rows are values of the norm by `1 + w`:
/// the rows that each rank stores as `kq` are named as that norm's.
#[part]
pub fn picked_heads_plus_one<
    F: Format,
    const K: usize,
    const N0: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    n: Live<PICKS>,
    rows: Live<ROWS>,
>(
    l: Launch,
    pick_rows: In![i32; n],
    x0: In![F; ROWS, K],
    x1: In![F; ROWS, K],
    x2: In![F; ROWS, K],
    x3: In![F; ROWS, K],
    x4: In![F; ROWS, K],
    x5: In![F; ROWS, K],
    x6: In![F; ROWS, K],
    x7: In![F; ROWS, K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    words: In![u32; n, SETTINGS],
    pos: In![i64; n],
    k0: Out![F; n, K],
    k1: Out![F; n, K],
    k2: Out![F; n, K],
    k3: Out![F; n, K],
    k4: Out![F; n, K],
    k5: Out![F; n, K],
    k6: Out![F; n, K],
    k7: Out![F; n, K],
    out0: Out![i64; n],
    out1: Out![i64; n],
    out2: Out![i64; n],
    out3: Out![i64; n],
    out4: Out![i64; n],
    out5: Out![i64; n],
    out6: Out![i64; n],
    out7: Out![i64; n],
) {
    checks![RANKS == 8, VOCAB == RANKS * N0];
    items![n];
    requires![at l: picks::<n, rows>(pick_rows)];
    requires![at l: forall |j < n| 1 <= words[j][TOP_P] && words[j][TOP_P] <= ONE_BITS,
        forall |j < n| words[j][MIN_P] <= ONE_BITS,
    ];
    let r0 = port![x0[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k0 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r0,
    );
    let [w0] = ports![flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r0, w0]);
    let r1 = port![x1[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k1 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r1,
    );
    let [w1] = ports![flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r1, w1]);
    let r2 = port![x2[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k2 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r2,
    );
    let [w2] = ports![flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r2, w2]);
    let r3 = port![x3[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k3 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r3,
    );
    let [w3] = ports![flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r3, w3]);
    let r4 = port![x4[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k4 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r4,
    );
    let [w4] = ports![flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r4, w4]);
    let r5 = port![x5[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k5 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r5,
    );
    let [w5] = ports![flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r5, w5]);
    let r6 = port![x6[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k6 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r6,
    );
    let [w6] = ports![flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r6, w6]);
    let r7 = port![x7[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k7 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r7,
    );
    let [w7] = ports![flat(w7, n)];
    let p7: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r7, w7]);
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let row = over("coral/concat", [1], [N0; RANKS], parts, RANKS * N0);
    let [words, pos] = ports![words, pos];
    let token: [_; 1] = op("coral/sample", [VOCAB], [row, words, pos]);
    out0 = token;
    out1 = token;
    out2 = token;
    out3 = token;
    out4 = token;
    out5 = token;
    out6 = token;
    out7 = token;
    ensures![at l:
        forall |j < PICKS| -REFUSALS <= out0[j] && out0[j] < VOCAB,
        forall |j < PICKS| -REFUSALS <= out1[j] && out1[j] < VOCAB,
        forall |j < PICKS| -REFUSALS <= out2[j] && out2[j] < VOCAB,
        forall |j < PICKS| -REFUSALS <= out3[j] && out3[j] < VOCAB,
        forall |j < PICKS| -REFUSALS <= out4[j] && out4[j] < VOCAB,
        forall |j < PICKS| -REFUSALS <= out5[j] && out5[j] < VOCAB,
        forall |j < PICKS| -REFUSALS <= out6[j] && out6[j] < VOCAB,
        forall |j < PICKS| -REFUSALS <= out7[j] && out7[j] < VOCAB,
    ];
}

/// The head over picked rows, which are values of the norm by `1 + w`, its token kept on chip 0
/// alone for the next step: [`picked_heads_plus_one`] with what
/// [`super::parts::heads::heads_once`] gives. Each other chip runs the same text, so it gives an
/// array back too, of which nothing is said.
#[part]
pub fn picked_heads_once_plus_one<
    F: Format,
    const K: usize,
    const N0: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    const KEPT: usize,
    n: Live<PICKS>,
    rows: Live<ROWS>,
>(
    l: Launch,
    pick_rows: In![i32; n],
    x0: In![F; ROWS, K],
    x1: In![F; ROWS, K],
    x2: In![F; ROWS, K],
    x3: In![F; ROWS, K],
    x4: In![F; ROWS, K],
    x5: In![F; ROWS, K],
    x6: In![F; ROWS, K],
    x7: In![F; ROWS, K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    words: In![u32; n, SETTINGS],
    pos: In![i64; n],
    k0: Out![F; n, K],
    k1: Out![F; n, K],
    k2: Out![F; n, K],
    k3: Out![F; n, K],
    k4: Out![F; n, K],
    k5: Out![F; n, K],
    k6: Out![F; n, K],
    k7: Out![F; n, K],
    out0: Out![i64; n],
    beside1: Unread![i64; KEPT],
    beside2: Unread![i64; KEPT],
    beside3: Unread![i64; KEPT],
    beside4: Unread![i64; KEPT],
    beside5: Unread![i64; KEPT],
    beside6: Unread![i64; KEPT],
    beside7: Unread![i64; KEPT],
) {
    checks![RANKS == 8, VOCAB == RANKS * N0];
    items![n];
    requires![at l: picks::<n, rows>(pick_rows)];
    requires![at l: forall |j < n| 1 <= words[j][TOP_P] && words[j][TOP_P] <= ONE_BITS,
        forall |j < n| words[j][MIN_P] <= ONE_BITS,
    ];
    let r0 = port![x0[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k0 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r0,
    );
    let [w0] = ports![flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r0, w0]);
    let r1 = port![x1[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k1 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r1,
    );
    let [w1] = ports![flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r1, w1]);
    let r2 = port![x2[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k2 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r2,
    );
    let [w2] = ports![flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r2, w2]);
    let r3 = port![x3[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k3 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r3,
    );
    let [w3] = ports![flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r3, w3]);
    let r4 = port![x4[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k4 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r4,
    );
    let [w4] = ports![flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r4, w4]);
    let r5 = port![x5[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k5 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r5,
    );
    let [w5] = ports![flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r5, w5]);
    let r6 = port![x6[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k6 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r6,
    );
    let [w6] = ports![flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r6, w6]);
    let r7 = port![x7[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k7 = gather(
        "coral/rms-norm-plus-one",
        [1, K, EPS_NUM, EPS_DEN, code(F)],
        r7,
    );
    let [w7] = ports![flat(w7, n)];
    let p7: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r7, w7]);
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let row = over("coral/concat", [1], [N0; RANKS], parts, RANKS * N0);
    let [words, pos] = ports![words, pos];
    let token: [_; 1] = op("coral/sample", [VOCAB], [row, words, pos]);
    out0 = token;
    ensures![at l:
        forall |j < PICKS| -REFUSALS <= out0[j] && out0[j] < VOCAB,
    ];
}

/// The head with the sampler over the rows that `pick_rows` names, whose tokens chip 0 has for the
/// next step. Each rank keeps its picked rows too.
#[kernel_contract(
    { build: each PICKED_HEADS_ONCE_262208_OF_128, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each PICKED_HEADS_ONCE_262208_OF_256, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each PICKED_HEADS_ONCE_262208_OF_512, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each PICKED_HEADS_ONCE_262208_OF_1024, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each PICKED_HEADS_ONCE_OF_512, K: 2048, N0: 31_040, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each PICKED_HEADS_ONCE_OF_1024, K: 2048, N0: 31_040, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each PICKED_HEADS_ONCE_OF_2048, K: 2048, N0: 31_040, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each PICKED_HEADS_ONCE_OF_256, K: 2048, N0: 31_040, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
)]
pub fn all_picked_heads_once_plus_one<
    const K: usize,
    const N0: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    const KEPT: usize,
    picks: Live<PICKS>,
    tokens: Live<ROWS>,
    build: Each<PICKS>,
>(
    io: picked_heads_once_plus_one::Buffers<
        bf16,
        K,
        N0,
        EPS_NUM,
        EPS_DEN,
        VOCAB,
        SETTINGS,
        TOP_P,
        MIN_P,
        ONE_BITS,
        REFUSALS,
        RANKS,
        KEPT,
        picks,
        tokens,
    >,
) {
    built(build {
        K,
        N: N0,
        OF_ROWS: ROWS,
    });
    let l = launch(
        [1],
        build {
            pick_rows: &io.pick_rows,
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, PICKS),
            w1: &flat(io.w1, PICKS),
            w2: &flat(io.w2, PICKS),
            w3: &flat(io.w3, PICKS),
            w4: &flat(io.w4, PICKS),
            w5: &flat(io.w5, PICKS),
            w6: &flat(io.w6, PICKS),
            w7: &flat(io.w7, PICKS),
            words: &io.words,
            pos: &io.pos,
            k0: &mut io.k0,
            k1: &mut io.k1,
            k2: &mut io.k2,
            k3: &mut io.k3,
            k4: &mut io.k4,
            k5: &mut io.k5,
            k6: &mut io.k6,
            k7: &mut io.k7,
            out0: &mut io.out0,
            out1: &mut io.beside1,
            out2: &mut io.beside2,
            out3: &mut io.beside3,
            out4: &mut io.beside4,
            out5: &mut io.beside5,
            out6: &mut io.beside6,
            out7: &mut io.beside7,
        },
    );
    picked_heads_once_plus_one(l, io);
    in_ranges![];
}

/// `all_picked_heads_once_plus_one` for a step in which nobody
/// draws: it asks that word 0 of each row's settings, the bits of the temperature, is 0. The token
/// is that of the same operator, so the first of the largest logits, and the program finds that
/// alone.
#[kernel_contract(
    { build: each PICKED_HEADS_GREEDY_262208_OF_128, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each PICKED_HEADS_GREEDY_262208_OF_256, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each PICKED_HEADS_GREEDY_262208_OF_512, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each PICKED_HEADS_GREEDY_262208_OF_1024, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each PICKED_HEADS_GREEDY_OF_512, K: 2048, N0: 31_040, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each PICKED_HEADS_GREEDY_OF_1024, K: 2048, N0: 31_040, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each PICKED_HEADS_GREEDY_OF_2048, K: 2048, N0: 31_040, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each PICKED_HEADS_GREEDY_OF_256, K: 2048, N0: 31_040, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
)]
pub fn all_picked_heads_greedy_plus_one<
    const K: usize,
    const N0: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    const KEPT: usize,
    picks: Live<PICKS>,
    tokens: Live<ROWS>,
    build: Each<PICKS>,
>(
    io: picked_heads_once_plus_one::Buffers<
        bf16,
        K,
        N0,
        EPS_NUM,
        EPS_DEN,
        VOCAB,
        SETTINGS,
        TOP_P,
        MIN_P,
        ONE_BITS,
        REFUSALS,
        RANKS,
        KEPT,
        picks,
        tokens,
    >,
) {
    built(build {
        K,
        N: N0,
        OF_ROWS: ROWS,
    });
    let l = launch(
        [1],
        build {
            pick_rows: &io.pick_rows,
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, PICKS),
            w1: &flat(io.w1, PICKS),
            w2: &flat(io.w2, PICKS),
            w3: &flat(io.w3, PICKS),
            w4: &flat(io.w4, PICKS),
            w5: &flat(io.w5, PICKS),
            w6: &flat(io.w6, PICKS),
            w7: &flat(io.w7, PICKS),
            words: &io.words,
            pos: &io.pos,
            k0: &mut io.k0,
            k1: &mut io.k1,
            k2: &mut io.k2,
            k3: &mut io.k3,
            k4: &mut io.k4,
            k5: &mut io.k5,
            k6: &mut io.k6,
            k7: &mut io.k7,
            out0: &mut io.out0,
            out1: &mut io.beside1,
            out2: &mut io.beside2,
            out3: &mut io.beside3,
            out4: &mut io.beside4,
            out5: &mut io.beside5,
            out6: &mut io.beside6,
            out7: &mut io.beside7,
        },
    );
    requires![at l: forall |j < picks| io.words[j][0] <= 0];
    picked_heads_once_plus_one(l, io);
    in_ranges![];
}

/// The head with the sampler over the rows that `pick_rows` names, which each rank keeps too.
#[kernel_contract(
    { build: each PICKED_HEADS_SAMPLED_262208_OF_128, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
    { build: each PICKED_HEADS_SAMPLED_262208_OF_256, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
    { build: each PICKED_HEADS_SAMPLED_262208_OF_512, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
    { build: each PICKED_HEADS_SAMPLED_262208_OF_1024, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
)]
pub fn all_picked_heads_plus_one<
    const K: usize,
    const N0: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    picks: Live<PICKS>,
    tokens: Live<ROWS>,
    build: Each<PICKS>,
>(
    io: picked_heads_plus_one::Buffers<
        bf16,
        K,
        N0,
        EPS_NUM,
        EPS_DEN,
        VOCAB,
        SETTINGS,
        TOP_P,
        MIN_P,
        ONE_BITS,
        REFUSALS,
        RANKS,
        picks,
        tokens,
    >,
) {
    built(build {
        K,
        N: N0,
        OF_ROWS: ROWS,
    });
    let l = launch(
        [1],
        build {
            pick_rows: &io.pick_rows,
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, PICKS),
            w1: &flat(io.w1, PICKS),
            w2: &flat(io.w2, PICKS),
            w3: &flat(io.w3, PICKS),
            w4: &flat(io.w4, PICKS),
            w5: &flat(io.w5, PICKS),
            w6: &flat(io.w6, PICKS),
            w7: &flat(io.w7, PICKS),
            words: &io.words,
            pos: &io.pos,
            k0: &mut io.k0,
            k1: &mut io.k1,
            k2: &mut io.k2,
            k3: &mut io.k3,
            k4: &mut io.k4,
            k5: &mut io.k5,
            k6: &mut io.k6,
            k7: &mut io.k7,
            out0: &mut io.out0,
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    picked_heads_plus_one(l, io);
    in_ranges![];
}
