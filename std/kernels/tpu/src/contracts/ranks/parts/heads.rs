//! **What each rank does with its own heads and its own inner numbers**, the turn and the gated
//! activation, and the head with the sampler, whose choice all ranks get. A name's number is the
//! rank that has the value.
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::facts::picks;

/// Each rank's rotary turn of its `HEADS` heads of `HEAD` numbers. Each rank has the angles.
#[part]
pub fn turns<F: Format, const HEADS: usize, const HEAD: usize, n: Live<ROWS>>(
    x0: In![F; n, HEADS * HEAD],
    x1: In![F; n, HEADS * HEAD],
    x2: In![F; n, HEADS * HEAD],
    x3: In![F; n, HEADS * HEAD],
    x4: In![F; n, HEADS * HEAD],
    x5: In![F; n, HEADS * HEAD],
    x6: In![F; n, HEADS * HEAD],
    x7: In![F; n, HEADS * HEAD],
    cos0: In![F; n, HEAD],
    cos1: In![F; n, HEAD],
    cos2: In![F; n, HEAD],
    cos3: In![F; n, HEAD],
    cos4: In![F; n, HEAD],
    cos5: In![F; n, HEAD],
    cos6: In![F; n, HEAD],
    cos7: In![F; n, HEAD],
    sin0: In![F; n, HEAD],
    sin1: In![F; n, HEAD],
    sin2: In![F; n, HEAD],
    sin3: In![F; n, HEAD],
    sin4: In![F; n, HEAD],
    sin5: In![F; n, HEAD],
    sin6: In![F; n, HEAD],
    sin7: In![F; n, HEAD],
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
    let [x0, cos0, sin0] = ports![x0, cos0, sin0];
    y0 = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x0, cos0, sin0]);
    let [x1, cos1, sin1] = ports![x1, cos1, sin1];
    y1 = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x1, cos1, sin1]);
    let [x2, cos2, sin2] = ports![x2, cos2, sin2];
    y2 = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x2, cos2, sin2]);
    let [x3, cos3, sin3] = ports![x3, cos3, sin3];
    y3 = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x3, cos3, sin3]);
    let [x4, cos4, sin4] = ports![x4, cos4, sin4];
    y4 = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x4, cos4, sin4]);
    let [x5, cos5, sin5] = ports![x5, cos5, sin5];
    y5 = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x5, cos5, sin5]);
    let [x6, cos6, sin6] = ports![x6, cos6, sin6];
    y6 = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x6, cos6, sin6]);
    let [x7, cos7, sin7] = ports![x7, cos7, sin7];
    y7 = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x7, cos7, sin7]);
}

/// Each rank's `y = silu(gate) * up` over its `WIDTH` inner numbers.
#[part]
pub fn gates<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    gate0: In![F; n, WIDTH],
    gate1: In![F; n, WIDTH],
    gate2: In![F; n, WIDTH],
    gate3: In![F; n, WIDTH],
    gate4: In![F; n, WIDTH],
    gate5: In![F; n, WIDTH],
    gate6: In![F; n, WIDTH],
    gate7: In![F; n, WIDTH],
    up0: In![F; n, WIDTH],
    up1: In![F; n, WIDTH],
    up2: In![F; n, WIDTH],
    up3: In![F; n, WIDTH],
    up4: In![F; n, WIDTH],
    up5: In![F; n, WIDTH],
    up6: In![F; n, WIDTH],
    up7: In![F; n, WIDTH],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    items![n];
    let [gate0, up0] = ports![gate0, up0];
    y0 = op("coral/gated-silu", [WIDTH, code(F)], [gate0, up0]);
    let [gate1, up1] = ports![gate1, up1];
    y1 = op("coral/gated-silu", [WIDTH, code(F)], [gate1, up1]);
    let [gate2, up2] = ports![gate2, up2];
    y2 = op("coral/gated-silu", [WIDTH, code(F)], [gate2, up2]);
    let [gate3, up3] = ports![gate3, up3];
    y3 = op("coral/gated-silu", [WIDTH, code(F)], [gate3, up3]);
    let [gate4, up4] = ports![gate4, up4];
    y4 = op("coral/gated-silu", [WIDTH, code(F)], [gate4, up4]);
    let [gate5, up5] = ports![gate5, up5];
    y5 = op("coral/gated-silu", [WIDTH, code(F)], [gate5, up5]);
    let [gate6, up6] = ports![gate6, up6];
    y6 = op("coral/gated-silu", [WIDTH, code(F)], [gate6, up6]);
    let [gate7, up7] = ports![gate7, up7];
    y7 = op("coral/gated-silu", [WIDTH, code(F)], [gate7, up7]);
}

/// The head with the sampler: a product cut by its outputs, a part a rank, the parts side by side,
/// and the one choice over them, as `coral_kernel_contract_parts::sampler::sample`. The logits lie
/// nowhere. Each rank gets the token, as a whole number.
#[part]
pub fn heads_sampled<
    F: Format,
    const K: usize,
    const N0: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    n: Live<PICKS>,
>(
    l: Launch,
    x0: In![F; n, K],
    x1: In![F; n, K],
    x2: In![F; n, K],
    x3: In![F; n, K],
    x4: In![F; n, K],
    x5: In![F; n, K],
    x6: In![F; n, K],
    x7: In![F; n, K],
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
    requires![at l: forall |j < n| 1 <= words[j][TOP_P] && words[j][TOP_P] <= ONE_BITS,
        forall |j < n| words[j][MIN_P] <= ONE_BITS,
    ];
    let [x0, w0] = ports![x0, flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x0, w0]);
    let [x1, w1] = ports![x1, flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x1, w1]);
    let [x2, w2] = ports![x2, flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x2, w2]);
    let [x3, w3] = ports![x3, flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x3, w3]);
    let [x4, w4] = ports![x4, flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x4, w4]);
    let [x5, w5] = ports![x5, flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x5, w5]);
    let [x6, w6] = ports![x6, flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x6, w6]);
    let [x7, w7] = ports![x7, flat(w7, n)];
    let p7: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x7, w7]);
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

/// [`heads_sampled`] of the rows that `pick_rows` names, a table that all ranks have once: row `p`
/// is token `pick_rows[p]`. The rows are values of the last norm; each rank stores its own of them
/// too, as `kq`, since the plan gathers them.
#[part]
pub fn picked_heads_sampled<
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
    k0 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r0);
    let [w0] = ports![flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r0, w0]);
    let r1 = port![x1[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k1 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r1);
    let [w1] = ports![flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r1, w1]);
    let r2 = port![x2[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k2 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r2);
    let [w2] = ports![flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r2, w2]);
    let r3 = port![x3[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k3 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r3);
    let [w3] = ports![flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r3, w3]);
    let r4 = port![x4[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k4 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r4);
    let [w4] = ports![flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r4, w4]);
    let r5 = port![x5[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k5 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r5);
    let [w5] = ports![flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r5, w5]);
    let r6 = port![x6[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k6 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r6);
    let [w6] = ports![flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r6, w6]);
    let r7 = port![x7[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k7 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r7);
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

/// [`heads_sampled`] whose token chip 0 alone has, where it stays for the next step. Each other
/// chip runs the same text, so it gives an array back too, of which nothing is said.
#[part]
pub fn heads_once<
    F: Format,
    const K: usize,
    const N0: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    const KEPT: usize,
    n: Live<PICKS>,
>(
    l: Launch,
    x0: In![F; n, K],
    x1: In![F; n, K],
    x2: In![F; n, K],
    x3: In![F; n, K],
    x4: In![F; n, K],
    x5: In![F; n, K],
    x6: In![F; n, K],
    x7: In![F; n, K],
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
    requires![at l: forall |j < n| 1 <= words[j][TOP_P] && words[j][TOP_P] <= ONE_BITS,
        forall |j < n| words[j][MIN_P] <= ONE_BITS,
    ];
    let [x0, w0] = ports![x0, flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x0, w0]);
    let [x1, w1] = ports![x1, flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x1, w1]);
    let [x2, w2] = ports![x2, flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x2, w2]);
    let [x3, w3] = ports![x3, flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x3, w3]);
    let [x4, w4] = ports![x4, flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x4, w4]);
    let [x5, w5] = ports![x5, flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x5, w5]);
    let [x6, w6] = ports![x6, flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x6, w6]);
    let [x7, w7] = ports![x7, flat(w7, n)];
    let p7: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x7, w7]);
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let row = over("coral/concat", [1], [N0; RANKS], parts, RANKS * N0);
    let [words, pos] = ports![words, pos];
    let token: [_; 1] = op("coral/sample", [VOCAB], [row, words, pos]);
    out0 = token;
    ensures![at l:
        forall |j < PICKS| -REFUSALS <= out0[j] && out0[j] < VOCAB,
    ];
}

/// [`heads_once`] over the rows that give a token.
#[part]
pub fn picked_heads_once<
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
    k0 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r0);
    let [w0] = ports![flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r0, w0]);
    let r1 = port![x1[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k1 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r1);
    let [w1] = ports![flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r1, w1]);
    let r2 = port![x2[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k2 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r2);
    let [w2] = ports![flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r2, w2]);
    let r3 = port![x3[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k3 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r3);
    let [w3] = ports![flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r3, w3]);
    let r4 = port![x4[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k4 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r4);
    let [w4] = ports![flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r4, w4]);
    let r5 = port![x5[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k5 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r5);
    let [w5] = ports![flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r5, w5]);
    let r6 = port![x6[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k6 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r6);
    let [w6] = ports![flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [r6, w6]);
    let r7 = port![x7[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k7 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], r7);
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
