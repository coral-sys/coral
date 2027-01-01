//! What the programs of a picture's encoder compute on eight ranks, in any size. An item is one
//! picture, whose patches are rows one behind the other. Each rank does the whole of it, a copy
//! each, and no value goes from one to another. A name's number is the rank that has the value.
use coral_kernel_contract_forms::part;

/// A picture of bytes, by channel, row and column, as one row for each patch: each byte `p` as
/// `(UP * p - LESS) / PARTS`, by channel, row and column of the patch. The picture has `GRID` x
/// `GRID` patches of `PATCH` x `PATCH`. The bytes are the host's, and all ranks have them once: so
/// the patches are said once, and each rank gets them.
#[part]
pub fn picture_patches<
    F: Format,
    const CHANNELS: usize,
    const GRID: usize,
    const PATCH: usize,
    const UP: usize,
    const LESS: usize,
    const PARTS: usize,
    n: Live<ROWS>,
>(
    picture: In![u8; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    y0: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    y1: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    y2: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    y3: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    y4: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    y5: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    y6: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    y7: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
) {
    items![n];
    let [picture] = ports![picture];
    let scaled: [_; CHANNELS * GRID * PATCH * GRID * PATCH] = op(
        "coral/affine",
        [
            CHANNELS * GRID * PATCH * GRID * PATCH,
            UP,
            LESS,
            PARTS,
            code(F),
        ],
        [picture],
    );
    let apart: [_; CHANNELS * GRID * PATCH * GRID * PATCH] = op(
        "coral/swap-axes",
        [1, CHANNELS, GRID, PATCH * GRID * PATCH],
        [scaled],
    );
    let patches: [_; CHANNELS * GRID * PATCH * GRID * PATCH] = op(
        "coral/swap-axes",
        [GRID, CHANNELS * PATCH, GRID, PATCH],
        [apart],
    );
    y0 = patches;
    y1 = patches;
    y2 = patches;
    y3 = patches;
    y4 = patches;
    y5 = patches;
    y6 = patches;
    y7 = patches;
}

/// The product of each of `PLACES` rows with the weight's `N0` rows, a copy on each rank.
#[part]
pub fn picture_products<
    F: Format,
    const PLACES: usize,
    const K: usize,
    const N0: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, PLACES * K],
    x1: In![F; n, PLACES * K],
    x2: In![F; n, PLACES * K],
    x3: In![F; n, PLACES * K],
    x4: In![F; n, PLACES * K],
    x5: In![F; n, PLACES * K],
    x6: In![F; n, PLACES * K],
    x7: In![F; n, PLACES * K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    y0: Out![F; n, PLACES * N0],
    y1: Out![F; n, PLACES * N0],
    y2: Out![F; n, PLACES * N0],
    y3: Out![F; n, PLACES * N0],
    y4: Out![F; n, PLACES * N0],
    y5: Out![F; n, PLACES * N0],
    y6: Out![F; n, PLACES * N0],
    y7: Out![F; n, PLACES * N0],
) {
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    y0 = op("coral/matmul", [PLACES, N0, K, code(F)], [x0, w0]);
    let [x1, w1] = ports![x1, flat(w1, n)];
    y1 = op("coral/matmul", [PLACES, N0, K, code(F)], [x1, w1]);
    let [x2, w2] = ports![x2, flat(w2, n)];
    y2 = op("coral/matmul", [PLACES, N0, K, code(F)], [x2, w2]);
    let [x3, w3] = ports![x3, flat(w3, n)];
    y3 = op("coral/matmul", [PLACES, N0, K, code(F)], [x3, w3]);
    let [x4, w4] = ports![x4, flat(w4, n)];
    y4 = op("coral/matmul", [PLACES, N0, K, code(F)], [x4, w4]);
    let [x5, w5] = ports![x5, flat(w5, n)];
    y5 = op("coral/matmul", [PLACES, N0, K, code(F)], [x5, w5]);
    let [x6, w6] = ports![x6, flat(w6, n)];
    y6 = op("coral/matmul", [PLACES, N0, K, code(F)], [x6, w6]);
    let [x7, w7] = ports![x7, flat(w7, n)];
    y7 = op("coral/matmul", [PLACES, N0, K, code(F)], [x7, w7]);
}

/// `y = x + b`, with `b` one row for all rows of the picture, a copy on each rank.
#[part]
pub fn picture_biases<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, PLACES * WIDTH],
    x1: In![F; n, PLACES * WIDTH],
    x2: In![F; n, PLACES * WIDTH],
    x3: In![F; n, PLACES * WIDTH],
    x4: In![F; n, PLACES * WIDTH],
    x5: In![F; n, PLACES * WIDTH],
    x6: In![F; n, PLACES * WIDTH],
    x7: In![F; n, PLACES * WIDTH],
    b0: In![F; WIDTH],
    b1: In![F; WIDTH],
    b2: In![F; WIDTH],
    b3: In![F; WIDTH],
    b4: In![F; WIDTH],
    b5: In![F; WIDTH],
    b6: In![F; WIDTH],
    b7: In![F; WIDTH],
    y0: Out![F; n, PLACES * WIDTH],
    y1: Out![F; n, PLACES * WIDTH],
    y2: Out![F; n, PLACES * WIDTH],
    y3: Out![F; n, PLACES * WIDTH],
    y4: Out![F; n, PLACES * WIDTH],
    y5: Out![F; n, PLACES * WIDTH],
    y6: Out![F; n, PLACES * WIDTH],
    y7: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [x0, b0] = ports![x0, flat(b0, n)];
    let c0: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b0]);
    y0 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x0, c0]);
    let [x1, b1] = ports![x1, flat(b1, n)];
    let c1: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b1]);
    y1 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x1, c1]);
    let [x2, b2] = ports![x2, flat(b2, n)];
    let c2: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b2]);
    y2 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x2, c2]);
    let [x3, b3] = ports![x3, flat(b3, n)];
    let c3: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b3]);
    y3 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x3, c3]);
    let [x4, b4] = ports![x4, flat(b4, n)];
    let c4: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b4]);
    y4 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x4, c4]);
    let [x5, b5] = ports![x5, flat(b5, n)];
    let c5: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b5]);
    y5 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x5, c5]);
    let [x6, b6] = ports![x6, flat(b6, n)];
    let c6: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b6]);
    y6 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x6, c6]);
    let [x7, b7] = ports![x7, flat(b7, n)];
    let c7: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b7]);
    y7 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x7, c7]);
}

/// `y = (x + b) + p`, the start of the encoder behind its product: `b` is one row for all rows of
/// the picture and `p` a table of the model for all pictures, a row for each patch. A copy on each
/// rank.
#[part]
pub fn picture_biased_positions<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, PLACES * WIDTH],
    x1: In![F; n, PLACES * WIDTH],
    x2: In![F; n, PLACES * WIDTH],
    x3: In![F; n, PLACES * WIDTH],
    x4: In![F; n, PLACES * WIDTH],
    x5: In![F; n, PLACES * WIDTH],
    x6: In![F; n, PLACES * WIDTH],
    x7: In![F; n, PLACES * WIDTH],
    b0: In![F; WIDTH],
    b1: In![F; WIDTH],
    b2: In![F; WIDTH],
    b3: In![F; WIDTH],
    b4: In![F; WIDTH],
    b5: In![F; WIDTH],
    b6: In![F; WIDTH],
    b7: In![F; WIDTH],
    p0: In![F; PLACES * WIDTH],
    p1: In![F; PLACES * WIDTH],
    p2: In![F; PLACES * WIDTH],
    p3: In![F; PLACES * WIDTH],
    p4: In![F; PLACES * WIDTH],
    p5: In![F; PLACES * WIDTH],
    p6: In![F; PLACES * WIDTH],
    p7: In![F; PLACES * WIDTH],
    y0: Out![F; n, PLACES * WIDTH],
    y1: Out![F; n, PLACES * WIDTH],
    y2: Out![F; n, PLACES * WIDTH],
    y3: Out![F; n, PLACES * WIDTH],
    y4: Out![F; n, PLACES * WIDTH],
    y5: Out![F; n, PLACES * WIDTH],
    y6: Out![F; n, PLACES * WIDTH],
    y7: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [x0, b0, p0] = ports![x0, flat(b0, n), flat(p0, n)];
    let c0: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b0]);
    let s0: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x0, c0]);
    y0 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [s0, p0]);
    let [x1, b1, p1] = ports![x1, flat(b1, n), flat(p1, n)];
    let c1: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b1]);
    let s1: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x1, c1]);
    y1 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [s1, p1]);
    let [x2, b2, p2] = ports![x2, flat(b2, n), flat(p2, n)];
    let c2: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b2]);
    let s2: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x2, c2]);
    y2 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [s2, p2]);
    let [x3, b3, p3] = ports![x3, flat(b3, n), flat(p3, n)];
    let c3: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b3]);
    let s3: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x3, c3]);
    y3 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [s3, p3]);
    let [x4, b4, p4] = ports![x4, flat(b4, n), flat(p4, n)];
    let c4: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b4]);
    let s4: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x4, c4]);
    y4 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [s4, p4]);
    let [x5, b5, p5] = ports![x5, flat(b5, n), flat(p5, n)];
    let c5: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b5]);
    let s5: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x5, c5]);
    y5 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [s5, p5]);
    let [x6, b6, p6] = ports![x6, flat(b6, n), flat(p6, n)];
    let c6: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b6]);
    let s6: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x6, c6]);
    y6 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [s6, p6]);
    let [x7, b7, p7] = ports![x7, flat(b7, n), flat(p7, n)];
    let c7: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b7]);
    let s7: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x7, c7]);
    y7 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [s7, p7]);
}

/// `y = a + (x + b)`, the end of each part of a layer: `b` is one row for all rows of the picture
/// and `a` what the part read. A copy on each rank.
#[part]
pub fn picture_biased_sums<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, PLACES * WIDTH],
    x1: In![F; n, PLACES * WIDTH],
    x2: In![F; n, PLACES * WIDTH],
    x3: In![F; n, PLACES * WIDTH],
    x4: In![F; n, PLACES * WIDTH],
    x5: In![F; n, PLACES * WIDTH],
    x6: In![F; n, PLACES * WIDTH],
    x7: In![F; n, PLACES * WIDTH],
    b0: In![F; WIDTH],
    b1: In![F; WIDTH],
    b2: In![F; WIDTH],
    b3: In![F; WIDTH],
    b4: In![F; WIDTH],
    b5: In![F; WIDTH],
    b6: In![F; WIDTH],
    b7: In![F; WIDTH],
    a0: In![F; n, PLACES * WIDTH],
    a1: In![F; n, PLACES * WIDTH],
    a2: In![F; n, PLACES * WIDTH],
    a3: In![F; n, PLACES * WIDTH],
    a4: In![F; n, PLACES * WIDTH],
    a5: In![F; n, PLACES * WIDTH],
    a6: In![F; n, PLACES * WIDTH],
    a7: In![F; n, PLACES * WIDTH],
    y0: Out![F; n, PLACES * WIDTH],
    y1: Out![F; n, PLACES * WIDTH],
    y2: Out![F; n, PLACES * WIDTH],
    y3: Out![F; n, PLACES * WIDTH],
    y4: Out![F; n, PLACES * WIDTH],
    y5: Out![F; n, PLACES * WIDTH],
    y6: Out![F; n, PLACES * WIDTH],
    y7: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [x0, b0, a0] = ports![x0, flat(b0, n), a0];
    let c0: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b0]);
    let s0: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x0, c0]);
    y0 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a0, s0]);
    let [x1, b1, a1] = ports![x1, flat(b1, n), a1];
    let c1: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b1]);
    let s1: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x1, c1]);
    y1 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a1, s1]);
    let [x2, b2, a2] = ports![x2, flat(b2, n), a2];
    let c2: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b2]);
    let s2: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x2, c2]);
    y2 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a2, s2]);
    let [x3, b3, a3] = ports![x3, flat(b3, n), a3];
    let c3: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b3]);
    let s3: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x3, c3]);
    y3 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a3, s3]);
    let [x4, b4, a4] = ports![x4, flat(b4, n), a4];
    let c4: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b4]);
    let s4: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x4, c4]);
    y4 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a4, s4]);
    let [x5, b5, a5] = ports![x5, flat(b5, n), a5];
    let c5: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b5]);
    let s5: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x5, c5]);
    y5 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a5, s5]);
    let [x6, b6, a6] = ports![x6, flat(b6, n), a6];
    let c6: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b6]);
    let s6: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x6, c6]);
    y6 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a6, s6]);
    let [x7, b7, a7] = ports![x7, flat(b7, n), a7];
    let c7: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b7]);
    let s7: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x7, c7]);
    y7 = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a7, s7]);
}

/// Each row less its mean, over the root of its variance and an epsilon, times `w`, plus `c`, a
/// copy on each rank.
#[part]
pub fn picture_layer_norms<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, PLACES * WIDTH],
    x1: In![F; n, PLACES * WIDTH],
    x2: In![F; n, PLACES * WIDTH],
    x3: In![F; n, PLACES * WIDTH],
    x4: In![F; n, PLACES * WIDTH],
    x5: In![F; n, PLACES * WIDTH],
    x6: In![F; n, PLACES * WIDTH],
    x7: In![F; n, PLACES * WIDTH],
    w0: In![F; WIDTH],
    w1: In![F; WIDTH],
    w2: In![F; WIDTH],
    w3: In![F; WIDTH],
    w4: In![F; WIDTH],
    w5: In![F; WIDTH],
    w6: In![F; WIDTH],
    w7: In![F; WIDTH],
    c0: In![F; WIDTH],
    c1: In![F; WIDTH],
    c2: In![F; WIDTH],
    c3: In![F; WIDTH],
    c4: In![F; WIDTH],
    c5: In![F; WIDTH],
    c6: In![F; WIDTH],
    c7: In![F; WIDTH],
    y0: Out![F; n, PLACES * WIDTH],
    y1: Out![F; n, PLACES * WIDTH],
    y2: Out![F; n, PLACES * WIDTH],
    y3: Out![F; n, PLACES * WIDTH],
    y4: Out![F; n, PLACES * WIDTH],
    y5: Out![F; n, PLACES * WIDTH],
    y6: Out![F; n, PLACES * WIDTH],
    y7: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [x0, w0, c0] = ports![x0, flat(w0, n), flat(c0, n)];
    y0 = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x0, w0, c0],
    );
    let [x1, w1, c1] = ports![x1, flat(w1, n), flat(c1, n)];
    y1 = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x1, w1, c1],
    );
    let [x2, w2, c2] = ports![x2, flat(w2, n), flat(c2, n)];
    y2 = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x2, w2, c2],
    );
    let [x3, w3, c3] = ports![x3, flat(w3, n), flat(c3, n)];
    y3 = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x3, w3, c3],
    );
    let [x4, w4, c4] = ports![x4, flat(w4, n), flat(c4, n)];
    y4 = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x4, w4, c4],
    );
    let [x5, w5, c5] = ports![x5, flat(w5, n), flat(c5, n)];
    y5 = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x5, w5, c5],
    );
    let [x6, w6, c6] = ports![x6, flat(w6, n), flat(c6, n)];
    y6 = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x6, w6, c6],
    );
    let [x7, w7, c7] = ports![x7, flat(w7, n), flat(c7, n)];
    y7 = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x7, w7, c7],
    );
}

/// Attention without an order: each patch sees every patch. A copy on each rank.
#[part]
pub fn picture_attends<
    F: Format,
    const PLACES: usize,
    const HEADS: usize,
    const HEAD: usize,
    n: Live<ROWS>,
>(
    q0: In![F; n, PLACES * HEADS * HEAD],
    q1: In![F; n, PLACES * HEADS * HEAD],
    q2: In![F; n, PLACES * HEADS * HEAD],
    q3: In![F; n, PLACES * HEADS * HEAD],
    q4: In![F; n, PLACES * HEADS * HEAD],
    q5: In![F; n, PLACES * HEADS * HEAD],
    q6: In![F; n, PLACES * HEADS * HEAD],
    q7: In![F; n, PLACES * HEADS * HEAD],
    k0: In![F; n, PLACES * HEADS * HEAD],
    k1: In![F; n, PLACES * HEADS * HEAD],
    k2: In![F; n, PLACES * HEADS * HEAD],
    k3: In![F; n, PLACES * HEADS * HEAD],
    k4: In![F; n, PLACES * HEADS * HEAD],
    k5: In![F; n, PLACES * HEADS * HEAD],
    k6: In![F; n, PLACES * HEADS * HEAD],
    k7: In![F; n, PLACES * HEADS * HEAD],
    v0: In![F; n, PLACES * HEADS * HEAD],
    v1: In![F; n, PLACES * HEADS * HEAD],
    v2: In![F; n, PLACES * HEADS * HEAD],
    v3: In![F; n, PLACES * HEADS * HEAD],
    v4: In![F; n, PLACES * HEADS * HEAD],
    v5: In![F; n, PLACES * HEADS * HEAD],
    v6: In![F; n, PLACES * HEADS * HEAD],
    v7: In![F; n, PLACES * HEADS * HEAD],
    out0: Out![F; n, PLACES * HEADS * HEAD],
    out1: Out![F; n, PLACES * HEADS * HEAD],
    out2: Out![F; n, PLACES * HEADS * HEAD],
    out3: Out![F; n, PLACES * HEADS * HEAD],
    out4: Out![F; n, PLACES * HEADS * HEAD],
    out5: Out![F; n, PLACES * HEADS * HEAD],
    out6: Out![F; n, PLACES * HEADS * HEAD],
    out7: Out![F; n, PLACES * HEADS * HEAD],
) {
    items![n];
    let [q0, k0, v0] = ports![q0, k0, v0];
    out0 = op(
        "coral/attention",
        [PLACES, HEADS, HEADS, HEAD, 0, 0, 0, code(F)],
        [q0, k0, v0],
    );
    let [q1, k1, v1] = ports![q1, k1, v1];
    out1 = op(
        "coral/attention",
        [PLACES, HEADS, HEADS, HEAD, 0, 0, 0, code(F)],
        [q1, k1, v1],
    );
    let [q2, k2, v2] = ports![q2, k2, v2];
    out2 = op(
        "coral/attention",
        [PLACES, HEADS, HEADS, HEAD, 0, 0, 0, code(F)],
        [q2, k2, v2],
    );
    let [q3, k3, v3] = ports![q3, k3, v3];
    out3 = op(
        "coral/attention",
        [PLACES, HEADS, HEADS, HEAD, 0, 0, 0, code(F)],
        [q3, k3, v3],
    );
    let [q4, k4, v4] = ports![q4, k4, v4];
    out4 = op(
        "coral/attention",
        [PLACES, HEADS, HEADS, HEAD, 0, 0, 0, code(F)],
        [q4, k4, v4],
    );
    let [q5, k5, v5] = ports![q5, k5, v5];
    out5 = op(
        "coral/attention",
        [PLACES, HEADS, HEADS, HEAD, 0, 0, 0, code(F)],
        [q5, k5, v5],
    );
    let [q6, k6, v6] = ports![q6, k6, v6];
    out6 = op(
        "coral/attention",
        [PLACES, HEADS, HEADS, HEAD, 0, 0, 0, code(F)],
        [q6, k6, v6],
    );
    let [q7, k7, v7] = ports![q7, k7, v7];
    out7 = op(
        "coral/attention",
        [PLACES, HEADS, HEADS, HEAD, 0, 0, 0, code(F)],
        [q7, k7, v7],
    );
}

/// The GELU by `tanh` of each number, a copy on each rank.
#[part]
pub fn picture_gelus<F: Format, const PLACES: usize, const WIDTH: usize, n: Live<ROWS>>(
    x0: In![F; n, PLACES * WIDTH],
    x1: In![F; n, PLACES * WIDTH],
    x2: In![F; n, PLACES * WIDTH],
    x3: In![F; n, PLACES * WIDTH],
    x4: In![F; n, PLACES * WIDTH],
    x5: In![F; n, PLACES * WIDTH],
    x6: In![F; n, PLACES * WIDTH],
    x7: In![F; n, PLACES * WIDTH],
    y0: Out![F; n, PLACES * WIDTH],
    y1: Out![F; n, PLACES * WIDTH],
    y2: Out![F; n, PLACES * WIDTH],
    y3: Out![F; n, PLACES * WIDTH],
    y4: Out![F; n, PLACES * WIDTH],
    y5: Out![F; n, PLACES * WIDTH],
    y6: Out![F; n, PLACES * WIDTH],
    y7: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [x0] = ports![x0];
    y0 = op("coral/gelu-tanh", [PLACES * WIDTH, code(F)], [x0]);
    let [x1] = ports![x1];
    y1 = op("coral/gelu-tanh", [PLACES * WIDTH, code(F)], [x1]);
    let [x2] = ports![x2];
    y2 = op("coral/gelu-tanh", [PLACES * WIDTH, code(F)], [x2]);
    let [x3] = ports![x3];
    y3 = op("coral/gelu-tanh", [PLACES * WIDTH, code(F)], [x3]);
    let [x4] = ports![x4];
    y4 = op("coral/gelu-tanh", [PLACES * WIDTH, code(F)], [x4]);
    let [x5] = ports![x5];
    y5 = op("coral/gelu-tanh", [PLACES * WIDTH, code(F)], [x5]);
    let [x6] = ports![x6];
    y6 = op("coral/gelu-tanh", [PLACES * WIDTH, code(F)], [x6]);
    let [x7] = ports![x7];
    y7 = op("coral/gelu-tanh", [PLACES * WIDTH, code(F)], [x7]);
}

/// The mean of each square of `BLOCK` x `BLOCK` patches, of `SIDE` x `SIDE` squares, a copy on each
/// rank.
#[part]
pub fn picture_means<
    F: Format,
    const SIDE: usize,
    const BLOCK: usize,
    const WIDTH: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, SIDE * BLOCK * SIDE * BLOCK * WIDTH],
    x1: In![F; n, SIDE * BLOCK * SIDE * BLOCK * WIDTH],
    x2: In![F; n, SIDE * BLOCK * SIDE * BLOCK * WIDTH],
    x3: In![F; n, SIDE * BLOCK * SIDE * BLOCK * WIDTH],
    x4: In![F; n, SIDE * BLOCK * SIDE * BLOCK * WIDTH],
    x5: In![F; n, SIDE * BLOCK * SIDE * BLOCK * WIDTH],
    x6: In![F; n, SIDE * BLOCK * SIDE * BLOCK * WIDTH],
    x7: In![F; n, SIDE * BLOCK * SIDE * BLOCK * WIDTH],
    y0: Out![F; n, SIDE * SIDE * WIDTH],
    y1: Out![F; n, SIDE * SIDE * WIDTH],
    y2: Out![F; n, SIDE * SIDE * WIDTH],
    y3: Out![F; n, SIDE * SIDE * WIDTH],
    y4: Out![F; n, SIDE * SIDE * WIDTH],
    y5: Out![F; n, SIDE * SIDE * WIDTH],
    y6: Out![F; n, SIDE * SIDE * WIDTH],
    y7: Out![F; n, SIDE * SIDE * WIDTH],
) {
    items![n];
    let [x0] = ports![x0];
    let s0: [_; SIDE * BLOCK * SIDE * BLOCK * WIDTH] =
        op("coral/swap-axes", [SIDE, BLOCK, SIDE, BLOCK * WIDTH], [x0]);
    y0 = op(
        "coral/mean-rows",
        [SIDE * SIDE, BLOCK * BLOCK, WIDTH, code(F)],
        [s0],
    );
    let [x1] = ports![x1];
    let s1: [_; SIDE * BLOCK * SIDE * BLOCK * WIDTH] =
        op("coral/swap-axes", [SIDE, BLOCK, SIDE, BLOCK * WIDTH], [x1]);
    y1 = op(
        "coral/mean-rows",
        [SIDE * SIDE, BLOCK * BLOCK, WIDTH, code(F)],
        [s1],
    );
    let [x2] = ports![x2];
    let s2: [_; SIDE * BLOCK * SIDE * BLOCK * WIDTH] =
        op("coral/swap-axes", [SIDE, BLOCK, SIDE, BLOCK * WIDTH], [x2]);
    y2 = op(
        "coral/mean-rows",
        [SIDE * SIDE, BLOCK * BLOCK, WIDTH, code(F)],
        [s2],
    );
    let [x3] = ports![x3];
    let s3: [_; SIDE * BLOCK * SIDE * BLOCK * WIDTH] =
        op("coral/swap-axes", [SIDE, BLOCK, SIDE, BLOCK * WIDTH], [x3]);
    y3 = op(
        "coral/mean-rows",
        [SIDE * SIDE, BLOCK * BLOCK, WIDTH, code(F)],
        [s3],
    );
    let [x4] = ports![x4];
    let s4: [_; SIDE * BLOCK * SIDE * BLOCK * WIDTH] =
        op("coral/swap-axes", [SIDE, BLOCK, SIDE, BLOCK * WIDTH], [x4]);
    y4 = op(
        "coral/mean-rows",
        [SIDE * SIDE, BLOCK * BLOCK, WIDTH, code(F)],
        [s4],
    );
    let [x5] = ports![x5];
    let s5: [_; SIDE * BLOCK * SIDE * BLOCK * WIDTH] =
        op("coral/swap-axes", [SIDE, BLOCK, SIDE, BLOCK * WIDTH], [x5]);
    y5 = op(
        "coral/mean-rows",
        [SIDE * SIDE, BLOCK * BLOCK, WIDTH, code(F)],
        [s5],
    );
    let [x6] = ports![x6];
    let s6: [_; SIDE * BLOCK * SIDE * BLOCK * WIDTH] =
        op("coral/swap-axes", [SIDE, BLOCK, SIDE, BLOCK * WIDTH], [x6]);
    y6 = op(
        "coral/mean-rows",
        [SIDE * SIDE, BLOCK * BLOCK, WIDTH, code(F)],
        [s6],
    );
    let [x7] = ports![x7];
    let s7: [_; SIDE * BLOCK * SIDE * BLOCK * WIDTH] =
        op("coral/swap-axes", [SIDE, BLOCK, SIDE, BLOCK * WIDTH], [x7]);
    y7 = op(
        "coral/mean-rows",
        [SIDE * SIDE, BLOCK * BLOCK, WIDTH, code(F)],
        [s7],
    );
}

/// The RMS norm by `1 + w` of each of `PLACES` rows, a copy on each rank.
#[part]
pub fn picture_norms_plus_one<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, PLACES * WIDTH],
    x1: In![F; n, PLACES * WIDTH],
    x2: In![F; n, PLACES * WIDTH],
    x3: In![F; n, PLACES * WIDTH],
    x4: In![F; n, PLACES * WIDTH],
    x5: In![F; n, PLACES * WIDTH],
    x6: In![F; n, PLACES * WIDTH],
    x7: In![F; n, PLACES * WIDTH],
    w0: In![F; WIDTH],
    w1: In![F; WIDTH],
    w2: In![F; WIDTH],
    w3: In![F; WIDTH],
    w4: In![F; WIDTH],
    w5: In![F; WIDTH],
    w6: In![F; WIDTH],
    w7: In![F; WIDTH],
    y0: Out![F; n, PLACES * WIDTH],
    y1: Out![F; n, PLACES * WIDTH],
    y2: Out![F; n, PLACES * WIDTH],
    y3: Out![F; n, PLACES * WIDTH],
    y4: Out![F; n, PLACES * WIDTH],
    y5: Out![F; n, PLACES * WIDTH],
    y6: Out![F; n, PLACES * WIDTH],
    y7: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    y0 = op(
        "coral/rms-norm-plus-one",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x0, w0],
    );
    let [x1, w1] = ports![x1, flat(w1, n)];
    y1 = op(
        "coral/rms-norm-plus-one",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x1, w1],
    );
    let [x2, w2] = ports![x2, flat(w2, n)];
    y2 = op(
        "coral/rms-norm-plus-one",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x2, w2],
    );
    let [x3, w3] = ports![x3, flat(w3, n)];
    y3 = op(
        "coral/rms-norm-plus-one",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x3, w3],
    );
    let [x4, w4] = ports![x4, flat(w4, n)];
    y4 = op(
        "coral/rms-norm-plus-one",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x4, w4],
    );
    let [x5, w5] = ports![x5, flat(w5, n)];
    y5 = op(
        "coral/rms-norm-plus-one",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x5, w5],
    );
    let [x6, w6] = ports![x6, flat(w6, n)];
    y6 = op(
        "coral/rms-norm-plus-one",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x6, w6],
    );
    let [x7, w7] = ports![x7, flat(w7, n)];
    y7 = op(
        "coral/rms-norm-plus-one",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x7, w7],
    );
}

/// The product of each of `PLACES` rows with a weight that is stored a row for each number of `x`,
/// a copy on each rank. It is of one picture: what it stores is what the encoder leaves of it, so
/// its place has no row. Whoever takes this part asks for one row.
#[part]
pub fn picture_projections<
    F: Format,
    const PLACES: usize,
    const K: usize,
    const N0: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x0: In![F; n, PLACES * K],
    x1: In![F; n, PLACES * K],
    x2: In![F; n, PLACES * K],
    x3: In![F; n, PLACES * K],
    x4: In![F; n, PLACES * K],
    x5: In![F; n, PLACES * K],
    x6: In![F; n, PLACES * K],
    x7: In![F; n, PLACES * K],
    w0: In![F; K * N0],
    w1: In![F; K * N0],
    w2: In![F; K * N0],
    w3: In![F; K * N0],
    w4: In![F; K * N0],
    w5: In![F; K * N0],
    w6: In![F; K * N0],
    w7: In![F; K * N0],
    y0: Out![F; PLACES * N0],
    y1: Out![F; PLACES * N0],
    y2: Out![F; PLACES * N0],
    y3: Out![F; PLACES * N0],
    y4: Out![F; PLACES * N0],
    y5: Out![F; PLACES * N0],
    y6: Out![F; PLACES * N0],
    y7: Out![F; PLACES * N0],
) {
    writes![at l: y0[size(F) * el][i < ROWS, _ < 1, el < PLACES * N0], y1[size(F) * el][i < ROWS, _ < 1, el < PLACES * N0], y2[size(F) * el][i < ROWS, _ < 1, el < PLACES * N0], y3[size(F) * el][i < ROWS, _ < 1, el < PLACES * N0], y4[size(F) * el][i < ROWS, _ < 1, el < PLACES * N0], y5[size(F) * el][i < ROWS, _ < 1, el < PLACES * N0], y6[size(F) * el][i < ROWS, _ < 1, el < PLACES * N0], y7[size(F) * el][i < ROWS, _ < 1, el < PLACES * N0]];
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    let t0: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w0]);
    output![y0[size(F) * el][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x0, t0]);
    let [x1, w1] = ports![x1, flat(w1, n)];
    let t1: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w1]);
    output![y1[size(F) * el][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x1, t1]);
    let [x2, w2] = ports![x2, flat(w2, n)];
    let t2: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w2]);
    output![y2[size(F) * el][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x2, t2]);
    let [x3, w3] = ports![x3, flat(w3, n)];
    let t3: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w3]);
    output![y3[size(F) * el][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x3, t3]);
    let [x4, w4] = ports![x4, flat(w4, n)];
    let t4: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w4]);
    output![y4[size(F) * el][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x4, t4]);
    let [x5, w5] = ports![x5, flat(w5, n)];
    let t5: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w5]);
    output![y5[size(F) * el][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x5, t5]);
    let [x6, w6] = ports![x6, flat(w6, n)];
    let t6: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w6]);
    output![y6[size(F) * el][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x6, t6]);
    let [x7, w7] = ports![x7, flat(w7, n)];
    let t7: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w7]);
    output![y7[size(F) * el][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x7, t7]);
}
