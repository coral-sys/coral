//! **The picture's encoder cut by its patches, over eight ranks**: what an uncut encoder
//! ([`super::picture`]) has no contract for. Each rank computes its own run of `PLACES` patches
//! from its own weights, and what all have to read is laid side by side for each. The operators
//! that only go patch by patch are those of [`super::picture`] for fewer patches.
use coral_kernel_contract_forms::part;

/// The patches of a whole picture, made once, by rank 0, and given to every rank; and each rank's
/// own `PLACES` of them. One rank computes, so no two can have other numbers of one patch.
#[part]
pub fn picture_patches_cut<
    F: Format,
    const CHANNELS: usize,
    const GRID: usize,
    const PATCH: usize,
    const UP: usize,
    const LESS: usize,
    const PARTS: usize,
    const RANKS: usize,
    const PLACES: usize,
    const K: usize,
    n: Live<ROWS>,
>(
    picture: In![u8; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    all0: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    all1: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    all2: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    all3: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    all4: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    all5: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    all6: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    all7: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
    y0: Out![F; n, PLACES * K],
    y1: Out![F; n, PLACES * K],
    y2: Out![F; n, PLACES * K],
    y3: Out![F; n, PLACES * K],
    y4: Out![F; n, PLACES * K],
    y5: Out![F; n, PLACES * K],
    y6: Out![F; n, PLACES * K],
    y7: Out![F; n, PLACES * K],
) {
    checks![
        RANKS == 8,
        K == CHANNELS * PATCH * PATCH,
        RANKS * PLACES == GRID * GRID
    ];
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
    all0 = patches;
    // The others get what rank 0 has made.
    covers![gather(
        "coral/swap-axes",
        [GRID, CHANNELS * PATCH, GRID, PATCH]
    )];
    all1 = gather(patches);
    all2 = gather(patches);
    all3 = gather(patches);
    all4 = gather(patches);
    all5 = gather(patches);
    all6 = gather(patches);
    all7 = gather(patches);
    y0 = op(
        "coral/slice",
        [1, RANKS * PLACES * K, 0, PLACES * K],
        [patches],
    );
    y1 = op(
        "coral/slice",
        [1, RANKS * PLACES * K, PLACES * K, PLACES * K],
        [patches],
    );
    y2 = op(
        "coral/slice",
        [1, RANKS * PLACES * K, 2 * PLACES * K, PLACES * K],
        [patches],
    );
    y3 = op(
        "coral/slice",
        [1, RANKS * PLACES * K, 3 * PLACES * K, PLACES * K],
        [patches],
    );
    y4 = op(
        "coral/slice",
        [1, RANKS * PLACES * K, 4 * PLACES * K, PLACES * K],
        [patches],
    );
    y5 = op(
        "coral/slice",
        [1, RANKS * PLACES * K, 5 * PLACES * K, PLACES * K],
        [patches],
    );
    y6 = op(
        "coral/slice",
        [1, RANKS * PLACES * K, 6 * PLACES * K, PLACES * K],
        [patches],
    );
    y7 = op(
        "coral/slice",
        [1, RANKS * PLACES * K, 7 * PLACES * K, PLACES * K],
        [patches],
    );
}

/// [`super::picture::picture_biases`] of each rank's own patches, and the patches of all ranks side
/// by side, given to each: the keys, or the values, that every patch attends to.
#[part]
pub fn picture_biases_joined<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const RANKS: usize,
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
    all0: Out![F; n, RANKS * PLACES * WIDTH],
    all1: Out![F; n, RANKS * PLACES * WIDTH],
    all2: Out![F; n, RANKS * PLACES * WIDTH],
    all3: Out![F; n, RANKS * PLACES * WIDTH],
    all4: Out![F; n, RANKS * PLACES * WIDTH],
    all5: Out![F; n, RANKS * PLACES * WIDTH],
    all6: Out![F; n, RANKS * PLACES * WIDTH],
    all7: Out![F; n, RANKS * PLACES * WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, b0] = ports![x0, flat(b0, n)];
    let c0: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b0]);
    let p0: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x0, c0]);
    y0 = p0;
    let [x1, b1] = ports![x1, flat(b1, n)];
    let c1: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b1]);
    let p1: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x1, c1]);
    y1 = p1;
    let [x2, b2] = ports![x2, flat(b2, n)];
    let c2: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b2]);
    let p2: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x2, c2]);
    y2 = p2;
    let [x3, b3] = ports![x3, flat(b3, n)];
    let c3: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b3]);
    let p3: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x3, c3]);
    y3 = p3;
    let [x4, b4] = ports![x4, flat(b4, n)];
    let c4: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b4]);
    let p4: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x4, c4]);
    y4 = p4;
    let [x5, b5] = ports![x5, flat(b5, n)];
    let c5: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b5]);
    let p5: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x5, c5]);
    y5 = p5;
    let [x6, b6] = ports![x6, flat(b6, n)];
    let c6: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b6]);
    let p6: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x6, c6]);
    y6 = p6;
    let [x7, b7] = ports![x7, flat(b7, n)];
    let c7: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b7]);
    let p7: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x7, c7]);
    y7 = p7;
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let whole = over(
        "coral/concat",
        [1],
        [PLACES * WIDTH; RANKS],
        parts,
        RANKS * PLACES * WIDTH,
    );
    all0 = whole;
    all1 = whole;
    all2 = whole;
    all3 = whole;
    all4 = whole;
    all5 = whole;
    all6 = whole;
    all7 = whole;
}

/// [`super::picture::picture_layer_norms`] of each rank's own patches, and the patches of all ranks
/// side by side, given to each: what the rows of the text's places are made of.
#[part]
pub fn picture_layer_norms_joined<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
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
    all0: Out![F; n, RANKS * PLACES * WIDTH],
    all1: Out![F; n, RANKS * PLACES * WIDTH],
    all2: Out![F; n, RANKS * PLACES * WIDTH],
    all3: Out![F; n, RANKS * PLACES * WIDTH],
    all4: Out![F; n, RANKS * PLACES * WIDTH],
    all5: Out![F; n, RANKS * PLACES * WIDTH],
    all6: Out![F; n, RANKS * PLACES * WIDTH],
    all7: Out![F; n, RANKS * PLACES * WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, w0, c0] = ports![x0, flat(w0, n), flat(c0, n)];
    let p0: [_; PLACES * WIDTH] = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x0, w0, c0],
    );
    y0 = p0;
    let [x1, w1, c1] = ports![x1, flat(w1, n), flat(c1, n)];
    let p1: [_; PLACES * WIDTH] = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x1, w1, c1],
    );
    y1 = p1;
    let [x2, w2, c2] = ports![x2, flat(w2, n), flat(c2, n)];
    let p2: [_; PLACES * WIDTH] = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x2, w2, c2],
    );
    y2 = p2;
    let [x3, w3, c3] = ports![x3, flat(w3, n), flat(c3, n)];
    let p3: [_; PLACES * WIDTH] = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x3, w3, c3],
    );
    y3 = p3;
    let [x4, w4, c4] = ports![x4, flat(w4, n), flat(c4, n)];
    let p4: [_; PLACES * WIDTH] = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x4, w4, c4],
    );
    y4 = p4;
    let [x5, w5, c5] = ports![x5, flat(w5, n), flat(c5, n)];
    let p5: [_; PLACES * WIDTH] = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x5, w5, c5],
    );
    y5 = p5;
    let [x6, w6, c6] = ports![x6, flat(w6, n), flat(c6, n)];
    let p6: [_; PLACES * WIDTH] = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x6, w6, c6],
    );
    y6 = p6;
    let [x7, w7, c7] = ports![x7, flat(w7, n), flat(c7, n)];
    let p7: [_; PLACES * WIDTH] = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x7, w7, c7],
    );
    y7 = p7;
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let whole = over(
        "coral/concat",
        [1],
        [PLACES * WIDTH; RANKS],
        parts,
        RANKS * PLACES * WIDTH,
    );
    all0 = whole;
    all1 = whole;
    all2 = whole;
    all3 = whole;
    all4 = whole;
    all5 = whole;
    all6 = whole;
    all7 = whole;
}

/// Attention without an order for each rank's own `OWN` patches: each reads all `PLACES` keys.
#[part]
pub fn picture_attends_rows<
    F: Format,
    const OWN: usize,
    const PLACES: usize,
    const HEADS: usize,
    const HEAD: usize,
    n: Live<ROWS>,
>(
    q0: In![F; n, OWN * HEADS * HEAD],
    q1: In![F; n, OWN * HEADS * HEAD],
    q2: In![F; n, OWN * HEADS * HEAD],
    q3: In![F; n, OWN * HEADS * HEAD],
    q4: In![F; n, OWN * HEADS * HEAD],
    q5: In![F; n, OWN * HEADS * HEAD],
    q6: In![F; n, OWN * HEADS * HEAD],
    q7: In![F; n, OWN * HEADS * HEAD],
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
    out0: Out![F; n, OWN * HEADS * HEAD],
    out1: Out![F; n, OWN * HEADS * HEAD],
    out2: Out![F; n, OWN * HEADS * HEAD],
    out3: Out![F; n, OWN * HEADS * HEAD],
    out4: Out![F; n, OWN * HEADS * HEAD],
    out5: Out![F; n, OWN * HEADS * HEAD],
    out6: Out![F; n, OWN * HEADS * HEAD],
    out7: Out![F; n, OWN * HEADS * HEAD],
) {
    checks![PLACES == 8 * OWN];
    items![n];
    let [q0, k0, v0] = ports![q0, k0, v0];
    out0 = op(
        "coral/attention-rows",
        [OWN, PLACES, HEADS, HEADS, HEAD, code(F)],
        [q0, k0, v0],
    );
    let [q1, k1, v1] = ports![q1, k1, v1];
    out1 = op(
        "coral/attention-rows",
        [OWN, PLACES, HEADS, HEADS, HEAD, code(F)],
        [q1, k1, v1],
    );
    let [q2, k2, v2] = ports![q2, k2, v2];
    out2 = op(
        "coral/attention-rows",
        [OWN, PLACES, HEADS, HEADS, HEAD, code(F)],
        [q2, k2, v2],
    );
    let [q3, k3, v3] = ports![q3, k3, v3];
    out3 = op(
        "coral/attention-rows",
        [OWN, PLACES, HEADS, HEADS, HEAD, code(F)],
        [q3, k3, v3],
    );
    let [q4, k4, v4] = ports![q4, k4, v4];
    out4 = op(
        "coral/attention-rows",
        [OWN, PLACES, HEADS, HEADS, HEAD, code(F)],
        [q4, k4, v4],
    );
    let [q5, k5, v5] = ports![q5, k5, v5];
    out5 = op(
        "coral/attention-rows",
        [OWN, PLACES, HEADS, HEADS, HEAD, code(F)],
        [q5, k5, v5],
    );
    let [q6, k6, v6] = ports![q6, k6, v6];
    out6 = op(
        "coral/attention-rows",
        [OWN, PLACES, HEADS, HEADS, HEAD, code(F)],
        [q6, k6, v6],
    );
    let [q7, k7, v7] = ports![q7, k7, v7];
    out7 = op(
        "coral/attention-rows",
        [OWN, PLACES, HEADS, HEADS, HEAD, code(F)],
        [q7, k7, v7],
    );
}
