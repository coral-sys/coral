//! What the programs of [`super`] compute, in any size. A name's number is the rank that has the
//! value.
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::facts::tokens;

pub mod coded;
pub mod experts;
pub mod heads;
pub mod latent;
pub mod pages;
pub mod picture;
pub mod picture_cut;
pub mod pictures;
pub mod recurrent;
pub mod windowed;
pub mod shared_block;
pub mod v4_attention;
pub mod v4_attention_taken;
pub mod v4_entries;
pub mod v4_rows;
pub mod v4_search;
pub mod v4_stores;
pub mod v4_tables;

/// A product cut by its inputs, a part a rank, and the sum of the parts, which each rank gets. No
/// part is stored.
#[part]
pub fn products_summed<
    F: Format,
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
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
    y0: Out![F; n, N0],
    y1: Out![F; n, N0],
    y2: Out![F; n, N0],
    y3: Out![F; n, N0],
    y4: Out![F; n, N0],
    y5: Out![F; n, N0],
    y6: Out![F; n, N0],
    y7: Out![F; n, N0],
) {
    checks![RANKS == 8];
    items![n];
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
    let sum = over("coral/add", [N0, RANKS, code(F)], parts, N0);
    y0 = sum;
    y1 = sum;
    y2 = sum;
    y3 = sum;
    y4 = sum;
    y5 = sum;
    y6 = sum;
    y7 = sum;
}

/// A product cut by its outputs: each rank keeps its part.
#[part]
pub fn products<F: Format, const K: usize, const N0: usize, const RANKS: usize, n: Live<ROWS>>(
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
    y0: Out![F; n, N0],
    y1: Out![F; n, N0],
    y2: Out![F; n, N0],
    y3: Out![F; n, N0],
    y4: Out![F; n, N0],
    y5: Out![F; n, N0],
    y6: Out![F; n, N0],
    y7: Out![F; n, N0],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    y0 = op("coral/matmul", [1, N0, K, code(F)], [x0, w0]);
    let [x1, w1] = ports![x1, flat(w1, n)];
    y1 = op("coral/matmul", [1, N0, K, code(F)], [x1, w1]);
    let [x2, w2] = ports![x2, flat(w2, n)];
    y2 = op("coral/matmul", [1, N0, K, code(F)], [x2, w2]);
    let [x3, w3] = ports![x3, flat(w3, n)];
    y3 = op("coral/matmul", [1, N0, K, code(F)], [x3, w3]);
    let [x4, w4] = ports![x4, flat(w4, n)];
    y4 = op("coral/matmul", [1, N0, K, code(F)], [x4, w4]);
    let [x5, w5] = ports![x5, flat(w5, n)];
    y5 = op("coral/matmul", [1, N0, K, code(F)], [x5, w5]);
    let [x6, w6] = ports![x6, flat(w6, n)];
    y6 = op("coral/matmul", [1, N0, K, code(F)], [x6, w6]);
    let [x7, w7] = ports![x7, flat(w7, n)];
    y7 = op("coral/matmul", [1, N0, K, code(F)], [x7, w7]);
}

/// Each row's token on each rank: the picks of an earlier step, which chip 0 has, where `has[t]` is
/// 1, else the host's. Each other chip runs the same text, so it is handed an array in the place of
/// the picks too, and nothing is made of it.
///
/// A row that the host feeds reads entry 0 of the picks all the same: the program looks one up for
/// every row. Its value takes nothing from there, it says the leaf.
#[part]
pub fn feeds_once<const VOCAB: usize, const RANKS: usize, n: Live<ROWS>, prev: Live<KEPT>>(
    l: Launch,
    leaf: In![i32; n],
    last0: In![i64; KEPT],
    beside1: Idle![i64; KEPT],
    beside2: Idle![i64; KEPT],
    beside3: Idle![i64; KEPT],
    beside4: Idle![i64; KEPT],
    beside5: Idle![i64; KEPT],
    beside6: Idle![i64; KEPT],
    beside7: Idle![i64; KEPT],
    has: In![i32; n],
    src: In![i32; n],
    tok0: Out![i32; n],
    tok1: Out![i32; n],
    tok2: Out![i32; n],
    tok3: Out![i32; n],
    tok4: Out![i32; n],
    tok5: Out![i32; n],
    tok6: Out![i32; n],
    tok7: Out![i32; n],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: forall |t < ROWS| 0 <= has[t] && has[t] <= 1,
        forall |t < ROWS| 1 <= has[t] ==> 0 <= src[t] && src[t] < KEPT && src[t] < prev,
        forall |t < n| has[t] <= 0 ==> 0 <= leaf[t] && leaf[t] < VOCAB,
        forall |t < ROWS| least(i32) <= src[t],
    ];
    let [leaf] = ports![leaf];
    reads![at l: last0[size(i64) * src[t]][t < ROWS] where 1 <= has[t], last0[size(i64) * e][t < ROWS, e < 1] where has[t] <= 0];
    let fed = port![
        last0[size(i64) * src[t]][t < n, _ < 1, _ < 1] when has[t] where 0 <= src[t] && src[t] < prev && src[t] < KEPT
        key(kept, src[t])
    ];
    let word: [_; 1] = op("coral/feed-word", [VOCAB], [leaf, fed]);
    tok0 = word;
    tok1 = word;
    tok2 = word;
    tok3 = word;
    tok4 = word;
    tok5 = word;
    tok6 = word;
    tok7 = word;
    ensures![at l: tokens::<VOCAB, n>(tok0)];
    ensures![at l: tokens::<VOCAB, n>(tok1)];
    ensures![at l: tokens::<VOCAB, n>(tok2)];
    ensures![at l: tokens::<VOCAB, n>(tok3)];
    ensures![at l: tokens::<VOCAB, n>(tok4)];
    ensures![at l: tokens::<VOCAB, n>(tok5)];
    ensures![at l: tokens::<VOCAB, n>(tok6)];
    ensures![at l: tokens::<VOCAB, n>(tok7)];
}

/// The embedding, a copy on each rank. Each rank has the tokens.
#[part]
pub fn embeds_fed<
    F: Format,
    const VOCAB: usize,
    const WIDTH: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok0: In![i32; n],
    tok1: In![i32; n],
    tok2: In![i32; n],
    tok3: In![i32; n],
    tok4: In![i32; n],
    tok5: In![i32; n],
    tok6: In![i32; n],
    tok7: In![i32; n],
    table0: In![F; VOCAB, WIDTH],
    table1: In![F; VOCAB, WIDTH],
    table2: In![F; VOCAB, WIDTH],
    table3: In![F; VOCAB, WIDTH],
    table4: In![F; VOCAB, WIDTH],
    table5: In![F; VOCAB, WIDTH],
    table6: In![F; VOCAB, WIDTH],
    table7: In![F; VOCAB, WIDTH],
    out0: Out![F; n, WIDTH],
    out1: Out![F; n, WIDTH],
    out2: Out![F; n, WIDTH],
    out3: Out![F; n, WIDTH],
    out4: Out![F; n, WIDTH],
    out5: Out![F; n, WIDTH],
    out6: Out![F; n, WIDTH],
    out7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok0)];
    let [tok0, table0] = ports![tok0, flat(table0, n)];
    out0 = op("coral/lookup", [1, VOCAB, WIDTH], [tok0, table0]);
    requires![at l: tokens::<VOCAB, n>(tok1)];
    let [tok1, table1] = ports![tok1, flat(table1, n)];
    out1 = op("coral/lookup", [1, VOCAB, WIDTH], [tok1, table1]);
    requires![at l: tokens::<VOCAB, n>(tok2)];
    let [tok2, table2] = ports![tok2, flat(table2, n)];
    out2 = op("coral/lookup", [1, VOCAB, WIDTH], [tok2, table2]);
    requires![at l: tokens::<VOCAB, n>(tok3)];
    let [tok3, table3] = ports![tok3, flat(table3, n)];
    out3 = op("coral/lookup", [1, VOCAB, WIDTH], [tok3, table3]);
    requires![at l: tokens::<VOCAB, n>(tok4)];
    let [tok4, table4] = ports![tok4, flat(table4, n)];
    out4 = op("coral/lookup", [1, VOCAB, WIDTH], [tok4, table4]);
    requires![at l: tokens::<VOCAB, n>(tok5)];
    let [tok5, table5] = ports![tok5, flat(table5, n)];
    out5 = op("coral/lookup", [1, VOCAB, WIDTH], [tok5, table5]);
    requires![at l: tokens::<VOCAB, n>(tok6)];
    let [tok6, table6] = ports![tok6, flat(table6, n)];
    out6 = op("coral/lookup", [1, VOCAB, WIDTH], [tok6, table6]);
    requires![at l: tokens::<VOCAB, n>(tok7)];
    let [tok7, table7] = ports![tok7, flat(table7, n)];
    out7 = op("coral/lookup", [1, VOCAB, WIDTH], [tok7, table7]);
}

/// The embedding, a copy on each rank. The tokens are the host's, and all ranks have them once.
#[part]
pub fn embeds<
    F: Format,
    const VOCAB: usize,
    const WIDTH: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok: In![i32; n],
    table0: In![F; VOCAB, WIDTH],
    table1: In![F; VOCAB, WIDTH],
    table2: In![F; VOCAB, WIDTH],
    table3: In![F; VOCAB, WIDTH],
    table4: In![F; VOCAB, WIDTH],
    table5: In![F; VOCAB, WIDTH],
    table6: In![F; VOCAB, WIDTH],
    table7: In![F; VOCAB, WIDTH],
    out0: Out![F; n, WIDTH],
    out1: Out![F; n, WIDTH],
    out2: Out![F; n, WIDTH],
    out3: Out![F; n, WIDTH],
    out4: Out![F; n, WIDTH],
    out5: Out![F; n, WIDTH],
    out6: Out![F; n, WIDTH],
    out7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok)];
    let [tok] = ports![tok];
    let [table0] = ports![flat(table0, n)];
    out0 = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table0]);
    let [table1] = ports![flat(table1, n)];
    out1 = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table1]);
    let [table2] = ports![flat(table2, n)];
    out2 = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table2]);
    let [table3] = ports![flat(table3, n)];
    out3 = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table3]);
    let [table4] = ports![flat(table4, n)];
    out4 = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table4]);
    let [table5] = ports![flat(table5, n)];
    out5 = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table5]);
    let [table6] = ports![flat(table6, n)];
    out6 = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table6]);
    let [table7] = ports![flat(table7, n)];
    out7 = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table7]);
}

/// The cosines and the sines of each position, a copy on each rank. The positions are the host's,
/// and all ranks have them once.
#[part]
pub fn angles_of_rows<
    F: Format,
    const TABLE_ROWS: usize,
    const HALF: usize,
    const TIMES: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    pos: In![i64; n],
    table0: In![F; TABLE_ROWS, HALF * TIMES],
    table1: In![F; TABLE_ROWS, HALF * TIMES],
    table2: In![F; TABLE_ROWS, HALF * TIMES],
    table3: In![F; TABLE_ROWS, HALF * TIMES],
    table4: In![F; TABLE_ROWS, HALF * TIMES],
    table5: In![F; TABLE_ROWS, HALF * TIMES],
    table6: In![F; TABLE_ROWS, HALF * TIMES],
    table7: In![F; TABLE_ROWS, HALF * TIMES],
    cos0: Out![F; n, HALF * TIMES],
    cos1: Out![F; n, HALF * TIMES],
    cos2: Out![F; n, HALF * TIMES],
    cos3: Out![F; n, HALF * TIMES],
    cos4: Out![F; n, HALF * TIMES],
    cos5: Out![F; n, HALF * TIMES],
    cos6: Out![F; n, HALF * TIMES],
    cos7: Out![F; n, HALF * TIMES],
    sin0: Out![F; n, HALF * TIMES],
    sin1: Out![F; n, HALF * TIMES],
    sin2: Out![F; n, HALF * TIMES],
    sin3: Out![F; n, HALF * TIMES],
    sin4: Out![F; n, HALF * TIMES],
    sin5: Out![F; n, HALF * TIMES],
    sin6: Out![F; n, HALF * TIMES],
    sin7: Out![F; n, HALF * TIMES],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS];
    let [pos] = ports![pos];
    let [table0] = ports![flat(table0, n)];
    let row0: [_; HALF * TIMES] = op("coral/lookup", [1, TABLE_ROWS, HALF * TIMES], [pos, table0]);
    cos0 = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row0]);
    sin0 = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row0],
    );
    let [table1] = ports![flat(table1, n)];
    let row1: [_; HALF * TIMES] = op("coral/lookup", [1, TABLE_ROWS, HALF * TIMES], [pos, table1]);
    cos1 = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row1]);
    sin1 = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row1],
    );
    let [table2] = ports![flat(table2, n)];
    let row2: [_; HALF * TIMES] = op("coral/lookup", [1, TABLE_ROWS, HALF * TIMES], [pos, table2]);
    cos2 = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row2]);
    sin2 = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row2],
    );
    let [table3] = ports![flat(table3, n)];
    let row3: [_; HALF * TIMES] = op("coral/lookup", [1, TABLE_ROWS, HALF * TIMES], [pos, table3]);
    cos3 = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row3]);
    sin3 = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row3],
    );
    let [table4] = ports![flat(table4, n)];
    let row4: [_; HALF * TIMES] = op("coral/lookup", [1, TABLE_ROWS, HALF * TIMES], [pos, table4]);
    cos4 = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row4]);
    sin4 = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row4],
    );
    let [table5] = ports![flat(table5, n)];
    let row5: [_; HALF * TIMES] = op("coral/lookup", [1, TABLE_ROWS, HALF * TIMES], [pos, table5]);
    cos5 = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row5]);
    sin5 = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row5],
    );
    let [table6] = ports![flat(table6, n)];
    let row6: [_; HALF * TIMES] = op("coral/lookup", [1, TABLE_ROWS, HALF * TIMES], [pos, table6]);
    cos6 = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row6]);
    sin6 = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row6],
    );
    let [table7] = ports![flat(table7, n)];
    let row7: [_; HALF * TIMES] = op("coral/lookup", [1, TABLE_ROWS, HALF * TIMES], [pos, table7]);
    cos7 = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row7]);
    sin7 = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row7],
    );
}

/// The RMS norm, a copy on each rank.
#[part]
pub fn norms<
    F: Format,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, WIDTH],
    x1: In![F; n, WIDTH],
    x2: In![F; n, WIDTH],
    x3: In![F; n, WIDTH],
    x4: In![F; n, WIDTH],
    x5: In![F; n, WIDTH],
    x6: In![F; n, WIDTH],
    x7: In![F; n, WIDTH],
    w0: In![F; WIDTH],
    w1: In![F; WIDTH],
    w2: In![F; WIDTH],
    w3: In![F; WIDTH],
    w4: In![F; WIDTH],
    w5: In![F; WIDTH],
    w6: In![F; WIDTH],
    w7: In![F; WIDTH],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    y0 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x0, w0],
    );
    let [x1, w1] = ports![x1, flat(w1, n)];
    y1 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x1, w1],
    );
    let [x2, w2] = ports![x2, flat(w2, n)];
    y2 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x2, w2],
    );
    let [x3, w3] = ports![x3, flat(w3, n)];
    y3 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x3, w3],
    );
    let [x4, w4] = ports![x4, flat(w4, n)];
    y4 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x4, w4],
    );
    let [x5, w5] = ports![x5, flat(w5, n)];
    y5 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x5, w5],
    );
    let [x6, w6] = ports![x6, flat(w6, n)];
    y6 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x6, w6],
    );
    let [x7, w7] = ports![x7, flat(w7, n)];
    y7 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x7, w7],
    );
}

/// `y = a + b`, a copy on each rank.
#[part]
pub fn adds<
    F: Format,
    const WIDTH: usize,
    const TERMS: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    a0: In![F; n, WIDTH],
    a1: In![F; n, WIDTH],
    a2: In![F; n, WIDTH],
    a3: In![F; n, WIDTH],
    a4: In![F; n, WIDTH],
    a5: In![F; n, WIDTH],
    a6: In![F; n, WIDTH],
    a7: In![F; n, WIDTH],
    b0: In![F; n, WIDTH],
    b1: In![F; n, WIDTH],
    b2: In![F; n, WIDTH],
    b3: In![F; n, WIDTH],
    b4: In![F; n, WIDTH],
    b5: In![F; n, WIDTH],
    b6: In![F; n, WIDTH],
    b7: In![F; n, WIDTH],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [a0, b0] = ports![a0, b0];
    y0 = op("coral/add", [WIDTH, TERMS, code(F)], [a0, b0]);
    let [a1, b1] = ports![a1, b1];
    y1 = op("coral/add", [WIDTH, TERMS, code(F)], [a1, b1]);
    let [a2, b2] = ports![a2, b2];
    y2 = op("coral/add", [WIDTH, TERMS, code(F)], [a2, b2]);
    let [a3, b3] = ports![a3, b3];
    y3 = op("coral/add", [WIDTH, TERMS, code(F)], [a3, b3]);
    let [a4, b4] = ports![a4, b4];
    y4 = op("coral/add", [WIDTH, TERMS, code(F)], [a4, b4]);
    let [a5, b5] = ports![a5, b5];
    y5 = op("coral/add", [WIDTH, TERMS, code(F)], [a5, b5]);
    let [a6, b6] = ports![a6, b6];
    y6 = op("coral/add", [WIDTH, TERMS, code(F)], [a6, b6]);
    let [a7, b7] = ports![a7, b7];
    y7 = op("coral/add", [WIDTH, TERMS, code(F)], [a7, b7]);
}
