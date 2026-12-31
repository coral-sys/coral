//! Speculative decoding and block diffusion: how many of a run's proposals stand.
use crate::facts::tokens;
use coral_kernel_contract_forms::part;

/// The row that a trained draft head's layer reads: the word's row of the model's table and `row`,
/// a row of the model or the head's own of the pass before, side by side as they are; the
/// projection `w` of both to one row; and the bias `b`, one row for all. Unlike [`draft_row`] it
/// norms neither half.
#[part]
pub fn head_start<
    F: Format,
    const VOCAB: usize,
    const WIDTH: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok: In![i32; n],
    table: In![F; VOCAB, WIDTH],
    row: In![F; n, WIDTH],
    w: In![F; WIDTH * (WIDTH + WIDTH)],
    b: In![F; WIDTH],
    out: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok)];
    let [tok, table, row, w, b] = ports![tok, flat(table, n), row, flat(w, n), flat(b, n)];
    let word: [_; WIDTH] = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table]);
    let joined: [_; WIDTH + WIDTH] = op("coral/concat", [1, WIDTH, WIDTH], [word, row]);
    let projected: [_; WIDTH] = op(
        "coral/matmul",
        [1, WIDTH, WIDTH + WIDTH, code(F)],
        [joined, w],
    );
    out = op("coral/add", [WIDTH, TERMS, code(F)], [projected, b]);
}

/// What the first layer of a drafter starts from: the word's row of the model's table and a hidden
/// row, each normalized with the norm that multiplies by its weight itself, the word's half first.
#[part]
pub fn word_and_row_normed<
    F: Format,
    const VOCAB: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok: In![i32; n],
    table: In![F; VOCAB, WIDTH],
    w_word: In![F; WIDTH],
    x: In![F; n, WIDTH],
    w_x: In![F; WIDTH],
    out: Out![F; n, WIDTH + WIDTH],
) {
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok)];
    let [tok, table, w_word, x, w_x] =
        ports![tok, flat(table, n), flat(w_word, n), x, flat(w_x, n)];
    let word: [_; WIDTH] = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table]);
    let word_normed: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [word, w_word],
    );
    let x_normed: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x, w_x],
    );
    out = op("coral/concat", [1, WIDTH, WIDTH], [word_normed, x_normed]);
}

/// Three rows one behind the other: what a drafter that reads three layers of its model starts
/// from.
#[part]
pub fn three_rows<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    a: In![F; n, WIDTH],
    b: In![F; n, WIDTH],
    c: In![F; n, WIDTH],
    out: Out![F; n, WIDTH + WIDTH + WIDTH],
) {
    items![n];
    let [a, b, c] = ports![a, b, c];
    let two: [_; WIDTH + WIDTH] = op("coral/concat", [1, WIDTH, WIDTH], [a, b]);
    out = op("coral/concat", [1, WIDTH + WIDTH, WIDTH], [two, c]);
}

/// What the first layer of a drafter starts from: the word's row of the model's table and a hidden
/// row `h`, each normalized by 1 plus its weight, the word's half first. `h` is a row of the
/// model's last norm, or the drafter's own of the pass before. Then the projection: `w` takes both
/// halves to one row of the model's width, which the drafter's layer reads.
#[part]
pub fn draft_row<
    F: Format,
    const VOCAB: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok: In![i32; n],
    table: In![F; VOCAB, WIDTH],
    w_word: In![F; WIDTH],
    h: In![F; n, WIDTH],
    w_h: In![F; WIDTH],
    w: In![F; WIDTH * (WIDTH + WIDTH)],
    d: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok)];
    let [tok, table, w_word, h, w_h, w] = ports![
        tok,
        flat(table, n),
        flat(w_word, n),
        h,
        flat(w_h, n),
        flat(w, n)
    ];
    let word: [_; WIDTH] = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table]);
    let word_normed: [_; WIDTH] = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [word, w_word],
    );
    let h_normed: [_; WIDTH] = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [h, w_h],
    );
    let joined: [_; WIDTH + WIDTH] = op("coral/concat", [1, WIDTH, WIDTH], [word_normed, h_normed]);
    d = op(
        "coral/matmul",
        [1, WIDTH, WIDTH + WIDTH, code(F)],
        [joined, w],
    );
}
