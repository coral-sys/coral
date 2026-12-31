//! Hyper-connections: a model keeps `COPIES` copies of the hidden row, mixes them into the one row
//! that a half of a layer reads, and mixes that half's result back into all of them. DeepSeek-V4's
//! operators.
//!
//! The weights of the mixing come from the copies themselves: `copies / rms(copies)` through a
//! matrix gives `COPIES + COPIES + COPIES * COPIES` numbers, those times one of `SCALES` scales,
//! one for each of the three kinds, plus a base give the weights: `COPIES` for the way in, `COPIES`
//! for the way out, and a matrix of `COPIES` by `COPIES` whose rows and columns are made to add up
//! to 1 in `ROUNDS` rounds. Entry `(i, j)` of the matrix is how much of old copy `i` goes into new
//! copy `j`.
//!
//! The weights of the way out and the matrix are kept in f32 from one unit to the next, each in a
//! buffer of its own. Those of the way in are stored nowhere.
//!
//! As in [`crate::row::rms_norm`], no contract states how far a kernel is right: for copies in
//! `[-2^56, 2^56]` at `COPIES * WIDTH` up to 16,384 numbers, whose f32 sum of squares stays finite.
use coral_kernel_contract_forms::part;

/// `COPIES` equal copies of one row: what the first layer starts from.
#[part]
pub fn copied<F: Format, const COPIES: usize, const WIDTH: usize, n: Live<ROWS>>(
    x: In![F; n, WIDTH],
    copies: Out![F; n, COPIES * WIDTH],
) {
    items![n];
    let [x] = ports![x];
    copies = op("coral/repeat-slice", [WIDTH, 0, WIDTH, COPIES], [x]);
}

/// The new copies of a half's result `x` and the old copies: new copy `j` is `post[j] * x` plus the
/// sum over `i` of `comb[i][j]` times old copy `i`.
#[part]
pub fn mix_out<F: Format, const COPIES: usize, const WIDTH: usize, n: Live<ROWS>>(
    x: In![F; n, WIDTH],
    old: In![F; n, COPIES * WIDTH],
    post: In![f32; n, COPIES],
    comb: In![f32; n, COPIES * COPIES],
    new: Out![F; n, COPIES * WIDTH],
) {
    items![n];
    let [x, old, post, comb] = ports![x, old, post, comb];
    new = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x, old, post, comb],
    );
}

/// The weights of the next mixing from the copies, the copies mixed into one row, and that row
/// normed. The epsilon of both norms is `EPS_NUM / EPS_DEN`, that of the weights
/// `MIX_NUM / MIX_DEN`.
#[part]
pub fn mix_in<
    F: Format,
    const COPIES: usize,
    const WIDTH: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    n: Live<ROWS>,
>(
    copies: In![F; n, COPIES * WIDTH],
    matrix: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    scale: In![f32; SCALES],
    base: In![f32; COPIES + COPIES + COPIES * COPIES],
    w: In![F; WIDTH],
    post: Out![f32; n, COPIES],
    comb: Out![f32; n, COPIES * COPIES],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [copies, matrix, scale, base, w] = ports![
        copies,
        flat(matrix, n),
        flat(scale, n),
        flat(base, n),
        flat(w, n)
    ];
    let weights: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [copies, matrix, scale, base],
    );
    let pre: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights],
    );
    post = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights],
    );
    comb = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights],
    );
    let row: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies, pre]);
    y = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row, w],
    );
}

/// [`mix_out`], then [`mix_in`] of the new copies. The mixing out stands twice, because the next
/// weights are made from the new copies before they are rounded to be stored, and the next row is
/// mixed from the stored ones.
#[part]
pub fn mix_out_in<
    F: Format,
    const COPIES: usize,
    const WIDTH: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, WIDTH],
    old: In![F; n, COPIES * WIDTH],
    old_post: In![f32; n, COPIES],
    old_comb: In![f32; n, COPIES * COPIES],
    matrix: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    scale: In![f32; SCALES],
    base: In![f32; COPIES + COPIES + COPIES * COPIES],
    w: In![F; WIDTH],
    new: Out![F; n, COPIES * WIDTH],
    post: Out![f32; n, COPIES],
    comb: Out![f32; n, COPIES * COPIES],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [x, old, old_post, old_comb, matrix, scale, base, w] = ports![
        x,
        old,
        old_post,
        old_comb,
        flat(matrix, n),
        flat(scale, n),
        flat(base, n),
        flat(w, n)
    ];
    let unrounded: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x, old, old_post, old_comb],
    );
    let made_new: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x, old, old_post, old_comb],
    );
    let weights: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [unrounded, matrix, scale, base],
    );
    let pre: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights],
    );
    let made_post: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights],
    );
    let made_comb: [_; COPIES * COPIES] = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights],
    );
    let row: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [made_new, pre]);
    let made_y: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row, w],
    );
    new = made_new;
    post = made_post;
    comb = made_comb;
    y = made_y;
}

/// The copies behind the last layer mixed into one row, by `COPIES` weights that are made like
/// those of the way in, with one scale. The row is not normed.
#[part]
pub fn mix_last<
    F: Format,
    const COPIES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    n: Live<ROWS>,
>(
    copies: In![F; n, COPIES * WIDTH],
    matrix: In![f32; COPIES, COPIES * WIDTH],
    scale: In![f32; 1],
    base: In![f32; COPIES],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [copies, matrix, scale, base] =
        ports![copies, flat(matrix, n), flat(scale, n), flat(base, n)];
    let pre: [_; COPIES] = op(
        "coral/hyper-last",
        [COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, code(f32)],
        [copies, matrix, scale, base],
    );
    y = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies, pre]);
}
