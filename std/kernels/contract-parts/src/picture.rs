//! The operations of a picture's encoder. An item is one picture: its patches are rows one after
//! another, and an operation's words count all of them.
use coral_kernel_contract_forms::part;

/// A picture of bytes, by channel, row and column, as one row for each patch: each byte `p` as
/// `(UP * p - LESS) / PARTS`, by channel, row and column of the patch. The picture has `GRID` x
/// `GRID` patches of `PATCH` x `PATCH`.
#[part]
pub fn patches<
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
    y: Out![F; n, CHANNELS * GRID * PATCH * GRID * PATCH],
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
    y = op(
        "coral/swap-axes",
        [GRID, CHANNELS * PATCH, GRID, PATCH],
        [apart],
    );
}

/// `d = x * w` for each of `PLACES` rows of a picture.
#[part]
pub fn picture_product<
    F: Format,
    const PLACES: usize,
    const K: usize,
    const N: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, PLACES * K],
    w: In![F; N * K],
    d: Out![F; n, PLACES * N],
) {
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    d = op("coral/matmul", [PLACES, N, K, code(F)], [x, w]);
}

/// [`picture_product`] of one card's rows of a picture, where `x` holds the rows of all `WORLD`
/// cards: those of card `CARD` are read.
#[part]
pub fn picture_product_of_part<
    F: Format,
    const WORLD: usize,
    const CARD: usize,
    const PLACES: usize,
    const K: usize,
    const N: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, WORLD * PLACES * K],
    w: In![F; N * K],
    d: Out![F; n, PLACES * N],
) {
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    let own: [_; PLACES * K] = op(
        "coral/slice",
        [1, WORLD * PLACES * K, CARD * PLACES * K, PLACES * K],
        [x],
    );
    d = op("coral/matmul", [PLACES, N, K, code(F)], [own, w]);
}

/// [`picture_product`] with a weight that is stored the other way round, a row for each number of
/// `x`, and of one picture: what it stores is what the encoder leaves of the picture, so its place
/// has no row, and a plan says of the value kept there just what this says. Whoever takes this part
/// asks for one row.
#[part]
pub fn picture_product_turned<
    F: Format,
    const PLACES: usize,
    const K: usize,
    const N: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, PLACES * K],
    w: In![F; K * N],
    d: Out![F; PLACES * N],
) {
    writes![at l: d[size(F) * el][i < ROWS, _ < 1, el < PLACES * N]];
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    let turned: [_; K * N] = op("coral/swap-axes", [1, K, N, 1], [w]);
    output![d[size(F) * el][i < n, _ < 1, el < PLACES * N]] =
        op("coral/matmul", [PLACES, N, K, code(F)], [x, turned]);
}

/// `y = x + b`, with `b` one row for all rows of the picture.
#[part]
pub fn picture_bias<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, PLACES * WIDTH],
    b: In![F; WIDTH],
    y: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [x, b] = ports![x, flat(b, n)];
    let each: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b]);
    y = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x, each]);
}

/// Attention without an order for `OWN` rows of a picture, those that one card computes: each reads
/// all `PLACES` keys.
#[part]
pub fn picture_attention_rows<
    F: Format,
    const OWN: usize,
    const PLACES: usize,
    const HEADS: usize,
    const HEAD: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    q: In![F; n, OWN * HEADS * HEAD],
    k: In![F; n, PLACES * HEADS * HEAD],
    v: In![F; n, PLACES * HEADS * HEAD],
    first: In![i32; n],
    many: In![i32; n],
    out: Out![F; n, OWN * HEADS * HEAD],
) {
    requires![
        at l:
        forall |i < ROWS| i * PLACES <= first[i] && first[i] <= i * PLACES,
        forall |i < ROWS| PLACES <= many[i] && many[i] <= PLACES,
    ];
    items![n];
    let [q, k, v] = ports![q, k, v];
    out = op(
        "coral/attention-rows",
        [OWN, PLACES, HEADS, HEADS, HEAD, code(F)],
        [q, k, v],
    );
}

/// `sum = r + (a + b)`, with `b` one row for all rows of the picture, and `y` the layer norm of the
/// stored sum: the row less its mean, over the root of its variance, times `w`, plus `c`.
#[part]
pub fn picture_bias_add_layer_norm<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    a: In![F; n, PLACES * WIDTH],
    b: In![F; WIDTH],
    r: In![F; n, PLACES * WIDTH],
    w: In![F; WIDTH],
    c: In![F; WIDTH],
    sum: Out![F; n, PLACES * WIDTH],
    y: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [a, b, r, w, c] = ports![a, flat(b, n), r, flat(w, n), flat(c, n)];
    let each: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b]);
    let part: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a, each]);
    let whole: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [r, part]);
    sum = whole;
    y = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [whole, w, c],
    );
}

/// The start of the encoder behind its first product `a`: `sum = (a + b) + r`, with `r` the
/// positions, one table of the model for all pictures, and `y` the layer norm of the stored sum as
/// in [`picture_bias_add_layer_norm`].
#[part]
pub fn picture_bias_add_table_layer_norm<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    a: In![F; n, PLACES * WIDTH],
    b: In![F; WIDTH],
    r: In![F; PLACES * WIDTH],
    w: In![F; WIDTH],
    c: In![F; WIDTH],
    sum: Out![F; n, PLACES * WIDTH],
    y: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [a, b, r, w, c] = ports![a, flat(b, n), flat(r, n), flat(w, n), flat(c, n)];
    let each: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b]);
    let part: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [a, each]);
    let whole: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [part, r]);
    sum = whole;
    y = op(
        "coral/layer-norm",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [whole, w, c],
    );
}

/// `y = gelu(x + b)`, with `b` one row for all rows of the picture and the tanh form of GELU.
#[part]
pub fn picture_bias_gelu_tanh<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, PLACES * WIDTH],
    b: In![F; WIDTH],
    y: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [x, b] = ports![x, flat(b, n)];
    let each: [_; PLACES * WIDTH] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, PLACES], [b]);
    let sum: [_; PLACES * WIDTH] = op("coral/add", [PLACES * WIDTH, TERMS, code(F)], [x, each]);
    y = op("coral/gelu-tanh", [PLACES * WIDTH, code(F)], [sum]);
}

/// The mean of each square of `BLOCK` x `BLOCK` patches, of `SIDE` x `SIDE` squares.
#[part]
pub fn picture_mean<
    F: Format,
    const SIDE: usize,
    const BLOCK: usize,
    const WIDTH: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, SIDE * BLOCK * SIDE * BLOCK * WIDTH],
    y: Out![F; n, SIDE * SIDE * WIDTH],
) {
    items![n];
    let [x] = ports![x];
    let squares: [_; SIDE * BLOCK * SIDE * BLOCK * WIDTH] =
        op("coral/swap-axes", [SIDE, BLOCK, SIDE, BLOCK * WIDTH], [x]);
    y = op(
        "coral/mean-rows",
        [SIDE * SIDE, BLOCK * BLOCK, WIDTH, code(F)],
        [squares],
    );
}

/// The RMS norm by `1 + w` of each of `PLACES` rows of a picture.
#[part]
pub fn picture_rms_norm_plus_one<
    F: Format,
    const PLACES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, PLACES * WIDTH],
    w: In![F; WIDTH],
    y: Out![F; n, PLACES * WIDTH],
) {
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    y = op(
        "coral/rms-norm-plus-one",
        [PLACES, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x, w],
    );
}
