//! Block-scaled numbers: a code and a scale that a block of codes shares. `by |t, k| ..` in a shape
//! says which scale belongs to which code, so an operation reads `code * scale` as one number, and
//! a kernel that stores both stores one value. `at |t, g| ..` says where a cell lies.
use coral_kernel_contract_forms::part;

/// Each row rounded to codes of `C`, with one scale for each `GROUP` numbers: the group's largest
/// over the largest code, and that scale as computed, no power of two. The scales lie group by
/// group, `PADDED` cells a group, of which a row has one; the kernel leaves those past the rows as
/// they are. A code that is no number leaves no trace: it is stored as the least one.
#[part]
pub fn block_quantize<
    F: Format,
    C: Format,
    const K: usize,
    const GROUP: usize,
    const PADDED: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, K],
    codes: Out![C; n, K],
    scales: Out![f32; K / GROUP, PADDED],
) {
    items![n];
    writes![at l: scales[size(f32) * (PADDED * g + t)][g < K / GROUP, _ < 1, t < ROWS]];
    let [x] = ports![x];
    output![by_group(codes, scales, n, GROUP)] = op("coral/quant-fp8-e4m3", [1, K, GROUP, 0], [x]);
}

/// [`add_norm_plus_one_fused_in_place`](crate::row::add_norm_plus_one_fused_in_place) with
/// [`block_quantize`] of its norm: `b = a + b`, `a` the norm of the unrounded sum, and the codes
/// and scales of `a` as it was stored.
#[part]
pub fn add_norm_plus_one_rounded_in_place<
    F: Format,
    C: Format,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const GROUP: usize,
    const PADDED: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    a: InOut![F; n, WIDTH],
    b: InOut![F; n, WIDTH],
    w: In![F; WIDTH],
    codes: Out![C; n, WIDTH],
    scales: Out![f32; WIDTH / GROUP, PADDED],
) {
    items![n];
    writes![at l: scales[size(f32) * (PADDED * g + t)][g < WIDTH / GROUP, _ < 1, t < ROWS]];
    let [old_a, old_b, w] = ports![a, b, flat(w, n)];
    let whole: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [old_a, old_b]);
    let normed: [_; WIDTH] = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [whole, w],
    );
    let sum: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [old_a, old_b]);
    let made_codes: [_; WIDTH] = op("coral/quant-fp8-e4m3", [1, WIDTH, GROUP, 0], [normed]);
    a = normed;
    b = sum;
    output![by_group(codes, scales, n, GROUP)] = made_codes;
}

/// [`add_norm_plus_one_fused_in_place`](crate::row::add_norm_plus_one_fused_in_place) with
/// [`block_quantize`] of its norm: `b = a + b`, `a` the norm of the unrounded sum, and the codes
/// and scales of `a` as it was stored. The scales lie row by row, as the experts' products read
/// them.
#[part]
pub fn add_norm_plus_one_rounded_by_row_in_place<
    F: Format,
    C: Format,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const GROUP: usize,
    n: Live<ROWS>,
>(
    a: InOut![F; n, WIDTH],
    b: InOut![F; n, WIDTH],
    w: In![F; WIDTH],
    codes: Out![C; n, WIDTH],
    scales: Out![f32; n, WIDTH / GROUP],
) {
    items![n];
    let [old_a, old_b, w] = ports![a, b, flat(w, n)];
    let whole: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [old_a, old_b]);
    let normed: [_; WIDTH] = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [whole, w],
    );
    let sum: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [old_a, old_b]);
    let made_codes: [_; WIDTH] = op("coral/quant-fp8-e4m3", [1, WIDTH, GROUP, 0], [normed]);
    a = normed;
    b = sum;
    output![by_row(codes, scales, n, GROUP)] = made_codes;
}
