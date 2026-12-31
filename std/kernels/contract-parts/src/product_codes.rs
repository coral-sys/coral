//! Matrix products over block-scaled numbers: a code, and a scale that a block of codes shares. An
//! element is one number, the code times its scale.
use coral_kernel_contract_forms::part;

/// Rows that [`block_quantize`](crate::quant::block_quantize) rounded times a weight of the same
/// codes, with a scale in `Q` for each block of `BLOCK` outputs and `GROUP` inputs. The kernel
/// reads the scales past the rows too, and nothing of them reaches a result.
#[part]
pub fn block_times_one_weight<
    F: Format,
    C: Format,
    Q: Format,
    const K: usize,
    const N0: usize,
    const GROUP: usize,
    const BLOCK: usize,
    const PADDED: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    a: In![C; n, K],
    a_scale: In![Q; K / GROUP, PADDED],
    w: In![C; N0, K],
    w_scale: In![Q; N0 / BLOCK, K / GROUP],
    d: Out![F; n, N0],
) {
    reads![at l: by_group(a, a_scale, ROWS, GROUP), all_rows(a_scale), by_blocks(w, w_scale, BLOCK, GROUP), all_rows(w_scale)];
    writes![at l: rows(d, ROWS)];
    in_ranges![];
    items![n];
    let [a, w] = ports![
        by_group(a, a_scale, n, GROUP),
        flat_by_blocks(w, w_scale, n, BLOCK, GROUP)
    ];
    d = op("coral/matmul", [1, N0, K, code(F)], [a, w]);
}

/// Rows times a weight as [`block_times_one_weight`] has it, with the rounding of the rows by
/// [`block_quantize`](crate::quant::block_quantize) in the same unit: the codes and their scales
/// are the kernels' own.
#[part]
pub fn rounded_times_one_weight<
    F: Format,
    C: Format,
    Q: Format,
    const K: usize,
    const N0: usize,
    const GROUP: usize,
    const BLOCK: usize,
    n: Live<ROWS>,
>(
    rounded: Launch,
    multiplied: Launch,
    x: In![F; n, K],
    w: In![C; N0, K],
    w_scale: In![Q; N0 / BLOCK, K / GROUP],
    d: Out![F; n, N0],
) {
    reads![at rounded: rows(x, ROWS)];
    reads![at multiplied: by_blocks(w, w_scale, BLOCK, GROUP), all_rows(w_scale)];
    writes![at multiplied: rows(d, ROWS)];
    in_ranges![];
    items![n];
    let [x, w] = ports![x, flat_by_blocks(w, w_scale, n, BLOCK, GROUP)];
    let row: [_; K] = op("coral/quant-fp8-e4m3", [1, K, GROUP, 0], [x]);
    d = op("coral/matmul", [1, N0, K, code(F)], [row, w]);
}

/// [`block_times_one_weight`] with two weights that the plan keeps as one, the second behind the
/// first. Each fills whole blocks, so its scales are whole rows of the one's scales, and each
/// product is judged by itself.
#[part]
pub fn block_times_two_weights<
    F: Format,
    C: Format,
    Q: Format,
    const K: usize,
    const N0: usize,
    const N1: usize,
    const GROUP: usize,
    const BLOCK: usize,
    const PADDED: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    a: In![C; n, K],
    a_scale: In![Q; K / GROUP, PADDED],
    w: In![C; N0 + N1, K],
    w_scale: In![Q; N0 / BLOCK + N1 / BLOCK, K / GROUP],
    d: Out![F; n, N0 + N1],
) {
    let [d0, d1] = pieces![d: N0, N1];
    reads![at l: by_group(a, a_scale, ROWS, GROUP), all_rows(a_scale), by_blocks(w, w_scale, BLOCK, GROUP), all_rows(w_scale)];
    writes![at l: over(d0, ROWS), over(d1, ROWS)];
    in_ranges![];
    items![n];
    let [a, w] = ports![
        by_group(a, a_scale, n, GROUP),
        flat_by_blocks(w, w_scale, n, BLOCK, GROUP)
    ];
    let w0: [_; N0 * K] = op("coral/slice", [1, (N0 + N1) * K, 0, N0 * K], [w]);
    let w1: [_; N1 * K] = op("coral/slice", [1, (N0 + N1) * K, N0 * K, N1 * K], [w]);
    output![over(d0, n)] = op("coral/matmul", [1, N0, K, code(F)], [a, w0]);
    output![over(d1, n)] = op("coral/matmul", [1, N1, K, code(F)], [a, w1]);
}

/// [`block_times_two_weights`] with three weights.
#[part]
pub fn block_times_three_weights<
    F: Format,
    C: Format,
    Q: Format,
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    const GROUP: usize,
    const BLOCK: usize,
    const PADDED: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    a: In![C; n, K],
    a_scale: In![Q; K / GROUP, PADDED],
    w: In![C; N0 + N1 + N2, K],
    w_scale: In![Q; N0 / BLOCK + N1 / BLOCK + N2 / BLOCK, K / GROUP],
    d: Out![F; n, N0 + N1 + N2],
) {
    let [d0, d1, d2] = pieces![d: N0, N1, N2];
    reads![at l: by_group(a, a_scale, ROWS, GROUP), all_rows(a_scale), by_blocks(w, w_scale, BLOCK, GROUP), all_rows(w_scale)];
    writes![at l: over(d0, ROWS), over(d1, ROWS), over(d2, ROWS)];
    in_ranges![];
    items![n];
    let [a, w] = ports![
        by_group(a, a_scale, n, GROUP),
        flat_by_blocks(w, w_scale, n, BLOCK, GROUP)
    ];
    let w0: [_; N0 * K] = op("coral/slice", [1, (N0 + N1 + N2) * K, 0, N0 * K], [w]);
    let w1: [_; N1 * K] = op("coral/slice", [1, (N0 + N1 + N2) * K, N0 * K, N1 * K], [w]);
    let w2: [_; N2 * K] = op(
        "coral/slice",
        [1, (N0 + N1 + N2) * K, (N0 + N1) * K, N2 * K],
        [w],
    );
    output![over(d0, n)] = op("coral/matmul", [1, N0, K, code(F)], [a, w0]);
    output![over(d1, n)] = op("coral/matmul", [1, N1, K, code(F)], [a, w1]);
    output![over(d2, n)] = op("coral/matmul", [1, N2, K, code(F)], [a, w2]);
}

/// Each of `GROUPS` parts of a row, `K` rounded numbers, times a weight of its own, which gives
/// `N0`. The parts' codes lie group after group, `ROWS` rows in each, and their scales with the
/// rows innermost, as [`unturned_rounded`](crate::turned::unturned_rounded) writes them; the
/// weights lie one behind the other, each with a factor in `Q` for `BLOCK` outputs and `SCALE`
/// inputs. The results of a row stand side by side.
#[part]
pub fn grouped_product<
    F: Format,
    C: Format,
    Q: Format,
    const GROUPS: usize,
    const N0: usize,
    const K: usize,
    const SCALE: usize,
    const BLOCK: usize,
    const PADDED: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    a: In![C; n, GROUPS * K],
    a_scale: In![Q; GROUPS * K / SCALE, PADDED],
    w: In![C; GROUPS * N0, K],
    w_scale: In![Q; GROUPS * N0 / BLOCK, K / SCALE],
    d: Out![F; n, GROUPS * N0],
) {
    // The codes of a row lie group after group, all rows of a group together.
    checks![1 <= ROWS];
    let captured = view![
        a[size(C) * (g * (ROWS * K) + t * K + i)][t < ROWS, _ < 1, e < GROUPS * K, (g, i) = split(e, K), (s, _) = split(e, SCALE)]
            scaled a_scale[size(Q) * (PADDED * s + t)]
    ];
    let live = view![
        a[size(C) * (g * (ROWS * K) + t * K + i)][t < n, _ < 1, e < GROUPS * K, (g, i) = split(e, K), (s, _) = split(e, SCALE)]
            scaled a_scale[size(Q) * (PADDED * s + t)] members 1
    ];
    reads![at l: captured, all_rows(a_scale), by_blocks(w, w_scale, BLOCK, SCALE), all_rows(w_scale)];
    // A result, and the same bytes as the box that a kernel writes them through: row, group and
    // number.
    writes![at l: rows(d, ROWS), d[size(F) * (GROUPS * N0 * t + N0 * g + e)][t < ROWS, g < GROUPS, e < N0]];
    in_ranges![];
    items![n];
    let a = port![live];
    let w = port![flat_by_blocks(w, w_scale, n, BLOCK, SCALE)];
    d = op("coral/grouped-matmul", [GROUPS, N0, K, code(F)], [a, w]);
}
