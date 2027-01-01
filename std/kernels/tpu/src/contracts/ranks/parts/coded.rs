//! **Products by a weight in codes, a rank's own on each chip.**
use coral_kernel_contract_forms::part;

/// Each rank's rows times its own weight: a code for each number and a scale in `Q` for each block
/// of `BLOCK` rows and `BLOCK` columns of codes. A number of the weight is its code times its
/// block's scale. The weight is whole for each row: number `e` is that of row `e / K` and column
/// `e % K`, and its scale that of block `(e / K / BLOCK, e % K / BLOCK)`.
///
/// A matrix whose parts on the chips do not begin and end where blocks do has no scales of its own
/// on a chip, and no such port.
#[part]
pub fn products_in_codes<
    F: Format,
    C: Format,
    Q: Format,
    const K: usize,
    const N0: usize,
    const BLOCK: usize,
    const RANKS: usize,
    n: Live<ROWS>,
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
    w0: In![C; N0, K],
    w1: In![C; N0, K],
    w2: In![C; N0, K],
    w3: In![C; N0, K],
    w4: In![C; N0, K],
    w5: In![C; N0, K],
    w6: In![C; N0, K],
    w7: In![C; N0, K],
    scale0: In![Q; N0 / BLOCK, K / BLOCK],
    scale1: In![Q; N0 / BLOCK, K / BLOCK],
    scale2: In![Q; N0 / BLOCK, K / BLOCK],
    scale3: In![Q; N0 / BLOCK, K / BLOCK],
    scale4: In![Q; N0 / BLOCK, K / BLOCK],
    scale5: In![Q; N0 / BLOCK, K / BLOCK],
    scale6: In![Q; N0 / BLOCK, K / BLOCK],
    scale7: In![Q; N0 / BLOCK, K / BLOCK],
    y0: Out![F; n, N0],
    y1: Out![F; n, N0],
    y2: Out![F; n, N0],
    y3: Out![F; n, N0],
    y4: Out![F; n, N0],
    y5: Out![F; n, N0],
    y6: Out![F; n, N0],
    y7: Out![F; n, N0],
) {
    checks![RANKS == 8, N0 % BLOCK == 0, K % BLOCK == 0];
    reads![at l: rows(x0, ROWS), by_blocks(w0, scale0, BLOCK, BLOCK), all_rows(scale0)];
    reads![at l: rows(x1, ROWS), by_blocks(w1, scale1, BLOCK, BLOCK), all_rows(scale1)];
    reads![at l: rows(x2, ROWS), by_blocks(w2, scale2, BLOCK, BLOCK), all_rows(scale2)];
    reads![at l: rows(x3, ROWS), by_blocks(w3, scale3, BLOCK, BLOCK), all_rows(scale3)];
    reads![at l: rows(x4, ROWS), by_blocks(w4, scale4, BLOCK, BLOCK), all_rows(scale4)];
    reads![at l: rows(x5, ROWS), by_blocks(w5, scale5, BLOCK, BLOCK), all_rows(scale5)];
    reads![at l: rows(x6, ROWS), by_blocks(w6, scale6, BLOCK, BLOCK), all_rows(scale6)];
    reads![at l: rows(x7, ROWS), by_blocks(w7, scale7, BLOCK, BLOCK), all_rows(scale7)];
    writes![at l: rows(y0, ROWS), rows(y1, ROWS), rows(y2, ROWS), rows(y3, ROWS), rows(y4, ROWS), rows(y5, ROWS), rows(y6, ROWS), rows(y7, ROWS)];
    in_ranges![];
    items![n];
    let [x0, w0] = ports![x0, flat_by_blocks(w0, scale0, n, BLOCK, BLOCK)];
    y0 = op("coral/matmul", [1, N0, K, code(F)], [x0, w0]);
    let [x1, w1] = ports![x1, flat_by_blocks(w1, scale1, n, BLOCK, BLOCK)];
    y1 = op("coral/matmul", [1, N0, K, code(F)], [x1, w1]);
    let [x2, w2] = ports![x2, flat_by_blocks(w2, scale2, n, BLOCK, BLOCK)];
    y2 = op("coral/matmul", [1, N0, K, code(F)], [x2, w2]);
    let [x3, w3] = ports![x3, flat_by_blocks(w3, scale3, n, BLOCK, BLOCK)];
    y3 = op("coral/matmul", [1, N0, K, code(F)], [x3, w3]);
    let [x4, w4] = ports![x4, flat_by_blocks(w4, scale4, n, BLOCK, BLOCK)];
    y4 = op("coral/matmul", [1, N0, K, code(F)], [x4, w4]);
    let [x5, w5] = ports![x5, flat_by_blocks(w5, scale5, n, BLOCK, BLOCK)];
    y5 = op("coral/matmul", [1, N0, K, code(F)], [x5, w5]);
    let [x6, w6] = ports![x6, flat_by_blocks(w6, scale6, n, BLOCK, BLOCK)];
    y6 = op("coral/matmul", [1, N0, K, code(F)], [x6, w6]);
    let [x7, w7] = ports![x7, flat_by_blocks(w7, scale7, n, BLOCK, BLOCK)];
    y7 = op("coral/matmul", [1, N0, K, code(F)], [x7, w7]);
}
