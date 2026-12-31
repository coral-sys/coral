//! Matrix products of one input row and one, two or three weights stored one after another. Each
//! part says which cells its launch reads and writes; the ones of two launches name the one that
//! reads and the one that writes.
use coral_kernel_contract_forms::part;

/// `d = x * w`.
#[part]
pub fn times_one_weight<F: Format, const K: usize, const N0: usize, n: Live<ROWS>>(
    l: Launch,
    x: In![F; n, K],
    w: In![F; N0 * K],
    d: Out![F; n, N0],
) {
    reads![at l: rows(x, ROWS), flat(w, ROWS)];
    writes![at l: rows(d, ROWS)];
    in_ranges![];
    items![n];
    let [x, by] = ports![x, flat(w, n)];
    d = op("coral/matmul", [1, N0, K, code(F)], [x, by]);
}

/// The same input times two weights.
#[part]
pub fn times_two_weights<
    F: Format,
    const K: usize,
    const N0: usize,
    const N1: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, K],
    w: In![F; (N0 + N1) * K],
    d: Out![F; n, N0 + N1],
) {
    let [w0, w1] = pieces![w: N0 * K, N1 * K];
    let [d0, d1] = pieces![d: N0, N1];
    reads![at l: rows(x, ROWS), over(w0, ROWS), over(w1, ROWS)];
    writes![at l: over(d0, ROWS), over(d1, ROWS)];
    in_ranges![];
    items![n];
    let [x, by0, by1] = ports![x, over(w0, n), over(w1, n)];
    output![over(d0, n)] = op("coral/matmul", [1, N0, K, code(F)], [x, by0]);
    output![over(d1, n)] = op("coral/matmul", [1, N1, K, code(F)], [x, by1]);
}

/// The same input times three weights.
#[part]
pub fn times_three_weights<
    F: Format,
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, K],
    w: In![F; (N0 + N1 + N2) * K],
    d: Out![F; n, N0 + N1 + N2],
) {
    let [w0, w1, w2] = pieces![w: N0 * K, N1 * K, N2 * K];
    let [d0, d1, d2] = pieces![d: N0, N1, N2];
    reads![at l: rows(x, ROWS), over(w0, ROWS), over(w1, ROWS), over(w2, ROWS)];
    writes![at l: over(d0, ROWS), over(d1, ROWS), over(d2, ROWS)];
    in_ranges![];
    items![n];
    let [x, by0, by1, by2] = ports![x, over(w0, n), over(w1, n), over(w2, n)];
    output![over(d0, n)] = op("coral/matmul", [1, N0, K, code(F)], [x, by0]);
    output![over(d1, n)] = op("coral/matmul", [1, N1, K, code(F)], [x, by1]);
    output![over(d2, n)] = op("coral/matmul", [1, N2, K, code(F)], [x, by2]);
}

/// [`times_one_weight`] with its result stored in another format, `G`.
#[part]
pub fn product1_stored<F: Format, G: Format, const K: usize, const N0: usize, n: Live<ROWS>>(
    l: Launch,
    x: In![F; n, K],
    w: In![F; N0 * K],
    d: Out![G; n, N0],
) {
    reads![at l: rows(x, ROWS), flat(w, ROWS)];
    writes![at l: rows(d, ROWS)];
    in_ranges![];
    items![n];
    let [x, by] = ports![x, flat(w, n)];
    d = op("coral/matmul", [1, N0, K, code(G)], [x, by]);
}

/// [`times_two_weights`] with its results stored in another format, `G`.
#[part]
pub fn product2_stored<
    F: Format,
    G: Format,
    const K: usize,
    const N0: usize,
    const N1: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, K],
    w: In![F; (N0 + N1) * K],
    d: Out![G; n, N0 + N1],
) {
    let [d0, d1] = pieces![d: N0, N1];
    reads![at l: rows(x, ROWS), flat(w, ROWS)];
    writes![at l: over(d0, ROWS), over(d1, ROWS)];
    in_ranges![];
    items![n];
    let [x, whole] = ports![x, flat(w, n)];
    let by0: [_; N0 * K] = op("coral/slice", [1, (N0 + N1) * K, 0, N0 * K], [whole]);
    let by1: [_; N1 * K] = op("coral/slice", [1, (N0 + N1) * K, N0 * K, N1 * K], [whole]);
    output![over(d0, n)] = op("coral/matmul", [1, N0, K, code(G)], [x, by0]);
    output![over(d1, n)] = op("coral/matmul", [1, N1, K, code(G)], [x, by1]);
}

/// Three products of one row in one launch: the two halves of a first weight, the two of a second,
/// and a third weight whole, in the order in which a graph has them. The weights lie one behind the
/// other, and so do the results, in rows of all their numbers. The results are stored in `G`; the
/// last is asked no nearer than `F`, which `G` has to hold.
#[part]
pub fn halves_halves_and_one<
    F: Format,
    G: Format,
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, K],
    w: In![F; (N0 + N0 + N1 + N1 + N2) * K],
    d: Out![G; n, N0 + N0 + N1 + N1 + N2],
) {
    let [first, second, third] = pieces![w: (N0 + N0) * K, (N1 + N1) * K, N2 * K];
    let [a0, a1, b0, b1, c] = pieces![d: N0, N0, N1, N1, N2];
    reads![at l: rows(x, ROWS), over(first, ROWS), over(second, ROWS), over(third, ROWS)];
    writes![at l: over(a0, ROWS), over(a1, ROWS), over(b0, ROWS), over(b1, ROWS), over(c, ROWS)];
    in_ranges![];
    items![n];
    let [x, first, second, third] = ports![x, over(first, n), over(second, n), over(third, n)];
    let w0: [_; N0 * K] = op("coral/slice", [1, (N0 + N0) * K, 0, N0 * K], [first]);
    let w1: [_; N0 * K] = op("coral/slice", [1, (N0 + N0) * K, N0 * K, N0 * K], [first]);
    output![over(a0, n)] = op("coral/matmul", [1, N0, K, code(G)], [x, w0]);
    output![over(a1, n)] = op("coral/matmul", [1, N0, K, code(G)], [x, w1]);
    let w2: [_; N1 * K] = op("coral/slice", [1, (N1 + N1) * K, 0, N1 * K], [second]);
    let w3: [_; N1 * K] = op("coral/slice", [1, (N1 + N1) * K, N1 * K, N1 * K], [second]);
    output![over(b0, n)] = op("coral/matmul", [1, N1, K, code(G)], [x, w2]);
    output![over(b1, n)] = op("coral/matmul", [1, N1, K, code(G)], [x, w3]);
    output![over(c, n)] = op("coral/matmul", [1, N2, K, code(F)], [x, third]);
}

/// [`times_one_weight`] with its weight stored a row for each number of `x`: in row `k` the `N0`
/// numbers that it is multiplied with. The weight is the same value: its number `e` lies in row
/// `e % K`, at place `e / K`.
#[part]
pub fn product1_by_input<F: Format, const K: usize, const N0: usize, n: Live<ROWS>>(
    reader: Launch,
    writer: Launch,
    x: In![F; n, K],
    w: In![F; N0 * K],
    d: Out![F; n, N0],
) {
    reads![at reader: rows(x, ROWS), rows(w, N0 * K)];
    writes![at writer: rows(d, ROWS)];
    in_ranges![];
    items![n];
    let x = port![rows(x, n)];
    let by0 =
        port![w[size(F) * (p + r * N0)][i < n, _ < 1, e < N0 * K, (p, r) = split(e, K)] members 1];
    d = op("coral/matmul", [1, N0, K, code(F)], [x, by0]);
}

/// [`times_two_weights`] with its weights stored a row for each number of `x`: in row `k` the `N0`
/// and the `N1` numbers that it is multiplied with, side by side. The weights are the same values:
/// number `e` of one lies in row `e % K`, at place `e / K` behind the numbers of the one before it.
#[part]
pub fn product2_by_input<
    F: Format,
    const K: usize,
    const N0: usize,
    const N1: usize,
    n: Live<ROWS>,
>(
    reader: Launch,
    writer: Launch,
    x: In![F; n, K],
    w: In![F; (N0 + N1) * K],
    d: Out![F; n, N0 + N1],
) {
    let [d0, d1] = pieces![d: N0, N1];
    reads![at reader: rows(x, ROWS), rows(w, (N0 + N1) * K)];
    writes![at writer: over(d0, ROWS), over(d1, ROWS)];
    in_ranges![];
    items![n];
    let x = port![rows(x, n)];
    let by0 = port![w[size(F) * (p + r * (N0 + N1))][i < n, _ < 1, e < N0 * K, (p, r) = split(e, K)] members 1];
    let by1 = port![w[size(F) * (N0 + p + r * (N0 + N1))][i < n, _ < 1, e < N1 * K, (p, r) = split(e, K)] members 1];
    output![over(d0, n)] = op("coral/matmul", [1, N0, K, code(F)], [x, by0]);
    output![over(d1, n)] = op("coral/matmul", [1, N1, K, code(F)], [x, by1]);
}

/// [`times_three_weights`] with its weights stored a row for each number of `x`: in row `k` the
/// `N0`, the `N1` and the `N2` numbers that it is multiplied with, side by side. The weights are
/// the same values: number `e` of one lies in row `e % K`, at place `e / K` behind the numbers of
/// those before it.
#[part]
pub fn product3_by_input<
    F: Format,
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
    n: Live<ROWS>,
>(
    reader: Launch,
    writer: Launch,
    x: In![F; n, K],
    w: In![F; (N0 + N1 + N2) * K],
    d: Out![F; n, N0 + N1 + N2],
) {
    let [d0, d1, d2] = pieces![d: N0, N1, N2];
    reads![at reader: rows(x, ROWS), rows(w, (N0 + N1 + N2) * K)];
    writes![at writer: over(d0, ROWS), over(d1, ROWS), over(d2, ROWS)];
    in_ranges![];
    items![n];
    let x = port![rows(x, n)];
    let by0 = port![w[size(F) * (p + r * (N0 + N1 + N2))][i < n, _ < 1, e < N0 * K, (p, r) = split(e, K)] members 1];
    let by1 = port![w[size(F) * (N0 + p + r * (N0 + N1 + N2))][i < n, _ < 1, e < N1 * K, (p, r) = split(e, K)] members 1];
    let by2 = port![w[size(F) * (N0 + N1 + p + r * (N0 + N1 + N2))][i < n, _ < 1, e < N2 * K, (p, r) = split(e, K)] members 1];
    output![over(d0, n)] = op("coral/matmul", [1, N0, K, code(F)], [x, by0]);
    output![over(d1, n)] = op("coral/matmul", [1, N1, K, code(F)], [x, by1]);
    output![over(d2, n)] = op("coral/matmul", [1, N2, K, code(F)], [x, by2]);
}

/// One product's weight, whose numbers lie output after output, stored anew as
/// [`product1_by_input`] reads it. The value is the same: only the place of each number is another.
/// It is no step's work, so there is no row: the weight is one item.
#[part]
pub fn stored1_by_input<F: Format, const K: usize, const N0: usize>(
    l: Launch,
    from: In![F; N0 * K],
    to: Out![F; N0 * K],
) {
    let to0 = view![to[size(F) * (p + r * N0)][_ < 1, _ < 1, e < N0 * K, (p, r) = split(e, K)]];
    reads![at l: rows(from, N0 * K)];
    writes![at l: to0];
    items![1];
    let from0 = port![from[size(F) * e][_ < 1, _ < 1, e < N0 * K] members 1];
    output![to0] = from0;
}

/// Two weights that lie one behind the other, stored anew as [`product2_by_input`] reads them. The
/// values are the same.
#[part]
pub fn stored2_by_input<F: Format, const K: usize, const N0: usize, const N1: usize>(
    l: Launch,
    from: In![F; (N0 + N1) * K],
    to: Out![F; (N0 + N1) * K],
) {
    let to0 =
        view![to[size(F) * (p + r * (N0 + N1))][_ < 1, _ < 1, e < N0 * K, (p, r) = split(e, K)]];
    let to1 = view![to[size(F) * (N0 + p + r * (N0 + N1))][_ < 1, _ < 1, e < N1 * K, (p, r) = split(e, K)]];
    reads![at l: rows(from, (N0 + N1) * K)];
    writes![at l: to0, to1];
    items![1];
    let from0 = port![from[size(F) * e][_ < 1, _ < 1, e < N0 * K] members 1];
    let from1 = port![from[size(F) * (N0 * K + e)][_ < 1, _ < 1, e < N1 * K] members 1];
    output![to0] = from0;
    output![to1] = from1;
}

/// Three weights that lie one behind the other, stored anew as [`product3_by_input`] reads them.
/// The values are the same.
#[part]
pub fn stored3_by_input<
    F: Format,
    const K: usize,
    const N0: usize,
    const N1: usize,
    const N2: usize,
>(
    l: Launch,
    from: In![F; (N0 + N1 + N2) * K],
    to: Out![F; (N0 + N1 + N2) * K],
) {
    let to0 = view![to[size(F) * (p + r * (N0 + N1 + N2))][_ < 1, _ < 1, e < N0 * K, (p, r) = split(e, K)]];
    let to1 = view![to[size(F) * (N0 + p + r * (N0 + N1 + N2))][_ < 1, _ < 1, e < N1 * K, (p, r) = split(e, K)]];
    let to2 = view![to[size(F) * (N0 + N1 + p + r * (N0 + N1 + N2))][_ < 1, _ < 1, e < N2 * K, (p, r) = split(e, K)]];
    reads![at l: rows(from, (N0 + N1 + N2) * K)];
    writes![at l: to0, to1, to2];
    items![1];
    let from0 = port![from[size(F) * e][_ < 1, _ < 1, e < N0 * K] members 1];
    let from1 = port![from[size(F) * (N0 * K + e)][_ < 1, _ < 1, e < N1 * K] members 1];
    let from2 = port![from[size(F) * ((N0 + N1) * K + e)][_ < 1, _ < 1, e < N2 * K] members 1];
    output![to0] = from0;
    output![to1] = from1;
    output![to2] = from2;
}
