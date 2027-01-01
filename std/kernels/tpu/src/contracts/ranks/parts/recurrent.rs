//! What the programs of [`crate::contracts::ranks::recurrent`] compute, in any size. A name's
//! number is the rank that has the value.
use coral_kernel_contract_forms::part;

/// The norm of each value head that a rank has, and its gate `silu(z)`:
/// `coral_kernel_contract_parts::gate::gated_group_norm` on each rank.
#[part]
pub fn gated_norms<
    F: Format,
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, HEADS * HEAD],
    x1: In![F; n, HEADS * HEAD],
    x2: In![F; n, HEADS * HEAD],
    x3: In![F; n, HEADS * HEAD],
    x4: In![F; n, HEADS * HEAD],
    x5: In![F; n, HEADS * HEAD],
    x6: In![F; n, HEADS * HEAD],
    x7: In![F; n, HEADS * HEAD],
    w0: In![F; HEAD],
    w1: In![F; HEAD],
    w2: In![F; HEAD],
    w3: In![F; HEAD],
    w4: In![F; HEAD],
    w5: In![F; HEAD],
    w6: In![F; HEAD],
    w7: In![F; HEAD],
    gate0: In![F; n, HEADS * HEAD],
    gate1: In![F; n, HEADS * HEAD],
    gate2: In![F; n, HEADS * HEAD],
    gate3: In![F; n, HEADS * HEAD],
    gate4: In![F; n, HEADS * HEAD],
    gate5: In![F; n, HEADS * HEAD],
    gate6: In![F; n, HEADS * HEAD],
    gate7: In![F; n, HEADS * HEAD],
    y0: Out![F; n, HEADS * HEAD],
    y1: Out![F; n, HEADS * HEAD],
    y2: Out![F; n, HEADS * HEAD],
    y3: Out![F; n, HEADS * HEAD],
    y4: Out![F; n, HEADS * HEAD],
    y5: Out![F; n, HEADS * HEAD],
    y6: Out![F; n, HEADS * HEAD],
    y7: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [x0, w0, gate0] = ports![x0, flat(w0, n), gate0];
    let normed0: [_; HEADS * HEAD] = op(
        "coral/rms-norm",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x0, w0],
    );
    y0 = op(
        "coral/gated-silu",
        [HEADS * HEAD, code(F)],
        [gate0, normed0],
    );
    let [x1, w1, gate1] = ports![x1, flat(w1, n), gate1];
    let normed1: [_; HEADS * HEAD] = op(
        "coral/rms-norm",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x1, w1],
    );
    y1 = op(
        "coral/gated-silu",
        [HEADS * HEAD, code(F)],
        [gate1, normed1],
    );
    let [x2, w2, gate2] = ports![x2, flat(w2, n), gate2];
    let normed2: [_; HEADS * HEAD] = op(
        "coral/rms-norm",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x2, w2],
    );
    y2 = op(
        "coral/gated-silu",
        [HEADS * HEAD, code(F)],
        [gate2, normed2],
    );
    let [x3, w3, gate3] = ports![x3, flat(w3, n), gate3];
    let normed3: [_; HEADS * HEAD] = op(
        "coral/rms-norm",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x3, w3],
    );
    y3 = op(
        "coral/gated-silu",
        [HEADS * HEAD, code(F)],
        [gate3, normed3],
    );
    let [x4, w4, gate4] = ports![x4, flat(w4, n), gate4];
    let normed4: [_; HEADS * HEAD] = op(
        "coral/rms-norm",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x4, w4],
    );
    y4 = op(
        "coral/gated-silu",
        [HEADS * HEAD, code(F)],
        [gate4, normed4],
    );
    let [x5, w5, gate5] = ports![x5, flat(w5, n), gate5];
    let normed5: [_; HEADS * HEAD] = op(
        "coral/rms-norm",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x5, w5],
    );
    y5 = op(
        "coral/gated-silu",
        [HEADS * HEAD, code(F)],
        [gate5, normed5],
    );
    let [x6, w6, gate6] = ports![x6, flat(w6, n), gate6];
    let normed6: [_; HEADS * HEAD] = op(
        "coral/rms-norm",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x6, w6],
    );
    y6 = op(
        "coral/gated-silu",
        [HEADS * HEAD, code(F)],
        [gate6, normed6],
    );
    let [x7, w7, gate7] = ports![x7, flat(w7, n), gate7];
    let normed7: [_; HEADS * HEAD] = op(
        "coral/rms-norm",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x7, w7],
    );
    y7 = op(
        "coral/gated-silu",
        [HEADS * HEAD, code(F)],
        [gate7, normed7],
    );
}
