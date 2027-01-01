//! What the programs of [`crate::contracts::ranks::experts`] compute, in any size. A name's number
//! is the rank that has the value.
use coral_kernel_contract_forms::part;

/// The router's product cut by its outputs, a part a rank, the parts side by side, and the one
/// choice over them: each row's `TOP_K` experts and their shares of the softmax, as
/// `coral_kernel_contract_parts::expert_sums::route`. The scores lie nowhere. Each rank gets the
/// choice, its numbers and its shares. `SCORES` is the word of the format in which the products
/// give the scores.
#[part]
pub fn routes<
    F: Format,
    const K: usize,
    const N0: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const SCORES: usize,
    const NORMALIZED: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    leaves: Launch,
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
    weights0: Out![f32; n, TOP_K],
    weights1: Out![f32; n, TOP_K],
    weights2: Out![f32; n, TOP_K],
    weights3: Out![f32; n, TOP_K],
    weights4: Out![f32; n, TOP_K],
    weights5: Out![f32; n, TOP_K],
    weights6: Out![f32; n, TOP_K],
    weights7: Out![f32; n, TOP_K],
    ids0: Out![i32; n, TOP_K],
    ids1: Out![i32; n, TOP_K],
    ids2: Out![i32; n, TOP_K],
    ids3: Out![i32; n, TOP_K],
    ids4: Out![i32; n, TOP_K],
    ids5: Out![i32; n, TOP_K],
    ids6: Out![i32; n, TOP_K],
    ids7: Out![i32; n, TOP_K],
) {
    checks![RANKS == 8, EXPERTS == RANKS * N0];
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x0, w0]);
    let [x1, w1] = ports![x1, flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x1, w1]);
    let [x2, w2] = ports![x2, flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x2, w2]);
    let [x3, w3] = ports![x3, flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x3, w3]);
    let [x4, w4] = ports![x4, flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x4, w4]);
    let [x5, w5] = ports![x5, flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x5, w5]);
    let [x6, w6] = ports![x6, flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x6, w6]);
    let [x7, w7] = ports![x7, flat(w7, n)];
    let p7: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x7, w7]);
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let row = over("coral/concat", [1], [N0; RANKS], parts, RANKS * N0);
    let chosen: [_; TOP_K] = op("coral/expert-choice", [EXPERTS, TOP_K, 0, 1, 1], [row]);
    let shares: [_; TOP_K] = op(
        "coral/expert-weights",
        [EXPERTS, TOP_K, 0, NORMALIZED, 1, 1, code(f32)],
        [row, chosen],
    );
    weights0 = shares;
    weights1 = shares;
    weights2 = shares;
    weights3 = shares;
    weights4 = shares;
    weights5 = shares;
    weights6 = shares;
    weights7 = shares;
    ids0 = chosen;
    ids1 = chosen;
    ids2 = chosen;
    ids3 = chosen;
    ids4 = chosen;
    ids5 = chosen;
    ids6 = chosen;
    ids7 = chosen;
    ensures![at leaves:
        forall |e < ROWS * TOP_K| 0 <= ids0[e] && ids0[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids0[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids1[e] && ids1[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids1[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids2[e] && ids2[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids2[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids3[e] && ids3[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids3[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids4[e] && ids4[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids4[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids5[e] && ids5[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids5[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids6[e] && ids6[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids6[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids7[e] && ids7[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids7[t][c],
    ];
}

/// The experts of each row and the shared one,
/// `coral_kernel_contract_parts::expert_sums::folded_sum` with `INNER` inner numbers of each expert
/// a rank. **The ranks' parts of an expert's result are added up before the row's weights are put
/// on them**, and those of the shared one before its gate: that is where the split of a product by
/// its inputs has its sum. What comes behind a sum is made once and given to each rank: with the
/// weights that rank 0 has, and with the first of the gate's numbers that the ranks make, each of
/// its own copy of the row.
///
/// Only the last sum is stored, so a kernel may add in another place where the exact value is the
/// same. **It may weigh a rank's part before the sum over the ranks only by a weight that is one
/// value for all ranks**: nothing here says that the ranks' copies of a row are equal. The weights
/// are such a value, since the router makes them once and gives them to each rank ([`routes`]), and
/// so is the gate, if rank 0 gives its number to all. A gate of a rank's own number is none.
#[part]
pub fn folded_sums<
    F: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x0: In![F; n, HIDDEN],
    x1: In![F; n, HIDDEN],
    x2: In![F; n, HIDDEN],
    x3: In![F; n, HIDDEN],
    x4: In![F; n, HIDDEN],
    x5: In![F; n, HIDDEN],
    x6: In![F; n, HIDDEN],
    x7: In![F; n, HIDDEN],
    ids0: In![i32; n, TOP_K],
    ids1: In![i32; n, TOP_K],
    ids2: In![i32; n, TOP_K],
    ids3: In![i32; n, TOP_K],
    ids4: In![i32; n, TOP_K],
    ids5: In![i32; n, TOP_K],
    ids6: In![i32; n, TOP_K],
    ids7: In![i32; n, TOP_K],
    weights0: In![f32; n, TOP_K],
    gate_up0: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    gate_up1: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    gate_up2: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    gate_up3: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    gate_up4: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    gate_up5: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    gate_up6: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    gate_up7: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    down0: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER],
    down1: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER],
    down2: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER],
    down3: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER],
    down4: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER],
    down5: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER],
    down6: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER],
    down7: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER],
    share0: In![F; HIDDEN],
    share1: In![F; HIDDEN],
    share2: In![F; HIDDEN],
    share3: In![F; HIDDEN],
    share4: In![F; HIDDEN],
    share5: In![F; HIDDEN],
    share6: In![F; HIDDEN],
    share7: In![F; HIDDEN],
    out0: Out![F; n, HIDDEN],
    out1: Out![F; n, HIDDEN],
    out2: Out![F; n, HIDDEN],
    out3: Out![F; n, HIDDEN],
    out4: Out![F; n, HIDDEN],
    out5: Out![F; n, HIDDEN],
    out6: Out![F; n, HIDDEN],
    out7: Out![F; n, HIDDEN],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids0[e] && ids0[e] < EXPERTS];
    let [routed_gate_up0, shared_gates0, shared_ups0] =
        pieces![gate_up0: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down0, shared_downs0] = pieces![down0: EXPERTS * HIDDEN * INNER, HIDDEN * INNER];
    reads![at l: over(routed_gate_up0, ROWS), over(shared_gates0, ROWS), over(shared_ups0, ROWS)];
    reads![at l: over(routed_down0, ROWS), over(shared_downs0, ROWS)];
    let [x0, ids0, weights0, routed_gate_up0, shared_gates0, shared_ups0, routed_down0, shared_downs0, share0] = ports![
        x0,
        ids0,
        weights0,
        over(routed_gate_up0, n),
        over(shared_gates0, n),
        over(shared_ups0, n),
        over(routed_down0, n),
        over(shared_downs0, n),
        flat(share0, n)
    ];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids1[e] && ids1[e] < EXPERTS];
    let [routed_gate_up1, shared_gates1, shared_ups1] =
        pieces![gate_up1: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down1, shared_downs1] = pieces![down1: EXPERTS * HIDDEN * INNER, HIDDEN * INNER];
    reads![at l: over(routed_gate_up1, ROWS), over(shared_gates1, ROWS), over(shared_ups1, ROWS)];
    reads![at l: over(routed_down1, ROWS), over(shared_downs1, ROWS)];
    let [x1, ids1, routed_gate_up1, shared_gates1, shared_ups1, routed_down1, shared_downs1, share1] = ports![
        x1,
        ids1,
        over(routed_gate_up1, n),
        over(shared_gates1, n),
        over(shared_ups1, n),
        over(routed_down1, n),
        over(shared_downs1, n),
        flat(share1, n)
    ];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids2[e] && ids2[e] < EXPERTS];
    let [routed_gate_up2, shared_gates2, shared_ups2] =
        pieces![gate_up2: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down2, shared_downs2] = pieces![down2: EXPERTS * HIDDEN * INNER, HIDDEN * INNER];
    reads![at l: over(routed_gate_up2, ROWS), over(shared_gates2, ROWS), over(shared_ups2, ROWS)];
    reads![at l: over(routed_down2, ROWS), over(shared_downs2, ROWS)];
    let [x2, ids2, routed_gate_up2, shared_gates2, shared_ups2, routed_down2, shared_downs2, share2] = ports![
        x2,
        ids2,
        over(routed_gate_up2, n),
        over(shared_gates2, n),
        over(shared_ups2, n),
        over(routed_down2, n),
        over(shared_downs2, n),
        flat(share2, n)
    ];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids3[e] && ids3[e] < EXPERTS];
    let [routed_gate_up3, shared_gates3, shared_ups3] =
        pieces![gate_up3: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down3, shared_downs3] = pieces![down3: EXPERTS * HIDDEN * INNER, HIDDEN * INNER];
    reads![at l: over(routed_gate_up3, ROWS), over(shared_gates3, ROWS), over(shared_ups3, ROWS)];
    reads![at l: over(routed_down3, ROWS), over(shared_downs3, ROWS)];
    let [x3, ids3, routed_gate_up3, shared_gates3, shared_ups3, routed_down3, shared_downs3, share3] = ports![
        x3,
        ids3,
        over(routed_gate_up3, n),
        over(shared_gates3, n),
        over(shared_ups3, n),
        over(routed_down3, n),
        over(shared_downs3, n),
        flat(share3, n)
    ];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids4[e] && ids4[e] < EXPERTS];
    let [routed_gate_up4, shared_gates4, shared_ups4] =
        pieces![gate_up4: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down4, shared_downs4] = pieces![down4: EXPERTS * HIDDEN * INNER, HIDDEN * INNER];
    reads![at l: over(routed_gate_up4, ROWS), over(shared_gates4, ROWS), over(shared_ups4, ROWS)];
    reads![at l: over(routed_down4, ROWS), over(shared_downs4, ROWS)];
    let [x4, ids4, routed_gate_up4, shared_gates4, shared_ups4, routed_down4, shared_downs4, share4] = ports![
        x4,
        ids4,
        over(routed_gate_up4, n),
        over(shared_gates4, n),
        over(shared_ups4, n),
        over(routed_down4, n),
        over(shared_downs4, n),
        flat(share4, n)
    ];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids5[e] && ids5[e] < EXPERTS];
    let [routed_gate_up5, shared_gates5, shared_ups5] =
        pieces![gate_up5: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down5, shared_downs5] = pieces![down5: EXPERTS * HIDDEN * INNER, HIDDEN * INNER];
    reads![at l: over(routed_gate_up5, ROWS), over(shared_gates5, ROWS), over(shared_ups5, ROWS)];
    reads![at l: over(routed_down5, ROWS), over(shared_downs5, ROWS)];
    let [x5, ids5, routed_gate_up5, shared_gates5, shared_ups5, routed_down5, shared_downs5, share5] = ports![
        x5,
        ids5,
        over(routed_gate_up5, n),
        over(shared_gates5, n),
        over(shared_ups5, n),
        over(routed_down5, n),
        over(shared_downs5, n),
        flat(share5, n)
    ];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids6[e] && ids6[e] < EXPERTS];
    let [routed_gate_up6, shared_gates6, shared_ups6] =
        pieces![gate_up6: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down6, shared_downs6] = pieces![down6: EXPERTS * HIDDEN * INNER, HIDDEN * INNER];
    reads![at l: over(routed_gate_up6, ROWS), over(shared_gates6, ROWS), over(shared_ups6, ROWS)];
    reads![at l: over(routed_down6, ROWS), over(shared_downs6, ROWS)];
    let [x6, ids6, routed_gate_up6, shared_gates6, shared_ups6, routed_down6, shared_downs6, share6] = ports![
        x6,
        ids6,
        over(routed_gate_up6, n),
        over(shared_gates6, n),
        over(shared_ups6, n),
        over(routed_down6, n),
        over(shared_downs6, n),
        flat(share6, n)
    ];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids7[e] && ids7[e] < EXPERTS];
    let [routed_gate_up7, shared_gates7, shared_ups7] =
        pieces![gate_up7: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down7, shared_downs7] = pieces![down7: EXPERTS * HIDDEN * INNER, HIDDEN * INNER];
    reads![at l: over(routed_gate_up7, ROWS), over(shared_gates7, ROWS), over(shared_ups7, ROWS)];
    reads![at l: over(routed_down7, ROWS), over(shared_downs7, ROWS)];
    let [x7, ids7, routed_gate_up7, shared_gates7, shared_ups7, routed_down7, shared_downs7, share7] = ports![
        x7,
        ids7,
        over(routed_gate_up7, n),
        over(shared_gates7, n),
        over(shared_ups7, n),
        over(routed_down7, n),
        over(shared_downs7, n),
        flat(share7, n)
    ];
    let gates0: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up0],
    );
    let ups0: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up0],
    );
    let gate0: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x0, ids0, gates0],
    );
    let up0: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x0, ids0, ups0],
    );
    let inner0: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate0, up0]);
    let each0: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner0, ids0, routed_down0],
    );
    let gates1: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up1],
    );
    let ups1: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up1],
    );
    let gate1: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x1, ids1, gates1],
    );
    let up1: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x1, ids1, ups1],
    );
    let inner1: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate1, up1]);
    let each1: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner1, ids1, routed_down1],
    );
    let gates2: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up2],
    );
    let ups2: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up2],
    );
    let gate2: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x2, ids2, gates2],
    );
    let up2: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x2, ids2, ups2],
    );
    let inner2: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate2, up2]);
    let each2: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner2, ids2, routed_down2],
    );
    let gates3: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up3],
    );
    let ups3: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up3],
    );
    let gate3: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x3, ids3, gates3],
    );
    let up3: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x3, ids3, ups3],
    );
    let inner3: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate3, up3]);
    let each3: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner3, ids3, routed_down3],
    );
    let gates4: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up4],
    );
    let ups4: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up4],
    );
    let gate4: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x4, ids4, gates4],
    );
    let up4: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x4, ids4, ups4],
    );
    let inner4: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate4, up4]);
    let each4: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner4, ids4, routed_down4],
    );
    let gates5: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up5],
    );
    let ups5: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up5],
    );
    let gate5: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x5, ids5, gates5],
    );
    let up5: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x5, ids5, ups5],
    );
    let inner5: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate5, up5]);
    let each5: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner5, ids5, routed_down5],
    );
    let gates6: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up6],
    );
    let ups6: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up6],
    );
    let gate6: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x6, ids6, gates6],
    );
    let up6: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x6, ids6, ups6],
    );
    let inner6: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate6, up6]);
    let each6: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner6, ids6, routed_down6],
    );
    let gates7: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up7],
    );
    let ups7: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up7],
    );
    let gate7: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x7, ids7, gates7],
    );
    let up7: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x7, ids7, ups7],
    );
    let inner7: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate7, up7]);
    let each7: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner7, ids7, routed_down7],
    );
    let routed_parts = list![each0, each1, each2, each3, each4, each5, each6, each7];
    let each = over(
        "coral/add",
        [TOP_K * HIDDEN, RANKS, code(F)],
        routed_parts,
        TOP_K * HIDDEN,
    );
    let routed: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights0, each],
    );
    let shared_gate0: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x0, shared_gates0],
    );
    let shared_up0: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x0, shared_ups0],
    );
    let shared_inner0: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate0, shared_up0],
    );
    let shared_down0: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_inner0, shared_downs0],
    );
    let shared_gate1: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x1, shared_gates1],
    );
    let shared_up1: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x1, shared_ups1],
    );
    let shared_inner1: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate1, shared_up1],
    );
    let shared_down1: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_inner1, shared_downs1],
    );
    let shared_gate2: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x2, shared_gates2],
    );
    let shared_up2: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x2, shared_ups2],
    );
    let shared_inner2: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate2, shared_up2],
    );
    let shared_down2: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_inner2, shared_downs2],
    );
    let shared_gate3: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x3, shared_gates3],
    );
    let shared_up3: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x3, shared_ups3],
    );
    let shared_inner3: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate3, shared_up3],
    );
    let shared_down3: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_inner3, shared_downs3],
    );
    let shared_gate4: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x4, shared_gates4],
    );
    let shared_up4: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x4, shared_ups4],
    );
    let shared_inner4: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate4, shared_up4],
    );
    let shared_down4: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_inner4, shared_downs4],
    );
    let shared_gate5: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x5, shared_gates5],
    );
    let shared_up5: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x5, shared_ups5],
    );
    let shared_inner5: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate5, shared_up5],
    );
    let shared_down5: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_inner5, shared_downs5],
    );
    let shared_gate6: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x6, shared_gates6],
    );
    let shared_up6: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x6, shared_ups6],
    );
    let shared_inner6: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate6, shared_up6],
    );
    let shared_down6: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_inner6, shared_downs6],
    );
    let shared_gate7: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x7, shared_gates7],
    );
    let shared_up7: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x7, shared_ups7],
    );
    let shared_inner7: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate7, shared_up7],
    );
    let shared_down7: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_inner7, shared_downs7],
    );
    let shared_parts = list![
        shared_down0,
        shared_down1,
        shared_down2,
        shared_down3,
        shared_down4,
        shared_down5,
        shared_down6,
        shared_down7
    ];
    let shared_down = over("coral/add", [HIDDEN, RANKS, code(F)], shared_parts, HIDDEN);
    let score0: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x0, share0]);
    let score1: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x1, share1]);
    let score2: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x2, share2]);
    let score3: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x3, share3]);
    let score4: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x4, share4]);
    let score5: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x5, share5]);
    let score6: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x6, share6]);
    let score7: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x7, share7]);
    let scores = list![score0, score1, score2, score3, score4, score5, score6, score7];
    let scores = over("coral/concat", [1], [1; RANKS], scores, RANKS);
    let logit: [_; 1] = op("coral/slice", [1, RANKS, 0, 1], [scores]);
    let shared: [_; HIDDEN] = op(
        "coral/gated-sigmoid",
        [1, HIDDEN, code(F)],
        [logit, shared_down],
    );
    let row: [_; HIDDEN] = op("coral/add", [HIDDEN, TERMS, code(F)], [routed, shared]);
    out0 = row;
    out1 = row;
    out2 = row;
    out3 = row;
    out4 = row;
    out5 = row;
    out6 = row;
    out7 = row;
}
