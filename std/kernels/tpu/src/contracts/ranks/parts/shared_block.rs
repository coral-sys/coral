//! **A row's experts and a shared block without a gate, over all ranks**. A name's number is the
//! rank that has the value.
use coral_kernel_contract_forms::part;

/// The experts of each row, `INNER` inner numbers of each a rank, and the shared block, `SHARED`
/// inner numbers a rank. The ranks' parts of an expert's result are added up before the row's
/// weights are put on them, and those of the shared block among themselves: that is where the split
/// of a product by its inputs has its sum. What comes behind a sum, each rank computes for itself.
///
/// Only the last sum is stored, so a kernel may add over the ranks once, at the end, where the
/// exact value is the same: the shares are one value for all ranks ([`super::experts::routes`]),
/// and nothing of a rank's own stands behind the shared block's sum.
#[part]
pub fn routed_and_shared<
    F: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const SHARED: usize,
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
    weights1: In![f32; n, TOP_K],
    weights2: In![f32; n, TOP_K],
    weights3: In![f32; n, TOP_K],
    weights4: In![f32; n, TOP_K],
    weights5: In![f32; n, TOP_K],
    weights6: In![f32; n, TOP_K],
    weights7: In![f32; n, TOP_K],
    gate_up0: In![F; EXPERTS * (INNER + INNER) * HIDDEN],
    gate_up1: In![F; EXPERTS * (INNER + INNER) * HIDDEN],
    gate_up2: In![F; EXPERTS * (INNER + INNER) * HIDDEN],
    gate_up3: In![F; EXPERTS * (INNER + INNER) * HIDDEN],
    gate_up4: In![F; EXPERTS * (INNER + INNER) * HIDDEN],
    gate_up5: In![F; EXPERTS * (INNER + INNER) * HIDDEN],
    gate_up6: In![F; EXPERTS * (INNER + INNER) * HIDDEN],
    gate_up7: In![F; EXPERTS * (INNER + INNER) * HIDDEN],
    down0: In![F; EXPERTS * HIDDEN * INNER],
    down1: In![F; EXPERTS * HIDDEN * INNER],
    down2: In![F; EXPERTS * HIDDEN * INNER],
    down3: In![F; EXPERTS * HIDDEN * INNER],
    down4: In![F; EXPERTS * HIDDEN * INNER],
    down5: In![F; EXPERTS * HIDDEN * INNER],
    down6: In![F; EXPERTS * HIDDEN * INNER],
    down7: In![F; EXPERTS * HIDDEN * INNER],
    shared_gate0: In![F; SHARED * HIDDEN],
    shared_gate1: In![F; SHARED * HIDDEN],
    shared_gate2: In![F; SHARED * HIDDEN],
    shared_gate3: In![F; SHARED * HIDDEN],
    shared_gate4: In![F; SHARED * HIDDEN],
    shared_gate5: In![F; SHARED * HIDDEN],
    shared_gate6: In![F; SHARED * HIDDEN],
    shared_gate7: In![F; SHARED * HIDDEN],
    shared_up0: In![F; SHARED * HIDDEN],
    shared_up1: In![F; SHARED * HIDDEN],
    shared_up2: In![F; SHARED * HIDDEN],
    shared_up3: In![F; SHARED * HIDDEN],
    shared_up4: In![F; SHARED * HIDDEN],
    shared_up5: In![F; SHARED * HIDDEN],
    shared_up6: In![F; SHARED * HIDDEN],
    shared_up7: In![F; SHARED * HIDDEN],
    shared_down0: In![F; HIDDEN * SHARED],
    shared_down1: In![F; HIDDEN * SHARED],
    shared_down2: In![F; HIDDEN * SHARED],
    shared_down3: In![F; HIDDEN * SHARED],
    shared_down4: In![F; HIDDEN * SHARED],
    shared_down5: In![F; HIDDEN * SHARED],
    shared_down6: In![F; HIDDEN * SHARED],
    shared_down7: In![F; HIDDEN * SHARED],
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
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids1[e] && ids1[e] < EXPERTS];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids2[e] && ids2[e] < EXPERTS];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids3[e] && ids3[e] < EXPERTS];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids4[e] && ids4[e] < EXPERTS];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids5[e] && ids5[e] < EXPERTS];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids6[e] && ids6[e] < EXPERTS];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids7[e] && ids7[e] < EXPERTS];
    let [x0, ids0, weights0, gate_up0, down0, shared_gate0, shared_up0, shared_down0] = ports![
        x0,
        ids0,
        weights0,
        flat(gate_up0, n),
        flat(down0, n),
        flat(shared_gate0, n),
        flat(shared_up0, n),
        flat(shared_down0, n)
    ];
    let [x1, ids1, weights1, gate_up1, down1, shared_gate1, shared_up1, shared_down1] = ports![
        x1,
        ids1,
        weights1,
        flat(gate_up1, n),
        flat(down1, n),
        flat(shared_gate1, n),
        flat(shared_up1, n),
        flat(shared_down1, n)
    ];
    let [x2, ids2, weights2, gate_up2, down2, shared_gate2, shared_up2, shared_down2] = ports![
        x2,
        ids2,
        weights2,
        flat(gate_up2, n),
        flat(down2, n),
        flat(shared_gate2, n),
        flat(shared_up2, n),
        flat(shared_down2, n)
    ];
    let [x3, ids3, weights3, gate_up3, down3, shared_gate3, shared_up3, shared_down3] = ports![
        x3,
        ids3,
        weights3,
        flat(gate_up3, n),
        flat(down3, n),
        flat(shared_gate3, n),
        flat(shared_up3, n),
        flat(shared_down3, n)
    ];
    let [x4, ids4, weights4, gate_up4, down4, shared_gate4, shared_up4, shared_down4] = ports![
        x4,
        ids4,
        weights4,
        flat(gate_up4, n),
        flat(down4, n),
        flat(shared_gate4, n),
        flat(shared_up4, n),
        flat(shared_down4, n)
    ];
    let [x5, ids5, weights5, gate_up5, down5, shared_gate5, shared_up5, shared_down5] = ports![
        x5,
        ids5,
        weights5,
        flat(gate_up5, n),
        flat(down5, n),
        flat(shared_gate5, n),
        flat(shared_up5, n),
        flat(shared_down5, n)
    ];
    let [x6, ids6, weights6, gate_up6, down6, shared_gate6, shared_up6, shared_down6] = ports![
        x6,
        ids6,
        weights6,
        flat(gate_up6, n),
        flat(down6, n),
        flat(shared_gate6, n),
        flat(shared_up6, n),
        flat(shared_down6, n)
    ];
    let [x7, ids7, weights7, gate_up7, down7, shared_gate7, shared_up7, shared_down7] = ports![
        x7,
        ids7,
        weights7,
        flat(gate_up7, n),
        flat(down7, n),
        flat(shared_gate7, n),
        flat(shared_up7, n),
        flat(shared_down7, n)
    ];
    let gates0: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [gate_up0],
    );
    let ups0: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [gate_up0],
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
        [inner0, ids0, down0],
    );
    let gates1: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [gate_up1],
    );
    let ups1: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [gate_up1],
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
        [inner1, ids1, down1],
    );
    let gates2: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [gate_up2],
    );
    let ups2: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [gate_up2],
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
        [inner2, ids2, down2],
    );
    let gates3: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [gate_up3],
    );
    let ups3: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [gate_up3],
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
        [inner3, ids3, down3],
    );
    let gates4: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [gate_up4],
    );
    let ups4: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [gate_up4],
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
        [inner4, ids4, down4],
    );
    let gates5: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [gate_up5],
    );
    let ups5: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [gate_up5],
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
        [inner5, ids5, down5],
    );
    let gates6: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [gate_up6],
    );
    let ups6: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [gate_up6],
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
        [inner6, ids6, down6],
    );
    let gates7: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [gate_up7],
    );
    let ups7: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [gate_up7],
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
        [inner7, ids7, down7],
    );
    let routed_parts = list![each0, each1, each2, each3, each4, each5, each6, each7];
    let each = over(
        "coral/add",
        [TOP_K * HIDDEN, RANKS, code(F)],
        routed_parts,
        TOP_K * HIDDEN,
    );
    let routed0: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights0, each],
    );
    let block_gate0: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x0, shared_gate0],
    );
    let block_up0: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x0, shared_up0],
    );
    let block_inner0: [_; SHARED] = op(
        "coral/gated-silu",
        [SHARED, code(F)],
        [block_gate0, block_up0],
    );
    let block_down0: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, SHARED, code(F)],
        [block_inner0, shared_down0],
    );
    let routed1: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights1, each],
    );
    let block_gate1: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x1, shared_gate1],
    );
    let block_up1: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x1, shared_up1],
    );
    let block_inner1: [_; SHARED] = op(
        "coral/gated-silu",
        [SHARED, code(F)],
        [block_gate1, block_up1],
    );
    let block_down1: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, SHARED, code(F)],
        [block_inner1, shared_down1],
    );
    let routed2: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights2, each],
    );
    let block_gate2: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x2, shared_gate2],
    );
    let block_up2: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x2, shared_up2],
    );
    let block_inner2: [_; SHARED] = op(
        "coral/gated-silu",
        [SHARED, code(F)],
        [block_gate2, block_up2],
    );
    let block_down2: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, SHARED, code(F)],
        [block_inner2, shared_down2],
    );
    let routed3: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights3, each],
    );
    let block_gate3: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x3, shared_gate3],
    );
    let block_up3: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x3, shared_up3],
    );
    let block_inner3: [_; SHARED] = op(
        "coral/gated-silu",
        [SHARED, code(F)],
        [block_gate3, block_up3],
    );
    let block_down3: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, SHARED, code(F)],
        [block_inner3, shared_down3],
    );
    let routed4: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights4, each],
    );
    let block_gate4: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x4, shared_gate4],
    );
    let block_up4: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x4, shared_up4],
    );
    let block_inner4: [_; SHARED] = op(
        "coral/gated-silu",
        [SHARED, code(F)],
        [block_gate4, block_up4],
    );
    let block_down4: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, SHARED, code(F)],
        [block_inner4, shared_down4],
    );
    let routed5: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights5, each],
    );
    let block_gate5: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x5, shared_gate5],
    );
    let block_up5: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x5, shared_up5],
    );
    let block_inner5: [_; SHARED] = op(
        "coral/gated-silu",
        [SHARED, code(F)],
        [block_gate5, block_up5],
    );
    let block_down5: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, SHARED, code(F)],
        [block_inner5, shared_down5],
    );
    let routed6: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights6, each],
    );
    let block_gate6: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x6, shared_gate6],
    );
    let block_up6: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x6, shared_up6],
    );
    let block_inner6: [_; SHARED] = op(
        "coral/gated-silu",
        [SHARED, code(F)],
        [block_gate6, block_up6],
    );
    let block_down6: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, SHARED, code(F)],
        [block_inner6, shared_down6],
    );
    let routed7: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights7, each],
    );
    let block_gate7: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x7, shared_gate7],
    );
    let block_up7: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x7, shared_up7],
    );
    let block_inner7: [_; SHARED] = op(
        "coral/gated-silu",
        [SHARED, code(F)],
        [block_gate7, block_up7],
    );
    let block_down7: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, SHARED, code(F)],
        [block_inner7, shared_down7],
    );
    let shared_parts = list![
        block_down0,
        block_down1,
        block_down2,
        block_down3,
        block_down4,
        block_down5,
        block_down6,
        block_down7
    ];
    let shared = over("coral/add", [HIDDEN, RANKS, code(F)], shared_parts, HIDDEN);
    out0 = op("coral/add", [HIDDEN, TERMS, code(F)], [routed0, shared]);
    out1 = op("coral/add", [HIDDEN, TERMS, code(F)], [routed1, shared]);
    out2 = op("coral/add", [HIDDEN, TERMS, code(F)], [routed2, shared]);
    out3 = op("coral/add", [HIDDEN, TERMS, code(F)], [routed3, shared]);
    out4 = op("coral/add", [HIDDEN, TERMS, code(F)], [routed4, shared]);
    out5 = op("coral/add", [HIDDEN, TERMS, code(F)], [routed5, shared]);
    out6 = op("coral/add", [HIDDEN, TERMS, code(F)], [routed6, shared]);
    out7 = op("coral/add", [HIDDEN, TERMS, code(F)], [routed7, shared]);
}
