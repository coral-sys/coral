//! The experts of a row as one value, and the router whose choice they take. What an entry of a
//! routed step is, [`crate::experts`] says.
use coral_kernel_contract_forms::part;

/// Each row's `TOP_K` experts by their share of the softmax, and the shares of those taken: as they
/// are, or with `NORMALIZED` 1 divided by their sum. The shares are stored in f32, whatever the
/// logits are. The kernel is right for logits up to `2^63`: past it one overflows inside and the
/// result becomes a plain 0, which no stored value shows.
///
/// The experts are different ones and in range in every captured row, whatever its logits are: a
/// dead row's numbers form an address in the products after it as a live one's do.
#[part]
pub fn route<
    F: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const NORMALIZED: usize,
    n: Live<ROWS>,
>(
    leaves: Launch,
    logits: In![F; n, EXPERTS],
    weights: Out![f32; n, TOP_K],
    ids: Out![i32; n, TOP_K],
) {
    items![n];
    let [logits] = ports![logits];
    let chosen: [_; TOP_K] = op("coral/expert-choice", [EXPERTS, TOP_K, 0, 1, 1], [logits]);
    weights = op(
        "coral/expert-weights",
        [EXPERTS, TOP_K, 0, NORMALIZED, 1, 1, code(f32)],
        [logits, chosen],
    );
    ids = chosen;
    ensures![at leaves:
        forall |e < ROWS * TOP_K| 0 <= ids[e] && ids[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids[t][c],
    ];
}

/// The experts of each row, whole: the row through the gate and the up weights of each expert it
/// takes, `silu(gate) * up`, the down weights of the same expert, and the sum of the results with
/// the row's weights. What stands between is no value of the plan. The weights of all experts are
/// one value, and the operator takes the experts' own out of it; an expert's gate weights stand
/// before its up weights.
///
/// A kernel may compute gate and up in one product. They are two values here, each from its own
/// half of the weights, so the bound of each goes by its own numbers and not by the larger ones of
/// the other. A unit that stores the sum alone is tested on that sum: the bound on gate and up is
/// not tested by itself.
///
/// The kernels form an address from the ids of every captured row. Their range is said entry by
/// entry, over the whole list: so the plan's check looks one up.
#[part]
pub fn expert_sum<
    F: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    n: Live<ROWS>,
>(
    asks: Launches,
    x: In![F; n, HIDDEN],
    ids: In![i32; n, TOP_K],
    weights: In![f32; n, TOP_K],
    gate_up: In![F; EXPERTS * (INNER + INNER) * HIDDEN],
    down: In![F; EXPERTS * HIDDEN * INNER],
    out: Out![F; n, HIDDEN],
) {
    items![n];
    requires![at asks: forall |e < ROWS * TOP_K| 0 <= ids[e] && ids[e] < EXPERTS];
    let [x, ids, weights, gate_up, down] = ports![x, ids, weights, flat(gate_up, n), flat(down, n)];
    let gates: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [gate_up],
    );
    let ups: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [gate_up],
    );
    let gate: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, gates],
    );
    let up: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups],
    );
    let inner: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate, up]);
    let each: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner, ids, down],
    );
    out = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights, each],
    );
}

/// The experts of each row together with the one that every row takes, the shared one:
/// [`expert_sum`]'s value, plus the sigmoid of one number of the row times the shared expert's
/// result. `share` is the weight that this number comes from.
///
/// Only the last sum is stored. Each value before it is one of its own, held to the bound of its
/// own operator: the routed sum to that of a routed sum, by its own largest number, and the shared
/// products to theirs. So an error of the shared expert, whose result can be far the larger one, is
/// never counted into the bound of the routed ones, nor the other way round.
///
/// A kernel may run the shared expert as number `EXPERTS` of the routed ones, with that sigmoid as
/// its weight. So its weights lie right behind theirs: its gate rows and then its up rows are block
/// `EXPERTS` of the one buffer, its down rows that of the other. The lists of `TOP_K + 1` choices
/// that such a kernel reads are no value of the plan.
///
/// The model's authors add the shared result to the routed sum after that one is rounded. A kernel
/// that adds all choices at once rounds in another place; the exact value is the same.
#[part]
pub fn folded_sum<
    F: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    asks: Launch,
    up_reads: Launch,
    down_reads: Launch,
    x: In![F; n, HIDDEN],
    ids: In![i32; n, TOP_K],
    weights: In![f32; n, TOP_K],
    gate_up: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    down: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER],
    share: In![F; HIDDEN],
    out: Out![F; n, HIDDEN],
) {
    items![n];
    requires![at asks: forall |e < ROWS * TOP_K| 0 <= ids[e] && ids[e] < EXPERTS];
    let [routed_gate_up, shared_gates, shared_ups] =
        pieces![gate_up: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down, shared_downs] = pieces![down: EXPERTS * HIDDEN * INNER, HIDDEN * INNER];
    reads![at up_reads: over(routed_gate_up, ROWS), over(shared_gates, ROWS), over(shared_ups, ROWS)];
    reads![at down_reads: over(routed_down, ROWS), over(shared_downs, ROWS)];
    let [x, ids, weights, routed_gate_up, shared_gates, shared_ups, routed_down, shared_downs, share] = ports![
        x,
        ids,
        weights,
        over(routed_gate_up, n),
        over(shared_gates, n),
        over(shared_ups, n),
        over(routed_down, n),
        over(shared_downs, n),
        flat(share, n)
    ];
    let gates: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up],
    );
    let ups: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up],
    );
    let gate: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, gates],
    );
    let up: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups],
    );
    let inner: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate, up]);
    let each: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner, ids, routed_down],
    );
    let routed: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights, each],
    );
    let shared_gate: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [x, shared_gates],
    );
    let shared_up: [_; INNER] = op("coral/matmul", [1, INNER, HIDDEN, code(F)], [x, shared_ups]);
    let shared_inner: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate, shared_up],
    );
    let shared_down: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_inner, shared_downs],
    );
    let logit: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x, share]);
    let shared: [_; HIDDEN] = op(
        "coral/gated-sigmoid",
        [1, HIDDEN, code(F)],
        [logit, shared_down],
    );
    out = op("coral/add", [HIDDEN, TERMS, code(F)], [routed, shared]);
}

/// The experts of each row together with one that every row takes and that no gate weighs, twice as
/// wide as they are: [`expert_sum`]'s value plus that one's result. The wide expert is computed in
/// two halves of `INNER` inner numbers: half of its gate rows and of its up rows,
/// `silu(gate) * up`, and half of its down columns. Its result is the sum of what the two halves
/// give. That a split of its three products so gives the same exact number is the law of the plan's
/// certificate.
///
/// A kernel may run the halves as numbers `EXPERTS` and `EXPERTS + 1` of the routed ones, with
/// weight 1. So their weights lie right behind theirs, each half in the form of a routed expert:
/// its gate rows and then its up rows in the one buffer, its down matrix in the other. The lists of
/// `TOP_K + 2` choices that such a kernel reads are no value of the plan.
///
/// The operations stand in the order in which the plan walks the graph: the routed experts, the
/// first half, the second one, their sum. A plan picks a contract by that order.
///
/// Only the last sum is stored, and [`folded_sum`] says what that means for the bounds and for
/// where a kernel rounds.
#[part]
pub fn halved_sum<
    F: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    asks: Launch,
    up_reads: Launch,
    down_reads: Launch,
    x: In![F; n, HIDDEN],
    ids: In![i32; n, TOP_K],
    weights: In![f32; n, TOP_K],
    gate_up: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    down: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER + HIDDEN * INNER],
    out: Out![F; n, HIDDEN],
) {
    items![n];
    requires![at asks: forall |e < ROWS * TOP_K| 0 <= ids[e] && ids[e] < EXPERTS];
    let [routed_gate_up, gates_0, ups_0, gates_1, ups_1] = pieces![gate_up: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down, downs_0, downs_1] =
        pieces![down: EXPERTS * HIDDEN * INNER, HIDDEN * INNER, HIDDEN * INNER];
    reads![at up_reads: over(routed_gate_up, ROWS), over(gates_0, ROWS), over(ups_0, ROWS), over(gates_1, ROWS), over(ups_1, ROWS)];
    reads![at down_reads: over(routed_down, ROWS), over(downs_0, ROWS), over(downs_1, ROWS)];
    let [x, ids, weights, routed_gate_up, gates_0, ups_0, gates_1, ups_1, routed_down, downs_0, downs_1] = ports![
        x,
        ids,
        weights,
        over(routed_gate_up, n),
        over(gates_0, n),
        over(ups_0, n),
        over(gates_1, n),
        over(ups_1, n),
        over(routed_down, n),
        over(downs_0, n),
        over(downs_1, n)
    ];
    let gates: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up],
    );
    let ups: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up],
    );
    let gate: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, gates],
    );
    let up: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups],
    );
    let inner: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate, up]);
    let each: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner, ids, routed_down],
    );
    let routed: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights, each],
    );
    let gate_0: [_; INNER] = op("coral/matmul", [1, INNER, HIDDEN, code(F)], [x, gates_0]);
    let up_0: [_; INNER] = op("coral/matmul", [1, INNER, HIDDEN, code(F)], [x, ups_0]);
    let inner_0: [_; INNER] = op("coral/gated-silu", [INNER, code(F)], [gate_0, up_0]);
    let part_0: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [inner_0, downs_0],
    );
    let gate_1: [_; INNER] = op("coral/matmul", [1, INNER, HIDDEN, code(F)], [x, gates_1]);
    let up_1: [_; INNER] = op("coral/matmul", [1, INNER, HIDDEN, code(F)], [x, ups_1]);
    let inner_1: [_; INNER] = op("coral/gated-silu", [INNER, code(F)], [gate_1, up_1]);
    let part_1: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [inner_1, downs_1],
    );
    let wide: [_; HIDDEN] = op("coral/add", [HIDDEN, TERMS, code(F)], [part_0, part_1]);
    out = op("coral/add", [HIDDEN, TERMS, code(F)], [routed, wide]);
}

/// [`halved_sum`] with the choice in front of it: each row's `TOP_K` experts by its scores and
/// their shares of the softmax, as [`route`] gives them with `NORMALIZED` 0. The choice is an
/// output, as each choice of a plan has to be; the shares are values of the unit alone. So a kernel
/// may lay a row's choices out as its products want them.
#[part]
pub fn routed_halved_sum<
    F: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    up_reads: Launch,
    down_reads: Launch,
    x: In![F; n, HIDDEN],
    logits: In![f32; n, EXPERTS],
    gate_up: In![F; EXPERTS * (INNER + INNER) * HIDDEN + INNER * HIDDEN + INNER * HIDDEN + INNER * HIDDEN + INNER * HIDDEN],
    down: In![F; EXPERTS * HIDDEN * INNER + HIDDEN * INNER + HIDDEN * INNER],
    chosen: Out![i32; n, TOP_K],
    out: Out![F; n, HIDDEN],
) {
    items![n];
    let [routed_gate_up, gates_0, ups_0, gates_1, ups_1] = pieces![gate_up: EXPERTS * (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN, INNER * HIDDEN, INNER * HIDDEN];
    let [routed_down, downs_0, downs_1] =
        pieces![down: EXPERTS * HIDDEN * INNER, HIDDEN * INNER, HIDDEN * INNER];
    reads![at up_reads: over(routed_gate_up, ROWS), over(gates_0, ROWS), over(ups_0, ROWS), over(gates_1, ROWS), over(ups_1, ROWS)];
    reads![at down_reads: over(routed_down, ROWS), over(downs_0, ROWS), over(downs_1, ROWS)];
    let [x, logits, routed_gate_up, gates_0, ups_0, gates_1, ups_1, routed_down, downs_0, downs_1] = ports![
        x,
        logits,
        over(routed_gate_up, n),
        over(gates_0, n),
        over(ups_0, n),
        over(gates_1, n),
        over(ups_1, n),
        over(routed_down, n),
        over(downs_0, n),
        over(downs_1, n)
    ];
    let experts: [_; TOP_K] = op("coral/expert-choice", [EXPERTS, TOP_K, 0, 1, 1], [logits]);
    chosen = experts;
    let weights: [_; TOP_K] = op(
        "coral/expert-weights",
        [EXPERTS, TOP_K, 0, 0, 1, 1, code(f32)],
        [logits, experts],
    );
    let gates: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up],
    );
    let ups: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up],
    );
    let gate: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, experts, gates],
    );
    let up: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, experts, ups],
    );
    let inner: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate, up]);
    let each: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner, experts, routed_down],
    );
    let routed: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights, each],
    );
    let gate_0: [_; INNER] = op("coral/matmul", [1, INNER, HIDDEN, code(F)], [x, gates_0]);
    let up_0: [_; INNER] = op("coral/matmul", [1, INNER, HIDDEN, code(F)], [x, ups_0]);
    let inner_0: [_; INNER] = op("coral/gated-silu", [INNER, code(F)], [gate_0, up_0]);
    let part_0: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [inner_0, downs_0],
    );
    let gate_1: [_; INNER] = op("coral/matmul", [1, INNER, HIDDEN, code(F)], [x, gates_1]);
    let up_1: [_; INNER] = op("coral/matmul", [1, INNER, HIDDEN, code(F)], [x, ups_1]);
    let inner_1: [_; INNER] = op("coral/gated-silu", [INNER, code(F)], [gate_1, up_1]);
    let part_1: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [inner_1, downs_1],
    );
    let wide: [_; HIDDEN] = op("coral/add", [HIDDEN, TERMS, code(F)], [part_0, part_1]);
    out = op("coral/add", [HIDDEN, TERMS, code(F)], [routed, wide]);
}

/// [`folded_sum`] on block-scaled weights: before each product its row is rounded to codes, one
/// scale for `GROUP` of them.
///
/// Gate and up of all `EXPERTS` routed experts and of the shared one behind them are one weight of
/// the model, and so are their down matrices: all codes, then all scales, so that expert `EXPERTS`
/// of the kernel is the shared one. Slices cut the routed experts and the shared one out of it. A
/// weight is its code times the scale of its block of `GROUP` outputs by `GROUP` inputs. `C` is the
/// format of the codes and `Q` that of the scales.
///
/// The row comes rounded, by the kernel that made it: `codes`, a scale for each `GROUP` of them,
/// row by row in `scales`. `x` is the row itself, for the shared expert's gate.
///
/// `SCALE_FORM` is how the rounding between the two products makes a group's scale, which need not
/// be how the row's was made: 2 for vLLM's kernel that multiplies and rounds in one launch, whose
/// least magnitude of a group is `1/512`, where the rounding of a row has `10^-10`
/// (`coral_op_quant::fp8`).
#[part]
pub fn rounded_folded_sum<
    F: Format,
    C: Format,
    Q: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const GROUP: usize,
    const SCALE_FORM: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    asks: Launch,
    x: In![F; n, HIDDEN],
    codes: In![C; n, HIDDEN],
    scales: In![f32; n, HIDDEN / GROUP],
    ids: In![i32; n, TOP_K],
    weights: In![f32; n, TOP_K],
    gate_up: In![C; (EXPERTS + 1) * (INNER + INNER), HIDDEN],
    gate_up_scales: In![Q; (EXPERTS + 1) * (INNER + INNER) / GROUP, HIDDEN / GROUP],
    down: In![C; (EXPERTS + 1) * HIDDEN, INNER],
    down_scales: In![Q; (EXPERTS + 1) * HIDDEN / GROUP, INNER / GROUP],
    share: In![F; HIDDEN],
    out: Out![F; n, HIDDEN],
) {
    items![n];
    requires![at asks: forall |e < ROWS * TOP_K| 0 <= ids[e] && ids[e] < EXPERTS];
    let [x, codes, ids, weights, gate_up, down, share] = ports![
        x,
        by_row(codes, scales, n, GROUP),
        ids,
        weights,
        flat_by_blocks(gate_up, gate_up_scales, n, GROUP, GROUP),
        flat_by_blocks(down, down_scales, n, GROUP, GROUP),
        flat(share, n)
    ];
    // The routed experts, in the order of the model's graph.
    let routed_gate_up: [_; EXPERTS * (INNER + INNER) * HIDDEN] = op(
        "coral/slice",
        [
            1,
            (EXPERTS + 1) * (INNER + INNER) * HIDDEN,
            0,
            EXPERTS * (INNER + INNER) * HIDDEN,
        ],
        [gate_up],
    );
    let gates: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [EXPERTS, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [routed_gate_up],
    );
    let ups: [_; EXPERTS * INNER * HIDDEN] = op(
        "coral/slice",
        [
            EXPERTS,
            (INNER + INNER) * HIDDEN,
            INNER * HIDDEN,
            INNER * HIDDEN,
        ],
        [routed_gate_up],
    );
    let gate: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [codes, ids, gates],
    );
    let up: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [codes, ids, ups],
    );
    let inner: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate, up]);
    let rows: [_; TOP_K * INNER] = op(
        "coral/quant-fp8-e4m3",
        [TOP_K, INNER, GROUP, SCALE_FORM],
        [inner],
    );
    let routed_down: [_; EXPERTS * HIDDEN * INNER] = op(
        "coral/slice",
        [
            1,
            (EXPERTS + 1) * HIDDEN * INNER,
            0,
            EXPERTS * HIDDEN * INNER,
        ],
        [down],
    );
    let each: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [rows, ids, routed_down],
    );
    let routed: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights, each],
    );
    // The shared expert.
    let shared_gate_up: [_; (INNER + INNER) * HIDDEN] = op(
        "coral/slice",
        [
            1,
            (EXPERTS + 1) * (INNER + INNER) * HIDDEN,
            EXPERTS * (INNER + INNER) * HIDDEN,
            (INNER + INNER) * HIDDEN,
        ],
        [gate_up],
    );
    let shared_gates: [_; INNER * HIDDEN] = op(
        "coral/slice",
        [1, (INNER + INNER) * HIDDEN, 0, INNER * HIDDEN],
        [shared_gate_up],
    );
    let shared_ups: [_; INNER * HIDDEN] = op(
        "coral/slice",
        [1, (INNER + INNER) * HIDDEN, INNER * HIDDEN, INNER * HIDDEN],
        [shared_gate_up],
    );
    let shared_gate: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [codes, shared_gates],
    );
    let shared_up: [_; INNER] = op(
        "coral/matmul",
        [1, INNER, HIDDEN, code(F)],
        [codes, shared_ups],
    );
    let shared_inner: [_; INNER] = op(
        "coral/gated-silu",
        [INNER, code(F)],
        [shared_gate, shared_up],
    );
    let shared_rows: [_; INNER] = op(
        "coral/quant-fp8-e4m3",
        [1, INNER, GROUP, SCALE_FORM],
        [shared_inner],
    );
    let shared_downs: [_; HIDDEN * INNER] = op(
        "coral/slice",
        [
            1,
            (EXPERTS + 1) * HIDDEN * INNER,
            EXPERTS * HIDDEN * INNER,
            HIDDEN * INNER,
        ],
        [down],
    );
    let shared_down: [_; HIDDEN] = op(
        "coral/matmul",
        [1, HIDDEN, INNER, code(F)],
        [shared_rows, shared_downs],
    );
    let logit: [_; 1] = op("coral/matmul", [1, 1, HIDDEN, code(f32)], [x, share]);
    let shared_out: [_; HIDDEN] = op(
        "coral/gated-sigmoid",
        [1, HIDDEN, code(F)],
        [logit, shared_down],
    );
    out = op("coral/add", [HIDDEN, TERMS, code(F)], [routed, shared_out]);
}

/// The chosen experts of a row and one product more, that of the expert that every word takes,
/// added, as the one operation `coral/rounded-experts-and-product`: this GPU has `COUNT` of the
/// `EXPERTS`, the first of them number `FROM`, and the others add nothing. A product's row is
/// rounded to FP8 before it, `GROUP` numbers a scale. Of the last product it has `SHARED` of the
/// inputs: rows that a unit in front rounded, and their columns of the weight.
///
/// The weights are bytes with two FP4 codes each, laid in tiles, with a code's sign away from its
/// size (`FORM`: `coral_op_quant::humming::tiles` says where). So this part names no place for a
/// code, only that a whole weight is read, as plain bytes. A scale, one for `CODES` codes of a row,
/// is a byte `b` for the power `2^(b + SHIFT - 127)`: the checkpoint's byte less `SHIFT`, in the
/// format `S`, in which a byte that is no scale is no number. They lie in the order of the kernels,
/// which the operation reads them in (`coral_op_quant::humming::card_scales`). The down product's
/// input is rounded with one f32 scale for `GROUP` numbers, the largest of them over 448, which is
/// no power of two. An expert's share stands behind that product.
#[part]
pub fn fp4_tiled_experts<
    F: Format,
    S: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const LIMIT: usize,
    const OVER: usize,
    const GROUP: usize,
    const LEAST: usize,
    const CODES: usize,
    const FROM: usize,
    const COUNT: usize,
    const FORM: usize,
    const SHIFT: usize,
    const HALVES: usize,
    const SHARED: usize,
    const PADDED: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, HIDDEN],
    ids: In![i32; n, TOP_K],
    shares: In![f32; n, TOP_K],
    gate_up: In![u8; COUNT * (INNER + INNER), HIDDEN / HALVES],
    gate_up_scales: In![S; COUNT * (INNER + INNER) * (HIDDEN / CODES)],
    down: In![u8; COUNT * HIDDEN, INNER / HALVES],
    down_scales: In![S; COUNT * HIDDEN * (INNER / CODES)],
    shared_row: In![fp8_e4m3; n, SHARED],
    shared_row_scale: In![f32; SHARED / GROUP, PADDED],
    shared_down: In![fp8_e4m3; HIDDEN, SHARED],
    shared_down_scale: In![f32; HIDDEN / GROUP, SHARED / GROUP],
    out: Out![F; n, HIDDEN],
) {
    items![n];
    let [x, ids, shares, gate_up, gate_up_scales, down, down_scales, shared_row, shared_down] = ports![
        x,
        ids,
        shares,
        flat(gate_up, n),
        flat(gate_up_scales, n),
        flat(down, n),
        flat(down_scales, n),
        by_group(shared_row, shared_row_scale, n, GROUP),
        flat_by_blocks(shared_down, shared_down_scale, n, GROUP, GROUP)
    ];
    out = op(
        "coral/rounded-experts-and-product",
        [
            EXPERTS,
            TOP_K,
            HIDDEN,
            INNER,
            LIMIT,
            OVER,
            GROUP,
            LEAST,
            CODES,
            FROM,
            COUNT,
            code(F),
            FORM,
            SHIFT,
            SHARED,
        ],
        [
            x,
            ids,
            shares,
            gate_up,
            gate_up_scales,
            down,
            down_scales,
            shared_row,
            shared_down,
        ],
    );
}
