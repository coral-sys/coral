//! Mixture of experts: which experts a row takes and with which weights, and the experts of a row
//! as one value, also with an expert that every row takes. Entry `e` of a routed step is choice
//! `e % TOP_K` of row `e / TOP_K`. The kernels read the entries of all `ROWS` captured rows, so
//! what keeps them inside their buffers speaks of `ROWS * TOP_K` entries; what a value is speaks of
//! the live `n * TOP_K`.
use coral_kernel_contract_forms::part;

/// Each row's `TOP_K` experts by the root of the softplus of its logit and a bias for each expert,
/// and the scores of those taken without the bias, divided by their sum, times `UP / UNDER`.
///
/// The experts are different ones and in range in every captured row, whatever its logits are, as
/// in [`route`](crate::expert_sums::route).
#[part]
pub fn route_biased<
    F: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    logits: In![F; n, EXPERTS],
    bias: In![f32; EXPERTS],
    weights: Out![f32; n, TOP_K],
    ids: Out![i32; n, TOP_K],
) {
    items![n];
    let [logits, bias] = ports![logits, flat(bias, n)];
    let made_ids: [_; TOP_K] = op("coral/routed-choice", [EXPERTS, TOP_K], [logits, bias]);
    let made_weights: [_; TOP_K] = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits, made_ids],
    );
    weights = made_weights;
    ids = made_ids;
    ensures![at l: forall |e < ROWS * TOP_K| 0 <= ids[e] && ids[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids[t][c],
    ];
}

/// The first half of [`route_biased`]: the experts alone, for a choice that one card makes for all.
#[part]
pub fn choose_biased<F: Format, const EXPERTS: usize, const TOP_K: usize, n: Live<ROWS>>(
    l: Launch,
    logits: In![F; n, EXPERTS],
    bias: In![f32; EXPERTS],
    ids: Out![i32; n, TOP_K],
) {
    items![n];
    let [logits, bias] = ports![logits, flat(bias, n)];
    ids = op("coral/routed-choice", [EXPERTS, TOP_K], [logits, bias]);
    ensures![at l: forall |e < ROWS * TOP_K| 0 <= ids[e] && ids[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids[t][c],
    ];
}

/// [`route_biased`] on each of four cards, as one value of the plan: the one choice is by the
/// scores of rank 0, every rank stores it, and rank `q` weighs it by its own scores.
///
/// **A rank's kernel is given its own scores, and is held here to those of rank 0.** Where the two
/// differ so far that it takes another expert than rank 0's scores allow, the item is a miss. And
/// of two experts with nearly equal scores either is right, so two ranks may each be right and
/// store different lists: that is a miss of the unit too, and nothing here sees it. Who serves by
/// this has to compare the lists.
///
/// The bias is one weight, and each rank reads its own copy of it.
///
/// `THIRD` and `FOURTH` are the ranks 2 and 3: with another number one card's buffers would be
/// spoken of twice and another's never, which rustc refuses.
///
/// The operations stand in the order in which a plan over four GPUs walks the graph: the choice,
/// its copy to every rank, and the weights rank by rank.
#[part]
pub fn route_biased_on_each<
    F: Format,
    const WORLD: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    n: Live<ROWS>,
>(
    each_l: Launches,
    logits: In![F; n, EXPERTS],
    bias: In![f32; EXPERTS],
    weights: Out![f32; n, TOP_K],
    ids: Out![i32; n, TOP_K],
) {
    items![n];
    let own = each![q < WORLD: port![live_rows(logits.on(q))]];
    let first = port![flat(bias.on(0), n)];
    for q in 1..WORLD {
        mirror![flat(bias.on(q), n) of first];
    }
    let chosen: [_; TOP_K] = op("coral/routed-choice", [EXPERTS, TOP_K], [own.nth(0), first]);
    covers![gather("coral/routed-choice", [EXPERTS, TOP_K])];
    for q in 0..WORLD {
        weights.on(q) = op(
            "coral/routed-weights",
            [EXPERTS, TOP_K, UP, UNDER, code(f32)],
            [own.nth(q), chosen],
        );
    }
    for q in 0..WORLD {
        ids.on(q) = gather(chosen);
        ensures![at each_l.nth(q):
            forall |e < ROWS * TOP_K| 0 <= ids.on(q)[e] && ids.on(q)[e] < EXPERTS,
            distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids.on(q)[t][c],
        ];
    }
}

/// The other half: the weights of the experts that `ids` names, which came from another card.
/// Nothing is asked of them: what a call over several cards leaves says no fact, so a kernel keeps
/// inside the scores whatever came. The operator has no value where a number names no expert.
#[part]
pub fn weigh_chosen<
    F: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    n: Live<ROWS>,
>(
    logits: In![F; n, EXPERTS],
    ids: In![i32; n, TOP_K],
    weights: Out![f32; n, TOP_K],
) {
    items![n];
    let [logits, ids] = ports![logits, ids];
    weights = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits, ids],
    );
}

/// Each row's `TOP_K` experts as the model's `table` names them for its token, and their weights as
/// in [`route_biased`].
///
/// A kernel takes the row of the table from the token in every captured row, so it asks that a row
/// past the live ones has a token too. `T` is the format of the table's numbers, and it has those
/// of the experts alone: a contract names one for its number of experts. The launch `named` reads
/// the table, `weighed` gives the experts.
#[part]
pub fn route_named<
    F: Format,
    T: Format,
    const VOCAB: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    n: Live<ROWS>,
>(
    named: Launch,
    weighed: Launch,
    logits: In![F; n, EXPERTS],
    tok: In![i32; n],
    table: In![T; VOCAB, TOP_K],
    weights: Out![f32; n, TOP_K],
    ids: Out![i32; n, TOP_K],
) {
    items![n];
    requires![at named: forall |t < ROWS| 0 <= tok[t] && tok[t] < VOCAB];
    let [logits, tok, table] = ports![logits, tok, flat(table, n)];
    let made_ids: [_; TOP_K] = op("coral/lookup", [1, VOCAB, TOP_K], [tok, table]);
    let made_weights: [_; TOP_K] = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits, made_ids],
    );
    weights = made_weights;
    ids = made_ids;
    ensures![at weighed: forall |e < ROWS * TOP_K| 0 <= ids[e] && ids[e] < EXPERTS];
}
