//! Layers that carry a state from step to step. A request's state is a row of a store on the
//! device. A step takes it from row `from[r]` and leaves the new one in row `to[r]`
//! ([`written_rows`], [`rows_started_from`]), which may be the same row. A kernel that knows only
//! one row runs on the written one, after a launch that brings the state there. In the parts with
//! `src` and `dst` the two rows are never the same. Row 0 belongs to nobody: the reference engine's
//! kernels skip a request that names it.
use coral_kernel_contract_forms::part;

/// The row that each live request writes: one of the store's, not row 0, and no other request's.
/// Requests past the live ones name row 0.
#[part]
pub fn written_rows<const STORE: usize, s: Live<REQS>>(to: In![i32; REQS]) {
    facts![
        forall |r < REQS| 0 <= to[r] && to[r] < STORE,
        forall |r < s| 1 <= to[r],
        distinct |r < s| to[r],
        forall |r < REQS - s| 0 <= to[r + s] && to[r + s] <= 0,
    ];
}

/// **The row each live request takes its state from, and the one it leaves the new state in.**
/// `from[r]` is `to[r]`, where the request works in place, or a row that no live request writes: a
/// state that several requests start from, or that a draft may have to go back to, stays whole.
/// `has[r]` is 0 for a request without a state, which starts from zeros: no result depends on what
/// stood in either row, another request's state too, since the old state is read only where
/// `has[r]` is 1. Such a request may name its own `to[r]`. No live request names row 0, from which
/// the kernels copy nothing. Requests past the live ones name row 0 twice and may say either in
/// `has[r]`: row 0 keeps its bytes. That a row is no other request's written one keeps the items of
/// a launch from reading what another item writes. Two live requests may read one row, on purpose.
/// Not said here: that `has[r]` and `from[r]` are the true ones, of the step before this request's
/// own. The session shows it of its store. The range is not said once more where `has[r]` is 1: a
/// launch is given the row whatever `has[r]` is, and a bound under a guard that a reader lacks
/// keeps a contract from any receipt. What else holds of `to` is [`written_rows`]: a launch that is
/// given the written row alone is asked that one and not this.
#[part]
pub fn rows_started_from<const STORE: usize, s: Live<REQS>>(
    from: In![i32; REQS],
    to: In![i32; REQS],
    has: In![i32; REQS],
) {
    facts![
        forall |r < REQS| 0 <= has[r] && has[r] <= 1,
        forall |r < REQS| 0 <= from[r] && from[r] < STORE,
        forall |r < s| 1 <= from[r],
        // No request reads a row that another one writes. Its own it may.
        apart(|r < s| to[r], |r < s| from[r] + 1 <= to[r] ==> from[r]),
        apart(|r < s| to[r], |r < s| to[r] + 1 <= from[r] ==> from[r]),
        forall |r < REQS - s| 0 <= from[r + s] && from[r + s] <= 0,
    ];
}

/// **The rows of running requests, each of which has a state and works in place**: `from[r]` is
/// `to[r]` and `has[r]` is 1 for every live request. So a kernel that knows one row needs no launch
/// before it that brings a state there. A request without a state, and one that starts from a row
/// that it does not write, are not let in: a record with one of them is refused, and takes a step
/// with [`rows_started_from`]. No launch is given `from` and `has`. They stand here because a store
/// tells them of each request, and a plan's check reads the old state under them.
#[part]
pub fn rows_in_place<const STORE: usize, s: Live<REQS>>(
    from: Facts![i32; REQS],
    to: In![i32; REQS],
    has: Facts![i32; REQS],
) {
    facts![
        written_rows::<STORE, s>(to),
        forall |r < REQS| 0 <= has[r] && has[r] <= 1,
        forall |r < s| 1 <= has[r],
        forall |r < REQS| 0 <= from[r] && from[r] < STORE,
        forall |r < s| 1 <= from[r],
        forall |r < s| from[r] <= to[r] && to[r] <= from[r],
        forall |r < REQS - s| 0 <= from[r + s] && from[r + s] <= 0,
    ];
}

/// **The rows of each request in a step that takes many.** Request `r` has rows
/// `starts[r] .. starts[r + 1]`: every live request at least one, so each leaves its state, and the
/// live requests share all rows. Requests past the live ones have none. Said of each captured
/// request with one number: a plan's check looks for these facts as they stand, among those of the
/// first launch.
#[part]
pub fn run_starts<n: Live<ROWS>, s: Live<REQS>>(starts: In![i32; REQS + 1]) {
    facts![
        forall |r < REQS| 0 <= starts[r] && starts[r] <= starts[r + 1] && starts[r + 1] <= n,
        forall |r < s| starts[r] < starts[r + 1],
        starts[0] == 0,
        starts[s] == n,
        starts[REQS] == n,
    ];
}

/// The rows that a request with `STEP` places leaves states in, or row 0 at a place without one:
/// each is written once.
#[part]
pub fn places_of_rows<const STORE: usize, const STEP: usize, s: Live<REQS>>(
    to: In![i32; REQS * STEP],
) {
    facts![
        forall |x < REQS * STEP| 0 <= to[x] && to[x] < STORE,
        forall |x < REQS * STEP - s * STEP| 0 <= to[x + s * STEP] && to[x + s * STEP] <= 0,
        distinct |r < s, j < STEP| 1 <= to[r * STEP + j] ==> to[r * STEP + j],
    ];
}

/// The rows that the live requests start from: nobody writes one, its own request neither.
#[part]
pub fn started_rows_stay<
    const STORE: usize,
    const LAST: usize,
    const STEP: usize,
    s: Live<REQS>,
>(
    from: In![i32; REQS],
    to: In![i32; REQS * STEP],
) {
    facts![
        forall |r < REQS| 0 <= from[r] && from[r] < STORE,
        forall |r < REQS - s| 0 <= from[r + s] && from[r + s] <= 0,
        forall |r < s| 1 <= from[r],
        // The last is one fact a place: a session judges such a fact on each record if it names one
        // row a request, and refuses it over several.
        apart(|r < s| 1 <= to[r * STEP] ==> to[r * STEP], |r < s| from[r]),
        apart(|r < s| 1 <= to[r * STEP + 1] ==> to[r * STEP + 1], |r < s| from[r]),
        apart(|r < s| 1 <= to[r * STEP + 1 + 1] ==> to[r * STEP + 1 + 1], |r < s| from[r]),
        apart(|r < s| 1 <= to[r * STEP + 1 + 1 + 1] ==> to[r * STEP + 1 + 1 + 1], |r < s| from[r]),
        apart(|r < s| 1 <= to[r * STEP + 1 + 1 + 1 + 1] ==> to[r * STEP + 1 + 1 + 1 + 1], |r < s| from[r]),
        apart(|r < s| 1 <= to[r * STEP + LAST - 1 - 1 - 1] ==> to[r * STEP + LAST - 1 - 1 - 1], |r < s| from[r]),
        apart(|r < s| 1 <= to[r * STEP + LAST - 1 - 1] ==> to[r * STEP + LAST - 1 - 1], |r < s| from[r]),
        apart(|r < s| 1 <= to[r * STEP + LAST - 1] ==> to[r * STEP + LAST - 1], |r < s| from[r]),
        apart(|r < s| 1 <= to[r * STEP + LAST] ==> to[r * STEP + LAST], |r < s| from[r]),
    ];
}

/// **The rows of a store in a step over draft tokens, where a request keeps its state after each of
/// its rows.** Request `r` runs one to `STEP` rows, `starts[r] .. starts[r + 1]`. It starts from
/// the state in row `from[r]` and leaves the state after its row `j` in row `to[r * STEP + j]`: any
/// of them may turn out to be the last that counts. So each is a row of its own, which no other
/// request writes, and nobody writes the old one: several requests may start from one. A place
/// without a row of the run names row 0, as all places of the requests past the live ones do; row 0
/// keeps its bytes. **Every live request has a state**, since a draft token follows an accepted
/// step that left one, and the parts say `has[r]` is 1 for each. No launch is given that word,
/// since the kernels cannot start a state: they give rows of zeros where the old row is row 0. It
/// stands there because a store tells it of each request, and a plan's check reads the old state
/// under it. Not said here: that `from[r]` is the state of the step before this request's first
/// row. The session shows it of its store. A request has nine places, from 0 to `LAST`. The ranges
/// are said of whole tables, one word after another, as a plan's check takes them.
#[part]
pub fn rows_of_drafts<
    const STORE: usize,
    const LAST: usize,
    const STEP: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    from: In![i32; REQS],
    to: In![i32; REQS * STEP],
    starts: In![i32; REQS + 1],
) {
    facts![
        short_runs::<STEP, n, s>(starts),
        started_rows_stay::<STORE, LAST, STEP, s>(from, to),
        places_of_rows::<STORE, STEP, s>(to),
        // The place of a row of the run names a row of the store, and any other row 0: a word above
        // 0 has its row. It is said from the word, as a bound under a guard that a reader lacks
        // keeps a contract from any receipt.
        forall |r < s, j < STEP| starts[r] + j < starts[r + 1] ==> 1 <= to[r * STEP + j],
        forall |r < s, j < STEP| 1 <= to[r * STEP + j] ==> starts[r] + j < starts[r + 1],
    ];
}

/// Runs of at most `STEP` rows.
#[part]
pub fn short_runs<const STEP: usize, n: Live<ROWS>, s: Live<REQS>>(starts: In![i32; REQS + 1]) {
    facts![
        run_starts::<n, s>(starts),
        forall |r < REQS| starts[r + 1] - starts[r] <= STEP,
    ];
}

/// A causal convolution over the last `TAPS + 1` inputs of each channel, then SiLU, one row a
/// request. A request's state holds the last `TAPS` inputs, a row of `DIM` channels each, the
/// oldest first. Rows of `x` and `out` stand `ROW` elements apart. The shift stands first, as in
/// the model's graph: a plan takes a contract by its operations in that order.
#[part]
pub fn shift_conv<
    F: Format,
    const DIM: usize,
    const TAPS: usize,
    const ROW: usize,
    const STORE: usize,
    s: Live<REQS>,
>(
    first: Launch,
    rule: Launch,
    x: In![F; s, DIM; stride ROW],
    w: In![F; DIM * (TAPS + 1)],
    state: Store![F; STORE, DIM * TAPS],
    from: In![i32; REQS],
    to: In![i32; REQS],
    has: In![i32; REQS],
    out: Out![F; s, DIM; stride ROW],
) {
    let at = |row, e| size(F) * (DIM * TAPS) * row + size(F) * e;
    let read = view![state[at(from[r], e)][r < s, _ < 1, e < DIM * TAPS]];
    let written = view![state[at(to[r], e)][r < s, _ < 1, e < DIM * TAPS]];
    requires![at [first, rule]: written_rows::<STORE, s>(to)];
    requires![at first: rows_started_from::<STORE, s>(from, to, has)];
    reads![at first: read];
    writes![at [first, rule]: written];
    reads![at rule: written];
    items![s];
    let [x, w] = ports![x, flat(w, s)];
    let old = port![
        state[at(from[r], e)][r < s, _ < 1, e < DIM * TAPS] when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let after: [_; DIM * TAPS] = op("coral/conv-shift", [DIM, TAPS], [old, x]);
    output![written] = after;
    out = op("coral/conv-step", [DIM, TAPS, code(F)], [old, x, w]);
}

/// [`shift_conv`] for running requests, each in place ([`rows_in_place`]).
#[part]
pub fn shift_conv_in_place<
    F: Format,
    const DIM: usize,
    const TAPS: usize,
    const ROW: usize,
    const STORE: usize,
    s: Live<REQS>,
>(
    l: Launch,
    x: In![F; s, DIM; stride ROW],
    w: In![F; DIM * (TAPS + 1)],
    state: Store![F; STORE, DIM * TAPS],
    from: Facts![i32; REQS],
    to: In![i32; REQS],
    has: Facts![i32; REQS],
    out: Out![F; s, DIM; stride ROW],
) {
    let at = |row, e| size(F) * (DIM * TAPS) * row + size(F) * e;
    let read = view![state[at(from[r], e)][r < s, _ < 1, e < DIM * TAPS]];
    let written = view![state[at(to[r], e)][r < s, _ < 1, e < DIM * TAPS]];
    requires![at l: rows_in_place::<STORE, s>(from, to, has)];
    reads![at l: read];
    writes![at l: written];
    items![s];
    let [x, w] = ports![x, flat(w, s)];
    let old = port![
        state[at(from[r], e)][r < s, _ < 1, e < DIM * TAPS] when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let after: [_; DIM * TAPS] = op("coral/conv-shift", [DIM, TAPS], [old, x]);
    output![written] = after;
    out = op("coral/conv-step", [DIM, TAPS, code(F)], [old, x, w]);
}

/// The convolution of [`shift_conv`] over runs of rows, as a prompt taken in chunks has them:
/// request `r` has rows `starts[r] .. starts[r + 1]`, at least one. Each row is one step of
/// [`shift_conv`], on the state that the row before it left; the first row of a run is on the state
/// in row `from[r]`, or on zeros where `has[r]` is 0. The last row of a run leaves its state in row
/// `to[r]`; those between are in no buffer. Rows of `x` and `out` stand `ROW` elements apart.
#[part]
pub fn conv_runs<
    F: Format,
    const DIM: usize,
    const TAPS: usize,
    const ROW: usize,
    const STORE: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    first: Launch,
    rule: Launch,
    x: In![F; n, DIM; stride ROW],
    w: In![F; DIM * (TAPS + 1)],
    state: Store![F; STORE, DIM * TAPS],
    from: In![i32; REQS],
    to: In![i32; REQS],
    has: In![i32; REQS],
    starts: In![i32; REQS + 1],
    out: Out![F; n, DIM; stride ROW],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let at = |row, e| size(F) * (DIM * TAPS) * row + size(F) * e;
    let written = view![state[at(to[r], e)][r < s, _ < 1, e < DIM * TAPS]];
    requires![at [first, rule]: written_rows::<STORE, s>(to)];
    requires![at first: rows_started_from::<STORE, s>(from, to, has)];
    requires![at rule: run_starts::<n, s>(starts)];
    reads![at first: state[at(from[r], e)][r < s, _ < 1, e < DIM * TAPS]];
    writes![at [first, rule]: written];
    reads![at rule: written];
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    let old = port![
        state[at(from[r], e)][t < n, _ < 1, e < DIM * TAPS, r < s]
        pin r (own(t, r)) when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let prev = carry(old, item() - starts[pinned()] - 1);
    let after: [_; DIM * TAPS] = op("coral/conv-shift", [DIM, TAPS], [prev, x]);
    output![
        state[at(to[r], e)][t < n, _ < 1, e < DIM * TAPS, r < s] live (starts[r + 1] <= t + 1) pin r (own(t, r))
    ] = after;
    out = op("coral/conv-step", [DIM, TAPS, code(F)], [prev, x, w]);
}

/// The convolution over a run of one to nine rows, an emitted token and draft tokens: as
/// [`conv_runs`], but every row leaves its own state ([`rows_of_drafts`]). Rows of `x` and `out`
/// stand `ROW` elements apart.
#[part]
pub fn conv_drafts<
    F: Format,
    const DIM: usize,
    const TAPS: usize,
    const ROW: usize,
    const STORE: usize,
    const LAST: usize,
    const STEP: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    first: Launch,
    rule: Launch,
    x: In![F; n, DIM; stride ROW],
    w: In![F; DIM * (TAPS + 1)],
    state: Store![F; STORE, DIM * TAPS],
    from: In![i32; REQS],
    to: In![i32; REQS * STEP],
    has: Facts![i32; REQS],
    starts: In![i32; REQS + 1],
    out: Out![F; n, DIM; stride ROW],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let at = |row, e| size(F) * (DIM * TAPS) * row + size(F) * e;
    checks![LAST == 8, STEP == LAST + 1];
    requires![
        at first: rows_of_drafts::<STORE, LAST, STEP, n, s>(from, to, starts),
    ];
    requires![at rule: short_runs::<STEP, n, s>(starts)];
    requires![
        at [first, rule]: forall |r < REQS| 0 <= has[r] && has[r] <= 1,
        forall |r < s| 1 <= has[r],
    ];
    reads![at first: state[at(from[r], e)][r < s, _ < 1, e < DIM * TAPS]];
    // A launch writes the row for a run's row only where the run has it: elsewhere the place names
    // row 0, which is nobody's.
    for j in 0..STEP {
        writes![at first: state[at(to[r * STEP + j], e)][r < s, _ < 1, e < DIM * TAPS] where starts[r] + j < starts[r + 1]];
    }
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    let old = port![
        state[at(from[r], e)][t < n, _ < 1, e < DIM * TAPS, r < s]
        pin r (own(t, r)) when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let prev = carry(old, item() - starts[pinned()] - 1);
    let after: [_; DIM * TAPS] = op("coral/conv-shift", [DIM, TAPS], [prev, x]);
    for j in 0..STEP {
        output![
            state[at(to[r * STEP + j], e)][t < n, _ < 1, e < DIM * TAPS, r < s] live (t == starts[r] + j) pin r (own(t, r))
        ] = after;
    }
    out = op("coral/conv-step", [DIM, TAPS, code(F)], [prev, x, w]);
}

/// One gated delta step on queries and keys of length 1, which the kernel makes so
/// (`EPS_NUM / EPS_DEN` is added under the root): each head's `V` by `K` state, a row of `K` a
/// value, forgets by the gate, moves toward the row's value, and is read. Rows of `qkv` stand `ROW`
/// elements apart, those of the gates `FUSED`.
#[part]
pub fn gated_delta<
    F: Format,
    A: Format,
    const HEADS: usize,
    const V_HEADS: usize,
    const K: usize,
    const V: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const ROW: usize,
    const FUSED: usize,
    const STORE: usize,
    s: Live<REQS>,
>(
    first: Launch,
    rule: Launch,
    qkv: In![F; s, HEADS * K + HEADS * K + V_HEADS * V; stride ROW],
    beta: In![F; s, V_HEADS; stride FUSED],
    alpha: In![F; s, V_HEADS; stride FUSED],
    a_log: In![A; V_HEADS],
    dt_bias: In![F; V_HEADS],
    state: Store![f32; STORE, V_HEADS * V * K],
    from: In![i32; REQS],
    to: In![i32; REQS],
    has: In![i32; REQS],
    out: Out![F; s, V_HEADS * V],
) {
    let at = |row, e| size(f32) * (V_HEADS * V * K) * row + size(f32) * e;
    let read = view![state[at(from[r], e)][r < s, _ < 1, e < V_HEADS * V * K]];
    let written = view![state[at(to[r], e)][r < s, _ < 1, e < V_HEADS * V * K]];
    requires![at [first, rule]: written_rows::<STORE, s>(to)];
    requires![at first: rows_started_from::<STORE, s>(from, to, has)];
    reads![at first: read];
    writes![at [first, rule]: written];
    reads![at rule: written];
    items![s];
    let [qkv, beta, alpha, a_log, dt_bias] =
        ports![qkv, beta, alpha, flat(a_log, s), flat(dt_bias, s)];
    let old = port![
        state[at(from[r], e)][r < s, _ < 1, e < V_HEADS * V * K] when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let after: [_; V_HEADS * V * K] = op(
        "coral/gated-delta",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN],
        [old, qkv, beta, alpha, a_log, dt_bias],
    );
    output![written] = after;
    out = op(
        "coral/gated-delta-read",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN, code(F)],
        [after, qkv],
    );
}

/// [`gated_delta`] for running requests, each in place ([`rows_in_place`]).
#[part]
pub fn gated_delta_in_place<
    F: Format,
    A: Format,
    const HEADS: usize,
    const V_HEADS: usize,
    const K: usize,
    const V: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const ROW: usize,
    const FUSED: usize,
    const STORE: usize,
    s: Live<REQS>,
>(
    l: Launch,
    qkv: In![F; s, HEADS * K + HEADS * K + V_HEADS * V; stride ROW],
    beta: In![F; s, V_HEADS; stride FUSED],
    alpha: In![F; s, V_HEADS; stride FUSED],
    a_log: In![A; V_HEADS],
    dt_bias: In![F; V_HEADS],
    state: Store![f32; STORE, V_HEADS * V * K],
    from: Facts![i32; REQS],
    to: In![i32; REQS],
    has: Facts![i32; REQS],
    out: Out![F; s, V_HEADS * V],
) {
    let at = |row, e| size(f32) * (V_HEADS * V * K) * row + size(f32) * e;
    let read = view![state[at(from[r], e)][r < s, _ < 1, e < V_HEADS * V * K]];
    let written = view![state[at(to[r], e)][r < s, _ < 1, e < V_HEADS * V * K]];
    requires![at l: rows_in_place::<STORE, s>(from, to, has)];
    reads![at l: read];
    writes![at l: written];
    items![s];
    let [qkv, beta, alpha, a_log, dt_bias] =
        ports![qkv, beta, alpha, flat(a_log, s), flat(dt_bias, s)];
    let old = port![
        state[at(from[r], e)][r < s, _ < 1, e < V_HEADS * V * K] when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let after: [_; V_HEADS * V * K] = op(
        "coral/gated-delta",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN],
        [old, qkv, beta, alpha, a_log, dt_bias],
    );
    output![written] = after;
    out = op(
        "coral/gated-delta-read",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN, code(F)],
        [after, qkv],
    );
}

/// The gated delta rule over runs of rows, as a prompt taken in chunks has them: request `r` has
/// rows `starts[r] .. starts[r + 1]`, at least one. Each row is one step of [`gated_delta`], on the
/// state that the row before it left; the first row of a run is on the state in row `from[r]`, or
/// on zeros where `has[r]` is 0. The last row of a run leaves its state in row `to[r]`; those
/// between are in no buffer. `MAPPED`: a launch stores `out` through a tensor map of rows, heads
/// and numbers, and a server's startup asks that a write has a coordinate for each. The bytes are
/// those that the shape of `out` says too.
#[part]
pub fn gated_delta_runs<
    F: Format,
    A: Format,
    const HEADS: usize,
    const V_HEADS: usize,
    const K: usize,
    const V: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const ROW: usize,
    const FUSED: usize,
    const STORE: usize,
    const MAPPED: bool,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    first: Launch,
    rule: Launch,
    qkv: In![F; n, HEADS * K + HEADS * K + V_HEADS * V; stride ROW],
    beta: In![F; n, V_HEADS; stride FUSED],
    alpha: In![F; n, V_HEADS; stride FUSED],
    a_log: In![A; V_HEADS],
    dt_bias: In![F; V_HEADS],
    state: Store![f32; STORE, V_HEADS * V * K],
    from: In![i32; REQS],
    to: In![i32; REQS],
    has: In![i32; REQS],
    starts: In![i32; REQS + 1],
    out: Out![F; n, V_HEADS * V],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let at = |row, e| size(f32) * (V_HEADS * V * K) * row + size(f32) * e;
    let written = view![state[at(to[r], e)][r < s, _ < 1, e < V_HEADS * V * K]];
    requires![at [first, rule]: written_rows::<STORE, s>(to)];
    requires![at first: rows_started_from::<STORE, s>(from, to, has)];
    requires![at rule: run_starts::<n, s>(starts)];
    reads![at first: state[at(from[r], e)][r < s, _ < 1, e < V_HEADS * V * K]];
    writes![at [first, rule]: written];
    reads![at rule: written];
    if MAPPED {
        writes![at rule: out[size(F) * (V_HEADS * V) * t + size(F) * V * h + size(F) * e][t < ROWS, h < V_HEADS, e < V]];
    } else {
        writes![at rule: all_rows(out)];
    }
    items![n];
    let [qkv, beta, alpha, a_log, dt_bias] =
        ports![qkv, beta, alpha, flat(a_log, n), flat(dt_bias, n)];
    let old = port![
        state[at(from[r], e)][t < n, _ < 1, e < V_HEADS * V * K, r < s]
        pin r (own(t, r)) when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let prev = carry(old, item() - starts[pinned()] - 1);
    let after: [_; V_HEADS * V * K] = op(
        "coral/gated-delta",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN],
        [prev, qkv, beta, alpha, a_log, dt_bias],
    );
    output![
        state[at(to[r], e)][t < n, _ < 1, e < V_HEADS * V * K, r < s] live (starts[r + 1] <= t + 1) pin r (own(t, r))
    ] = after;
    out = op(
        "coral/gated-delta-read",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN, code(F)],
        [after, qkv],
    );
}

/// The gated delta rule over a run of one to nine rows, an emitted token and draft tokens, with the
/// norm and the gate behind it. Each row is one step of [`gated_delta`] on the state that the row
/// before it left, the first one on the state in row `from[r]`, and each leaves its own state
/// ([`rows_of_drafts`]). What the rows read goes on through [`crate::gate::gated_group_norm`]: each
/// value head is normed for itself and multiplied by `silu` of the gate at its place. The rule adds
/// `EPS_NUM / EPS_DEN` under its roots, the norm behind it `NORM_NUM / NORM_DEN`. Rows of `qkv`
/// stand `ROW` elements apart, those of the two rates `FUSED`, those of `gate` `GATE_ROW`.
#[part]
pub fn gated_delta_drafts<
    F: Format,
    A: Format,
    const HEADS: usize,
    const V_HEADS: usize,
    const K: usize,
    const V: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const NORM_NUM: usize,
    const NORM_DEN: usize,
    const ROW: usize,
    const FUSED: usize,
    const GATE_ROW: usize,
    const STORE: usize,
    const LAST: usize,
    const STEP: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    first: Launch,
    rule: Launch,
    qkv: In![F; n, HEADS * K + HEADS * K + V_HEADS * V; stride ROW],
    beta: In![F; n, V_HEADS; stride FUSED],
    alpha: In![F; n, V_HEADS; stride FUSED],
    a_log: In![A; V_HEADS],
    dt_bias: In![F; V_HEADS],
    state: Store![f32; STORE, V_HEADS * V * K],
    from: In![i32; REQS],
    to: In![i32; REQS * STEP],
    has: Facts![i32; REQS],
    starts: In![i32; REQS + 1],
    gate: In![F; n, V_HEADS * V; stride GATE_ROW],
    w: In![F; V],
    out: Out![F; n, V_HEADS * V],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let at = |row, e| size(f32) * (V_HEADS * V * K) * row + size(f32) * e;
    checks![LAST == 8, STEP == LAST + 1];
    requires![
        at rule: rows_of_drafts::<STORE, LAST, STEP, n, s>(from, to, starts),
    ];
    requires![at first: started_rows_stay::<STORE, LAST, STEP, s>(from, to), places_of_rows::<STORE, STEP, s>(to)];
    requires![
        at [first, rule]: forall |r < REQS| 0 <= has[r] && has[r] <= 1,
        forall |r < s| 1 <= has[r],
    ];
    reads![at rule: state[at(from[r], e)][r < s, _ < 1, e < V_HEADS * V * K]];
    // A launch writes the row for a run's row only where the run has it: elsewhere the place names
    // row 0, which is nobody's.
    for j in 0..STEP {
        writes![at rule: state[at(to[r * STEP + j], e)][r < s, _ < 1, e < V_HEADS * V * K] where starts[r] + j < starts[r + 1]];
    }
    items![n];
    let [qkv, beta, alpha, a_log, dt_bias] =
        ports![qkv, beta, alpha, flat(a_log, n), flat(dt_bias, n)];
    let old = port![
        state[at(from[r], e)][t < n, _ < 1, e < V_HEADS * V * K, r < s]
        pin r (own(t, r)) when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let [gate, w] = ports![gate, flat(w, n)];
    let prev = carry(old, item() - starts[pinned()] - 1);
    let after: [_; V_HEADS * V * K] = op(
        "coral/gated-delta",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN],
        [prev, qkv, beta, alpha, a_log, dt_bias],
    );
    for j in 0..STEP {
        output![
            state[at(to[r * STEP + j], e)][t < n, _ < 1, e < V_HEADS * V * K, r < s] live (t == starts[r] + j) pin r (own(t, r))
        ] = after;
    }
    let read: [_; V_HEADS * V] = op(
        "coral/gated-delta-read",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN, code(F)],
        [after, qkv],
    );
    let normed: [_; V_HEADS * V] = op(
        "coral/rms-norm",
        [V_HEADS, V, NORM_NUM, NORM_DEN, code(F)],
        [read, w],
    );
    out = op("coral/gated-silu", [V_HEADS * V, code(F)], [gate, normed]);
}

/// What [`rows_beside_runs`] says of the rows that are written.
#[part]
pub fn places_beside_runs<
    const STORE: usize,
    const LAST: usize,
    const STEP: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    to: In![i32; REQS * STEP],
    has: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    facts![
        run_starts::<n, s>(starts),
        places_of_rows::<STORE, STEP, s>(to),
        forall |r < REQS| 0 <= has[r] && has[r] <= 1,
        // The places before the last: a row of a short request, and nothing else.
        forall |r < s, j < LAST| starts[r] + j < starts[r + 1] && starts[r + 1] <= starts[r] + STEP * has[r]
            ==> 1 <= to[r * STEP + j],
        forall |r < s, j < LAST| 1 <= to[r * STEP + j] ==> starts[r] + j < starts[r + 1],
        forall |r < s, j < LAST| 1 <= to[r * STEP + j] ==> starts[r + 1] <= starts[r] + STEP * has[r],
        // The last one: the ninth row of a short request, and the last row of a piece.
        forall |r < s| starts[r] + LAST * has[r] + 1 <= starts[r + 1] ==> 1 <= to[r * STEP + LAST],
        forall |r < s| 1 <= to[r * STEP + LAST] ==> starts[r] + LAST * has[r] + 1 <= starts[r + 1],
    ];
}

/// **The rows of a store in a step that takes prompts beside requests with a told word and draft
/// tokens.** Request `r` has rows `starts[r] .. starts[r + 1]`. It is **short** where it has at
/// most `STEP` of them and a state before them, any other is a **piece**, however few rows it has.
/// A short request keeps its state after each row, as in [`rows_of_drafts`]: that after row `j` in
/// row `to[r * STEP + j]` of the store. A piece keeps the last one alone, at the last of its `STEP`
/// places. A place without a state names row 0, which is nobody's. Nobody writes a row that a
/// request starts from, its own neither.
#[part]
pub fn rows_beside_runs<
    const STORE: usize,
    const LAST: usize,
    const STEP: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    from: In![i32; REQS],
    to: In![i32; REQS * STEP],
    has: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    facts![
        places_beside_runs::<STORE, LAST, STEP, n, s>(to, has, starts),
        started_rows_stay::<STORE, LAST, STEP, s>(from, to)
    ];
}

/// The convolution over runs of rows, [`conv_runs`], where the short requests keep their state
/// after each row ([`rows_beside_runs`]).
#[part]
pub fn conv_beside_runs<
    F: Format,
    const DIM: usize,
    const TAPS: usize,
    const ROW: usize,
    const STORE: usize,
    const LAST: usize,
    const STEP: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    first: Launch,
    rule: Launch,
    words: Launch,
    x: In![F; n, DIM; stride ROW],
    w: In![F; DIM * (TAPS + 1)],
    state: Store![F; STORE, DIM * TAPS],
    from: In![i32; REQS],
    to: In![i32; REQS * STEP],
    has: In![i32; REQS],
    starts: In![i32; REQS + 1],
    out: Out![F; n, DIM; stride ROW],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let short = |r| starts[r + 1] <= starts[r] + STEP * has[r];
    let last = |r| starts[r] + LAST * has[r] + 1 <= starts[r + 1];
    let at = |row, e| size(F) * (DIM * TAPS) * row + size(F) * e;
    checks![LAST == 8, STEP == LAST + 1];
    requires![at [first, words]: rows_beside_runs::<STORE, LAST, STEP, n, s>(from, to, has, starts)];
    requires![at rule: places_beside_runs::<STORE, LAST, STEP, n, s>(to, has, starts)];
    reads![at [first, words]: state[at(from[r], e)][r < s, _ < 1, e < DIM * TAPS]];
    // A launch writes a row of the store only where its place names one: row 0 is nobody's.
    for j in 0..LAST {
        writes![
            at [first, rule, words]: state[at(to[r * STEP + j], e)][r < s, _ < 1, e < DIM * TAPS]
            where starts[r] + j < starts[r + 1] && short(r)
        ];
    }
    writes![at [first, rule, words]: state[at(to[r * STEP + LAST], e)][r < s, _ < 1, e < DIM * TAPS] where last(r)];
    for j in 0..STEP {
        reads![at rule: state[at(to[r * STEP + j], e)][r < s, _ < 1, e < DIM * TAPS]];
    }
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    let old = port![
        state[at(from[r], e)][t < n, _ < 1, e < DIM * TAPS, r < s]
        pin r (own(t, r)) when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let prev = carry(old, item() - starts[pinned()] - 1);
    let after: [_; DIM * TAPS] = op("coral/conv-shift", [DIM, TAPS], [prev, x]);
    for j in 0..LAST {
        output![
            state[at(to[r * STEP + j], e)][t < n, _ < 1, e < DIM * TAPS, r < s] live (t == starts[r] + j && short(r)) pin r (own(t, r))
        ] = after;
    }
    output![
        state[at(to[r * STEP + LAST], e)][t < n, _ < 1, e < DIM * TAPS, r < s] live (starts[r + 1] <= t + 1 && last(r)) pin r (own(t, r))
    ] = after;
    out = op("coral/conv-step", [DIM, TAPS, code(F)], [prev, x, w]);
}

/// The gated delta rule over runs of rows with the norm and the gate behind it,
/// [`gated_delta_drafts`]' operators, where the short requests keep their state after each row
/// ([`rows_beside_runs`]). `raw` is scratch: the rows of the pieces leave there what they read,
/// before the norm, and no plan has it. Of a piece only the last state is stored, so a judge of the
/// norm takes what it was given from `raw`, in the same run. `MAPPED`: a launch stores `raw`
/// through a tensor map of rows, heads and numbers ([`gated_delta_runs`]), so the part says its
/// writes with a coordinate for each.
#[part]
pub fn gated_delta_beside_runs<
    F: Format,
    A: Format,
    const HEADS: usize,
    const V_HEADS: usize,
    const K: usize,
    const V: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const NORM_NUM: usize,
    const NORM_DEN: usize,
    const ROW: usize,
    const FUSED: usize,
    const GATE_ROW: usize,
    const STORE: usize,
    const MAPPED: bool,
    const LAST: usize,
    const STEP: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    first: Launch,
    rule: Launch,
    tables: Launch,
    words: Launch,
    qkv: In![F; n, HEADS * K + HEADS * K + V_HEADS * V; stride ROW],
    beta: In![F; n, V_HEADS; stride FUSED],
    alpha: In![F; n, V_HEADS; stride FUSED],
    a_log: In![A; V_HEADS],
    dt_bias: In![F; V_HEADS],
    state: Store![f32; STORE, V_HEADS * V * K],
    from: In![i32; REQS],
    to: In![i32; REQS * STEP],
    has: In![i32; REQS],
    starts: In![i32; REQS + 1],
    gate: In![F; n, V_HEADS * V; stride GATE_ROW],
    w: In![F; V],
    out: Out![F; n, V_HEADS * V],
    raw: Scratch![F; ROWS, V_HEADS * V],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let short = |r| starts[r + 1] <= starts[r] + STEP * has[r];
    let last = |r| starts[r] + LAST * has[r] + 1 <= starts[r + 1];
    let at = |row, e| size(f32) * (V_HEADS * V * K) * row + size(f32) * e;
    checks![LAST == 8, STEP == LAST + 1];
    requires![at [first, words]: rows_beside_runs::<STORE, LAST, STEP, n, s>(from, to, has, starts)];
    requires![at rule: places_beside_runs::<STORE, LAST, STEP, n, s>(to, has, starts)];
    requires![at tables: started_rows_stay::<STORE, LAST, STEP, s>(from, to), places_of_rows::<STORE, STEP, s>(to)];
    reads![at [first, words]: state[at(from[r], e)][r < s, _ < 1, e < V_HEADS * V * K]];
    // A launch writes a row of the store only where its place names one: row 0 is nobody's.
    for j in 0..LAST {
        writes![
            at [first, rule, words]: state[at(to[r * STEP + j], e)][r < s, _ < 1, e < V_HEADS * V * K]
            where starts[r] + j < starts[r + 1] && short(r)
        ];
    }
    writes![at [first, rule, words]: state[at(to[r * STEP + LAST], e)][r < s, _ < 1, e < V_HEADS * V * K] where last(r)];
    for j in 0..STEP {
        reads![at rule: state[at(to[r * STEP + j], e)][r < s, _ < 1, e < V_HEADS * V * K]];
    }
    if MAPPED {
        writes![at rule: raw[size(F) * (V_HEADS * V) * t + size(F) * V * h + size(F) * e][t < ROWS, h < V_HEADS, e < V]];
    } else {
        writes![at rule: all_rows(raw)];
    }
    items![n];
    let [qkv, beta, alpha, a_log, dt_bias] =
        ports![qkv, beta, alpha, flat(a_log, n), flat(dt_bias, n)];
    let old = port![
        state[at(from[r], e)][t < n, _ < 1, e < V_HEADS * V * K, r < s]
        pin r (own(t, r)) when has[r] where 0 <= from[r] && from[r] < STORE
    ];
    let [gate, w] = ports![gate, flat(w, n)];
    let prev = carry(old, item() - starts[pinned()] - 1);
    let after: [_; V_HEADS * V * K] = op(
        "coral/gated-delta",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN],
        [prev, qkv, beta, alpha, a_log, dt_bias],
    );
    for j in 0..LAST {
        output![
            state[at(to[r * STEP + j], e)][t < n, _ < 1, e < V_HEADS * V * K, r < s] live (t == starts[r] + j && short(r)) pin r (own(t, r))
        ] = after;
    }
    output![
        state[at(to[r * STEP + LAST], e)][t < n, _ < 1, e < V_HEADS * V * K, r < s] live (starts[r + 1] <= t + 1 && last(r)) pin r (own(t, r))
    ] = after;
    let read: [_; V_HEADS * V] = op(
        "coral/gated-delta-read",
        [HEADS, V_HEADS, K, V, EPS_NUM, EPS_DEN, code(F)],
        [after, qkv],
    );
    let normed: [_; V_HEADS * V] = op(
        "coral/rms-norm",
        [V_HEADS, V, NORM_NUM, NORM_DEN, code(F)],
        [read, w],
    );
    out = op("coral/gated-silu", [V_HEADS * V, code(F)], [gate, normed]);
}
