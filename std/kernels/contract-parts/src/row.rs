//! Operations of one row an item.
use coral_kernel_contract_forms::part;

/// `y = x / rms(x) * w`; the added epsilon is `EPS_NUM / EPS_DEN`.
///
/// How far a kernel is right, which its contract does not state:
/// - `x` in `[-2^57, 2^57]` for rows of 4,096 values: past it the f32 sum of squares overflows
///   inside, the row may become a plain 0, and no stored value shows it. Nothing checks this;
/// - `w` in `[-2^16, 2^16]`: the kernel forms `s * rsqrt(..)` before it multiplies by the weight,
///   and in a row with a large value that product can fall below f32's smallest number (`2^-149`),
///   an error of at most `2^-150`. A weight up to `2^16` makes that at most `2^-134`, at most half
///   of bf16's smallest unit; with the half unit of the final rounding it stays within the one unit
///   the norm's bound allows. A server opens only with weights within it (`RMS_NORM_WEIGHT` of
///   `coral-op-dense`).
#[part]
pub fn rms_norm<
    F: Format,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, WIDTH],
    w: In![F; WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    y = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x, w],
    );
}

/// `sum = a + b`, and `y` the norm of the unrounded sum. It is right for `a` and `b` in
/// `[-2^56, 2^56]`, whose sum stays within what [`rms_norm`] takes, and for its weights.
#[part]
pub fn add_norm<
    F: Format,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    a: In![F; n, WIDTH],
    b: In![F; n, WIDTH],
    w: In![F; WIDTH],
    y: Out![F; n, WIDTH],
    sum: Out![F; n, WIDTH],
) {
    items![n];
    let [a, b, w] = ports![a, b, flat(w, n)];
    let whole: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [a, b]);
    y = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [whole, w],
    );
    sum = op("coral/add", [WIDTH, TERMS, code(F)], [a, b]);
}

/// [`add_norm`] in place, with the norm that multiplies by `1 + w`: `b = a + b`, and `a` the norm
/// of the unrounded sum. The add stands twice, because the norm does not read the sum that is
/// stored. Both adds are named before `a` and `b` change: a name that has a new value means that
/// one.
#[part]
pub fn add_norm_plus_one_fused_in_place<
    F: Format,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    a: InOut![F; n, WIDTH],
    b: InOut![F; n, WIDTH],
    w: In![F; WIDTH],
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
    a = normed;
    b = sum;
}

/// `y = x / rms(x) * (1 + w)`, the norm whose stored weight is the distance from 1. As in
/// [`rms_norm`], no contract states how far a kernel is right: for `x` in `[-2^57, 2^57]` where a
/// row has up to 8,192 values, and, as the factor is `1 + w`, for `w` in `[-2^15, 2^15]`.
#[part]
pub fn rms_norm_plus_one<
    F: Format,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, WIDTH],
    w: In![F; WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    y = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x, w],
    );
}

/// `y = norm(r + norm(a))`, both norms by `1 + w`, of which the sum is not stored. Nothing is
/// rounded before the next step reads it. It is right for `a` and `r` in `[-2^56, 2^56]`, whose sum
/// stays within what [`rms_norm_plus_one`] takes, and for its weights.
#[part]
pub fn norm_of_add_norm<
    F: Format,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    a: In![F; n, WIDTH],
    a_w: In![F; WIDTH],
    r: In![F; n, WIDTH],
    w: In![F; WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [a, a_w, r, w] = ports![a, flat(a_w, n), r, flat(w, n)];
    let normed: [_; WIDTH] = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [a, a_w],
    );
    let whole: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [r, normed]);
    y = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [whole, w],
    );
}

/// `sum = (r + norm(a)) + norm(b)` and `y = norm(sum)`, the norms by `1 + w`: two residual adds of
/// which only the second is stored, so that a row is rounded once. Nothing is rounded before the
/// next step reads it: `y` comes from the unrounded sum, so the last add stands twice. It is right
/// for `a` and `b` in `[-2^56, 2^56]`, for `r` in `[-2^55, 2^55]`, and for the weights that
/// [`rms_norm_plus_one`] takes.
#[part]
pub fn norm_add_norm_add_norm<
    F: Format,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    a: In![F; n, WIDTH],
    a_w: In![F; WIDTH],
    r: In![F; n, WIDTH],
    b: In![F; n, WIDTH],
    b_w: In![F; WIDTH],
    w: In![F; WIDTH],
    sum: Out![F; n, WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [a, a_w, r, b, b_w, w] = ports![a, flat(a_w, n), r, b, flat(b_w, n), flat(w, n)];
    let first: [_; WIDTH] = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [a, a_w],
    );
    let between: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [r, first]);
    let second: [_; WIDTH] = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [b, b_w],
    );
    let whole: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [between, second]);
    let made_y: [_; WIDTH] = op(
        "coral/rms-norm-plus-one",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [whole, w],
    );
    let made_sum: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [between, second]);
    sum = made_sum;
    y = made_y;
}

/// `y = silu(gate) * up`, the two halves of one row.
#[part]
pub fn gated_silu<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    l: Launch,
    gate_up: In![F; n, WIDTH + WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [gate, up] = pieces![gate_up: WIDTH, WIDTH];
    reads![at l: over(gate, ROWS), over(up, ROWS)];
    let [gate, up] = ports![over(gate, n), over(up, n)];
    y = op("coral/gated-silu", [WIDTH, code(F)], [gate, up]);
}

/// `y = gelu(gate) * up`, the two halves of one row, with the tanh form of GELU and not the one by
/// the error function.
#[part]
pub fn gated_gelu_tanh<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    l: Launch,
    gate_up: In![F; n, WIDTH + WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [gate, up] = pieces![gate_up: WIDTH, WIDTH];
    reads![at l: over(gate, ROWS), over(up, ROWS)];
    let [gate, up] = ports![over(gate, n), over(up, n)];
    y = op("coral/gated-gelu-tanh", [WIDTH, code(F)], [gate, up]);
}

/// The rotary position turn of `q` and `k`, read from the fused row `q | k | v`.
#[part]
pub fn rotary<
    F: Format,
    const HEADS: usize,
    const KV_HEADS: usize,
    const HEAD: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    qkv: In![F; n, HEADS * HEAD + KV_HEADS * HEAD + KV_HEADS * HEAD],
    cos: In![F; n, HEAD],
    sin: In![F; n, HEAD],
    k_out: Out![F; n, KV_HEADS * HEAD],
    q_out: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [q, k, _rest] = pieces![qkv: HEADS * HEAD, KV_HEADS * HEAD, KV_HEADS * HEAD];
    reads![at l: over(q, ROWS), over(k, ROWS)];
    let [q, k, cos, sin] = ports![over(q, n), over(k, n), cos, sin];
    q_out = op("coral/rotate", [1, HEADS, HEAD, code(F)], [q, cos, sin]);
    k_out = op("coral/rotate", [1, KV_HEADS, HEAD, code(F)], [k, cos, sin]);
}

/// [`rotary`] of the keys alone, read from the fused row `k | v`: for a network that only keeps a
/// row and looks at none.
#[part]
pub fn rotary_key<F: Format, const KV_HEADS: usize, const HEAD: usize, n: Live<ROWS>>(
    l: Launch,
    kv: In![F; n, KV_HEADS * HEAD + KV_HEADS * HEAD],
    cos: In![F; n, HEAD],
    sin: In![F; n, HEAD],
    k_out: Out![F; n, KV_HEADS * HEAD],
) {
    items![n];
    let [k, _rest] = pieces![kv: KV_HEADS * HEAD, KV_HEADS * HEAD];
    reads![at l: over(k, ROWS)];
    let [k, cos, sin] = ports![over(k, n), cos, sin];
    k_out = op("coral/rotate", [1, KV_HEADS, HEAD, code(F)], [k, cos, sin]);
}

/// Each head of `q` and of `k` normed by `1 + w`, then turned by the angles of its row's position;
/// the norm is not rounded between. `q | k | v` is one row. A table row is `HEAD / TIMES` cos
/// values, then as many sin values, each used `TIMES` times. A row past the live ones has a
/// position in the table too: kernels read it for every row they were launched for. As in
/// [`rms_norm`], it is right for `qkv` up to `2^60` where a head has 128 values, and for the
/// weights up to `2^15`.
#[part]
pub fn rotary_normed<
    F: Format,
    const HEADS: usize,
    const KV_HEADS: usize,
    const HEAD: usize,
    const TIMES: usize,
    const TABLE_ROWS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    qkv: In![F; n, HEADS * HEAD + KV_HEADS * HEAD + KV_HEADS * HEAD],
    q_w: In![F; HEAD],
    k_w: In![F; HEAD],
    pos: In![i64; n],
    rope_table: In![F; TABLE_ROWS, HEAD],
    q_out: Out![F; n, HEADS * HEAD],
    k_out: Out![F; n, KV_HEADS * HEAD],
) {
    items![n];
    requires![at l: forall |t < ROWS| 0 <= pos[t] && pos[t] < TABLE_ROWS];
    let [q, k, _rest] = pieces![qkv: HEADS * HEAD, KV_HEADS * HEAD, KV_HEADS * HEAD];
    reads![at l: over(q, ROWS), over(k, ROWS)];
    let [q, k, q_w, k_w, pos, rope_table] = ports![
        over(q, n),
        over(k, n),
        flat(q_w, n),
        flat(k_w, n),
        pos,
        flat(rope_table, n)
    ];
    let q_normed: [_; HEADS * HEAD] = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [q, q_w],
    );
    let k_normed: [_; KV_HEADS * HEAD] = op(
        "coral/rms-norm-plus-one",
        [KV_HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [k, k_w],
    );
    let angles: [_; HEAD] = op("coral/lookup", [1, TABLE_ROWS, HEAD], [pos, rope_table]);
    let cos: [_; HEAD] = op(
        "coral/repeat-slice",
        [HEAD, 0, HEAD / TIMES, TIMES],
        [angles],
    );
    let sin: [_; HEAD] = op(
        "coral/repeat-slice",
        [HEAD, HEAD / TIMES, HEAD / TIMES, TIMES],
        [angles],
    );
    q_out = op(
        "coral/rotate",
        [1, HEADS, HEAD, code(F)],
        [q_normed, cos, sin],
    );
    k_out = op(
        "coral/rotate",
        [1, KV_HEADS, HEAD, code(F)],
        [k_normed, cos, sin],
    );
}

/// Queries and keys made ready for attention, and the gate. A row of `qkv` is, head by head, a
/// query and its gate, then the keys, then the values, which are not read. Each query and key head
/// is normed, `x / rms(x) * (1 + w)`; its first `TURNED` values are then rotated by the row's
/// position, and the others stay as normed. The gate is copied. A table row is the cosines of
/// `HALF` angles, then their sines, and each angle turns a value of the first half with one of the
/// second. A row past the live ones has a position in the table too: kernels read it for every row
/// they were launched for. As in [`rms_norm`], it is right for `x` up to `2^59` where a head has
/// 256 values, and, as the factor is `1 + w`, for `w` up to `2^15`.
#[part]
pub fn norm_rotary_gate<
    F: Format,
    const HEADS: usize,
    const KV_HEADS: usize,
    const HEAD: usize,
    const TURNED: usize,
    const HALF: usize,
    const TABLE_ROWS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    qkv: In![F; n, HEADS * (HEAD + HEAD) + KV_HEADS * HEAD + KV_HEADS * HEAD],
    w_q: In![F; HEAD],
    w_k: In![F; HEAD],
    pos: In![i64; n],
    rope_table: In![F; TABLE_ROWS, TURNED],
    q_out: Out![F; n, HEADS * HEAD],
    k_out: Out![F; n, KV_HEADS * HEAD],
    gate: Out![F; n, HEADS * HEAD],
) {
    items![n];
    requires![at l: forall |t < ROWS| 0 <= pos[t] && pos[t] < TABLE_ROWS];
    let [q_gate, k, _rest] = pieces![qkv: HEADS * (HEAD + HEAD), KV_HEADS * HEAD, KV_HEADS * HEAD];
    reads![at l: over(q_gate, ROWS), over(k, ROWS)];
    let [q_gate, k, w_q, w_k, pos, rope_table] = ports![
        over(q_gate, n),
        over(k, n),
        flat(w_q, n),
        flat(w_k, n),
        pos,
        flat(rope_table, n)
    ];
    let angles: [_; TURNED] = op("coral/lookup", [1, TABLE_ROWS, TURNED], [pos, rope_table]);
    let cos: [_; TURNED] = op(
        "coral/repeat-slice",
        [TURNED, 0, HALF, TURNED / HALF],
        [angles],
    );
    let sin: [_; TURNED] = op(
        "coral/repeat-slice",
        [TURNED, HALF, HALF, TURNED / HALF],
        [angles],
    );

    let q: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [q_gate]);
    let q_normed: [_; HEADS * HEAD] = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [q, w_q],
    );
    let q_first: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [q_normed]);
    let q_turned: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [q_first, cos, sin],
    );
    let q_rest: [_; HEADS * (HEAD - TURNED)] = op(
        "coral/slice",
        [HEADS, HEAD, TURNED, HEAD - TURNED],
        [q_normed],
    );
    q_out = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [q_turned, q_rest],
    );

    let k_normed: [_; KV_HEADS * HEAD] = op(
        "coral/rms-norm-plus-one",
        [KV_HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [k, w_k],
    );
    let k_first: [_; KV_HEADS * TURNED] =
        op("coral/slice", [KV_HEADS, HEAD, 0, TURNED], [k_normed]);
    let k_turned: [_; KV_HEADS * TURNED] = op(
        "coral/rotate",
        [1, KV_HEADS, TURNED, code(F)],
        [k_first, cos, sin],
    );
    let k_rest: [_; KV_HEADS * (HEAD - TURNED)] = op(
        "coral/slice",
        [KV_HEADS, HEAD, TURNED, HEAD - TURNED],
        [k_normed],
    );
    k_out = op(
        "coral/concat",
        [KV_HEADS, TURNED, HEAD - TURNED],
        [k_turned, k_rest],
    );

    gate = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [q_gate]);
}

/// The sum of one part, which is the part itself: what a plan has behind an operator that several
/// cards would share, where there is one card.
#[part]
pub fn sum_of_one_part<F: Format, const WIDTH: usize, const TERMS: usize, n: Live<ROWS>>(
    a: In![F; n, WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [a] = ports![a];
    y = op("coral/add", [WIDTH, TERMS, code(F)], [a]);
}

/// `y = a + b`.
#[part]
pub fn sum_of_two_terms<F: Format, const WIDTH: usize, const TERMS: usize, n: Live<ROWS>>(
    a: In![F; n, WIDTH],
    b: In![F; n, WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [a, b] = ports![a, b];
    y = op("coral/add", [WIDTH, TERMS, code(F)], [a, b]);
}

/// The rotary turn of a row of heads that stands alone, a key or a query: each head by the angles
/// of the row's position.
#[part]
pub fn turned_rows<F: Format, const HEADS: usize, const HEAD: usize, n: Live<ROWS>>(
    x: In![F; n, HEADS * HEAD],
    cos: In![F; n, HEAD],
    sin: In![F; n, HEAD],
    y: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [x, cos, sin] = ports![x, cos, sin];
    y = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x, cos, sin]);
}
