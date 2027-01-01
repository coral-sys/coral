//! **What an operator over whole arrays says**, as a function over its sizes: the parts of the
//! contracts of this folder, of a rank's share beside them, and of the small models that
//! `tests/tpu-sim` serves. No served contract has one of them: those over eight ranks say each
//! rank's share themselves (`coral_kernel_tpu::contracts::ranks`), and the tests beside this folder
//! hold the two against each other.

use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::paged::{lengths, rows_by_request, slots_of};
use coral_kernel_tpu::contracts::pages::{kept, listed};
use coral_kernel_tpu::pools::PairedKv;

/// `y = a + b`.
#[part]
pub fn add_two<F: Format, const WIDTH: usize, const TERMS: usize, n: Live<ROWS>>(
    a: In![F; n, WIDTH],
    b: In![F; n, WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [a, b] = ports![a, b];
    y = op("coral/add", [WIDTH, TERMS, code(F)], [a, b]);
}

/// `y = silu(gate) * up`.
#[part]
pub fn gate_two<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    gate: In![F; n, WIDTH],
    up: In![F; n, WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [gate, up] = ports![gate, up];
    y = op("coral/gated-silu", [WIDTH, code(F)], [gate, up]);
}

/// The rotary turn of `HEADS` heads of `HEAD` numbers.
#[part]
pub fn turn_heads<F: Format, const HEADS: usize, const HEAD: usize, n: Live<ROWS>>(
    x: In![F; n, HEADS * HEAD],
    cos: In![F; n, HEAD],
    sin: In![F; n, HEAD],
    y: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [x, cos, sin] = ports![x, cos, sin];
    y = op("coral/rotate", [1, HEADS, HEAD, code(F)], [x, cos, sin]);
}

/// The cosines and the sines of each position. A table row is `HALF` cosines, then `HALF` sines,
/// each used `TIMES` times.
#[part]
pub fn angle_rows<
    F: Format,
    const TABLE_ROWS: usize,
    const HALF: usize,
    const TIMES: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    pos: In![i64; n],
    table: In![F; TABLE_ROWS, HALF * TIMES],
    cos: Out![F; n, HALF * TIMES],
    sin: Out![F; n, HALF * TIMES],
) {
    items![n];
    requires![at l: forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS];
    let [pos, table] = ports![pos, flat(table, n)];
    let row: [_; HALF * TIMES] = op("coral/lookup", [1, TABLE_ROWS, HALF * TIMES], [pos, table]);
    cos = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row]);
    sin = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row],
    );
}

/// Each of `HEADS` heads normed for itself, all by the same weight:
/// `y = x / rms(x's head) * (1 + w)`. With one head it is the norm of a row.
#[part]
pub fn norm_heads<
    F: Format,
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, HEADS * HEAD],
    w: In![F; HEAD],
    y: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    y = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [x, w],
    );
}

/// [`norm_heads`] of the queries, read from the row that has the gates too.
#[part]
pub fn norm_first_halves<
    F: Format,
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, HEADS * (HEAD + HEAD)],
    w: In![F; HEAD],
    y: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    let queries: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [x]);
    y = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [queries, w],
    );
}

/// The rotary turn of the first `TURNED` numbers of each head. The others stay as they are.
#[part]
pub fn turn_first_numbers<
    F: Format,
    const HEADS: usize,
    const HEAD: usize,
    const TURNED: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, HEADS * HEAD],
    cos: In![F; n, TURNED],
    sin: In![F; n, TURNED],
    y: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [x, cos, sin] = ports![x, cos, sin];
    let first: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [x]);
    let turned: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [first, cos, sin],
    );
    let rest: [_; HEADS * (HEAD - TURNED)] =
        op("coral/slice", [HEADS, HEAD, TURNED, HEAD - TURNED], [x]);
    y = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [turned, rest],
    );
}

/// The gates of that row, in a buffer of their own.
#[part]
pub fn second_halves<F: Format, const HEADS: usize, const HEAD: usize, n: Live<ROWS>>(
    x: In![F; n, HEADS * (HEAD + HEAD)],
    gate: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [x] = ports![x];
    gate = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [x]);
}

/// Row `t`'s key and value stored at position `slots[t]` of the pool; one below 0 stores nothing.
/// The program is given neither `table`, `lens` nor `starts`: they say which position a row has,
/// and that none in use is written. Of a key that is `JOINED`, the first `TURNED` numbers of each
/// head were turned and the rest left alone: two values of the model, joined head by head.
#[part]
pub fn keep_pairs<
    F: Format,
    const S: PairedKv,
    const HIDDEN: usize,
    const TURNED: usize,
    const JOINED: bool,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    k: In![F; n, S.KV],
    v: In![F; n, S.KV],
    kv: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    requires![at l: slots_of::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(slots, table, lens, starts)];
    let k_cell = view![
        kv[kept(S, p, i, 0, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell = view![
        kv[kept(S, p, i, 1, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: k_cell, v_cell];
    items![n];
    let [key, value] = ports![k, v];
    if JOINED {
        output![k_cell] = store("coral/concat", [S.KV_HEADS, TURNED, S.HEAD - TURNED], key);
    } else {
        output![k_cell] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key);
    }
    output![v_cell] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value);
}

/// Row `t` of request `r` attends to the positions of its request up to its own.
#[part]
pub fn attend_pairs<
    F: Format,
    const S: PairedKv,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    l: Launch,
    out: Out![F; n, S.Q],
    q: In![F; n, S.Q],
    kv: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    reads![at l:
        kv[kept(S, listed(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv[kept(S, listed(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    items![n];
    let [query] = ports![q];
    let k = port![
        kv[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v = port![
        kv[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    // Why the mask is `any` says `attend_layer` of coral-kernel-contract-parts.
    out = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query, k, v],
    );
}
