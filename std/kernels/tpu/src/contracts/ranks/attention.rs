//! **The contracts over all ranks that only the gated attention of Qwen3.6 has.** Each rank makes
//! all queries, keys and values for itself, and cuts out what is its own: of the two key heads the
//! one that its two query heads read, which it keeps in a pool of its own, a key beside its value;
//! and of the 16 query heads those two. The attentions' results are put side by side once, and each
//! rank gets the row. All else is one operator eight times, side by side. The product that gives
//! the queries gives their gates with them: a row of it is, head by head, a query and then its
//! gate. A name's number is the rank that has the value; a table that the host alone writes is
//! there once.
use crate::contracts::pages::{kept, listed};
use crate::binaries::width_2048::{
    ATTENDS_OWN_2_1, ATTENDS_OWN_OF_FEW, ATTENTION_GATES_4096, CUT_GATES_16, KEEPS_OWN_2_1,
    NORM_QUERIES_16_256, TURNS_FIRST_16, TURNS_FIRST_2,
};
use crate::pools::width_2048::HEADS_2_1;
use crate::pools::PairedKv;
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::paged::{lengths, rows_by_request, slots_of};

/// The norm of the queries, read from the row that has the gates too.
#[part]
pub fn norms_first_halves<
    F: Format,
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, HEADS * (HEAD + HEAD)],
    x1: In![F; n, HEADS * (HEAD + HEAD)],
    x2: In![F; n, HEADS * (HEAD + HEAD)],
    x3: In![F; n, HEADS * (HEAD + HEAD)],
    x4: In![F; n, HEADS * (HEAD + HEAD)],
    x5: In![F; n, HEADS * (HEAD + HEAD)],
    x6: In![F; n, HEADS * (HEAD + HEAD)],
    x7: In![F; n, HEADS * (HEAD + HEAD)],
    w0: In![F; HEAD],
    w1: In![F; HEAD],
    w2: In![F; HEAD],
    w3: In![F; HEAD],
    w4: In![F; HEAD],
    w5: In![F; HEAD],
    w6: In![F; HEAD],
    w7: In![F; HEAD],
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
    let [x0, w0] = ports![x0, flat(w0, n)];
    let queries0: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [x0]);
    y0 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [queries0, w0],
    );
    let [x1, w1] = ports![x1, flat(w1, n)];
    let queries1: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [x1]);
    y1 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [queries1, w1],
    );
    let [x2, w2] = ports![x2, flat(w2, n)];
    let queries2: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [x2]);
    y2 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [queries2, w2],
    );
    let [x3, w3] = ports![x3, flat(w3, n)];
    let queries3: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [x3]);
    y3 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [queries3, w3],
    );
    let [x4, w4] = ports![x4, flat(w4, n)];
    let queries4: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [x4]);
    y4 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [queries4, w4],
    );
    let [x5, w5] = ports![x5, flat(w5, n)];
    let queries5: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [x5]);
    y5 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [queries5, w5],
    );
    let [x6, w6] = ports![x6, flat(w6, n)];
    let queries6: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [x6]);
    y6 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [queries6, w6],
    );
    let [x7, w7] = ports![x7, flat(w7, n)];
    let queries7: [_; HEADS * HEAD] = op("coral/slice", [HEADS, HEAD + HEAD, 0, HEAD], [x7]);
    y7 = op(
        "coral/rms-norm-plus-one",
        [HEADS, HEAD, EPS_NUM, EPS_DEN, code(F)],
        [queries7, w7],
    );
}

/// The norm of the query heads.
#[kernel_contract(
    { build: each NORM_QUERIES_16_256, HEADS: 16, HEAD: 256, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn all_norm_queries<
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: norms_first_halves::Buffers<bf16, HEADS, HEAD, EPS_NUM, EPS_DEN, rows>,
) {
    built(build {
        HEADS,
        HEAD,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    norms_first_halves(io);
    in_ranges![];
}

/// The rotary turn of the first `TURNED` numbers of each head. The others stay as they are.
#[part]
pub fn turns_first_numbers<
    F: Format,
    const HEADS: usize,
    const HEAD: usize,
    const TURNED: usize,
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
    cos0: In![F; n, TURNED],
    cos1: In![F; n, TURNED],
    cos2: In![F; n, TURNED],
    cos3: In![F; n, TURNED],
    cos4: In![F; n, TURNED],
    cos5: In![F; n, TURNED],
    cos6: In![F; n, TURNED],
    cos7: In![F; n, TURNED],
    sin0: In![F; n, TURNED],
    sin1: In![F; n, TURNED],
    sin2: In![F; n, TURNED],
    sin3: In![F; n, TURNED],
    sin4: In![F; n, TURNED],
    sin5: In![F; n, TURNED],
    sin6: In![F; n, TURNED],
    sin7: In![F; n, TURNED],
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
    let [x0, cos0, sin0] = ports![x0, cos0, sin0];
    let first0: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [x0]);
    let turned0: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [first0, cos0, sin0],
    );
    let rest0: [_; HEADS * (HEAD - TURNED)] =
        op("coral/slice", [HEADS, HEAD, TURNED, HEAD - TURNED], [x0]);
    y0 = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [turned0, rest0],
    );
    let [x1, cos1, sin1] = ports![x1, cos1, sin1];
    let first1: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [x1]);
    let turned1: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [first1, cos1, sin1],
    );
    let rest1: [_; HEADS * (HEAD - TURNED)] =
        op("coral/slice", [HEADS, HEAD, TURNED, HEAD - TURNED], [x1]);
    y1 = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [turned1, rest1],
    );
    let [x2, cos2, sin2] = ports![x2, cos2, sin2];
    let first2: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [x2]);
    let turned2: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [first2, cos2, sin2],
    );
    let rest2: [_; HEADS * (HEAD - TURNED)] =
        op("coral/slice", [HEADS, HEAD, TURNED, HEAD - TURNED], [x2]);
    y2 = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [turned2, rest2],
    );
    let [x3, cos3, sin3] = ports![x3, cos3, sin3];
    let first3: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [x3]);
    let turned3: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [first3, cos3, sin3],
    );
    let rest3: [_; HEADS * (HEAD - TURNED)] =
        op("coral/slice", [HEADS, HEAD, TURNED, HEAD - TURNED], [x3]);
    y3 = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [turned3, rest3],
    );
    let [x4, cos4, sin4] = ports![x4, cos4, sin4];
    let first4: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [x4]);
    let turned4: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [first4, cos4, sin4],
    );
    let rest4: [_; HEADS * (HEAD - TURNED)] =
        op("coral/slice", [HEADS, HEAD, TURNED, HEAD - TURNED], [x4]);
    y4 = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [turned4, rest4],
    );
    let [x5, cos5, sin5] = ports![x5, cos5, sin5];
    let first5: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [x5]);
    let turned5: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [first5, cos5, sin5],
    );
    let rest5: [_; HEADS * (HEAD - TURNED)] =
        op("coral/slice", [HEADS, HEAD, TURNED, HEAD - TURNED], [x5]);
    y5 = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [turned5, rest5],
    );
    let [x6, cos6, sin6] = ports![x6, cos6, sin6];
    let first6: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [x6]);
    let turned6: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [first6, cos6, sin6],
    );
    let rest6: [_; HEADS * (HEAD - TURNED)] =
        op("coral/slice", [HEADS, HEAD, TURNED, HEAD - TURNED], [x6]);
    y6 = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [turned6, rest6],
    );
    let [x7, cos7, sin7] = ports![x7, cos7, sin7];
    let first7: [_; HEADS * TURNED] = op("coral/slice", [HEADS, HEAD, 0, TURNED], [x7]);
    let turned7: [_; HEADS * TURNED] = op(
        "coral/rotate",
        [1, HEADS, TURNED, code(F)],
        [first7, cos7, sin7],
    );
    let rest7: [_; HEADS * (HEAD - TURNED)] =
        op("coral/slice", [HEADS, HEAD, TURNED, HEAD - TURNED], [x7]);
    y7 = op(
        "coral/concat",
        [HEADS, TURNED, HEAD - TURNED],
        [turned7, rest7],
    );
}

/// The partial rotary turn of the queries, or of the keys.
#[kernel_contract(
    { build: each TURNS_FIRST_16, HEADS: 16, HEAD: 256, TURNED: 64, on: MESH },
    { build: each TURNS_FIRST_2, HEADS: 2, HEAD: 256, TURNED: 64, on: MESH },
)]
pub fn all_turn_first<
    const HEADS: usize,
    const HEAD: usize,
    const TURNED: usize,
    tokens: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: turns_first_numbers::Buffers<bf16, HEADS, HEAD, TURNED, tokens>,
) {
    built(build {
        HEADS,
        HEAD,
        TURNED,
    });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            cos0: &io.cos0,
            cos1: &io.cos1,
            cos2: &io.cos2,
            cos3: &io.cos3,
            cos4: &io.cos4,
            cos5: &io.cos5,
            cos6: &io.cos6,
            cos7: &io.cos7,
            sin0: &io.sin0,
            sin1: &io.sin1,
            sin2: &io.sin2,
            sin3: &io.sin3,
            sin4: &io.sin4,
            sin5: &io.sin5,
            sin6: &io.sin6,
            sin7: &io.sin7,
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    turns_first_numbers(io);
    in_ranges![];
}

/// The gates of the row of the queries, in a buffer of their own.
#[part]
pub fn all_second_halves<F: Format, const HEADS: usize, const HEAD: usize, n: Live<ROWS>>(
    x0: In![F; n, HEADS * (HEAD + HEAD)],
    x1: In![F; n, HEADS * (HEAD + HEAD)],
    x2: In![F; n, HEADS * (HEAD + HEAD)],
    x3: In![F; n, HEADS * (HEAD + HEAD)],
    x4: In![F; n, HEADS * (HEAD + HEAD)],
    x5: In![F; n, HEADS * (HEAD + HEAD)],
    x6: In![F; n, HEADS * (HEAD + HEAD)],
    x7: In![F; n, HEADS * (HEAD + HEAD)],
    gate0: Out![F; n, HEADS * HEAD],
    gate1: Out![F; n, HEADS * HEAD],
    gate2: Out![F; n, HEADS * HEAD],
    gate3: Out![F; n, HEADS * HEAD],
    gate4: Out![F; n, HEADS * HEAD],
    gate5: Out![F; n, HEADS * HEAD],
    gate6: Out![F; n, HEADS * HEAD],
    gate7: Out![F; n, HEADS * HEAD],
) {
    items![n];
    let [x0] = ports![x0];
    gate0 = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [x0]);
    let [x1] = ports![x1];
    gate1 = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [x1]);
    let [x2] = ports![x2];
    gate2 = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [x2]);
    let [x3] = ports![x3];
    gate3 = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [x3]);
    let [x4] = ports![x4];
    gate4 = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [x4]);
    let [x5] = ports![x5];
    gate5 = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [x5]);
    let [x6] = ports![x6];
    gate6 = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [x6]);
    let [x7] = ports![x7];
    gate7 = op("coral/slice", [HEADS, HEAD + HEAD, HEAD, HEAD], [x7]);
}

/// The gates, cut out of the row of the queries.
#[kernel_contract(
    { build: each CUT_GATES_16, HEADS: 16, HEAD: 256, on: MESH },
)]
pub fn all_cut_gates<const HEADS: usize, const HEAD: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: all_second_halves::Buffers<bf16, HEADS, HEAD, rows>,
) {
    built(build { HEADS, HEAD });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            gate0: &mut io.gate0,
            gate1: &mut io.gate1,
            gate2: &mut io.gate2,
            gate3: &mut io.gate3,
            gate4: &mut io.gate4,
            gate5: &mut io.gate5,
            gate6: &mut io.gate6,
            gate7: &mut io.gate7,
        },
    );
    all_second_halves(io);
    in_ranges![];
}

/// `y = x * sigmoid(gate)`, as `coral_kernel_contract_parts::gate::gated_sigmoid`.
#[part]
pub fn gated_sigmoids<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    x0: In![F; n, WIDTH],
    x1: In![F; n, WIDTH],
    x2: In![F; n, WIDTH],
    x3: In![F; n, WIDTH],
    x4: In![F; n, WIDTH],
    x5: In![F; n, WIDTH],
    x6: In![F; n, WIDTH],
    x7: In![F; n, WIDTH],
    gate0: In![F; n, WIDTH],
    gate1: In![F; n, WIDTH],
    gate2: In![F; n, WIDTH],
    gate3: In![F; n, WIDTH],
    gate4: In![F; n, WIDTH],
    gate5: In![F; n, WIDTH],
    gate6: In![F; n, WIDTH],
    gate7: In![F; n, WIDTH],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    items![n];
    let [x0, gate0] = ports![x0, gate0];
    y0 = op("coral/gated-sigmoid", [WIDTH, 1, code(F)], [gate0, x0]);
    let [x1, gate1] = ports![x1, gate1];
    y1 = op("coral/gated-sigmoid", [WIDTH, 1, code(F)], [gate1, x1]);
    let [x2, gate2] = ports![x2, gate2];
    y2 = op("coral/gated-sigmoid", [WIDTH, 1, code(F)], [gate2, x2]);
    let [x3, gate3] = ports![x3, gate3];
    y3 = op("coral/gated-sigmoid", [WIDTH, 1, code(F)], [gate3, x3]);
    let [x4, gate4] = ports![x4, gate4];
    y4 = op("coral/gated-sigmoid", [WIDTH, 1, code(F)], [gate4, x4]);
    let [x5, gate5] = ports![x5, gate5];
    y5 = op("coral/gated-sigmoid", [WIDTH, 1, code(F)], [gate5, x5]);
    let [x6, gate6] = ports![x6, gate6];
    y6 = op("coral/gated-sigmoid", [WIDTH, 1, code(F)], [gate6, x6]);
    let [x7, gate7] = ports![x7, gate7];
    y7 = op("coral/gated-sigmoid", [WIDTH, 1, code(F)], [gate7, x7]);
}

/// What the attention gives, times the sigmoid of the gates.
#[kernel_contract(
    { build: each ATTENTION_GATES_4096, WIDTH: 4096, on: MESH },
)]
pub fn all_attention_gate<const WIDTH: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: gated_sigmoids::Buffers<bf16, WIDTH, rows>,
) {
    built(build { WIDTH });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            gate0: &io.gate0,
            gate1: &io.gate1,
            gate2: &io.gate2,
            gate3: &io.gate3,
            gate4: &io.gate4,
            gate5: &io.gate5,
            gate6: &io.gate6,
            gate7: &io.gate7,
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    gated_sigmoids(io);
    in_ranges![];
}

/// Each rank stores one of the row's two key heads and no other: ranks 0 to 3 the first, ranks 4 to
/// 7 the second, the head's key and value of row `t` at position `slots[t]` of the rank's one pool.
/// `S` is one key head with a rank's own query heads; `k` and `v` have both key heads, one behind
/// the other.
#[part]
pub fn keeps_own_head<
    F: Format,
    const S: PairedKv,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    k0: In![F; n, 2 * S.KV],
    k1: In![F; n, 2 * S.KV],
    k2: In![F; n, 2 * S.KV],
    k3: In![F; n, 2 * S.KV],
    k4: In![F; n, 2 * S.KV],
    k5: In![F; n, 2 * S.KV],
    k6: In![F; n, 2 * S.KV],
    k7: In![F; n, 2 * S.KV],
    v0: In![F; n, 2 * S.KV],
    v1: In![F; n, 2 * S.KV],
    v2: In![F; n, 2 * S.KV],
    v3: In![F; n, 2 * S.KV],
    v4: In![F; n, 2 * S.KV],
    v5: In![F; n, 2 * S.KV],
    v6: In![F; n, 2 * S.KV],
    v7: In![F; n, 2 * S.KV],
    kv0: Pool![F; pages],
    kv1: Pool![F; pages],
    kv2: Pool![F; pages],
    kv3: Pool![F; pages],
    kv4: Pool![F; pages],
    kv5: Pool![F; pages],
    kv6: Pool![F; pages],
    kv7: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    requires![at l: slots_of::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(slots, table, lens, starts)];
    let k_cell0 = view![
        kv0[kept(S, p, i, 0, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell0 = view![
        kv0[kept(S, p, i, 1, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell1 = view![
        kv1[kept(S, p, i, 0, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell1 = view![
        kv1[kept(S, p, i, 1, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell2 = view![
        kv2[kept(S, p, i, 0, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell2 = view![
        kv2[kept(S, p, i, 1, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell3 = view![
        kv3[kept(S, p, i, 0, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell3 = view![
        kv3[kept(S, p, i, 1, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell4 = view![
        kv4[kept(S, p, i, 0, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell4 = view![
        kv4[kept(S, p, i, 1, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell5 = view![
        kv5[kept(S, p, i, 0, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell5 = view![
        kv5[kept(S, p, i, 1, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell6 = view![
        kv6[kept(S, p, i, 0, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell6 = view![
        kv6[kept(S, p, i, 1, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell7 = view![
        kv7[kept(S, p, i, 0, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell7 = view![
        kv7[kept(S, p, i, 1, el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: k_cell0, v_cell0];
    writes![at l: k_cell1, v_cell1];
    writes![at l: k_cell2, v_cell2];
    writes![at l: k_cell3, v_cell3];
    writes![at l: k_cell4, v_cell4];
    writes![at l: k_cell5, v_cell5];
    writes![at l: k_cell6, v_cell6];
    writes![at l: k_cell7, v_cell7];
    items![n];
    let [k0, v0] = ports![k0, v0];
    let own_k0: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, 0, S.KV], [k0]);
    let own_v0: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, 0, S.KV], [v0]);
    output![k_cell0] = store("coral/slice", [1, 2 * S.KV, 0, S.KV], own_k0);
    output![v_cell0] = store("coral/slice", [1, 2 * S.KV, 0, S.KV], own_v0);
    let [k1, v1] = ports![k1, v1];
    let own_k1: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, 0, S.KV], [k1]);
    let own_v1: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, 0, S.KV], [v1]);
    output![k_cell1] = store("coral/slice", [1, 2 * S.KV, 0, S.KV], own_k1);
    output![v_cell1] = store("coral/slice", [1, 2 * S.KV, 0, S.KV], own_v1);
    let [k2, v2] = ports![k2, v2];
    let own_k2: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, 0, S.KV], [k2]);
    let own_v2: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, 0, S.KV], [v2]);
    output![k_cell2] = store("coral/slice", [1, 2 * S.KV, 0, S.KV], own_k2);
    output![v_cell2] = store("coral/slice", [1, 2 * S.KV, 0, S.KV], own_v2);
    let [k3, v3] = ports![k3, v3];
    let own_k3: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, 0, S.KV], [k3]);
    let own_v3: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, 0, S.KV], [v3]);
    output![k_cell3] = store("coral/slice", [1, 2 * S.KV, 0, S.KV], own_k3);
    output![v_cell3] = store("coral/slice", [1, 2 * S.KV, 0, S.KV], own_v3);
    let [k4, v4] = ports![k4, v4];
    let own_k4: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, S.KV, S.KV], [k4]);
    let own_v4: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, S.KV, S.KV], [v4]);
    output![k_cell4] = store("coral/slice", [1, 2 * S.KV, S.KV, S.KV], own_k4);
    output![v_cell4] = store("coral/slice", [1, 2 * S.KV, S.KV, S.KV], own_v4);
    let [k5, v5] = ports![k5, v5];
    let own_k5: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, S.KV, S.KV], [k5]);
    let own_v5: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, S.KV, S.KV], [v5]);
    output![k_cell5] = store("coral/slice", [1, 2 * S.KV, S.KV, S.KV], own_k5);
    output![v_cell5] = store("coral/slice", [1, 2 * S.KV, S.KV, S.KV], own_v5);
    let [k6, v6] = ports![k6, v6];
    let own_k6: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, S.KV, S.KV], [k6]);
    let own_v6: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, S.KV, S.KV], [v6]);
    output![k_cell6] = store("coral/slice", [1, 2 * S.KV, S.KV, S.KV], own_k6);
    output![v_cell6] = store("coral/slice", [1, 2 * S.KV, S.KV, S.KV], own_v6);
    let [k7, v7] = ports![k7, v7];
    let own_k7: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, S.KV, S.KV], [k7]);
    let own_v7: [_; S.KV] = op("coral/slice", [1, 2 * S.KV, S.KV, S.KV], [v7]);
    output![k_cell7] = store("coral/slice", [1, 2 * S.KV, S.KV, S.KV], own_k7);
    output![v_cell7] = store("coral/slice", [1, 2 * S.KV, S.KV, S.KV], own_v7);
}

/// The attention of `RANKS` times as many query heads as `S` has, each rank with `S.HEADS` of them
/// over the one key head that it keeps: ranks 0 to 3 have the first half of the queries and the
/// first key head, ranks 4 to 7 the second half and the second. A rank cuts the half out of its own
/// whole row, and out of that its own heads. Row `t` of request `r` attends to the positions of its
/// request up to its own. The eight results, side by side in the ranks' order, are the row that
/// each rank gets.
#[part]
pub fn attends_own_heads<
    F: Format,
    const S: PairedKv,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    l: Launch,
    out0: Out![F; n, RANKS * S.Q],
    out1: Out![F; n, RANKS * S.Q],
    out2: Out![F; n, RANKS * S.Q],
    out3: Out![F; n, RANKS * S.Q],
    out4: Out![F; n, RANKS * S.Q],
    out5: Out![F; n, RANKS * S.Q],
    out6: Out![F; n, RANKS * S.Q],
    out7: Out![F; n, RANKS * S.Q],
    q0: In![F; n, RANKS * S.Q],
    q1: In![F; n, RANKS * S.Q],
    q2: In![F; n, RANKS * S.Q],
    q3: In![F; n, RANKS * S.Q],
    q4: In![F; n, RANKS * S.Q],
    q5: In![F; n, RANKS * S.Q],
    q6: In![F; n, RANKS * S.Q],
    q7: In![F; n, RANKS * S.Q],
    kv0: Pool![F; pages],
    kv1: Pool![F; pages],
    kv2: Pool![F; pages],
    kv3: Pool![F; pages],
    kv4: Pool![F; pages],
    kv5: Pool![F; pages],
    kv6: Pool![F; pages],
    kv7: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    checks![RANKS == 8];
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
        kv0[kept(S, listed(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv0[kept(S, listed(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv1[kept(S, listed(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv1[kept(S, listed(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv2[kept(S, listed(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv2[kept(S, listed(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv3[kept(S, listed(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv3[kept(S, listed(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv4[kept(S, listed(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv4[kept(S, listed(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv5[kept(S, listed(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv5[kept(S, listed(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv6[kept(S, listed(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv6[kept(S, listed(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv7[kept(S, listed(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv7[kept(S, listed(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    items![n];
    let [q0] = ports![q0];
    let half_q0: [_; 4 * S.Q] = op("coral/slice", [1, RANKS * S.Q, 0, 4 * S.Q], [q0]);
    let own_q0: [_; S.Q] = op("coral/slice", [1, 4 * S.Q, 0, S.Q], [half_q0]);
    let k0 = port![
        kv0[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v0 = port![
        kv0[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let part0: [_; S.Q] = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [own_q0, k0, v0],
    );
    let [q1] = ports![q1];
    let half_q1: [_; 4 * S.Q] = op("coral/slice", [1, RANKS * S.Q, 0, 4 * S.Q], [q1]);
    let own_q1: [_; S.Q] = op("coral/slice", [1, 4 * S.Q, S.Q, S.Q], [half_q1]);
    let k1 = port![
        kv1[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v1 = port![
        kv1[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let part1: [_; S.Q] = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [own_q1, k1, v1],
    );
    let [q2] = ports![q2];
    let half_q2: [_; 4 * S.Q] = op("coral/slice", [1, RANKS * S.Q, 0, 4 * S.Q], [q2]);
    let own_q2: [_; S.Q] = op("coral/slice", [1, 4 * S.Q, 2 * S.Q, S.Q], [half_q2]);
    let k2 = port![
        kv2[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v2 = port![
        kv2[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let part2: [_; S.Q] = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [own_q2, k2, v2],
    );
    let [q3] = ports![q3];
    let half_q3: [_; 4 * S.Q] = op("coral/slice", [1, RANKS * S.Q, 0, 4 * S.Q], [q3]);
    let own_q3: [_; S.Q] = op("coral/slice", [1, 4 * S.Q, 3 * S.Q, S.Q], [half_q3]);
    let k3 = port![
        kv3[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v3 = port![
        kv3[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let part3: [_; S.Q] = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [own_q3, k3, v3],
    );
    let [q4] = ports![q4];
    let half_q4: [_; 4 * S.Q] = op("coral/slice", [1, RANKS * S.Q, 4 * S.Q, 4 * S.Q], [q4]);
    let own_q4: [_; S.Q] = op("coral/slice", [1, 4 * S.Q, 0, S.Q], [half_q4]);
    let k4 = port![
        kv4[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v4 = port![
        kv4[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let part4: [_; S.Q] = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [own_q4, k4, v4],
    );
    let [q5] = ports![q5];
    let half_q5: [_; 4 * S.Q] = op("coral/slice", [1, RANKS * S.Q, 4 * S.Q, 4 * S.Q], [q5]);
    let own_q5: [_; S.Q] = op("coral/slice", [1, 4 * S.Q, S.Q, S.Q], [half_q5]);
    let k5 = port![
        kv5[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v5 = port![
        kv5[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let part5: [_; S.Q] = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [own_q5, k5, v5],
    );
    let [q6] = ports![q6];
    let half_q6: [_; 4 * S.Q] = op("coral/slice", [1, RANKS * S.Q, 4 * S.Q, 4 * S.Q], [q6]);
    let own_q6: [_; S.Q] = op("coral/slice", [1, 4 * S.Q, 2 * S.Q, S.Q], [half_q6]);
    let k6 = port![
        kv6[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v6 = port![
        kv6[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let part6: [_; S.Q] = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [own_q6, k6, v6],
    );
    let [q7] = ports![q7];
    let half_q7: [_; 4 * S.Q] = op("coral/slice", [1, RANKS * S.Q, 4 * S.Q, 4 * S.Q], [q7]);
    let own_q7: [_; S.Q] = op("coral/slice", [1, 4 * S.Q, 3 * S.Q, S.Q], [half_q7]);
    let k7 = port![
        kv7[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v7 = port![
        kv7[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let part7: [_; S.Q] = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [own_q7, k7, v7],
    );
    let parts = list![part0, part1, part2, part3, part4, part5, part6, part7];
    let row = over("coral/concat", [1], [S.Q; RANKS], parts, RANKS * S.Q);
    out0 = row;
    out1 = row;
    out2 = row;
    out3 = row;
    out4 = row;
    out5 = row;
    out6 = row;
    out7 = row;
}

/// The store of a step's keys and values, a key head a rank.
#[kernel_contract(
    { build: each KEEPS_OWN_2_1, S: HEADS_2_1, on: MESH },
)]
pub fn all_keep_own_head<
    const S: PairedKv,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: keeps_own_head::Buffers<bf16, S, tokens, requests, pages, slots>,
) {
    built(build {
        KV_HEADS: 2 * S.KV_HEADS,
        HEAD: S.HEAD,
        PAGE: S.PAGE,
        PAGES,
    });
    let l = launch(
        [1],
        build {
            k0: &io.k0,
            k1: &io.k1,
            k2: &io.k2,
            k3: &io.k3,
            k4: &io.k4,
            k5: &io.k5,
            k6: &io.k6,
            k7: &io.k7,
            v0: &io.v0,
            v1: &io.v1,
            v2: &io.v2,
            v3: &io.v3,
            v4: &io.v4,
            v5: &io.v5,
            v6: &io.v6,
            v7: &io.v7,
            pool0: io.kv0,
            pool1: io.kv1,
            pool2: io.kv2,
            pool3: io.kv3,
            pool4: io.kv4,
            pool5: io.kv5,
            pool6: io.kv6,
            pool7: io.kv7,
            slots: &io.slots,
        },
    );
    keeps_own_head(l, io);
    in_ranges![];
}

/// The attention over pages, a rank's own query heads over the key head that it keeps.
#[kernel_contract(
    { build: each ATTENDS_OWN_2_1, S: HEADS_2_1, RANKS: 8, on: MESH },
    { build: each ATTENDS_OWN_OF_FEW, S: HEADS_2_1, RANKS: 8, on: MESH },
)]
pub fn all_attend_own_heads<
    const S: PairedKv,
    const RANKS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: attends_own_heads::Buffers<bf16, S, RANKS, tokens, requests, pages, slots>,
) {
    masked![none];
    built(build {
        HEADS: RANKS * S.HEADS,
        KV_HEADS: 2 * S.KV_HEADS,
        HEAD: S.HEAD,
        PAGE: S.PAGE,
        PAGES,
        TABLE_ROW: S.TABLE_ROW,
        REQUESTS: REQS,
    });
    let l = launch(
        [1],
        build {
            out0: &mut io.out0,
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
            q0: &io.q0,
            q1: &io.q1,
            q2: &io.q2,
            q3: &io.q3,
            q4: &io.q4,
            q5: &io.q5,
            q6: &io.q6,
            q7: &io.q7,
            pool0: io.kv0,
            pool1: io.kv1,
            pool2: io.kv2,
            pool3: io.kv3,
            pool4: io.kv4,
            pool5: io.kv5,
            pool6: io.kv6,
            pool7: io.kv7,
            table: &io.table,
            lens: &io.lens,
            starts: &io.starts,
        },
    );
    in_ranges![];
    attends_own_heads(l, io);
}
