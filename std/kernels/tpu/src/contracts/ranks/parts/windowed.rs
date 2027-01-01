//! **What the programs of [`super::super::windowed`] compute**, in any size: the operators of a
//! model of the Gemma 3 family that no other served model has. A name's number is the rank that has
//! the value; a table that the host alone writes is there once.
use crate::contracts::pages::{kept, listed as page_of};
use crate::pools::PairedKv;
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::facts::tokens;
use coral_kernel_contract_parts::kept::slid_slots;
use coral_kernel_contract_parts::paged::{lengths, rows_by_request};

/// The embedding, whose table is cut by its rows: rank `r` holds the `HELD` rows from row
/// `r * HELD` on, and a token whose row another rank holds gives it a row of zeros. The sum of the
/// eight is the look-up, and each rank gets it; no part is stored. A rank's rows are one run of
/// numbers, as the last product reads them, which has the same rows for its weight.
#[part]
pub fn embeds_by_rows<
    F: Format,
    const VOCAB: usize,
    const HELD: usize,
    const WIDTH: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok: In![i32; n],
    held0: In![F; HELD * WIDTH],
    held1: In![F; HELD * WIDTH],
    held2: In![F; HELD * WIDTH],
    held3: In![F; HELD * WIDTH],
    held4: In![F; HELD * WIDTH],
    held5: In![F; HELD * WIDTH],
    held6: In![F; HELD * WIDTH],
    held7: In![F; HELD * WIDTH],
    out0: Out![F; n, WIDTH],
    out1: Out![F; n, WIDTH],
    out2: Out![F; n, WIDTH],
    out3: Out![F; n, WIDTH],
    out4: Out![F; n, WIDTH],
    out5: Out![F; n, WIDTH],
    out6: Out![F; n, WIDTH],
    out7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8, VOCAB == RANKS * HELD];
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok)];
    let [tok] = ports![tok];
    let [held0] = ports![flat(held0, n)];
    let p0: [_; WIDTH] = op("coral/lookup-rows", [1, HELD, WIDTH, 0], [tok, held0]);
    let [held1] = ports![flat(held1, n)];
    let p1: [_; WIDTH] = op("coral/lookup-rows", [1, HELD, WIDTH, HELD], [tok, held1]);
    let [held2] = ports![flat(held2, n)];
    let p2: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 2 * HELD],
        [tok, held2],
    );
    let [held3] = ports![flat(held3, n)];
    let p3: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 3 * HELD],
        [tok, held3],
    );
    let [held4] = ports![flat(held4, n)];
    let p4: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 4 * HELD],
        [tok, held4],
    );
    let [held5] = ports![flat(held5, n)];
    let p5: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 5 * HELD],
        [tok, held5],
    );
    let [held6] = ports![flat(held6, n)];
    let p6: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 6 * HELD],
        [tok, held6],
    );
    let [held7] = ports![flat(held7, n)];
    let p7: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 7 * HELD],
        [tok, held7],
    );
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let sum = over("coral/add", [WIDTH, RANKS, code(F)], parts, WIDTH);
    out0 = sum;
    out1 = sum;
    out2 = sum;
    out3 = sum;
    out4 = sum;
    out5 = sum;
    out6 = sum;
    out7 = sum;
}

/// [`embeds_by_rows`] of the token that each rank has, as `feeds_once` gives it: rank `r` looks in
/// its own copy of the tokens for those whose row it holds.
#[part]
pub fn embeds_fed_by_rows<
    F: Format,
    const VOCAB: usize,
    const HELD: usize,
    const WIDTH: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok0: In![i32; n],
    tok1: In![i32; n],
    tok2: In![i32; n],
    tok3: In![i32; n],
    tok4: In![i32; n],
    tok5: In![i32; n],
    tok6: In![i32; n],
    tok7: In![i32; n],
    held0: In![F; HELD * WIDTH],
    held1: In![F; HELD * WIDTH],
    held2: In![F; HELD * WIDTH],
    held3: In![F; HELD * WIDTH],
    held4: In![F; HELD * WIDTH],
    held5: In![F; HELD * WIDTH],
    held6: In![F; HELD * WIDTH],
    held7: In![F; HELD * WIDTH],
    out0: Out![F; n, WIDTH],
    out1: Out![F; n, WIDTH],
    out2: Out![F; n, WIDTH],
    out3: Out![F; n, WIDTH],
    out4: Out![F; n, WIDTH],
    out5: Out![F; n, WIDTH],
    out6: Out![F; n, WIDTH],
    out7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8, VOCAB == RANKS * HELD];
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok0)];
    let [tok0, held0] = ports![tok0, flat(held0, n)];
    let p0: [_; WIDTH] = op("coral/lookup-rows", [1, HELD, WIDTH, 0], [tok0, held0]);
    requires![at l: tokens::<VOCAB, n>(tok1)];
    let [tok1, held1] = ports![tok1, flat(held1, n)];
    let p1: [_; WIDTH] = op("coral/lookup-rows", [1, HELD, WIDTH, HELD], [tok1, held1]);
    requires![at l: tokens::<VOCAB, n>(tok2)];
    let [tok2, held2] = ports![tok2, flat(held2, n)];
    let p2: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 2 * HELD],
        [tok2, held2],
    );
    requires![at l: tokens::<VOCAB, n>(tok3)];
    let [tok3, held3] = ports![tok3, flat(held3, n)];
    let p3: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 3 * HELD],
        [tok3, held3],
    );
    requires![at l: tokens::<VOCAB, n>(tok4)];
    let [tok4, held4] = ports![tok4, flat(held4, n)];
    let p4: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 4 * HELD],
        [tok4, held4],
    );
    requires![at l: tokens::<VOCAB, n>(tok5)];
    let [tok5, held5] = ports![tok5, flat(held5, n)];
    let p5: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 5 * HELD],
        [tok5, held5],
    );
    requires![at l: tokens::<VOCAB, n>(tok6)];
    let [tok6, held6] = ports![tok6, flat(held6, n)];
    let p6: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 6 * HELD],
        [tok6, held6],
    );
    requires![at l: tokens::<VOCAB, n>(tok7)];
    let [tok7, held7] = ports![tok7, flat(held7, n)];
    let p7: [_; WIDTH] = op(
        "coral/lookup-rows",
        [1, HELD, WIDTH, 7 * HELD],
        [tok7, held7],
    );
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let sum = over("coral/add", [WIDTH, RANKS, code(F)], parts, WIDTH);
    out0 = sum;
    out1 = sum;
    out2 = sum;
    out3 = sum;
    out4 = sum;
    out5 = sum;
    out6 = sum;
    out7 = sum;
}

/// `y = x * NUM / DEN`, a copy on each rank: the scale of an embedding.
#[part]
pub fn scales<F: Format, const WIDTH: usize, const NUM: usize, const DEN: usize, n: Live<ROWS>>(
    x0: In![F; n, WIDTH],
    x1: In![F; n, WIDTH],
    x2: In![F; n, WIDTH],
    x3: In![F; n, WIDTH],
    x4: In![F; n, WIDTH],
    x5: In![F; n, WIDTH],
    x6: In![F; n, WIDTH],
    x7: In![F; n, WIDTH],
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
    let [x0] = ports![x0];
    y0 = op("coral/scale", [WIDTH, NUM, DEN, code(F)], [x0]);
    let [x1] = ports![x1];
    y1 = op("coral/scale", [WIDTH, NUM, DEN, code(F)], [x1]);
    let [x2] = ports![x2];
    y2 = op("coral/scale", [WIDTH, NUM, DEN, code(F)], [x2]);
    let [x3] = ports![x3];
    y3 = op("coral/scale", [WIDTH, NUM, DEN, code(F)], [x3]);
    let [x4] = ports![x4];
    y4 = op("coral/scale", [WIDTH, NUM, DEN, code(F)], [x4]);
    let [x5] = ports![x5];
    y5 = op("coral/scale", [WIDTH, NUM, DEN, code(F)], [x5]);
    let [x6] = ports![x6];
    y6 = op("coral/scale", [WIDTH, NUM, DEN, code(F)], [x6]);
    let [x7] = ports![x7];
    y7 = op("coral/scale", [WIDTH, NUM, DEN, code(F)], [x7]);
}

/// Each rank's `y = gelu(gate) * up` over its `WIDTH` inner numbers, with the tanh form of GELU and
/// not the one by the error function.
#[part]
pub fn gelu_gates<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    gate0: In![F; n, WIDTH],
    gate1: In![F; n, WIDTH],
    gate2: In![F; n, WIDTH],
    gate3: In![F; n, WIDTH],
    gate4: In![F; n, WIDTH],
    gate5: In![F; n, WIDTH],
    gate6: In![F; n, WIDTH],
    gate7: In![F; n, WIDTH],
    up0: In![F; n, WIDTH],
    up1: In![F; n, WIDTH],
    up2: In![F; n, WIDTH],
    up3: In![F; n, WIDTH],
    up4: In![F; n, WIDTH],
    up5: In![F; n, WIDTH],
    up6: In![F; n, WIDTH],
    up7: In![F; n, WIDTH],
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
    let [gate0, up0] = ports![gate0, up0];
    y0 = op("coral/gated-gelu-tanh", [WIDTH, code(F)], [gate0, up0]);
    let [gate1, up1] = ports![gate1, up1];
    y1 = op("coral/gated-gelu-tanh", [WIDTH, code(F)], [gate1, up1]);
    let [gate2, up2] = ports![gate2, up2];
    y2 = op("coral/gated-gelu-tanh", [WIDTH, code(F)], [gate2, up2]);
    let [gate3, up3] = ports![gate3, up3];
    y3 = op("coral/gated-gelu-tanh", [WIDTH, code(F)], [gate3, up3]);
    let [gate4, up4] = ports![gate4, up4];
    y4 = op("coral/gated-gelu-tanh", [WIDTH, code(F)], [gate4, up4]);
    let [gate5, up5] = ports![gate5, up5];
    y5 = op("coral/gated-gelu-tanh", [WIDTH, code(F)], [gate5, up5]);
    let [gate6, up6] = ports![gate6, up6];
    y6 = op("coral/gated-gelu-tanh", [WIDTH, code(F)], [gate6, up6]);
    let [gate7, up7] = ports![gate7, up7];
    y7 = op("coral/gated-gelu-tanh", [WIDTH, code(F)], [gate7, up7]);
}

/// [`super::pages::attends`] for a model that divides its scores by the root of `DIVISOR`, a number
/// of its own, and not by that of a head's size: row `t` of request `r` attends to the positions of
/// its request up to its own, on each rank with that rank's heads over its own pool.
#[part]
pub fn attends_scaled<
    F: Format,
    const S: PairedKv,
    const DIVISOR: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    l: Launch,
    out0: Out![F; n, S.Q],
    out1: Out![F; n, S.Q],
    out2: Out![F; n, S.Q],
    out3: Out![F; n, S.Q],
    out4: Out![F; n, S.Q],
    out5: Out![F; n, S.Q],
    out6: Out![F; n, S.Q],
    out7: Out![F; n, S.Q],
    q0: In![F; n, S.Q],
    q1: In![F; n, S.Q],
    q2: In![F; n, S.Q],
    q3: In![F; n, S.Q],
    q4: In![F; n, S.Q],
    q5: In![F; n, S.Q],
    q6: In![F; n, S.Q],
    q7: In![F; n, S.Q],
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
        kv0[kept(S, page_of(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv0[kept(S, page_of(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv1[kept(S, page_of(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv1[kept(S, page_of(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv2[kept(S, page_of(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv2[kept(S, page_of(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv3[kept(S, page_of(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv3[kept(S, page_of(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv4[kept(S, page_of(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv4[kept(S, page_of(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv5[kept(S, page_of(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv5[kept(S, page_of(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv6[kept(S, page_of(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv6[kept(S, page_of(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    reads![at l:
        kv7[kept(S, page_of(S, table, r, p), i, 0, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv7[kept(S, page_of(S, table, r, p), i, 1, el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    items![n];
    let [query0] = ports![q0];
    let k0 = port![
        kv0[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v0 = port![
        kv0[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out0 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query0, k0, v0],
    );
    let [query1] = ports![q1];
    let k1 = port![
        kv1[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v1 = port![
        kv1[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out1 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query1, k1, v1],
    );
    let [query2] = ports![q2];
    let k2 = port![
        kv2[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v2 = port![
        kv2[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out2 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query2, k2, v2],
    );
    let [query3] = ports![q3];
    let k3 = port![
        kv3[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v3 = port![
        kv3[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out3 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query3, k3, v3],
    );
    let [query4] = ports![q4];
    let k4 = port![
        kv4[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v4 = port![
        kv4[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out4 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query4, k4, v4],
    );
    let [query5] = ports![q5];
    let k5 = port![
        kv5[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v5 = port![
        kv5[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out5 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query5, k5, v5],
    );
    let [query6] = ports![q6];
    let k6 = port![
        kv6[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v6 = port![
        kv6[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out6 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query6, k6, v6],
    );
    let [query7] = ports![q7];
    let k7 = port![
        kv7[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v7 = port![
        kv7[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out7 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query7, k7, v7],
    );
}

/// [`super::pages::keeps`] where old pages have left the front of the table
/// (`coral_kernel_contract_parts::kept::slid_slots`): entry `p` of request `r`'s row is its page
/// `first[r] + p`. The program is given `slots` alone.
#[part]
pub fn keeps_slid<
    F: Format,
    const S: PairedKv,
    const HIDDEN: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    k0: In![F; n, S.KV],
    k1: In![F; n, S.KV],
    k2: In![F; n, S.KV],
    k3: In![F; n, S.KV],
    k4: In![F; n, S.KV],
    k5: In![F; n, S.KV],
    k6: In![F; n, S.KV],
    k7: In![F; n, S.KV],
    v0: In![F; n, S.KV],
    v1: In![F; n, S.KV],
    v2: In![F; n, S.KV],
    v3: In![F; n, S.KV],
    v4: In![F; n, S.KV],
    v5: In![F; n, S.KV],
    v6: In![F; n, S.KV],
    v7: In![F; n, S.KV],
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
    first: Facts![i32; REQS],
) {
    requires![at l: slid_slots::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(slots, table, lens, starts, first)];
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
    let [key0, value0] = ports![k0, v0];
    output![k_cell0] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key0);
    output![v_cell0] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value0);
    let [key1, value1] = ports![k1, v1];
    output![k_cell1] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key1);
    output![v_cell1] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value1);
    let [key2, value2] = ports![k2, v2];
    output![k_cell2] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key2);
    output![v_cell2] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value2);
    let [key3, value3] = ports![k3, v3];
    output![k_cell3] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key3);
    output![v_cell3] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value3);
    let [key4, value4] = ports![k4, v4];
    output![k_cell4] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key4);
    output![v_cell4] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value4);
    let [key5, value5] = ports![k5, v5];
    output![k_cell5] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key5);
    output![v_cell5] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value5);
    let [key6, value6] = ports![k6, v6];
    output![k_cell6] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key6);
    output![v_cell6] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value6);
    let [key7, value7] = ports![k7, v7];
    output![k_cell7] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key7);
    output![v_cell7] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value7);
}

/// Attention over the last `WINDOW` positions up to the row's own, over the store that
/// [`keeps_slid`] writes, for any number of rows
/// (`coral_kernel_contract_parts::attention::attend_slid`, here on each rank with that rank's heads
/// over its own pool). `first[r]` is the first page that request `r` still lists, `low[t]` the
/// first position that row `t` reads, `lens[r]` the request's length: no program is given one of
/// these three. The program counts from the first listed page: `listed[r]` positions, and position
/// `i` of them in entry `i / PAGE`. Member `j` of a row is position `low[t] + j`, in row `i` of
/// page `first[r] + p`. A row reads a whole window but for its request's first ones, and nothing of
/// a page that has left. A load ends with the request's row of the table, which is shorter than the
/// longest request. The scores are divided by the root of `DIVISOR`.
/// `SEEN` is the window that the operator's words name: `WINDOW`, or 0 where they mask no key,
/// since a row is given those that it sees and no other.
#[part]
pub fn attends_slid<
    F: Format,
    const S: PairedKv,
    const WINDOW: usize,
    const SEEN: usize,
    const DIVISOR: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    l: Launch,
    out0: Out![F; n, S.Q],
    out1: Out![F; n, S.Q],
    out2: Out![F; n, S.Q],
    out3: Out![F; n, S.Q],
    out4: Out![F; n, S.Q],
    out5: Out![F; n, S.Q],
    out6: Out![F; n, S.Q],
    out7: Out![F; n, S.Q],
    q0: In![F; n, S.Q],
    q1: In![F; n, S.Q],
    q2: In![F; n, S.Q],
    q3: In![F; n, S.Q],
    q4: In![F; n, S.Q],
    q5: In![F; n, S.Q],
    q6: In![F; n, S.Q],
    q7: In![F; n, S.Q],
    kv0: Pool![F; pages],
    kv1: Pool![F; pages],
    kv2: Pool![F; pages],
    kv3: Pool![F; pages],
    kv4: Pool![F; pages],
    kv5: Pool![F; pages],
    kv6: Pool![F; pages],
    kv7: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    listed: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lens: Facts![i32; REQS],
    first: Facts![i32; REQS],
    low: Facts![i32; n],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
        forall |r < REQS| 0 <= listed[r] && listed[r] <= S.PAGE * S.TABLE_ROW,
        forall |r < s| 0 <= first[r] && first[r] <= (S.MAX_LEN - WINDOW) / S.PAGE && listed[r] == lens[r] - S.PAGE * first[r],
        forall |r < s| lens[r] - S.PAGE * first[r] <= S.PAGE * S.TABLE_ROW,
        forall |t < n| 0 <= low[t] && low[t] <= S.MAX_LEN - WINDOW,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1] ==> S.PAGE * first[r] <= low[t] && last(t, r) - low[t] < WINDOW,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1] && 1 <= low[t] ==> low[t] + WINDOW <= last(t, r) + 1,
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    reads![at l:
        kv0[kept(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv0[kept(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv1[kept(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv1[kept(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv2[kept(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv2[kept(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv3[kept(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv3[kept(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv4[kept(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv4[kept(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv5[kept(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv5[kept(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv6[kept(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv6[kept(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv7[kept(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv7[kept(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    items![n];
    let [query0] = ports![q0];
    let k0 = port![
        kv0[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let v0 = port![
        kv0[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    out0 = op(
        "coral/attention-scaled",
        [
            1,
            S.HEADS,
            S.KV_HEADS,
            S.HEAD,
            any,
            SEEN,
            0,
            code(F),
            DIVISOR,
        ],
        [query0, k0, v0],
    );
    let [query1] = ports![q1];
    let k1 = port![
        kv1[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let v1 = port![
        kv1[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    out1 = op(
        "coral/attention-scaled",
        [
            1,
            S.HEADS,
            S.KV_HEADS,
            S.HEAD,
            any,
            SEEN,
            0,
            code(F),
            DIVISOR,
        ],
        [query1, k1, v1],
    );
    let [query2] = ports![q2];
    let k2 = port![
        kv2[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let v2 = port![
        kv2[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    out2 = op(
        "coral/attention-scaled",
        [
            1,
            S.HEADS,
            S.KV_HEADS,
            S.HEAD,
            any,
            SEEN,
            0,
            code(F),
            DIVISOR,
        ],
        [query2, k2, v2],
    );
    let [query3] = ports![q3];
    let k3 = port![
        kv3[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let v3 = port![
        kv3[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    out3 = op(
        "coral/attention-scaled",
        [
            1,
            S.HEADS,
            S.KV_HEADS,
            S.HEAD,
            any,
            SEEN,
            0,
            code(F),
            DIVISOR,
        ],
        [query3, k3, v3],
    );
    let [query4] = ports![q4];
    let k4 = port![
        kv4[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let v4 = port![
        kv4[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    out4 = op(
        "coral/attention-scaled",
        [
            1,
            S.HEADS,
            S.KV_HEADS,
            S.HEAD,
            any,
            SEEN,
            0,
            code(F),
            DIVISOR,
        ],
        [query4, k4, v4],
    );
    let [query5] = ports![q5];
    let k5 = port![
        kv5[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let v5 = port![
        kv5[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    out5 = op(
        "coral/attention-scaled",
        [
            1,
            S.HEADS,
            S.KV_HEADS,
            S.HEAD,
            any,
            SEEN,
            0,
            code(F),
            DIVISOR,
        ],
        [query5, k5, v5],
    );
    let [query6] = ports![q6];
    let k6 = port![
        kv6[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let v6 = port![
        kv6[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    out6 = op(
        "coral/attention-scaled",
        [
            1,
            S.HEADS,
            S.KV_HEADS,
            S.HEAD,
            any,
            SEEN,
            0,
            code(F),
            DIVISOR,
        ],
        [query6, k6, v6],
    );
    let [query7] = ports![q7];
    let k7 = port![
        kv7[kept(S, page_of(S, table, r, p), i, 0, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let v7 = port![
        kv7[kept(S, page_of(S, table, r, p), i, 1, el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    out7 = op(
        "coral/attention-scaled",
        [
            1,
            S.HEADS,
            S.KV_HEADS,
            S.HEAD,
            any,
            SEEN,
            0,
            code(F),
            DIVISOR,
        ],
        [query7, k7, v7],
    );
}
