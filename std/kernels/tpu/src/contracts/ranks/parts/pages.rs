//! **The pool of keys and values, a rank's share in each rank's own pool.** The page table, the
//! lengths and the rows of each request are the host's: they are there once, and every rank's part
//! reads them.
use crate::contracts::pages::{kept, listed};
use crate::pools::PairedKv;
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::paged::{lengths, rows_by_request, slots_of};

/// Each rank stores its heads' keys and values of row `t` at position `slots[t]` of its own pool.
/// `S` are the heads of one rank.
#[part]
pub fn keeps<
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

/// Row `t` of request `r` attends to the positions of its request up to its own, on each rank with
/// that rank's heads over its own pool. `S` are the heads of one rank.
#[part]
pub fn attends<
    F: Format,
    const S: PairedKv,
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
    let [query0] = ports![q0];
    let k0 = port![
        kv0[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v0 = port![
        kv0[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out0 = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query0, k0, v0],
    );
    let [query1] = ports![q1];
    let k1 = port![
        kv1[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v1 = port![
        kv1[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out1 = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query1, k1, v1],
    );
    let [query2] = ports![q2];
    let k2 = port![
        kv2[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v2 = port![
        kv2[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out2 = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query2, k2, v2],
    );
    let [query3] = ports![q3];
    let k3 = port![
        kv3[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v3 = port![
        kv3[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out3 = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query3, k3, v3],
    );
    let [query4] = ports![q4];
    let k4 = port![
        kv4[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v4 = port![
        kv4[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out4 = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query4, k4, v4],
    );
    let [query5] = ports![q5];
    let k5 = port![
        kv5[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v5 = port![
        kv5[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out5 = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query5, k5, v5],
    );
    let [query6] = ports![q6];
    let k6 = port![
        kv6[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v6 = port![
        kv6[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out6 = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query6, k6, v6],
    );
    let [query7] = ports![q7];
    let k7 = port![
        kv7[kept(S, listed(S, table, r, p), i, 0, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v7 = port![
        kv7[kept(S, listed(S, table, r, p), i, 1, el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    out7 = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query7, k7, v7],
    );
}
