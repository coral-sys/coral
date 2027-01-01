//! **Attention over latents, on every rank with its own query heads.** The cache of a position is
//! its latent and the turned part of its key, which all heads share. Rank `r`'s part stores into
//! the pool of rank `r` and reads that pool alone. The page table, the lengths and the rows of each
//! request are the host's and are there once.
//!
//! A row of a pool is `S.CELL` numbers: the latent, the key's part, and room that is left free.
//! **No text here names the free room as written**, so it stays as it was, and no result depends on
//! it.
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::latent::{cell_byte, PagedLatent};
use coral_kernel_contract_parts::paged::{lengths, rows_by_request, slots_of};

/// Before the attention, on each rank: the latent normed, its queries and the key turned by the
/// row's position, and the latent and the key stored in row `slots[t]` of its own pool. `S.HEADS`
/// are the heads of one rank, and the turned queries go to rows of their own. In a head the first
/// `S.NOPE` numbers stay; of the `S.ROPE` behind them numbers `2 i` and `2 i + 1` are a pair, which
/// turns by the position times `freq[i]`. A row whose slot is below 0 stores nothing.
///
/// Both stored values are nodes of this text, so a part behind it that reads the pool can take them
/// from here.
#[part]
pub fn latents_in<
    F: Format,
    const S: PagedLatent,
    const PAIR: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    q0: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q1: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q2: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q3: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q4: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q5: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q6: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q7: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    kv0: In![F; n, S.LATENT + S.ROPE],
    kv1: In![F; n, S.LATENT + S.ROPE],
    kv2: In![F; n, S.LATENT + S.ROPE],
    kv3: In![F; n, S.LATENT + S.ROPE],
    kv4: In![F; n, S.LATENT + S.ROPE],
    kv5: In![F; n, S.LATENT + S.ROPE],
    kv6: In![F; n, S.LATENT + S.ROPE],
    kv7: In![F; n, S.LATENT + S.ROPE],
    w0: In![F; S.LATENT],
    w1: In![F; S.LATENT],
    w2: In![F; S.LATENT],
    w3: In![F; S.LATENT],
    w4: In![F; S.LATENT],
    w5: In![F; S.LATENT],
    w6: In![F; S.LATENT],
    w7: In![F; S.LATENT],
    freq0: In![f32; S.ROPE / PAIR],
    freq1: In![f32; S.ROPE / PAIR],
    freq2: In![f32; S.ROPE / PAIR],
    freq3: In![f32; S.ROPE / PAIR],
    freq4: In![f32; S.ROPE / PAIR],
    freq5: In![f32; S.ROPE / PAIR],
    freq6: In![f32; S.ROPE / PAIR],
    freq7: In![f32; S.ROPE / PAIR],
    pos: In![i64; n],
    pool0: Pool![F; pages],
    pool1: Pool![F; pages],
    pool2: Pool![F; pages],
    pool3: Pool![F; pages],
    pool4: Pool![F; pages],
    pool5: Pool![F; pages],
    pool6: Pool![F; pages],
    pool7: Pool![F; pages],
    out0: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    out1: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    out2: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    out3: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    out4: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    out5: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    out6: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    out7: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    checks![
        S.LATENT + S.ROPE <= S.CELL,
        S.PAGE * S.CELL * size(F) <= S.PAGE_BYTES
    ];
    requires![at l:
        forall |t < n| 0 <= pos[t] && pos[t] < S.MAX_LEN,
        slots_of::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts
        ),
    ];
    let c_cell0 = view![
        pool0[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell0 = view![
        pool0[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)][t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let c_cell1 = view![
        pool1[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell1 = view![
        pool1[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)][t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let c_cell2 = view![
        pool2[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell2 = view![
        pool2[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)][t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let c_cell3 = view![
        pool3[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell3 = view![
        pool3[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)][t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let c_cell4 = view![
        pool4[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell4 = view![
        pool4[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)][t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let c_cell5 = view![
        pool5[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell5 = view![
        pool5[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)][t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let c_cell6 = view![
        pool6[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell6 = view![
        pool6[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)][t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let c_cell7 = view![
        pool7[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell7 = view![
        pool7[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)][t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: c_cell0, k_cell0];
    writes![at l: c_cell1, k_cell1];
    writes![at l: c_cell2, k_cell2];
    writes![at l: c_cell3, k_cell3];
    writes![at l: c_cell4, k_cell4];
    writes![at l: c_cell5, k_cell5];
    writes![at l: c_cell6, k_cell6];
    writes![at l: c_cell7, k_cell7];
    items![n];
    let [pos] = ports![pos];
    let [query0, both0, weight0, angles0] = ports![q0, kv0, flat(w0, n), flat(freq0, n)];
    let first0: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both0]);
    let normed0: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first0, weight0],
    );
    let cos0: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles0],
    );
    let sin0: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles0],
    );
    let stays0: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query0],
    );
    let last0: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query0],
    );
    let turned0: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last0, cos0, sin0],
    );
    out0 = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays0, turned0]);
    let behind0: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both0],
    );
    let key0: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind0, cos0, sin0],
    );
    output![c_cell0] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed0,
    );
    output![k_cell0] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key0);
    let [query1, both1, weight1, angles1] = ports![q1, kv1, flat(w1, n), flat(freq1, n)];
    let first1: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both1]);
    let normed1: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first1, weight1],
    );
    let cos1: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles1],
    );
    let sin1: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles1],
    );
    let stays1: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query1],
    );
    let last1: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query1],
    );
    let turned1: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last1, cos1, sin1],
    );
    out1 = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays1, turned1]);
    let behind1: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both1],
    );
    let key1: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind1, cos1, sin1],
    );
    output![c_cell1] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed1,
    );
    output![k_cell1] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key1);
    let [query2, both2, weight2, angles2] = ports![q2, kv2, flat(w2, n), flat(freq2, n)];
    let first2: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both2]);
    let normed2: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first2, weight2],
    );
    let cos2: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles2],
    );
    let sin2: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles2],
    );
    let stays2: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query2],
    );
    let last2: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query2],
    );
    let turned2: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last2, cos2, sin2],
    );
    out2 = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays2, turned2]);
    let behind2: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both2],
    );
    let key2: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind2, cos2, sin2],
    );
    output![c_cell2] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed2,
    );
    output![k_cell2] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key2);
    let [query3, both3, weight3, angles3] = ports![q3, kv3, flat(w3, n), flat(freq3, n)];
    let first3: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both3]);
    let normed3: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first3, weight3],
    );
    let cos3: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles3],
    );
    let sin3: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles3],
    );
    let stays3: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query3],
    );
    let last3: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query3],
    );
    let turned3: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last3, cos3, sin3],
    );
    out3 = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays3, turned3]);
    let behind3: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both3],
    );
    let key3: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind3, cos3, sin3],
    );
    output![c_cell3] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed3,
    );
    output![k_cell3] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key3);
    let [query4, both4, weight4, angles4] = ports![q4, kv4, flat(w4, n), flat(freq4, n)];
    let first4: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both4]);
    let normed4: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first4, weight4],
    );
    let cos4: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles4],
    );
    let sin4: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles4],
    );
    let stays4: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query4],
    );
    let last4: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query4],
    );
    let turned4: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last4, cos4, sin4],
    );
    out4 = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays4, turned4]);
    let behind4: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both4],
    );
    let key4: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind4, cos4, sin4],
    );
    output![c_cell4] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed4,
    );
    output![k_cell4] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key4);
    let [query5, both5, weight5, angles5] = ports![q5, kv5, flat(w5, n), flat(freq5, n)];
    let first5: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both5]);
    let normed5: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first5, weight5],
    );
    let cos5: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles5],
    );
    let sin5: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles5],
    );
    let stays5: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query5],
    );
    let last5: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query5],
    );
    let turned5: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last5, cos5, sin5],
    );
    out5 = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays5, turned5]);
    let behind5: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both5],
    );
    let key5: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind5, cos5, sin5],
    );
    output![c_cell5] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed5,
    );
    output![k_cell5] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key5);
    let [query6, both6, weight6, angles6] = ports![q6, kv6, flat(w6, n), flat(freq6, n)];
    let first6: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both6]);
    let normed6: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first6, weight6],
    );
    let cos6: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles6],
    );
    let sin6: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles6],
    );
    let stays6: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query6],
    );
    let last6: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query6],
    );
    let turned6: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last6, cos6, sin6],
    );
    out6 = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays6, turned6]);
    let behind6: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both6],
    );
    let key6: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind6, cos6, sin6],
    );
    output![c_cell6] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed6,
    );
    output![k_cell6] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key6);
    let [query7, both7, weight7, angles7] = ports![q7, kv7, flat(w7, n), flat(freq7, n)];
    let first7: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both7]);
    let normed7: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first7, weight7],
    );
    let cos7: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles7],
    );
    let sin7: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [pos, angles7],
    );
    let stays7: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query7],
    );
    let last7: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query7],
    );
    let turned7: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last7, cos7, sin7],
    );
    out7 = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays7, turned7]);
    let behind7: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both7],
    );
    let key7: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind7, cos7, sin7],
    );
    output![c_cell7] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed7,
    );
    output![k_cell7] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key7);
}

/// Row `t` of request `r` attends to the positions of its request up to its own, on each rank with
/// that rank's `S.HEADS` heads over its own pool. `w` is a rank's rows of the weight as checkpoints
/// store it: each head's `S.NOPE` key rows, then its `S.VALUE` value rows, of `S.LATENT` each.
///
/// A kernel loads whole pages: the free room of each row, and the rows of the last page past the
/// request's length. Neither is an operand, so what stands there must not matter: it may be any
/// bits.
#[part]
pub fn attends_latents<
    F: Format,
    const S: PagedLatent,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    l: Launch,
    q0: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q1: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q2: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q3: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q4: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q5: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q6: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    q7: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    w0: In![F; S.HEADS * (S.NOPE + S.VALUE) * S.LATENT],
    w1: In![F; S.HEADS * (S.NOPE + S.VALUE) * S.LATENT],
    w2: In![F; S.HEADS * (S.NOPE + S.VALUE) * S.LATENT],
    w3: In![F; S.HEADS * (S.NOPE + S.VALUE) * S.LATENT],
    w4: In![F; S.HEADS * (S.NOPE + S.VALUE) * S.LATENT],
    w5: In![F; S.HEADS * (S.NOPE + S.VALUE) * S.LATENT],
    w6: In![F; S.HEADS * (S.NOPE + S.VALUE) * S.LATENT],
    w7: In![F; S.HEADS * (S.NOPE + S.VALUE) * S.LATENT],
    pool0: Pool![F; pages],
    pool1: Pool![F; pages],
    pool2: Pool![F; pages],
    pool3: Pool![F; pages],
    pool4: Pool![F; pages],
    pool5: Pool![F; pages],
    pool6: Pool![F; pages],
    pool7: Pool![F; pages],
    out0: Out![F; n, S.HEADS * S.VALUE],
    out1: Out![F; n, S.HEADS * S.VALUE],
    out2: Out![F; n, S.HEADS * S.VALUE],
    out3: Out![F; n, S.HEADS * S.VALUE],
    out4: Out![F; n, S.HEADS * S.VALUE],
    out5: Out![F; n, S.HEADS * S.VALUE],
    out6: Out![F; n, S.HEADS * S.VALUE],
    out7: Out![F; n, S.HEADS * S.VALUE],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    checks![
        S.LATENT + S.ROPE <= S.CELL,
        S.PAGE * S.CELL * size(F) <= S.PAGE_BYTES
    ];
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    reads![at l:
        pool0[cell_byte(F, S, table, r, p, i, el)][r < REQS, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.PAGE * p < lens[r],
    ];
    reads![at l:
        pool1[cell_byte(F, S, table, r, p, i, el)][r < REQS, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.PAGE * p < lens[r],
    ];
    reads![at l:
        pool2[cell_byte(F, S, table, r, p, i, el)][r < REQS, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.PAGE * p < lens[r],
    ];
    reads![at l:
        pool3[cell_byte(F, S, table, r, p, i, el)][r < REQS, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.PAGE * p < lens[r],
    ];
    reads![at l:
        pool4[cell_byte(F, S, table, r, p, i, el)][r < REQS, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.PAGE * p < lens[r],
    ];
    reads![at l:
        pool5[cell_byte(F, S, table, r, p, i, el)][r < REQS, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.PAGE * p < lens[r],
    ];
    reads![at l:
        pool6[cell_byte(F, S, table, r, p, i, el)][r < REQS, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.PAGE * p < lens[r],
    ];
    reads![at l:
        pool7[cell_byte(F, S, table, r, p, i, el)][r < REQS, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.PAGE * p < lens[r],
    ];
    items![n];
    let [query0, weight0] = ports![q0, flat(w0, n)];
    let c0 = port![
        pool0[cell_byte(F, S, table, r, p, i, el)][t < n, j < S.MAX_LEN, el < S.LATENT, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let k0 = port![
        pool0[cell_byte(F, S, table, r, p, i, S.LATENT + el)][t < n, j < S.MAX_LEN, el < S.ROPE, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let stays0: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query0],
    );
    let turned0: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query0],
    );
    out0 = op(
        "coral/mla-attend-latent",
        [
            1,
            S.HEADS,
            S.NOPE,
            S.ROPE,
            S.LATENT,
            S.VALUE,
            S.GAIN_NUM,
            S.GAIN_DEN,
            code(F),
        ],
        [stays0, turned0, weight0, c0, k0],
    );
    let [query1, weight1] = ports![q1, flat(w1, n)];
    let c1 = port![
        pool1[cell_byte(F, S, table, r, p, i, el)][t < n, j < S.MAX_LEN, el < S.LATENT, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let k1 = port![
        pool1[cell_byte(F, S, table, r, p, i, S.LATENT + el)][t < n, j < S.MAX_LEN, el < S.ROPE, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let stays1: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query1],
    );
    let turned1: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query1],
    );
    out1 = op(
        "coral/mla-attend-latent",
        [
            1,
            S.HEADS,
            S.NOPE,
            S.ROPE,
            S.LATENT,
            S.VALUE,
            S.GAIN_NUM,
            S.GAIN_DEN,
            code(F),
        ],
        [stays1, turned1, weight1, c1, k1],
    );
    let [query2, weight2] = ports![q2, flat(w2, n)];
    let c2 = port![
        pool2[cell_byte(F, S, table, r, p, i, el)][t < n, j < S.MAX_LEN, el < S.LATENT, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let k2 = port![
        pool2[cell_byte(F, S, table, r, p, i, S.LATENT + el)][t < n, j < S.MAX_LEN, el < S.ROPE, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let stays2: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query2],
    );
    let turned2: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query2],
    );
    out2 = op(
        "coral/mla-attend-latent",
        [
            1,
            S.HEADS,
            S.NOPE,
            S.ROPE,
            S.LATENT,
            S.VALUE,
            S.GAIN_NUM,
            S.GAIN_DEN,
            code(F),
        ],
        [stays2, turned2, weight2, c2, k2],
    );
    let [query3, weight3] = ports![q3, flat(w3, n)];
    let c3 = port![
        pool3[cell_byte(F, S, table, r, p, i, el)][t < n, j < S.MAX_LEN, el < S.LATENT, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let k3 = port![
        pool3[cell_byte(F, S, table, r, p, i, S.LATENT + el)][t < n, j < S.MAX_LEN, el < S.ROPE, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let stays3: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query3],
    );
    let turned3: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query3],
    );
    out3 = op(
        "coral/mla-attend-latent",
        [
            1,
            S.HEADS,
            S.NOPE,
            S.ROPE,
            S.LATENT,
            S.VALUE,
            S.GAIN_NUM,
            S.GAIN_DEN,
            code(F),
        ],
        [stays3, turned3, weight3, c3, k3],
    );
    let [query4, weight4] = ports![q4, flat(w4, n)];
    let c4 = port![
        pool4[cell_byte(F, S, table, r, p, i, el)][t < n, j < S.MAX_LEN, el < S.LATENT, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let k4 = port![
        pool4[cell_byte(F, S, table, r, p, i, S.LATENT + el)][t < n, j < S.MAX_LEN, el < S.ROPE, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let stays4: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query4],
    );
    let turned4: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query4],
    );
    out4 = op(
        "coral/mla-attend-latent",
        [
            1,
            S.HEADS,
            S.NOPE,
            S.ROPE,
            S.LATENT,
            S.VALUE,
            S.GAIN_NUM,
            S.GAIN_DEN,
            code(F),
        ],
        [stays4, turned4, weight4, c4, k4],
    );
    let [query5, weight5] = ports![q5, flat(w5, n)];
    let c5 = port![
        pool5[cell_byte(F, S, table, r, p, i, el)][t < n, j < S.MAX_LEN, el < S.LATENT, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let k5 = port![
        pool5[cell_byte(F, S, table, r, p, i, S.LATENT + el)][t < n, j < S.MAX_LEN, el < S.ROPE, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let stays5: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query5],
    );
    let turned5: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query5],
    );
    out5 = op(
        "coral/mla-attend-latent",
        [
            1,
            S.HEADS,
            S.NOPE,
            S.ROPE,
            S.LATENT,
            S.VALUE,
            S.GAIN_NUM,
            S.GAIN_DEN,
            code(F),
        ],
        [stays5, turned5, weight5, c5, k5],
    );
    let [query6, weight6] = ports![q6, flat(w6, n)];
    let c6 = port![
        pool6[cell_byte(F, S, table, r, p, i, el)][t < n, j < S.MAX_LEN, el < S.LATENT, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let k6 = port![
        pool6[cell_byte(F, S, table, r, p, i, S.LATENT + el)][t < n, j < S.MAX_LEN, el < S.ROPE, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let stays6: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query6],
    );
    let turned6: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query6],
    );
    out6 = op(
        "coral/mla-attend-latent",
        [
            1,
            S.HEADS,
            S.NOPE,
            S.ROPE,
            S.LATENT,
            S.VALUE,
            S.GAIN_NUM,
            S.GAIN_DEN,
            code(F),
        ],
        [stays6, turned6, weight6, c6, k6],
    );
    let [query7, weight7] = ports![q7, flat(w7, n)];
    let c7 = port![
        pool7[cell_byte(F, S, table, r, p, i, el)][t < n, j < S.MAX_LEN, el < S.LATENT, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let k7 = port![
        pool7[cell_byte(F, S, table, r, p, i, S.LATENT + el)][t < n, j < S.MAX_LEN, el < S.ROPE, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let stays7: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query7],
    );
    let turned7: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query7],
    );
    out7 = op(
        "coral/mla-attend-latent",
        [
            1,
            S.HEADS,
            S.NOPE,
            S.ROPE,
            S.LATENT,
            S.VALUE,
            S.GAIN_NUM,
            S.GAIN_DEN,
            code(F),
        ],
        [stays7, turned7, weight7, c7, k7],
    );
}
