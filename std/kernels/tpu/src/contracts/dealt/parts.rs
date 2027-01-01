//! **The parts of the form in which a value that all chips need is one** ([`super`]): what comes
//! before the attention, once for all heads; the products that are cut over the chips; the router
//! and the experts; and the head. Where a name ends in a number, it is the chip that has the value.
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::latent::PagedLatent;
use coral_kernel_contract_parts::paged::slots_of;
use coral_kernel_contract_parts::facts::picks;

/// The cosines and the sines of each row's position out of a table, each angle once: row `p` of the
/// table has the `HALF` cosines of position `p` and then its sines.
#[part]
pub fn angles_once<F: Format, const TABLE_ROWS: usize, const HALF: usize, n: Live<ROWS>>(
    l: Launch,
    pos: In![i64; n],
    table: In![F; TABLE_ROWS, 2 * HALF],
    cos: Out![F; n, HALF],
    sin: Out![F; n, HALF],
) {
    items![n];
    requires![at l: forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS];
    let [pos, table] = ports![pos, flat(table, n)];
    let row: [_; 2 * HALF] = op("coral/lookup", [1, TABLE_ROWS, 2 * HALF], [pos, table]);
    cos = op("coral/repeat-slice", [2 * HALF, 0, HALF, 1], [row]);
    sin = op("coral/repeat-slice", [2 * HALF, HALF, HALF, 1], [row]);
}

/// The latent normed, the queries of all heads and the key turned by the row's angles, and the
/// latent and the key stored in row `slots[t]` of the one pool. The turned queries go to rows of
/// their own. A row whose slot is below 0 stores nothing. `S.CELL` numbers of a position are the
/// latent, the key's part, and room that no text names as written.
#[part]
pub fn latent_kept<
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
    q: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    kv: In![F; n, S.LATENT + S.ROPE],
    w: In![F; S.LATENT],
    cos: In![f32; n, S.ROPE / PAIR],
    sin: In![f32; n, S.ROPE / PAIR],
    pool: Pool![F; pages],
    out: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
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
        slots_of::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts
        ),
    ];
    let c_cell = view![
        pool[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell = view![
        pool[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)][t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: c_cell, k_cell];
    items![n];
    let [query, both, weight, cos, sin] = ports![q, kv, flat(w, n), cos, sin];
    let first: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both]);
    let normed: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first, weight],
    );
    let stays: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query],
    );
    let last: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query],
    );
    let turned: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last, cos, sin],
    );
    out = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays, turned]);
    let behind: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both],
    );
    let key: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind, cos, sin],
    );
    output![c_cell] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed,
    );
    output![k_cell] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key);
}

/// The experts of each row, `INNER` inner numbers of each a chip, and the shared block, `SHARED` a
/// chip, as in [`super::super::ranks::parts::shared_block::routed_and_shared`], but of the one row
/// `x` and to the one row `out`: what stands behind the sums over the chips is computed once.
#[part]
pub fn one_routed_and_shared<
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
    x: In![F; n, HIDDEN],
    ids: In![i32; n, TOP_K],
    weights: In![f32; n, TOP_K],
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
    out: Out![F; n, HIDDEN],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: forall |e < ROWS * TOP_K| 0 <= ids[e] && ids[e] < EXPERTS];
    let [x, ids, weights] = ports![x, ids, weights];
    let [gate_up0, down0, shared_gate0, shared_up0, shared_down0] = ports![
        flat(gate_up0, n),
        flat(down0, n),
        flat(shared_gate0, n),
        flat(shared_up0, n),
        flat(shared_down0, n)
    ];
    let [gate_up1, down1, shared_gate1, shared_up1, shared_down1] = ports![
        flat(gate_up1, n),
        flat(down1, n),
        flat(shared_gate1, n),
        flat(shared_up1, n),
        flat(shared_down1, n)
    ];
    let [gate_up2, down2, shared_gate2, shared_up2, shared_down2] = ports![
        flat(gate_up2, n),
        flat(down2, n),
        flat(shared_gate2, n),
        flat(shared_up2, n),
        flat(shared_down2, n)
    ];
    let [gate_up3, down3, shared_gate3, shared_up3, shared_down3] = ports![
        flat(gate_up3, n),
        flat(down3, n),
        flat(shared_gate3, n),
        flat(shared_up3, n),
        flat(shared_down3, n)
    ];
    let [gate_up4, down4, shared_gate4, shared_up4, shared_down4] = ports![
        flat(gate_up4, n),
        flat(down4, n),
        flat(shared_gate4, n),
        flat(shared_up4, n),
        flat(shared_down4, n)
    ];
    let [gate_up5, down5, shared_gate5, shared_up5, shared_down5] = ports![
        flat(gate_up5, n),
        flat(down5, n),
        flat(shared_gate5, n),
        flat(shared_up5, n),
        flat(shared_down5, n)
    ];
    let [gate_up6, down6, shared_gate6, shared_up6, shared_down6] = ports![
        flat(gate_up6, n),
        flat(down6, n),
        flat(shared_gate6, n),
        flat(shared_up6, n),
        flat(shared_down6, n)
    ];
    let [gate_up7, down7, shared_gate7, shared_up7, shared_down7] = ports![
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
        [x, ids, gates0],
    );
    let up0: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups0],
    );
    let inner0: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate0, up0]);
    let each0: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner0, ids, down0],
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
        [x, ids, gates1],
    );
    let up1: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups1],
    );
    let inner1: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate1, up1]);
    let each1: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner1, ids, down1],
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
        [x, ids, gates2],
    );
    let up2: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups2],
    );
    let inner2: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate2, up2]);
    let each2: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner2, ids, down2],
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
        [x, ids, gates3],
    );
    let up3: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups3],
    );
    let inner3: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate3, up3]);
    let each3: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner3, ids, down3],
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
        [x, ids, gates4],
    );
    let up4: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups4],
    );
    let inner4: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate4, up4]);
    let each4: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner4, ids, down4],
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
        [x, ids, gates5],
    );
    let up5: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups5],
    );
    let inner5: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate5, up5]);
    let each5: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner5, ids, down5],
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
        [x, ids, gates6],
    );
    let up6: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups6],
    );
    let inner6: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate6, up6]);
    let each6: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner6, ids, down6],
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
        [x, ids, gates7],
    );
    let up7: [_; TOP_K * INNER] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, HIDDEN, INNER, 0, 0, EXPERTS, 1, code(F)],
        [x, ids, ups7],
    );
    let inner7: [_; TOP_K * INNER] = op("coral/gated-silu", [TOP_K * INNER, code(F)], [gate7, up7]);
    let each7: [_; TOP_K * HIDDEN] = op(
        "coral/expert-product",
        [EXPERTS, TOP_K, INNER, HIDDEN, 1, 0, EXPERTS, 1, code(F)],
        [inner7, ids, down7],
    );
    let routed_parts = list![each0, each1, each2, each3, each4, each5, each6, each7];
    let each = over(
        "coral/add",
        [TOP_K * HIDDEN, RANKS, code(F)],
        routed_parts,
        TOP_K * HIDDEN,
    );
    let routed: [_; HIDDEN] = op(
        "coral/expert-sum",
        [TOP_K, HIDDEN, code(F)],
        [weights, each],
    );
    let block_gate0: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_gate0],
    );
    let block_up0: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_up0],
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
    let block_gate1: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_gate1],
    );
    let block_up1: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_up1],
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
    let block_gate2: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_gate2],
    );
    let block_up2: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_up2],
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
    let block_gate3: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_gate3],
    );
    let block_up3: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_up3],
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
    let block_gate4: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_gate4],
    );
    let block_up4: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_up4],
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
    let block_gate5: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_gate5],
    );
    let block_up5: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_up5],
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
    let block_gate6: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_gate6],
    );
    let block_up6: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_up6],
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
    let block_gate7: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_gate7],
    );
    let block_up7: [_; SHARED] = op(
        "coral/matmul",
        [1, SHARED, HIDDEN, code(F)],
        [x, shared_up7],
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
    out = op("coral/add", [HIDDEN, TERMS, code(F)], [routed, shared]);
}

/// The rows that `pick_rows` names of the last norm's rows, which each chip has in an array of its
/// own, `x0` to `x7`: one node before, eight results of it. They are normed values that go on as
/// they are, kept once, in `k0`: a program gives a result on each chip, and what it gives on the
/// others, `k1` to `k7`, nobody may read; the head's parts on the chips, side by side; and the
/// token drawn from them, which chip 0 alone has, where it stays for the next step.
#[part]
pub fn one_picked_head_once<
    F: Format,
    const K: usize,
    const N0: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    const KEPT: usize,
    n: Live<PICKS>,
    rows: Live<ROWS>,
>(
    l: Launch,
    pick_rows: In![i32; n],
    x0: In![F; ROWS, K],
    x1: In![F; ROWS, K],
    x2: In![F; ROWS, K],
    x3: In![F; ROWS, K],
    x4: In![F; ROWS, K],
    x5: In![F; ROWS, K],
    x6: In![F; ROWS, K],
    x7: In![F; ROWS, K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    words: In![u32; n, SETTINGS],
    pos: In![i64; n],
    k0: Out![F; n, K],
    k1: Unread![F; PICKS, K],
    k2: Unread![F; PICKS, K],
    k3: Unread![F; PICKS, K],
    k4: Unread![F; PICKS, K],
    k5: Unread![F; PICKS, K],
    k6: Unread![F; PICKS, K],
    k7: Unread![F; PICKS, K],
    out0: Out![i64; n],
    beside1: Unread![i64; KEPT],
    beside2: Unread![i64; KEPT],
    beside3: Unread![i64; KEPT],
    beside4: Unread![i64; KEPT],
    beside5: Unread![i64; KEPT],
    beside6: Unread![i64; KEPT],
    beside7: Unread![i64; KEPT],
) {
    checks![RANKS == 8, VOCAB == RANKS * N0];
    items![n];
    requires![at l: picks::<n, rows>(pick_rows)];
    requires![at l: forall |j < n| 1 <= words[j][TOP_P] && words[j][TOP_P] <= ONE_BITS,
        forall |j < n| words[j][MIN_P] <= ONE_BITS,
    ];
    let row0 = port![x0[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    let row1 = port![x1[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    let row2 = port![x2[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    let row3 = port![x3[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    let row4 = port![x4[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    let row5 = port![x5[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    let row6 = port![x6[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    let row7 = port![x7[size(F) * (K * pick_rows[p] + el)][p < n, _ < 1, el < K] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    k0 = gather("coral/rms-norm", [1, K, EPS_NUM, EPS_DEN, code(F)], row0);
    let [w0] = ports![flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [row0, w0]);
    let [w1] = ports![flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [row1, w1]);
    let [w2] = ports![flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [row2, w2]);
    let [w3] = ports![flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [row3, w3]);
    let [w4] = ports![flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [row4, w4]);
    let [w5] = ports![flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [row5, w5]);
    let [w6] = ports![flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [row6, w6]);
    let [w7] = ports![flat(w7, n)];
    let p7: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [row7, w7]);
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let scores = over("coral/concat", [1], [N0; RANKS], parts, RANKS * N0);
    let [words, pos] = ports![words, pos];
    let token: [_; 1] = op("coral/sample", [VOCAB], [scores, words, pos]);
    out0 = token;
    ensures![at l:
        forall |j < PICKS| -REFUSALS <= out0[j] && out0[j] < VOCAB,
    ];
}

/// The products of the one row `x` with each chip's rows of a weight: each chip has its part of the
/// result.
#[part]
pub fn one_to_products<
    F: Format,
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    y0: Out![F; n, N0],
    y1: Out![F; n, N0],
    y2: Out![F; n, N0],
    y3: Out![F; n, N0],
    y4: Out![F; n, N0],
    y5: Out![F; n, N0],
    y6: Out![F; n, N0],
    y7: Out![F; n, N0],
) {
    checks![RANKS == 8];
    items![n];
    let [x] = ports![x];
    let [w0] = ports![flat(w0, n)];
    y0 = op("coral/matmul", [1, N0, K, code(F)], [x, w0]);
    let [w1] = ports![flat(w1, n)];
    y1 = op("coral/matmul", [1, N0, K, code(F)], [x, w1]);
    let [w2] = ports![flat(w2, n)];
    y2 = op("coral/matmul", [1, N0, K, code(F)], [x, w2]);
    let [w3] = ports![flat(w3, n)];
    y3 = op("coral/matmul", [1, N0, K, code(F)], [x, w3]);
    let [w4] = ports![flat(w4, n)];
    y4 = op("coral/matmul", [1, N0, K, code(F)], [x, w4]);
    let [w5] = ports![flat(w5, n)];
    y5 = op("coral/matmul", [1, N0, K, code(F)], [x, w5]);
    let [w6] = ports![flat(w6, n)];
    y6 = op("coral/matmul", [1, N0, K, code(F)], [x, w6]);
    let [w7] = ports![flat(w7, n)];
    y7 = op("coral/matmul", [1, N0, K, code(F)], [x, w7]);
}

/// The products of each chip's part of a row with its columns of a weight, and their sum, once.
#[part]
pub fn products_to_one<
    F: Format,
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, K],
    x1: In![F; n, K],
    x2: In![F; n, K],
    x3: In![F; n, K],
    x4: In![F; n, K],
    x5: In![F; n, K],
    x6: In![F; n, K],
    x7: In![F; n, K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    y: Out![F; n, N0],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x0, w0]);
    let [x1, w1] = ports![x1, flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x1, w1]);
    let [x2, w2] = ports![x2, flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x2, w2]);
    let [x3, w3] = ports![x3, flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x3, w3]);
    let [x4, w4] = ports![x4, flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x4, w4]);
    let [x5, w5] = ports![x5, flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x5, w5]);
    let [x6, w6] = ports![x6, flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x6, w6]);
    let [x7, w7] = ports![x7, flat(w7, n)];
    let p7: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x7, w7]);
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let sum = over("coral/add", [N0, RANKS, code(F)], parts, N0);
    y = sum;
}

/// The router of the one row `x`, whose scores each chip has a part of, side by side; and the
/// choice of the row's experts with their shares, made once and there once. `SCORES` is the word of
/// the scores' format in the products: 0 is bf16, 1 is f32.
#[part]
pub fn one_routes<
    F: Format,
    const K: usize,
    const N0: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const SCORES: usize,
    const NORMALIZED: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    weights: Out![f32; n, TOP_K],
    ids0: Out![i32; n, TOP_K],
    ids1: Out![i32; n, TOP_K],
    ids2: Out![i32; n, TOP_K],
    ids3: Out![i32; n, TOP_K],
    ids4: Out![i32; n, TOP_K],
    ids5: Out![i32; n, TOP_K],
    ids6: Out![i32; n, TOP_K],
    ids7: Out![i32; n, TOP_K],
) {
    checks![RANKS == 8, EXPERTS == RANKS * N0];
    items![n];
    let [x] = ports![x];
    let [w0] = ports![flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x, w0]);
    let [w1] = ports![flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x, w1]);
    let [w2] = ports![flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x, w2]);
    let [w3] = ports![flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x, w3]);
    let [w4] = ports![flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x, w4]);
    let [w5] = ports![flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x, w5]);
    let [w6] = ports![flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x, w6]);
    let [w7] = ports![flat(w7, n)];
    let p7: [_; N0] = op("coral/matmul", [1, N0, K, SCORES], [x, w7]);
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let row = over("coral/concat", [1], [N0; RANKS], parts, RANKS * N0);
    let chosen: [_; TOP_K] = op("coral/expert-choice", [EXPERTS, TOP_K, 0, 1, 1], [row]);
    let shares: [_; TOP_K] = op(
        "coral/expert-weights",
        [EXPERTS, TOP_K, 0, NORMALIZED, 1, 1, code(f32)],
        [row, chosen],
    );
    weights = shares;
    ids0 = chosen;
    ids1 = chosen;
    ids2 = chosen;
    ids3 = chosen;
    ids4 = chosen;
    ids5 = chosen;
    ids6 = chosen;
    ids7 = chosen;
    ensures![at l:
        forall |e < ROWS * TOP_K| 0 <= ids0[e] && ids0[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids0[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids1[e] && ids1[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids1[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids2[e] && ids2[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids2[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids3[e] && ids3[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids3[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids4[e] && ids4[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids4[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids5[e] && ids5[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids5[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids6[e] && ids6[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids6[t][c],
        forall |e < ROWS * TOP_K| 0 <= ids7[e] && ids7[e] < EXPERTS,
        distinct |t < ROWS, c < TOP_K| EXPERTS * t + ids7[t][c],
    ];
}

/// The head of the one row `x`, whose parts on the chips stand side by side, and the token drawn
/// from them, which chip 0 alone has, where it stays for the next step. Each other chip runs the
/// same text, so it gives an array back too, of which nothing is said.
#[part]
pub fn one_head_once<
    F: Format,
    const K: usize,
    const N0: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    const KEPT: usize,
    n: Live<PICKS>,
>(
    l: Launch,
    x: In![F; n, K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    words: In![u32; n, SETTINGS],
    pos: In![i64; n],
    out0: Out![i64; n],
    beside1: Unread![i64; KEPT],
    beside2: Unread![i64; KEPT],
    beside3: Unread![i64; KEPT],
    beside4: Unread![i64; KEPT],
    beside5: Unread![i64; KEPT],
    beside6: Unread![i64; KEPT],
    beside7: Unread![i64; KEPT],
) {
    checks![RANKS == 8, VOCAB == RANKS * N0];
    items![n];
    requires![at l: forall |j < n| 1 <= words[j][TOP_P] && words[j][TOP_P] <= ONE_BITS,
        forall |j < n| words[j][MIN_P] <= ONE_BITS,
    ];
    let [x] = ports![x];
    let [w0] = ports![flat(w0, n)];
    let p0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x, w0]);
    let [w1] = ports![flat(w1, n)];
    let p1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x, w1]);
    let [w2] = ports![flat(w2, n)];
    let p2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x, w2]);
    let [w3] = ports![flat(w3, n)];
    let p3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x, w3]);
    let [w4] = ports![flat(w4, n)];
    let p4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x, w4]);
    let [w5] = ports![flat(w5, n)];
    let p5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x, w5]);
    let [w6] = ports![flat(w6, n)];
    let p6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x, w6]);
    let [w7] = ports![flat(w7, n)];
    let p7: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x, w7]);
    let parts = list![p0, p1, p2, p3, p4, p5, p6, p7];
    let row = over("coral/concat", [1], [N0; RANKS], parts, RANKS * N0);
    let [words, pos] = ports![words, pos];
    let token: [_; 1] = op("coral/sample", [VOCAB], [row, words, pos]);
    out0 = token;
    ensures![at l:
        forall |j < PICKS| -REFUSALS <= out0[j] && out0[j] < VOCAB,
    ];
}

/// The last sum and the norm behind it, for a program that hands the rows to another one: the norm
/// is one node, and each chip gives it in an array of its own. The sum is stored nowhere.
#[part]
pub fn last_norm<
    F: Format,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    a: In![F; n, WIDTH],
    b: In![F; n, WIDTH],
    w: In![F; WIDTH],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [a, b, w] = ports![a, b, flat(w, n)];
    let sum: [_; WIDTH] = op("coral/add", [WIDTH, TERMS, code(F)], [a, b]);
    let normed: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [sum, w],
    );
    y0 = normed;
    y1 = normed;
    y2 = normed;
    y3 = normed;
    y4 = normed;
    y5 = normed;
    y6 = normed;
    y7 = normed;
}
