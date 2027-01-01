//! **The contracts of the small DeepSeek's programs, its pages dealt to eight chips**: one unit and
//! one launch for all chips. Each is the text of the served contract, with rows of small widths in
//! the place of its own; a script wrote the file from them. What all chips need is one value with
//! whole weights; a chip has 2 of the 16 scores of the router, 2 inner numbers of each expert, 4 of
//! the shared block, 5 of the dense one, and an eighth of the pages. Nobody trusts them, and no
//! server asks this table.
use super::programs::{
    ADDS, ANGLES, ATTENDS, ATTENDS_OF_FEW, EMBEDS, EXPERTS_SHARED_16_3, HEADS, HEADS_GREEDY,
    LAST_NORMS, LATENTS_IN, NORMS, PICKED_HEADS_GREEDY_OF_1024, PICKED_HEADS_GREEDY_OF_2048,
    PICKED_HEADS_GREEDY_OF_512, PICKED_HEADS_ONCE_OF_1024, PICKED_HEADS_ONCE_OF_2048,
    PICKED_HEADS_ONCE_OF_512, PRODUCTS_20, PRODUCTS_32, PRODUCTS_96, PRODUCTS_CUT_5,
    PRODUCTS_SUMMED_5, ROUTES_16_3, FEEDS, GATES_5,
};
use super::{MAX_LEN, PAGE, PAGES as HELD_PAGES, REQUESTS};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::latent::{attend_latent, cell_byte, PagedLatent};
use coral_kernel_contract_parts::product::times_one_weight;
use coral_kernel_contract_parts::row::{rms_norm, sum_of_two_terms};
use coral_kernel_contract_parts::table::lookup;
use coral_kernel_tpu::contracts::dealt::parts::{
    angles_once, last_norm, latent_kept, one_head_once, one_picked_head_once,
    one_routed_and_shared, one_routes, one_to_products, products_to_one,
};
use coral_kernel_tpu::contracts::ranks::parts::feeds_once;
use coral_kernel_tpu::contracts::ranks::parts::heads::gates;

/// The chips, and the bytes of the pages that one of them has.
pub const PARTS: usize = 8;
const PART_BYTES: usize = HELD_PAGES / PARTS * POOL.PAGE_BYTES;

/// The one pool of a layer: a position has a latent of 16 numbers, the 4 of its key that turn, and
/// 4 that are left free. A head has 2 numbers that stay and 4 that turn, and gives 2. The gain is
/// that of the published configuration, whose `rope_scaling` the small one has.
pub const POOL: PagedLatent = PagedLatent {
    HEADS: 16,
    NOPE: 2,
    ROPE: 4,
    LATENT: 16,
    VALUE: 2,
    CELL: 24,
    GAIN_NUM: 1_419_538_855_528_081,
    GAIN_DEN: 1 << 50,
    PAGE,
    PAGE_BYTES: PAGE * 24 * 2,
    MAX_LEN,
    TABLE_ROW: MAX_LEN / PAGE,
    MAX_SLOTS: REQUESTS,
    MAX_PAGES: HELD_PAGES,
};

/// The token of each row: the host's, or that of an earlier step out of the kept picks.
#[kernel_contract(
    { build: each FEEDS, VOCAB: 48, RANKS: 8, on: MESH },
)]
pub fn all_feeds_once<
    const VOCAB: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    prev: Live<KEPT>,
    build: Each<ROWS>,
>(
    io: feeds_once::Buffers<VOCAB, RANKS, rows, prev>,
) {
    built(build { VOCAB, KEPT });
    let l = launch(
        [1],
        build {
            leaf: &io.leaf,
            last0: &io.last0,
            last1: &io.beside1,
            last2: &io.beside2,
            last3: &io.beside3,
            last4: &io.beside4,
            last5: &io.beside5,
            last6: &io.beside6,
            last7: &io.beside7,
            has: &io.has,
            src: &io.src,
            tok0: &mut io.tok0,
            tok1: &mut io.tok1,
            tok2: &mut io.tok2,
            tok3: &mut io.tok3,
            tok4: &mut io.tok4,
            tok5: &mut io.tok5,
            tok6: &mut io.tok6,
            tok7: &mut io.tok7,
        },
    );
    feeds_once(l, io);
    in_ranges![];
}

/// The gated activation.
#[kernel_contract(
    { build: each GATES_5, WIDTH: 5, on: MESH },
)]
pub fn all_gate<const WIDTH: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: gates::Buffers<bf16, WIDTH, rows>,
) {
    built(build { WIDTH });
    launch(
        [1],
        build {
            gate0: &io.gate0,
            gate1: &io.gate1,
            gate2: &io.gate2,
            gate3: &io.gate3,
            gate4: &io.gate4,
            gate5: &io.gate5,
            gate6: &io.gate6,
            gate7: &io.gate7,
            up0: &io.up0,
            up1: &io.up1,
            up2: &io.up2,
            up3: &io.up3,
            up4: &io.up4,
            up5: &io.up5,
            up6: &io.up6,
            up7: &io.up7,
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
    gates(io);
    in_ranges![];
}

/// The row of the table that each token names.
#[kernel_contract(
    { build: each EMBEDS, VOCAB: 48, WIDTH: 32, on: MESH },
)]
pub fn dealt_embed<const VOCAB: usize, const WIDTH: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: lookup::Buffers<bf16, VOCAB, WIDTH, rows>,
) {
    built(build { VOCAB, WIDTH });
    let l = launch(
        [1],
        build {
            tok: &io.tok,
            table: &io.table,
            out: &mut io.out,
        },
    );
    lookup(l, io);
    in_ranges![];
}

/// The RMS norm of a row.
#[kernel_contract(
    { build: each NORMS, WIDTH: 32, EPS_NUM: 1, EPS_DEN: 100, on: MESH },
)]
pub fn dealt_norm<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: rms_norm::Buffers<bf16, WIDTH, EPS_NUM, EPS_DEN, rows>,
) {
    built(build {
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [1],
        build {
            x: &io.x,
            w: &flat(io.w, ROWS),
            y: &mut io.y,
        },
    );
    rms_norm(io);
    in_ranges![];
}

/// The sum of two rows.
#[kernel_contract(
    { build: each ADDS, WIDTH: 32, TERMS: 2, on: MESH },
)]
pub fn dealt_add<const WIDTH: usize, const TERMS: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: sum_of_two_terms::Buffers<bf16, WIDTH, TERMS, rows>,
) {
    built(build { WIDTH });
    launch(
        [1],
        build {
            a: &io.a,
            b: &io.b,
            y: &mut io.y,
        },
    );
    sum_of_two_terms(io);
    in_ranges![];
}

/// A product that no chip has a part of: the queries, the latent with the key's part, and the
/// output of the attention.
#[kernel_contract(
    { build: each PRODUCTS_96, K: 32, N0: 96, on: MESH },
    { build: each PRODUCTS_20, K: 32, N0: 20, on: MESH },
    { build: each PRODUCTS_32, K: 32, N0: 32, on: MESH },
)]
pub fn dealt_product<const K: usize, const N0: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: times_one_weight::Buffers<bf16, K, N0, rows>,
) {
    built(build { K, N: N0 });
    let l = launch(
        [1],
        build {
            x: io.x,
            w: io.w,
            y: io.d,
        },
    );
    times_one_weight(l, io);
}

/// The cosines and the sines of each row's position, out of the table.
#[kernel_contract(
    { build: each ANGLES, TABLE_ROWS: MAX_LEN, HALF: 2, on: MESH },
)]
pub fn dealt_angles<
    const TABLE_ROWS: usize,
    const HALF: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: angles_once::Buffers<f32, TABLE_ROWS, HALF, rows>,
) {
    built(build { TABLE_ROWS, HALF });
    let l = launch(
        [1],
        build {
            pos: &io.pos,
            table: &io.table,
            cos: &mut io.cos,
            sin: &mut io.sin,
        },
    );
    angles_once(l, io);
    in_ranges![];
}

/// The norm of the latent, the turns of the queries and of the key by the row's angles, and the
/// store of the latent and the turned key. `PART` are the bytes of a chip's pages.
#[kernel_contract(
    { build: each LATENTS_IN, S: POOL, PAIR: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, PART: PART_BYTES, CHIPS: PARTS, on: MESH },
)]
pub fn dealt_latent_in<
    const S: PagedLatent,
    const PAIR: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const PART: usize,
    const CHIPS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: latent_kept::Buffers<bf16, S, PAIR, EPS_NUM, EPS_DEN, tokens, requests, pages, slots>,
) {
    checks![
        CHIPS == 8,
        CHIPS * PART == PAGES * S.PAGE_BYTES,
        PAGES == S.MAX_PAGES
    ];
    built(build {
        HEADS: S.HEADS,
        NOPE: S.NOPE,
        ROPE: S.ROPE,
        LATENT: S.LATENT,
        CELL: S.CELL,
        PAGE: S.PAGE,
        PAGES,
        EPS_NUM,
        EPS_DEN,
    });
    let l = launch(
        [1],
        build {
            q: &io.q,
            kv: &io.kv,
            w: &flat(io.w, ROWS),
            cos: &io.cos,
            sin: &io.sin,
            pool0: io.pool + 0 * PART,
            pool1: io.pool + 1 * PART,
            pool2: io.pool + 2 * PART,
            pool3: io.pool + 3 * PART,
            pool4: io.pool + 4 * PART,
            pool5: io.pool + 5 * PART,
            pool6: io.pool + 6 * PART,
            pool7: io.pool + 7 * PART,
            slots: &io.slots,
            out: &mut io.out,
        },
    );
    latent_kept(l, io);
    in_ranges![];
}

/// The attention over latents, all heads over the one pool. Of what it loads two things count for
/// nothing: the free room behind the latent and the key of each position, and the positions behind
/// a row's own.
#[kernel_contract(
    { build: each ATTENDS, S: POOL, PART: PART_BYTES, CHIPS: PARTS, on: MESH },
    { build: each ATTENDS_OF_FEW, S: POOL, PART: PART_BYTES, CHIPS: PARTS, on: MESH },
)]
pub fn dealt_attend<
    const S: PagedLatent,
    const PART: usize,
    const CHIPS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: attend_latent::Buffers<bf16, S, tokens, requests, pages, slots>,
) {
    checks![
        CHIPS == 8,
        CHIPS * PART == PAGES * S.PAGE_BYTES,
        PAGES == S.MAX_PAGES,
        S.LATENT + S.ROPE <= S.CELL,
        S.PAGE * S.CELL * size(bf16) <= S.PAGE_BYTES
    ];
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.pool[cell_byte(bf16, S, io.table, r, p, i, el)][r < requests, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.LATENT + S.ROPE <= el && S.PAGE * p < io.lens[r],
        io.pool[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.CELL, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1] && last(t, r) < j && S.PAGE * p < io.lens[r],
    ];
    built(build {
        HEADS: S.HEADS,
        NOPE: S.NOPE,
        ROPE: S.ROPE,
        LATENT: S.LATENT,
        VALUE: S.VALUE,
        CELL: S.CELL,
        PAGE: S.PAGE,
        PAGES,
        TABLE_ROW: S.TABLE_ROW,
        REQUESTS: REQS,
    });
    let l = launch(
        [1],
        build {
            q: &io.q,
            w: &flat(io.w, ROWS),
            pool0: io.pool + 0 * PART,
            pool1: io.pool + 1 * PART,
            pool2: io.pool + 2 * PART,
            pool3: io.pool + 3 * PART,
            pool4: io.pool + 4 * PART,
            pool5: io.pool + 5 * PART,
            pool6: io.pool + 6 * PART,
            pool7: io.pool + 7 * PART,
            table: &io.table,
            lens: &io.lens,
            starts: &io.starts,
            out: &mut io.out,
        },
    );
    in_ranges![];
    attend_latent([l], [l], [l], io);
}

/// The experts of each row and the shared block, each chip with its inner numbers, from one row to
/// one.
#[kernel_contract(
    { build: each EXPERTS_SHARED_16_3, EXPERTS: 16, TOP_K: 3, HIDDEN: 32, INNER: 2, SHARED: 4, TERMS: 2, RANKS: 8, on: MESH },
)]
pub fn dealt_experts<
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const SHARED: usize,
    const TERMS: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: one_routed_and_shared::Buffers<
        bf16,
        EXPERTS,
        TOP_K,
        HIDDEN,
        INNER,
        SHARED,
        TERMS,
        RANKS,
        rows,
    >,
) {
    built(build {
        EXPERTS,
        TOP_K,
        HIDDEN,
        INNER,
        SHARED,
    });
    let l = launch(
        [1],
        build {
            x: &io.x,
            ids: &io.ids,
            weights: &io.weights,
            gate_up0: &flat(io.gate_up0, ROWS),
            gate_up1: &flat(io.gate_up1, ROWS),
            gate_up2: &flat(io.gate_up2, ROWS),
            gate_up3: &flat(io.gate_up3, ROWS),
            gate_up4: &flat(io.gate_up4, ROWS),
            gate_up5: &flat(io.gate_up5, ROWS),
            gate_up6: &flat(io.gate_up6, ROWS),
            gate_up7: &flat(io.gate_up7, ROWS),
            down0: &flat(io.down0, ROWS),
            down1: &flat(io.down1, ROWS),
            down2: &flat(io.down2, ROWS),
            down3: &flat(io.down3, ROWS),
            down4: &flat(io.down4, ROWS),
            down5: &flat(io.down5, ROWS),
            down6: &flat(io.down6, ROWS),
            down7: &flat(io.down7, ROWS),
            shared_gate0: &flat(io.shared_gate0, ROWS),
            shared_gate1: &flat(io.shared_gate1, ROWS),
            shared_gate2: &flat(io.shared_gate2, ROWS),
            shared_gate3: &flat(io.shared_gate3, ROWS),
            shared_gate4: &flat(io.shared_gate4, ROWS),
            shared_gate5: &flat(io.shared_gate5, ROWS),
            shared_gate6: &flat(io.shared_gate6, ROWS),
            shared_gate7: &flat(io.shared_gate7, ROWS),
            shared_up0: &flat(io.shared_up0, ROWS),
            shared_up1: &flat(io.shared_up1, ROWS),
            shared_up2: &flat(io.shared_up2, ROWS),
            shared_up3: &flat(io.shared_up3, ROWS),
            shared_up4: &flat(io.shared_up4, ROWS),
            shared_up5: &flat(io.shared_up5, ROWS),
            shared_up6: &flat(io.shared_up6, ROWS),
            shared_up7: &flat(io.shared_up7, ROWS),
            shared_down0: &flat(io.shared_down0, ROWS),
            shared_down1: &flat(io.shared_down1, ROWS),
            shared_down2: &flat(io.shared_down2, ROWS),
            shared_down3: &flat(io.shared_down3, ROWS),
            shared_down4: &flat(io.shared_down4, ROWS),
            shared_down5: &flat(io.shared_down5, ROWS),
            shared_down6: &flat(io.shared_down6, ROWS),
            shared_down7: &flat(io.shared_down7, ROWS),
            out: &mut io.out,
        },
    );
    in_ranges![];
    one_routed_and_shared(l, io);
}

/// The head with the sampler, whose tokens chip 0 has, over the rows that `pick_rows` names, which
/// are kept too.
#[kernel_contract(
    { build: each PICKED_HEADS_ONCE_OF_512, K: 32, N0: 6, EPS_NUM: 1, EPS_DEN: 100, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: REQUESTS, on: MESH },
    { build: each PICKED_HEADS_ONCE_OF_1024, K: 32, N0: 6, EPS_NUM: 1, EPS_DEN: 100, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: REQUESTS, on: MESH },
    { build: each PICKED_HEADS_ONCE_OF_2048, K: 32, N0: 6, EPS_NUM: 1, EPS_DEN: 100, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: REQUESTS, on: MESH },
)]
pub fn dealt_picked_head<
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
    picks: Live<PICKS>,
    tokens: Live<ROWS>,
    build: Each<PICKS>,
>(
    io: one_picked_head_once::Buffers<
        bf16,
        K,
        N0,
        EPS_NUM,
        EPS_DEN,
        VOCAB,
        SETTINGS,
        TOP_P,
        MIN_P,
        ONE_BITS,
        REFUSALS,
        RANKS,
        KEPT,
        picks,
        tokens,
    >,
) {
    built(build {
        K,
        N: N0,
        OF_ROWS: ROWS,
    });
    let l = launch(
        [1],
        build {
            pick_rows: &io.pick_rows,
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, PICKS),
            w1: &flat(io.w1, PICKS),
            w2: &flat(io.w2, PICKS),
            w3: &flat(io.w3, PICKS),
            w4: &flat(io.w4, PICKS),
            w5: &flat(io.w5, PICKS),
            w6: &flat(io.w6, PICKS),
            w7: &flat(io.w7, PICKS),
            words: &io.words,
            pos: &io.pos,
            k0: &mut io.k0,
            k1: &mut io.k1,
            k2: &mut io.k2,
            k3: &mut io.k3,
            k4: &mut io.k4,
            k5: &mut io.k5,
            k6: &mut io.k6,
            k7: &mut io.k7,
            out0: &mut io.out0,
            out1: &mut io.beside1,
            out2: &mut io.beside2,
            out3: &mut io.beside3,
            out4: &mut io.beside4,
            out5: &mut io.beside5,
            out6: &mut io.beside6,
            out7: &mut io.beside7,
        },
    );
    one_picked_head_once(l, io);
    in_ranges![];
}

/// [`dealt_picked_head`](mod@dealt_picked_head) for a step in which nobody draws, as
/// [`dealt_head_greedy`](mod@dealt_head_greedy) is.
#[kernel_contract(
    { build: each PICKED_HEADS_GREEDY_OF_512, K: 32, N0: 6, EPS_NUM: 1, EPS_DEN: 100, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: REQUESTS, on: MESH },
    { build: each PICKED_HEADS_GREEDY_OF_1024, K: 32, N0: 6, EPS_NUM: 1, EPS_DEN: 100, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: REQUESTS, on: MESH },
    { build: each PICKED_HEADS_GREEDY_OF_2048, K: 32, N0: 6, EPS_NUM: 1, EPS_DEN: 100, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: REQUESTS, on: MESH },
)]
pub fn dealt_picked_head_greedy<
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
    picks: Live<PICKS>,
    tokens: Live<ROWS>,
    build: Each<PICKS>,
>(
    io: one_picked_head_once::Buffers<
        bf16,
        K,
        N0,
        EPS_NUM,
        EPS_DEN,
        VOCAB,
        SETTINGS,
        TOP_P,
        MIN_P,
        ONE_BITS,
        REFUSALS,
        RANKS,
        KEPT,
        picks,
        tokens,
    >,
) {
    built(build {
        K,
        N: N0,
        OF_ROWS: ROWS,
    });
    let l = launch(
        [1],
        build {
            pick_rows: &io.pick_rows,
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, PICKS),
            w1: &flat(io.w1, PICKS),
            w2: &flat(io.w2, PICKS),
            w3: &flat(io.w3, PICKS),
            w4: &flat(io.w4, PICKS),
            w5: &flat(io.w5, PICKS),
            w6: &flat(io.w6, PICKS),
            w7: &flat(io.w7, PICKS),
            words: &io.words,
            pos: &io.pos,
            k0: &mut io.k0,
            k1: &mut io.k1,
            k2: &mut io.k2,
            k3: &mut io.k3,
            k4: &mut io.k4,
            k5: &mut io.k5,
            k6: &mut io.k6,
            k7: &mut io.k7,
            out0: &mut io.out0,
            out1: &mut io.beside1,
            out2: &mut io.beside2,
            out3: &mut io.beside3,
            out4: &mut io.beside4,
            out5: &mut io.beside5,
            out6: &mut io.beside6,
            out7: &mut io.beside7,
        },
    );
    requires![at l: forall |j < picks| io.words[j][0] <= 0];
    one_picked_head_once(l, io);
    in_ranges![];
}

/// The gate or the up of the dense layer, a chip's inner numbers on each.
#[kernel_contract(
    { build: each PRODUCTS_CUT_5, K: 32, N0: 5, RANKS: 8, on: MESH },
)]
pub fn dealt_products<
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: one_to_products::Buffers<bf16, K, N0, RANKS, rows>,
) {
    built(build { K, N: N0 });
    launch(
        [1],
        build {
            x: &io.x,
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
    one_to_products(io);
    in_ranges![];
}

/// The last product of the dense layer, cut by its inputs, with the sum over the chips once.
#[kernel_contract(
    { build: each PRODUCTS_SUMMED_5, K: 5, N0: 32, RANKS: 8, on: MESH },
)]
pub fn dealt_products_summed<
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: products_to_one::Buffers<bf16, K, N0, RANKS, rows>,
) {
    built(build { K, N: N0 });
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
            y: &mut io.y,
        },
    );
    products_to_one(io);
    in_ranges![];
}

/// The router's scores in f32 and the choice of each row's experts, once.
#[kernel_contract(
    { build: each ROUTES_16_3, K: 32, N0: 2, EXPERTS: 16, TOP_K: 3, SCORES: 1, NORMALIZED: 0, RANKS: 8, on: MESH },
)]
pub fn dealt_routes<
    const K: usize,
    const N0: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const SCORES: usize,
    const NORMALIZED: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: one_routes::Buffers<bf16, K, N0, EXPERTS, TOP_K, SCORES, NORMALIZED, RANKS, rows>,
) {
    built(build { K, N: N0, TOP_K });
    let l = launch(
        [1],
        build {
            x: &io.x,
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            weights: &mut io.weights,
            ids0: &mut io.ids0,
            ids1: &mut io.ids1,
            ids2: &mut io.ids2,
            ids3: &mut io.ids3,
            ids4: &mut io.ids4,
            ids5: &mut io.ids5,
            ids6: &mut io.ids6,
            ids7: &mut io.ids7,
        },
    );
    in_ranges![];
    one_routes(l, io);
}

/// The head with the sampler, whose tokens chip 0 has, where every row gives one.
#[kernel_contract(
    { build: each HEADS, K: 32, N0: 6, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: REQUESTS, on: MESH },
)]
pub fn dealt_head<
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
    emitted: Live<PICKS>,
    build: Each<PICKS>,
>(
    io: one_head_once::Buffers<
        bf16,
        K,
        N0,
        VOCAB,
        SETTINGS,
        TOP_P,
        MIN_P,
        ONE_BITS,
        REFUSALS,
        RANKS,
        KEPT,
        emitted,
    >,
) {
    built(build { K, N: N0 });
    let l = launch(
        [1],
        build {
            x: &io.x,
            w0: &flat(io.w0, PICKS),
            w1: &flat(io.w1, PICKS),
            w2: &flat(io.w2, PICKS),
            w3: &flat(io.w3, PICKS),
            w4: &flat(io.w4, PICKS),
            w5: &flat(io.w5, PICKS),
            w6: &flat(io.w6, PICKS),
            w7: &flat(io.w7, PICKS),
            words: &io.words,
            pos: &io.pos,
            out0: &mut io.out0,
            out1: &mut io.beside1,
            out2: &mut io.beside2,
            out3: &mut io.beside3,
            out4: &mut io.beside4,
            out5: &mut io.beside5,
            out6: &mut io.beside6,
            out7: &mut io.beside7,
        },
    );
    one_head_once(l, io);
    in_ranges![];
}

/// [`dealt_head`](mod@dealt_head) for a step in which nobody draws: it asks that word 0 of each
/// row's settings, the bits of the temperature, is 0. The token is that of the same operator, so
/// the first of the largest logits, and the program finds that alone.
#[kernel_contract(
    { build: each HEADS_GREEDY, K: 32, N0: 6, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: REQUESTS, on: MESH },
)]
pub fn dealt_head_greedy<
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
    emitted: Live<PICKS>,
    build: Each<PICKS>,
>(
    io: one_head_once::Buffers<
        bf16,
        K,
        N0,
        VOCAB,
        SETTINGS,
        TOP_P,
        MIN_P,
        ONE_BITS,
        REFUSALS,
        RANKS,
        KEPT,
        emitted,
    >,
) {
    built(build { K, N: N0 });
    let l = launch(
        [1],
        build {
            x: &io.x,
            w0: &flat(io.w0, PICKS),
            w1: &flat(io.w1, PICKS),
            w2: &flat(io.w2, PICKS),
            w3: &flat(io.w3, PICKS),
            w4: &flat(io.w4, PICKS),
            w5: &flat(io.w5, PICKS),
            w6: &flat(io.w6, PICKS),
            w7: &flat(io.w7, PICKS),
            words: &io.words,
            pos: &io.pos,
            out0: &mut io.out0,
            out1: &mut io.beside1,
            out2: &mut io.beside2,
            out3: &mut io.beside3,
            out4: &mut io.beside4,
            out5: &mut io.beside5,
            out6: &mut io.beside6,
            out7: &mut io.beside7,
        },
    );
    requires![at l: forall |j < emitted| io.words[j][0] <= 0];
    one_head_once(l, io);
    in_ranges![];
}

/// The last sum and norm of a step whose head is a program of its own: the rows that go to it, one
/// array a chip.
#[kernel_contract(
    { build: each LAST_NORMS, WIDTH: 32, TERMS: 2, EPS_NUM: 1, EPS_DEN: 100, RANKS: 8, on: MESH },
)]
pub fn dealt_last_norm<
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: last_norm::Buffers<bf16, WIDTH, TERMS, EPS_NUM, EPS_DEN, RANKS, rows>,
) {
    built(build {
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [1],
        build {
            a: &io.a,
            b: &io.b,
            w: &flat(io.w, ROWS),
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
    last_norm(io);
    in_ranges![];
}
