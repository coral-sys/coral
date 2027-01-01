//! **The contracts of the small model's programs over eight ranks**, each rank with a chip of its
//! own: one unit, one launch, an operator for all of them. What a program does is a part of
//! `coral-kernel-tpu`, the served one, and the sizes are not Llama's. Nobody trusts them, and no
//! server asks this table. The second rows of each contract, and the
//! last six contracts, are those of [`twin`].
use super::{twin, MAX_LEN, MAX_SLOTS, PAGE};
use coral_plan_contract_builders::Binary;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_tpu::binaries::program;
use coral_kernel_tpu::binaries::ranks::slots;
use coral_kernel_tpu::contracts::ranks::parts::heads::{
    gates, heads_once, heads_sampled, picked_heads_once, picked_heads_sampled, turns,
};
use coral_kernel_tpu::contracts::ranks::parts::pages::{attends, keeps};
use coral_kernel_tpu::contracts::ranks::parts::{
    adds, angles_of_rows, embeds, embeds_fed, feeds_once, norms, products, products_summed,
};
use coral_kernel_tpu::pools::{paired, PairedKv};

/// A rank's pool of a layer: 4 query heads and one key and value head, of 4 numbers each.
pub const POOL: PairedKv = paired(4, 1, 4, PAGE, MAX_LEN, MAX_SLOTS);

/// The embedding.
const EMBED: &[&Binary] = &[
    &program(
        "all8_embed_v48_w128_r8_bf16",
        &[("ROWS", 8), ("VOCAB", 48), ("WIDTH", 128)],
        slots::EMBED,
    ),
    &program(
        "all8_embed_v48_w128_r32_bf16",
        &[("ROWS", 32), ("VOCAB", 48), ("WIDTH", 128)],
        slots::EMBED,
    ),
];

/// The angles.
const ANGLES: &[&Binary] = &[
    &program(
        "all8_angles_t256_h2_r8_bf16",
        &[("ROWS", 8), ("TABLE_ROWS", 256), ("HALF", 2)],
        slots::ANGLES,
    ),
    &program(
        "all8_angles_t256_h2_r32_bf16",
        &[("ROWS", 32), ("TABLE_ROWS", 256), ("HALF", 2)],
        slots::ANGLES,
    ),
];

/// The norm.
const NORM: &[&Binary] = &[
    &program(
        "all8_norm_w128_r8_bf16",
        &[
            ("ROWS", 8),
            ("WIDTH", 128),
            ("EPS_NUM", 1),
            ("EPS_DEN", 100000),
        ],
        slots::NORM,
    ),
    &program(
        "all8_norm_w128_r32_bf16",
        &[
            ("ROWS", 32),
            ("WIDTH", 128),
            ("EPS_NUM", 1),
            ("EPS_DEN", 100000),
        ],
        slots::NORM,
    ),
];

/// The sum.
const ADD: &[&Binary] = &[
    &program(
        "all8_add_w128_r8_bf16",
        &[("ROWS", 8), ("WIDTH", 128)],
        slots::ADD,
    ),
    &program(
        "all8_add_w128_r32_bf16",
        &[("ROWS", 32), ("WIDTH", 128)],
        slots::ADD,
    ),
];

/// The queries.
const PRODUCT_16: &[&Binary] = &[
    &program(
        "all8_product_k128_n16_r8_bf16",
        &[("ROWS", 8), ("K", 128), ("N", 16)],
        slots::PRODUCT,
    ),
    &program(
        "all8_product_k128_n16_r32_bf16",
        &[("ROWS", 32), ("K", 128), ("N", 16)],
        slots::PRODUCT,
    ),
];

/// The keys, and the values.
const PRODUCT_4: &[&Binary] = &[
    &program(
        "all8_product_k128_n4_r8_bf16",
        &[("ROWS", 8), ("K", 128), ("N", 4)],
        slots::PRODUCT,
    ),
    &program(
        "all8_product_k128_n4_r32_bf16",
        &[("ROWS", 32), ("K", 128), ("N", 4)],
        slots::PRODUCT,
    ),
];

/// The gate, and what it gates.
const PRODUCT_12: &[&Binary] = &[
    &program(
        "all8_product_k128_n12_r8_bf16",
        &[("ROWS", 8), ("K", 128), ("N", 12)],
        slots::PRODUCT,
    ),
    &program(
        "all8_product_k128_n12_r32_bf16",
        &[("ROWS", 32), ("K", 128), ("N", 12)],
        slots::PRODUCT,
    ),
];

/// The outputs of the attention.
const SUMMED_16: &[&Binary] = &[
    &program(
        "all8_products_summed_k16_n128_r8_bf16",
        &[("ROWS", 8), ("K", 16), ("N", 128)],
        slots::PRODUCT,
    ),
    &program(
        "all8_products_summed_k16_n128_r32_bf16",
        &[("ROWS", 32), ("K", 16), ("N", 128)],
        slots::PRODUCT,
    ),
];

/// What the MLP gives.
const SUMMED_12: &[&Binary] = &[
    &program(
        "all8_products_summed_k12_n128_r8_bf16",
        &[("ROWS", 8), ("K", 12), ("N", 128)],
        slots::PRODUCT,
    ),
    &program(
        "all8_products_summed_k12_n128_r32_bf16",
        &[("ROWS", 32), ("K", 12), ("N", 128)],
        slots::PRODUCT,
    ),
];

/// The turn of the queries.
const TURN_4: &[&Binary] = &[
    &program(
        "all8_turn_h4_d4_r8_bf16",
        &[("ROWS", 8), ("HEADS", 4), ("HEAD", 4)],
        slots::TURN,
    ),
    &program(
        "all8_turn_h4_d4_r32_bf16",
        &[("ROWS", 32), ("HEADS", 4), ("HEAD", 4)],
        slots::TURN,
    ),
];

/// The turn of the keys.
const TURN_1: &[&Binary] = &[
    &program(
        "all8_turn_h1_d4_r8_bf16",
        &[("ROWS", 8), ("HEADS", 1), ("HEAD", 4)],
        slots::TURN,
    ),
    &program(
        "all8_turn_h1_d4_r32_bf16",
        &[("ROWS", 32), ("HEADS", 1), ("HEAD", 4)],
        slots::TURN,
    ),
];

/// The activation.
const GATE: &[&Binary] = &[
    &program(
        "all8_gate_w12_r8_bf16",
        &[("ROWS", 8), ("WIDTH", 12)],
        slots::GATE,
    ),
    &program(
        "all8_gate_w12_r32_bf16",
        &[("ROWS", 32), ("WIDTH", 12)],
        slots::GATE,
    ),
];

/// The store of keys and values.
const KEEP: &[&Binary] = &[
    &program(
        "all8_keep_g1_d4_c4_p64_r8_bf16",
        &[
            ("ROWS", 8),
            ("KV_HEADS", 1),
            ("HEAD", 4),
            ("PAGE", 4),
            ("PAGES", 64),
        ],
        slots::KEEP,
    ),
    &program(
        "all8_keep_g1_d4_c4_p64_r32_bf16",
        &[
            ("ROWS", 32),
            ("KV_HEADS", 1),
            ("HEAD", 4),
            ("PAGE", 4),
            ("PAGES", 64),
        ],
        slots::KEEP,
    ),
];

/// The attention.
const ATTEND: &[&Binary] = &[
    &program(
        "all8_attend_h4_g1_d4_c4_p64_m16_q8_r8_bf16",
        &[
            ("ROWS", 8),
            ("HEADS", 4),
            ("KV_HEADS", 1),
            ("HEAD", 4),
            ("PAGE", 4),
            ("PAGES", 64),
            ("TABLE_ROW", 16),
            ("REQUESTS", 8),
        ],
        slots::ATTEND,
    ),
    &program(
        "all8_attend_h4_g1_d4_c4_p64_m16_q8_r32_bf16",
        &[
            ("ROWS", 32),
            ("HEADS", 4),
            ("KV_HEADS", 1),
            ("HEAD", 4),
            ("PAGE", 4),
            ("PAGES", 64),
            ("TABLE_ROW", 16),
            ("REQUESTS", 8),
        ],
        slots::ATTEND,
    ),
];

/// The head with the sampler.
const HEAD_6: &[&Binary] = &[&program(
    "all8_heads_sampled_k128_n6_r8_bf16",
    &[("ROWS", 8), ("K", 128), ("N", 6)],
    slots::HEAD,
)];

/// The same over the rows that give a token.
const PICKED_HEAD_6: &[&Binary] = &[&program(
    "all8_picked_heads_sampled_k128_n6_of32_r8_bf16",
    &[("ROWS", 8), ("K", 128), ("N", 6), ("OF_ROWS", 32)],
    slots::PICKED_HEAD,
)];

/// Every program.
pub const PROGRAMS: &[&[&Binary]] = &[
    EMBED,
    ANGLES,
    NORM,
    ADD,
    PRODUCT_16,
    PRODUCT_4,
    PRODUCT_12,
    SUMMED_16,
    SUMMED_12,
    HEAD_6,
    TURN_4,
    TURN_1,
    GATE,
    KEEP,
    ATTEND,
    PICKED_HEAD_6,
];

/// The embedding, of which each rank has the table.
#[kernel_contract(
    { build: each EMBED, VOCAB: 48, WIDTH: 128, RANKS: 8, on: MESH },
)]
pub fn all_embeds<
    const VOCAB: usize,
    const WIDTH: usize,
    const RANKS: usize,
    tokens: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: embeds::Buffers<bf16, VOCAB, WIDTH, RANKS, tokens>,
) {
    built(build { VOCAB, WIDTH });
    let l = launch(
        [1],
        build {
            tok: &io.tok,
            table0: &io.table0,
            table1: &io.table1,
            table2: &io.table2,
            table3: &io.table3,
            table4: &io.table4,
            table5: &io.table5,
            table6: &io.table6,
            table7: &io.table7,
            out0: &mut io.out0,
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    embeds(l, io);
    in_ranges![];
}

/// The cosines and sines of a step's positions.
#[kernel_contract(
    { build: each ANGLES, TABLE_ROWS: 256, HALF: 2, TIMES: 2, RANKS: 8, on: MESH },
    { build: each twin::ANGLES, TABLE_ROWS: 256, HALF: 2, TIMES: 2, RANKS: 8, on: MESH },
)]
pub fn all_angles<
    const TABLE_ROWS: usize,
    const HALF: usize,
    const TIMES: usize,
    const RANKS: usize,
    tokens: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: angles_of_rows::Buffers<bf16, TABLE_ROWS, HALF, TIMES, RANKS, tokens>,
) {
    built(build { TABLE_ROWS, HALF });
    let l = launch(
        [1],
        build {
            pos: &io.pos,
            table0: &io.table0,
            table1: &io.table1,
            table2: &io.table2,
            table3: &io.table3,
            table4: &io.table4,
            table5: &io.table5,
            table6: &io.table6,
            table7: &io.table7,
            cos0: &mut io.cos0,
            cos1: &mut io.cos1,
            cos2: &mut io.cos2,
            cos3: &mut io.cos3,
            cos4: &mut io.cos4,
            cos5: &mut io.cos5,
            cos6: &mut io.cos6,
            cos7: &mut io.cos7,
            sin0: &mut io.sin0,
            sin1: &mut io.sin1,
            sin2: &mut io.sin2,
            sin3: &mut io.sin3,
            sin4: &mut io.sin4,
            sin5: &mut io.sin5,
            sin6: &mut io.sin6,
            sin7: &mut io.sin7,
        },
    );
    angles_of_rows(l, io);
    in_ranges![];
}

/// The RMS norm.
#[kernel_contract(
    { build: each NORM, WIDTH: 128, EPS_NUM: 1, EPS_DEN: 100_000, RANKS: 8, on: MESH },
    { build: each twin::NORM, WIDTH: 128, EPS_NUM: 1, EPS_DEN: 100_000, RANKS: 8, on: MESH },
)]
pub fn all_norms<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: norms::Buffers<bf16, WIDTH, EPS_NUM, EPS_DEN, RANKS, rows>,
) {
    built(build {
        WIDTH,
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
    norms(io);
    in_ranges![];
}

/// The sum with a layer's input.
#[kernel_contract(
    { build: each ADD, WIDTH: 128, TERMS: 2, RANKS: 8, on: MESH },
    { build: each twin::ADD, WIDTH: 128, TERMS: 2, RANKS: 8, on: MESH },
)]
pub fn all_adds<
    const WIDTH: usize,
    const TERMS: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: adds::Buffers<bf16, WIDTH, TERMS, RANKS, rows>,
) {
    built(build { WIDTH });
    launch(
        [1],
        build {
            a0: &io.a0,
            a1: &io.a1,
            a2: &io.a2,
            a3: &io.a3,
            a4: &io.a4,
            a5: &io.a5,
            a6: &io.a6,
            a7: &io.a7,
            b0: &io.b0,
            b1: &io.b1,
            b2: &io.b2,
            b3: &io.b3,
            b4: &io.b4,
            b5: &io.b5,
            b6: &io.b6,
            b7: &io.b7,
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
    adds(io);
    in_ranges![];
}

/// A product cut by its outputs, whose parts the ranks keep: q; k and v; gate and up.
#[kernel_contract(
    { build: each PRODUCT_16, K: 128, N0: 16, RANKS: 8, on: MESH },
    { build: each PRODUCT_4, K: 128, N0: 4, RANKS: 8, on: MESH },
    { build: each PRODUCT_12, K: 128, N0: 12, RANKS: 8, on: MESH },
    { build: each twin::PRODUCT_16, K: 128, N0: 16, RANKS: 8, on: MESH },
    { build: each twin::PRODUCT_4, K: 128, N0: 4, RANKS: 8, on: MESH },
    { build: each twin::PRODUCT_12, K: 128, N0: 12, RANKS: 8, on: MESH },
)]
pub fn all_products<
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: products::Buffers<bf16, K, N0, RANKS, rows>,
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
    products(io);
    in_ranges![];
}

/// A product cut by its inputs, with the sum of its parts: o and down.
#[kernel_contract(
    { build: each SUMMED_16, K: 16, N0: 128, RANKS: 8, on: MESH },
    { build: each SUMMED_12, K: 12, N0: 128, RANKS: 8, on: MESH },
    { build: each twin::SUMMED_16, K: 16, N0: 128, RANKS: 8, on: MESH },
    { build: each twin::SUMMED_12, K: 12, N0: 128, RANKS: 8, on: MESH },
)]
pub fn all_products_summed<
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: products_summed::Buffers<bf16, K, N0, RANKS, rows>,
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
    products_summed(io);
    in_ranges![];
}

/// The rotary turn of the queries, or of the keys.
#[kernel_contract(
    { build: each TURN_4, HEADS: 4, HEAD: 4, on: MESH },
    { build: each TURN_1, HEADS: 1, HEAD: 4, on: MESH },
    { build: each twin::TURN_4, HEADS: 4, HEAD: 4, on: MESH },
    { build: each twin::TURN_1, HEADS: 1, HEAD: 4, on: MESH },
)]
pub fn all_turn<const HEADS: usize, const HEAD: usize, tokens: Live<ROWS>, build: Each<ROWS>>(
    io: turns::Buffers<bf16, HEADS, HEAD, tokens>,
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
    turns(io);
    in_ranges![];
}

/// The gated activation.
#[kernel_contract(
    { build: each GATE, WIDTH: 12, on: MESH },
    { build: each twin::GATE, WIDTH: 12, on: MESH },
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

/// The store of a step's keys and values.
#[kernel_contract(
    { build: each KEEP, S: POOL, HIDDEN: 128, on: MESH },
    { build: each twin::KEEP, S: twin::POOL, HIDDEN: 128, on: MESH },
)]
pub fn all_keep<
    const S: PairedKv,
    const HIDDEN: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: keeps::Buffers<bf16, S, HIDDEN, tokens, requests, pages, slots>,
) {
    built(build {
        KV_HEADS: S.KV_HEADS,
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
    keeps(l, io);
    in_ranges![];
}

/// The attention over pages.
#[kernel_contract(
    { build: each ATTEND, S: POOL, on: MESH },
    { build: each twin::ATTEND, S: twin::POOL, on: MESH },
    { build: each twin::ATTEND_OF_FEW, S: twin::POOL, on: MESH },
)]
pub fn all_attend<
    const S: PairedKv,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: attends::Buffers<bf16, S, tokens, requests, pages, slots>,
) {
    masked![none];
    built(build {
        HEADS: S.HEADS,
        KV_HEADS: S.KV_HEADS,
        HEAD: S.HEAD,
        PAGE: S.PAGE,
        PAGES,
        TABLE_ROW: S.TABLE_ROW,
        REQUESTS: REQS,
    });
    let l = launch(
        [1],
        build {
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
            out0: &mut io.out0,
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    in_ranges![];
    attends(l, io);
}

/// The head with the sampler, where every row gives a token.
#[kernel_contract(
    { build: each HEAD_6, K: 128, N0: 6, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
)]
pub fn all_heads_sampled<
    const K: usize,
    const N0: usize,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const RANKS: usize,
    emitted: Live<PICKS>,
    build: Each<PICKS>,
>(
    io: heads_sampled::Buffers<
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
        emitted,
    >,
) {
    built(build { K, N: N0 });
    let l = launch(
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
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    heads_sampled(l, io);
    in_ranges![];
}

/// The head with the sampler over the rows that `pick_rows` names, which each rank keeps too.
#[kernel_contract(
    { build: each PICKED_HEAD_6, K: 128, N0: 6, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
)]
pub fn all_picked_heads_sampled<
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
    picks: Live<PICKS>,
    tokens: Live<ROWS>,
    build: Each<PICKS>,
>(
    io: picked_heads_sampled::Buffers<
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
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    picked_heads_sampled(l, io);
    in_ranges![];
}

/// The token of each row: the host's, or that of an earlier step out of the kept picks.
#[kernel_contract(
    { build: each twin::FEED, VOCAB: 48, RANKS: 8, on: MESH },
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

/// The embedding of the token that each rank has.
#[kernel_contract(
    { build: each twin::EMBED, VOCAB: 48, WIDTH: 128, RANKS: 8, on: MESH },
)]
pub fn all_embeds_fed<
    const VOCAB: usize,
    const WIDTH: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: embeds_fed::Buffers<bf16, VOCAB, WIDTH, RANKS, rows>,
) {
    built(build { VOCAB, WIDTH });
    let l = launch(
        [1],
        build {
            tok0: &io.tok0,
            tok1: &io.tok1,
            tok2: &io.tok2,
            tok3: &io.tok3,
            tok4: &io.tok4,
            tok5: &io.tok5,
            tok6: &io.tok6,
            tok7: &io.tok7,
            table0: &io.table0,
            table1: &io.table1,
            table2: &io.table2,
            table3: &io.table3,
            table4: &io.table4,
            table5: &io.table5,
            table6: &io.table6,
            table7: &io.table7,
            out0: &mut io.out0,
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    embeds_fed(l, io);
    in_ranges![];
}

/// The head with the sampler, whose tokens chip 0 has, where every row gives one.
#[kernel_contract(
    { build: each twin::HEAD_6, K: 128, N0: 6, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: twin::KEPT, on: MESH },
)]
pub fn all_heads_once<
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
    io: heads_once::Buffers<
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
    heads_once(l, io);
    in_ranges![];
}

/// The same over picked rows.
#[kernel_contract(
    { build: each twin::PICKED_HEAD_6, K: 128, N0: 6, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: twin::KEPT, on: MESH },
    { build: each twin::PICKED_HEAD_6_OF_1024, K: 128, N0: 6, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: twin::KEPT, on: MESH },
    { build: each twin::PICKED_HEAD_6_OF_2048, K: 128, N0: 6, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: twin::KEPT, on: MESH },
)]
pub fn all_picked_heads_once<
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
    io: picked_heads_once::Buffers<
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
    picked_heads_once(l, io);
    in_ranges![];
}

/// [`all_heads_once`](mod@all_heads_once) for a step in which nobody draws, as the served one is.
#[kernel_contract(
    { build: each twin::GREEDY_6, K: 128, N0: 6, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: twin::KEPT, on: MESH },
)]
pub fn all_heads_greedy<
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
    io: heads_once::Buffers<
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
    heads_once(l, io);
    in_ranges![];
}

/// The same over picked rows, for a step in which nobody draws.
#[kernel_contract(
    { build: each twin::PICKED_GREEDY_6, K: 128, N0: 6, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: twin::KEPT, on: MESH },
    { build: each twin::PICKED_GREEDY_6_OF_1024, K: 128, N0: 6, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: twin::KEPT, on: MESH },
    { build: each twin::PICKED_GREEDY_6_OF_2048, K: 128, N0: 6, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 48, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: twin::KEPT, on: MESH },
)]
pub fn all_picked_heads_greedy<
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
    io: picked_heads_once::Buffers<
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
    picked_heads_once(l, io);
    in_ranges![];
}
