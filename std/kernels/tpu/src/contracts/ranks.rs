//! **The contracts over all eight ranks of a plan, each rank with a chip of its own**: one unit,
//! one launch, the ranks' ports, nodes and results side by side. To the declaration all of them lie
//! on the one device; whose each buffer is says its name, which ends in the rank, and the catalog
//! reads it there ([`crate::catalog`]). A name without a number is a table that the host alone
//! writes and that all ranks have once.
//!
//! **Why no text here says `ranks = N`**, as those of several GPUs do: that form is of one launch a
//! GPU, and asks that each fact stands at a launch of the rank that it speaks of (`spoken_at_home`
//! of `coral-plan-contract-builders`). The mesh has one launch for all chips. So the eight slots of
//! a name are written out, and to its declaration each contract has one rank.
pub mod coded;
pub mod experts;
pub mod parts;
pub mod picture;
pub mod picture_cut;
pub mod recurrent;
pub mod latent;
pub mod attention;
pub mod dense;
pub mod windowed;
pub mod pictures;
pub mod v4_attention;
pub mod v4_entries;
pub mod v4_rows;
pub mod v4_search;
pub mod v4_stores;

use crate::binaries::ranks::{
    ADDS_4096, ANGLES_64, EMBEDS_4096, NORMS_4096, PRODUCTS_4096_128, PRODUCTS_4096_1792,
    PRODUCTS_4096_512, PRODUCTS_SUMMED_1792_4096, PRODUCTS_SUMMED_512_4096,
};
use crate::binaries::ranks::{
    ATTENDS_4_1, GATES_1792, KEEPS_1, HEADS_SAMPLED_128256, PICKED_HEADS_SAMPLED_128256,
    TURNS_1_128, TURNS_4_128,
};
use crate::binaries::ranks::latent::{
    ADDS_2048, EMBEDS_2048_102400, GATES_1368, HEADS_SAMPLED_102400, NORMS_2048,
    PICKED_HEADS_SAMPLED_102400, PRODUCTS_2048_1368, PRODUCTS_2048_384, PRODUCTS_2048_576,
    PRODUCTS_SUMMED_1368_2048, PRODUCTS_SUMMED_256_2048,
};
use crate::binaries::ranks::width_5376::{
    ADDS_5376, FEEDS_262208, HEADS_GREEDY_262208, HEADS_ONCE_262208, HEADS_SAMPLED_262208, KEEPS_2,
    PRODUCTS_5376_256, PRODUCTS_5376_2688, PRODUCTS_5376_512, PRODUCTS_SUMMED_2688_5376,
    PRODUCTS_SUMMED_512_5376, TURNS_2_128,
};
use crate::binaries::ranks::pictures_5376::KEEPS_2_BY_PICTURES;
use crate::pools::{paired, PairedKv, HEADS_4_2, SLOTS_4_2, MAX_LEN, MAX_SLOTS, PAGE};
use crate::binaries::dealt::FEEDS as DEALT_FEEDS;
use crate::binaries::v6e::{
    FEEDS as V6E_FEEDS, EMBEDS as V6E_EMBEDS, ANGLES_64 as V6E_ANGLES_64,
    NORMS_4096 as V6E_NORMS_4096, ADDS_4096 as V6E_ADDS_4096,
    PRODUCTS_4096_512 as V6E_PRODUCTS_4096_512, PRODUCTS_4096_128 as V6E_PRODUCTS_4096_128,
    PRODUCTS_4096_1792 as V6E_PRODUCTS_4096_1792,
    PRODUCTS_SUMMED_1792_4096 as V6E_PRODUCTS_SUMMED_1792_4096,
    PRODUCTS_SUMMED_512_4096 as V6E_PRODUCTS_SUMMED_512_4096, TURNS_4_128 as V6E_TURNS_4_128,
    TURNS_1_128 as V6E_TURNS_1_128, GATES_1792 as V6E_GATES_1792, KEEPS_1 as V6E_KEEPS_1,
    HEADS_GREEDY as V6E_HEADS_GREEDY, HEADS_ONCE as V6E_HEADS_ONCE,
    PICKED_HEADS_GREEDY_OF_512 as V6E_PICKED_HEADS_GREEDY_OF_512,
    PICKED_HEADS_GREEDY_OF_1024 as V6E_PICKED_HEADS_GREEDY_OF_1024,
    PICKED_HEADS_GREEDY_OF_2048 as V6E_PICKED_HEADS_GREEDY_OF_2048,
    PICKED_HEADS_ONCE_OF_512 as V6E_PICKED_HEADS_ONCE_OF_512,
    PICKED_HEADS_ONCE_OF_1024 as V6E_PICKED_HEADS_ONCE_OF_1024,
    PICKED_HEADS_ONCE_OF_2048 as V6E_PICKED_HEADS_ONCE_OF_2048, ATTENDS_4_1 as V6E_ATTENDS_4_1,
    ATTENDS_OF_FEW as V6E_ATTENDS_OF_FEW,
};
use crate::binaries::ranks::{v4_fed, v4_rows as v4_sizes};
use crate::binaries::width_2048::{
    ADDS_2048 as W2048_ADDS_2048, ANGLES_32 as W2048_ANGLES_32, EMBEDS as W2048_EMBEDS,
    FEEDS as W2048_FEEDS, HEADS_GREEDY as W2048_HEADS_GREEDY, HEADS_ONCE as W2048_HEADS_ONCE,
    PRODUCTS_2048_1024 as W2048_PRODUCTS_2048_1024, PRODUCTS_2048_4 as W2048_PRODUCTS_2048_4,
    PRODUCTS_2048_512 as W2048_PRODUCTS_2048_512, PRODUCTS_2048_8192 as W2048_PRODUCTS_2048_8192,
    PRODUCTS_4096_2048 as W2048_PRODUCTS_4096_2048,
    PRODUCTS_SUMMED_512_2048 as W2048_PRODUCTS_SUMMED_512_2048,
};
use crate::pools::{v4, v6e};
use coral_kernel_contract_forms::kernel_contract;
use parts::heads::{heads_once, picked_heads_once};
use parts::embeds_fed;
use parts::heads::{gates, heads_sampled, picked_heads_sampled, turns};
use parts::pages::{attends, keeps};
use parts::{adds, angles_of_rows, embeds, feeds_once, norms, products, products_summed};

/// A rank's pool of a layer of Llama 3.1 8B: 4 query heads, 1 key and value head.
pub const HEADS_4_1: PairedKv = paired(4, 1, 128, PAGE, MAX_LEN, MAX_SLOTS);

/// The same with the pages and lists of the form for chips with 32 GB.
pub const HEADS_4_1_V6E: PairedKv = v6e::HEADS_4_1;

/// The picks of a step that the next one may read, one for each request.
pub const V6E_KEPT: usize = v6e::REQUESTS;

/// A product cut by its inputs, with the sum of its parts.
#[kernel_contract(
    { build: each PRODUCTS_SUMMED_1792_4096, K: 1792, N0: 4096, RANKS: 8, on: MESH },
    { build: each PRODUCTS_SUMMED_512_4096, K: 512, N0: 4096, RANKS: 8, on: MESH },
    { build: each W2048_PRODUCTS_SUMMED_512_2048, K: 512, N0: 2048, RANKS: 8, on: MESH },
    { build: each V6E_PRODUCTS_SUMMED_1792_4096, K: 1792, N0: 4096, RANKS: 8, on: MESH },
    { build: each V6E_PRODUCTS_SUMMED_512_4096, K: 512, N0: 4096, RANKS: 8, on: MESH },
    { build: each PRODUCTS_SUMMED_512_5376, K: 512, N0: 5376, RANKS: 8, on: MESH },
    { build: each PRODUCTS_SUMMED_2688_5376, K: 2688, N0: 5376, RANKS: 8, on: MESH },
    { build: each PRODUCTS_SUMMED_256_2048, K: 256, N0: 2048, RANKS: 8, on: MESH },
    { build: each PRODUCTS_SUMMED_1368_2048, K: 1368, N0: 2048, RANKS: 8, on: MESH },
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

/// A product cut by its outputs, whose parts the ranks keep: q, k and v, gate and up.
#[kernel_contract(
    { build: each PRODUCTS_4096_512, K: 4096, N0: 512, RANKS: 8, on: MESH },
    { build: each PRODUCTS_4096_128, K: 4096, N0: 128, RANKS: 8, on: MESH },
    { build: each PRODUCTS_4096_1792, K: 4096, N0: 1792, RANKS: 8, on: MESH },
    { build: each W2048_PRODUCTS_2048_8192, K: 2048, N0: 8192, RANKS: 8, on: MESH },
    { build: each W2048_PRODUCTS_2048_512, K: 2048, N0: 512, RANKS: 8, on: MESH },
    { build: each W2048_PRODUCTS_4096_2048, K: 4096, N0: 2048, RANKS: 8, on: MESH },
    { build: each W2048_PRODUCTS_2048_1024, K: 2048, N0: 1024, RANKS: 8, on: MESH },
    { build: each W2048_PRODUCTS_2048_4, K: 2048, N0: 4, RANKS: 8, on: MESH },
    { build: each V6E_PRODUCTS_4096_512, K: 4096, N0: 512, RANKS: 8, on: MESH },
    { build: each V6E_PRODUCTS_4096_128, K: 4096, N0: 128, RANKS: 8, on: MESH },
    { build: each V6E_PRODUCTS_4096_1792, K: 4096, N0: 1792, RANKS: 8, on: MESH },
    { build: each PRODUCTS_5376_512, K: 5376, N0: 512, RANKS: 8, on: MESH },
    { build: each PRODUCTS_5376_256, K: 5376, N0: 256, RANKS: 8, on: MESH },
    { build: each PRODUCTS_5376_2688, K: 5376, N0: 2688, RANKS: 8, on: MESH },
    { build: each PRODUCTS_2048_384, K: 2048, N0: 384, RANKS: 8, on: MESH },
    { build: each PRODUCTS_2048_576, K: 2048, N0: 576, RANKS: 8, on: MESH },
    { build: each PRODUCTS_2048_1368, K: 2048, N0: 1368, RANKS: 8, on: MESH },
    { build: each v4_sizes::PRODUCTS_4096_64, K: 4096, N0: 64, RANKS: 8, on: MESH },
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

/// The embedding.
#[kernel_contract(
    { build: each EMBEDS_4096, VOCAB: 128_256, WIDTH: 4096, RANKS: 8, on: MESH },
    { build: each EMBEDS_2048_102400, VOCAB: 102_400, WIDTH: 2048, RANKS: 8, on: MESH },
)]
pub fn all_embeds<
    const VOCAB: usize,
    const WIDTH: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: embeds::Buffers<bf16, VOCAB, WIDTH, RANKS, rows>,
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
    { build: each ANGLES_64, TABLE_ROWS: 131_072, HALF: 64, TIMES: 2, RANKS: 8, on: MESH },
    { build: each W2048_ANGLES_32, TABLE_ROWS: 262_144, HALF: 32, TIMES: 2, RANKS: 8, on: MESH },
    { build: each V6E_ANGLES_64, TABLE_ROWS: 131_072, HALF: 64, TIMES: 2, RANKS: 8, on: MESH },
)]
pub fn all_angles<
    const TABLE_ROWS: usize,
    const HALF: usize,
    const TIMES: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: angles_of_rows::Buffers<bf16, TABLE_ROWS, HALF, TIMES, RANKS, rows>,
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
    { build: each NORMS_4096, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 100_000, RANKS: 8, on: MESH },
    { build: each V6E_NORMS_4096, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 100_000, RANKS: 8, on: MESH },
    { build: each NORMS_2048, WIDTH: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, RANKS: 8, on: MESH },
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
    { build: each ADDS_4096, WIDTH: 4096, TERMS: 2, RANKS: 8, on: MESH },
    { build: each W2048_ADDS_2048, WIDTH: 2048, TERMS: 2, RANKS: 8, on: MESH },
    { build: each V6E_ADDS_4096, WIDTH: 4096, TERMS: 2, RANKS: 8, on: MESH },
    { build: each ADDS_5376, WIDTH: 5376, TERMS: 2, RANKS: 8, on: MESH },
    { build: each ADDS_2048, WIDTH: 2048, TERMS: 2, RANKS: 8, on: MESH },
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

/// The rotary turn of the queries, or of the keys.
#[kernel_contract(
    { build: each TURNS_4_128, HEADS: 4, HEAD: 128, on: MESH },
    { build: each TURNS_1_128, HEADS: 1, HEAD: 128, on: MESH },
    { build: each V6E_TURNS_4_128, HEADS: 4, HEAD: 128, on: MESH },
    { build: each V6E_TURNS_1_128, HEADS: 1, HEAD: 128, on: MESH },
    { build: each TURNS_2_128, HEADS: 2, HEAD: 128, on: MESH },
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
    { build: each GATES_1792, WIDTH: 1792, on: MESH },
    { build: each V6E_GATES_1792, WIDTH: 1792, on: MESH },
    { build: each GATES_1368, WIDTH: 1368, on: MESH },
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
    { build: each KEEPS_1, S: HEADS_4_1, HIDDEN: 4096, on: MESH },
    { build: each V6E_KEEPS_1, S: HEADS_4_1_V6E, HIDDEN: 4096, on: MESH },
    { build: each KEEPS_2, S: HEADS_4_2, HIDDEN: 5376, on: MESH },
    { build: each KEEPS_2_BY_PICTURES, S: HEADS_4_2, HIDDEN: 5376, on: MESH },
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
    { build: each ATTENDS_4_1, S: HEADS_4_1, on: MESH },
    { build: each V6E_ATTENDS_4_1, S: HEADS_4_1_V6E, on: MESH },
    { build: each V6E_ATTENDS_OF_FEW, S: HEADS_4_1_V6E, on: MESH },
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
    { build: each HEADS_SAMPLED_128256, K: 4096, N0: 16_032, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
    { build: each HEADS_SAMPLED_262208, K: 5376, N0: 32_776, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
    { build: each HEADS_SAMPLED_102400, K: 2048, N0: 12_800, VOCAB: 102_400, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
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
    { build: each PICKED_HEADS_SAMPLED_128256, K: 4096, N0: 16_032, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
    { build: each PICKED_HEADS_SAMPLED_102400, K: 2048, N0: 12_800, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 102_400, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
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
    { build: each V6E_FEEDS, VOCAB: 128_256, RANKS: 8, on: MESH },
    { build: each FEEDS_262208, VOCAB: 262_208, RANKS: 8, on: MESH },
    { build: each W2048_FEEDS, VOCAB: 248_320, RANKS: 8, on: MESH },
    { build: each v4_fed::FEEDS_129280, VOCAB: 129_280, RANKS: 8, on: MESH },
    { build: each DEALT_FEEDS, VOCAB: 102_400, RANKS: 8, on: MESH },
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
    { build: each V6E_EMBEDS, VOCAB: 128_256, WIDTH: 4096, RANKS: 8, on: MESH },
    { build: each W2048_EMBEDS, VOCAB: 248_320, WIDTH: 2048, RANKS: 8, on: MESH },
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
    { build: each V6E_HEADS_ONCE, K: 4096, N0: 16_032, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each HEADS_ONCE_262208, K: 5376, N0: 32_776, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each W2048_HEADS_ONCE, K: 2048, N0: 31_040, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each v4_sizes::HEADS_ONCE_129280, K: 4096, N0: 16_160, VOCAB: 129_280, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: v4::REQUESTS, on: MESH },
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

/// `all_heads_once` for a step in which nobody draws: it asks that word 0 of
/// each row's settings, the bits of the temperature, is 0. The token is that of the same operator,
/// so the first of the largest logits, and the program finds that alone.
#[kernel_contract(
    { build: each V6E_HEADS_GREEDY, K: 4096, N0: 16_032, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each HEADS_GREEDY_262208, K: 5376, N0: 32_776, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: SLOTS_4_2, on: MESH },
    { build: each W2048_HEADS_GREEDY, K: 2048, N0: 31_040, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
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

/// The same over picked rows.
#[kernel_contract(
    { build: each V6E_PICKED_HEADS_ONCE_OF_512, K: 4096, N0: 16_032, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each V6E_PICKED_HEADS_ONCE_OF_1024, K: 4096, N0: 16_032, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each V6E_PICKED_HEADS_ONCE_OF_2048, K: 4096, N0: 16_032, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each v4_sizes::PICKED_HEADS_ONCE_129280, K: 4096, N0: 16_160, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 129_280, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: v4::REQUESTS, on: MESH },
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

/// `all_picked_heads_once` for a step in which nobody draws, as
/// `all_heads_greedy` is.
#[kernel_contract(
    { build: each V6E_PICKED_HEADS_GREEDY_OF_512, K: 4096, N0: 16_032, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each V6E_PICKED_HEADS_GREEDY_OF_1024, K: 4096, N0: 16_032, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
    { build: each V6E_PICKED_HEADS_GREEDY_OF_2048, K: 4096, N0: 16_032, EPS_NUM: 1, EPS_DEN: 100_000, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, KEPT: V6E_KEPT, on: MESH },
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
