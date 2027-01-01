//! **The contracts over all ranks that only Gemma 3 27B has**, width 5,376: the embedding cut by
//! its rows, its scale, the norm of each head, the gate by GELU, and the store and the attention of
//! its two kinds of layers. What it has in common with other models are rows of the contracts of
//! [`super`] and of [`super::dense`]. A name's number is the rank that has the value.
use crate::binaries::ranks::width_5376::{
    EMBEDS_FED_BY_ROWS_5376, ATTENDS_SCALED_4_2, ATTENDS_SLID_4_2, EMBEDS_BY_ROWS_5376,
    GELU_GATES_2688, KEEPS_SLID_2, NORMS_OF_HEADS_2_128, NORMS_OF_HEADS_4_128, SCALES_5376,
};
use crate::binaries::ranks::pictures_5376::{ATTENDS_SCALED_4_2_BY_PICTURES, KEEPS_2_BY_PICTURES};
use crate::contracts::ranks::dense::norms_plus_one;
use crate::contracts::ranks::parts::windowed::{
    embeds_fed_by_rows, attends_scaled, attends_slid, embeds_by_rows, gelu_gates, keeps_slid,
    scales,
};
use crate::pools::{PairedKv, HEADS_4_2, HEADS_4_2_SLID};
use coral_kernel_contract_forms::kernel_contract;

/// The embedding, of which each rank has an eighth of the rows, and the sum of the eight parts.
#[kernel_contract(
    { build: each EMBEDS_BY_ROWS_5376, VOCAB: 262_208, HELD: 32_776, WIDTH: 5376, RANKS: 8, on: MESH },
)]
pub fn all_embeds_by_rows<
    const VOCAB: usize,
    const HELD: usize,
    const WIDTH: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: embeds_by_rows::Buffers<bf16, VOCAB, HELD, WIDTH, RANKS, rows>,
) {
    built(build { VOCAB, HELD, WIDTH });
    let l = launch(
        [1],
        build {
            tok: &io.tok,
            held0: &flat(io.held0, ROWS),
            held1: &flat(io.held1, ROWS),
            held2: &flat(io.held2, ROWS),
            held3: &flat(io.held3, ROWS),
            held4: &flat(io.held4, ROWS),
            held5: &flat(io.held5, ROWS),
            held6: &flat(io.held6, ROWS),
            held7: &flat(io.held7, ROWS),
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
    embeds_by_rows(l, io);
    in_ranges![];
}

/// The same of the token that each rank has, fed on the chips by `all_feeds_once`.
#[kernel_contract(
    { build: each EMBEDS_FED_BY_ROWS_5376, VOCAB: 262_208, HELD: 32_776, WIDTH: 5376, RANKS: 8, on: MESH },
)]
pub fn all_embeds_fed_by_rows<
    const VOCAB: usize,
    const HELD: usize,
    const WIDTH: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: embeds_fed_by_rows::Buffers<bf16, VOCAB, HELD, WIDTH, RANKS, rows>,
) {
    built(build { VOCAB, HELD, WIDTH });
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
            held0: &flat(io.held0, ROWS),
            held1: &flat(io.held1, ROWS),
            held2: &flat(io.held2, ROWS),
            held3: &flat(io.held3, ROWS),
            held4: &flat(io.held4, ROWS),
            held5: &flat(io.held5, ROWS),
            held6: &flat(io.held6, ROWS),
            held7: &flat(io.held7, ROWS),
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
    embeds_fed_by_rows(l, io);
    in_ranges![];
}

/// The scale of the embedding: the root of the width, rounded to bf16, as the model's graph has it
/// (`Gemma3Config::embed_scale`, which a test of `tests/plans` holds this row against).
#[kernel_contract(
    { build: each SCALES_5376, WIDTH: 5376, NUM: 147, DEN: 2, on: MESH },
)]
pub fn all_scales<
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: scales::Buffers<bf16, WIDTH, NUM, DEN, rows>,
) {
    built(build { WIDTH, NUM, DEN });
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
    scales(io);
    in_ranges![];
}

/// The norm by `1 + w` of each of a rank's query heads, or of its key heads, by one weight for all.
#[kernel_contract(
    { build: each NORMS_OF_HEADS_4_128, HEADS: 4, HEAD: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
    { build: each NORMS_OF_HEADS_2_128, HEADS: 2, HEAD: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn all_norms_of_heads<
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: norms_plus_one::Buffers<bf16, HEADS, HEAD, EPS_NUM, EPS_DEN, rows>,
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
    norms_plus_one(io);
    in_ranges![];
}

/// The gated activation by GELU, in its tanh form.
#[kernel_contract(
    { build: each GELU_GATES_2688, WIDTH: 2688, on: MESH },
)]
pub fn all_gelu_gates<const WIDTH: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: gelu_gates::Buffers<bf16, WIDTH, rows>,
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
    gelu_gates(io);
    in_ranges![];
}

/// The attention of a layer that sees the whole text, its scores divided by the root of 168.
#[kernel_contract(
    { build: each ATTENDS_SCALED_4_2, S: HEADS_4_2, DIVISOR: 168, on: MESH },
    { build: each ATTENDS_SCALED_4_2_BY_PICTURES, S: HEADS_4_2, DIVISOR: 168, on: MESH },
)]
pub fn all_attend_scaled<
    const S: PairedKv,
    const DIVISOR: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: attends_scaled::Buffers<bf16, S, DIVISOR, tokens, requests, pages, slots>,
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
        DIVISOR,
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
    attends_scaled(l, io);
}

/// The store of a step's keys and values for a layer with a window, whose old pages leave. The
/// second row is the store of the whole text, which a step with a picture writes so too: its
/// attention counts from the first listed page, there 0.
#[kernel_contract(
    { build: each KEEPS_SLID_2, S: HEADS_4_2_SLID, HIDDEN: 5376, on: MESH },
    { build: each KEEPS_2_BY_PICTURES, S: HEADS_4_2, HIDDEN: 5376, on: MESH },
)]
pub fn all_keep_slid<
    const S: PairedKv,
    const HIDDEN: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: keeps_slid::Buffers<bf16, S, HIDDEN, tokens, requests, pages, slots>,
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
    keeps_slid(l, io);
    in_ranges![];
}

/// The attention of a layer with a window of 1,024 positions, over the store of [`all_keep_slid`],
/// its scores divided by the root of 168. It holds for any number of rows: a step may have more of
/// one request than the window has positions.
///
/// The row with `SEEN` 0 is for a graph that gives the operator the keys of the window and masks
/// none, as that with pictures. The programs are the same.
#[kernel_contract(
    { build: each ATTENDS_SLID_4_2, S: HEADS_4_2_SLID, WINDOW: 1024, SEEN: 1024, DIVISOR: 168, on: MESH },
    { build: each ATTENDS_SLID_4_2, S: HEADS_4_2_SLID, WINDOW: 1024, SEEN: 0, DIVISOR: 168, on: MESH },
)]
pub fn all_attend_slid<
    const S: PairedKv,
    const WINDOW: usize,
    const SEEN: usize,
    const DIVISOR: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: attends_slid::Buffers<bf16, S, WINDOW, SEEN, DIVISOR, tokens, requests, pages, slots>,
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
        WINDOW,
        DIVISOR,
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
            listed: &io.listed,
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
    attends_slid(l, io);
}
