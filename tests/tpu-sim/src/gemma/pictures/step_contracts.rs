//! The contracts that the small Gemma has with pictures alone: those of the mesh
//! (`std/kernels/tpu/src/contracts/ranks/{pictures,gemma,dense}.rs`) with small numbers, over the
//! same parts. All others are the text's ([`super::super::contracts`]).
use super::super::programs::{ATTEND_SLID, KEEP, KEEP_SLID};
use super::super::{SLID, WHOLE};
use super::programs::PROJECTIONS_16_64;
use super::steps::{
    ATTEND_GROUP, ATTEND_GROUP_SLID, EMBED_AUXILIARY, EMBED_NONE_AUXILIARY, GREEDY, HEAD,
    PICKED_GREEDY, PICKED_HEAD,
};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_tpu::contracts::ranks::dense::picked_heads_plus_one;
use coral_kernel_tpu::contracts::ranks::parts::windowed::{attends_slid, keeps_slid};
use coral_kernel_tpu::contracts::ranks::parts::heads::heads_sampled;
use coral_kernel_tpu::contracts::ranks::parts::pictures::{
    attends_group, embeds_auxiliary, embeds_none_auxiliary, picture_projections_kept,
};
use coral_kernel_tpu::pools::PairedKv;

/// The scaled row of each token, where no token of the step stands for a picture's row.
#[kernel_contract(
    { build: each EMBED_NONE_AUXILIARY, VOCAB: 256, WIDTH: 64, NUM: 8, DEN: 1, AUXILIARY: 4, on: MESH },
)]
pub fn all_embeds_none_auxiliary<
    const VOCAB: usize,
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    const AUXILIARY: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: embeds_none_auxiliary::Buffers<bf16, VOCAB, WIDTH, NUM, DEN, AUXILIARY, rows>,
) {
    built(build {
        VOCAB,
        WIDTH,
        NUM,
        DEN,
        AUXILIARY,
    });
    let l = launch(
        [1],
        build {
            tok: &io.tok,
            table0: &flat(io.table0, ROWS),
            table1: &flat(io.table1, ROWS),
            table2: &flat(io.table2, ROWS),
            table3: &flat(io.table3, ROWS),
            table4: &flat(io.table4, ROWS),
            table5: &flat(io.table5, ROWS),
            table6: &flat(io.table6, ROWS),
            table7: &flat(io.table7, ROWS),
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
    embeds_none_auxiliary(l, io);
    in_ranges![];
}

/// The scaled row of each token, or the row of the kept picture that it stands for.
#[kernel_contract(
    { build: each EMBED_AUXILIARY, VOCAB: 256, WIDTH: 64, NUM: 8, DEN: 1, AUXILIARY: 4, UNITS: 1, on: MESH },
)]
pub fn all_embeds_auxiliary<
    const VOCAB: usize,
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    const AUXILIARY: usize,
    const UNITS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: embeds_auxiliary::Buffers<bf16, VOCAB, WIDTH, NUM, DEN, AUXILIARY, UNITS, rows>,
) {
    built(build {
        VOCAB,
        WIDTH,
        NUM,
        DEN,
        AUXILIARY,
        UNITS,
    });
    let l = launch(
        [1],
        build {
            at: &io.at,
            table0: &flat(io.table0, ROWS),
            table1: &flat(io.table1, ROWS),
            table2: &flat(io.table2, ROWS),
            table3: &flat(io.table3, ROWS),
            table4: &flat(io.table4, ROWS),
            table5: &flat(io.table5, ROWS),
            table6: &flat(io.table6, ROWS),
            table7: &flat(io.table7, ROWS),
            kept0: &io.kept0,
            kept1: &io.kept1,
            kept2: &io.kept2,
            kept3: &io.kept3,
            kept4: &io.kept4,
            kept5: &io.kept5,
            kept6: &io.kept6,
            kept7: &io.kept7,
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
    embeds_auxiliary(l, io);
    in_ranges![];
}

/// The store of a layer with a window, and of one without in a step with a picture.
#[kernel_contract(
    { build: each KEEP_SLID, S: SLID, HIDDEN: 64, on: MESH },
    { build: each KEEP, S: WHOLE, HIDDEN: 64, on: MESH },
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

/// The attention with a window of a step without a picture, in a graph whose operator masks none.
#[kernel_contract(
    { build: each ATTEND_SLID, S: SLID, WINDOW: 16, SEEN: 0, DIVISOR: 10, on: MESH },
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

/// The attention over the whole text in a step with a picture, whose rows see all of them.
#[kernel_contract(
    { build: each ATTEND_GROUP, S: WHOLE, WINDOW: 128, SPAN: 128, GROUP: 4, DIVISOR: 10, on: MESH },
)]
pub fn all_attend_group<
    const S: PairedKv,
    const WINDOW: usize,
    const SPAN: usize,
    const GROUP: usize,
    const DIVISOR: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: attends_group::Buffers<
        bf16,
        S,
        WINDOW,
        SPAN,
        GROUP,
        DIVISOR,
        tokens,
        requests,
        pages,
        slots,
    >,
) {
    masked![none];
    checks![WINDOW == S.MAX_LEN, SPAN == S.MAX_LEN];
    built(build {
        HEADS: S.HEADS,
        KV_HEADS: S.KV_HEADS,
        HEAD: S.HEAD,
        PAGE: S.PAGE,
        PAGES,
        TABLE_ROW: S.TABLE_ROW,
        REQUESTS: REQS,
        GROUP,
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
            high: &io.high,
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
    attends_group(l, io);
}

/// The same with the window of 16 positions: a picture's row sees the last 16 up to its own, and
/// the rest of its picture.
#[kernel_contract(
    { build: each ATTEND_GROUP_SLID, S: SLID, WINDOW: 16, SPAN: 19, GROUP: 4, DIVISOR: 10, on: MESH },
)]
pub fn all_attend_group_slid<
    const S: PairedKv,
    const WINDOW: usize,
    const SPAN: usize,
    const GROUP: usize,
    const DIVISOR: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: attends_group::Buffers<
        bf16,
        S,
        WINDOW,
        SPAN,
        GROUP,
        DIVISOR,
        tokens,
        requests,
        pages,
        slots,
    >,
) {
    masked![none];
    checks![SPAN + 1 == WINDOW + GROUP];
    built(build {
        HEADS: S.HEADS,
        KV_HEADS: S.KV_HEADS,
        HEAD: S.HEAD,
        PAGE: S.PAGE,
        PAGES,
        TABLE_ROW: S.TABLE_ROW,
        REQUESTS: REQS,
        WINDOW,
        SPAN,
        GROUP,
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
            high: &io.high,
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
    attends_group(l, io);
}

/// The encoder's last operator, into the store of the kept picture.
#[kernel_contract(
    { build: each PROJECTIONS_16_64, PLACES: 4, K: 16, N0: 64, UNITS: 1, on: MESH },
)]
pub fn all_picture_projections_kept<
    const PLACES: usize,
    const K: usize,
    const N0: usize,
    const UNITS: usize,
    rows: Live<ROWS>,
    unit: Param,
    build: Each<ROWS>,
>(
    io: picture_projections_kept::Buffers<bf16, PLACES, K, N0, UNITS, rows, unit>,
) {
    built(build { PLACES, K, N: N0 });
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
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            y0: io.y0,
            y1: io.y1,
            y2: io.y2,
            y3: io.y3,
            y4: io.y4,
            y5: io.y5,
            y6: io.y6,
            y7: io.y7,
        },
    );
    requires![ROWS == 1];
    picture_projections_kept(l, io);
    in_ranges![];
}

/// The head with the sampler over picked rows, whose tokens every rank has.
#[kernel_contract(
    { build: each PICKED_HEAD, K: 64, N0: 32, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
)]
pub fn all_picked_heads_plus_one<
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
    io: picked_heads_plus_one::Buffers<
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
    picked_heads_plus_one(l, io);
    in_ranges![];
}

/// The head for a step in which every row gives a token and nobody draws.
#[kernel_contract(
    { build: each GREEDY, K: 64, N0: 32, VOCAB: 256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
)]
pub fn all_heads_greedy_unfed<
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
    requires![at l: forall |j < emitted| io.words[j][0] <= 0];
    heads_sampled(l, io);
    in_ranges![];
}

/// The same over picked rows.
#[kernel_contract(
    { build: each PICKED_GREEDY, K: 64, N0: 32, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
)]
pub fn all_picked_heads_greedy_unfed_plus_one<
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
    io: picked_heads_plus_one::Buffers<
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
    requires![at l: forall |j < picks| io.words[j][0] <= 0];
    picked_heads_plus_one(l, io);
    in_ranges![];
}

/// The same where every row gives a token.
#[kernel_contract(
    { build: each HEAD, K: 64, N0: 32, VOCAB: 256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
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
