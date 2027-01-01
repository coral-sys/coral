//! **The contracts over all ranks that only a step of Gemma 3 27B with pictures has**, width 5,376:
//! the first operator, for steps with a picture and for steps without, and the attention of a step
//! with a picture over both stores. All other operators are the text's ([`super::windowed`]).
use crate::binaries::ranks::pictures_5376::{
    HEADS_GREEDY_UNFED_262208, PICKED_HEADS_GREEDY_UNFED_262208_OF_128,
    PICKED_HEADS_GREEDY_UNFED_262208_OF_256, PICKED_HEADS_GREEDY_UNFED_262208_OF_512,
    PICKED_HEADS_GREEDY_UNFED_262208_OF_1024, ATTENDS_GROUP_4_2, ATTENDS_GROUP_SLID_4_2,
    EMBEDS_AUXILIARY_5376, EMBEDS_NONE_AUXILIARY_5376,
};
use crate::binaries::ranks::picture::PICTURE_PROJECTIONS_1152_5376;
use crate::contracts::ranks::dense::picked_heads_plus_one;
use crate::contracts::ranks::parts::heads::heads_sampled;
use crate::contracts::ranks::parts::pictures::{
    picture_projections_kept, attends_group, embeds_auxiliary, embeds_none_auxiliary,
};
use crate::pools::{PairedKv, HEADS_4_2, HEADS_4_2_SLID, PLACES_5376};
use coral_kernel_contract_forms::kernel_contract;

/// The scaled row of each token, where no token of the step stands for a picture's row.
#[kernel_contract(
    { build: each EMBEDS_NONE_AUXILIARY_5376, VOCAB: 262_208, WIDTH: 5376, NUM: 147, DEN: 2, AUXILIARY: 256, on: MESH },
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

/// The scaled row of each token, or the row of a kept picture that it stands for.
#[kernel_contract(
    { build: each EMBEDS_AUXILIARY_5376, VOCAB: 262_208, WIDTH: 5376, NUM: 147, DEN: 2, AUXILIARY: 256, UNITS: PLACES_5376, on: MESH },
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

/// The attention of a layer that sees the whole text, in a step with a picture: the rows of a
/// picture see all of them.
#[kernel_contract(
    { build: each ATTENDS_GROUP_4_2, S: HEADS_4_2, WINDOW: 131_072, SPAN: 131_072, GROUP: 256, DIVISOR: 168, on: MESH },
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

/// The same of a layer with a window of 1,024 positions, over the store of
/// [`super::windowed::all_keep_slid`]: a picture's row sees the last 1,024 up to its own, and the
/// rest of its picture.
#[kernel_contract(
    { build: each ATTENDS_GROUP_SLID_4_2, S: HEADS_4_2_SLID, WINDOW: 1024, SPAN: 1279, GROUP: 256, DIVISOR: 168, on: MESH },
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

/// `all_picture_projections` into the store of the
/// kept pictures. No catalog offers it: the planner moves a buffer by the parameter itself, and the
/// encoder's plan gets this contract behind the planner, so that its launch points at the store's
/// first byte.
#[kernel_contract(
    { build: each PICTURE_PROJECTIONS_1152_5376, PLACES: 256, K: 1152, N0: 5376, UNITS: PLACES_5376, on: MESH },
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

/// The head whose token each chip gets ([`crate::contracts::ranks::all_heads_sampled`]) for a step
/// in which nobody draws: it asks that word 0 of each row's settings, the bits of the temperature,
/// is 0. The token is that of the same operator, so the first of the largest logits, and the
/// program finds that alone.
#[kernel_contract(
    { build: each HEADS_GREEDY_UNFED_262208, K: 5376, N0: 32_776, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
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

/// The same over the rows that `pick_rows` names, which each rank keeps too.
#[kernel_contract(
    { build: each PICKED_HEADS_GREEDY_UNFED_262208_OF_128, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
    { build: each PICKED_HEADS_GREEDY_UNFED_262208_OF_256, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
    { build: each PICKED_HEADS_GREEDY_UNFED_262208_OF_512, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
    { build: each PICKED_HEADS_GREEDY_UNFED_262208_OF_1024, K: 5376, N0: 32_776, EPS_NUM: 1, EPS_DEN: 1_000_000, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, RANKS: 8, on: MESH },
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
