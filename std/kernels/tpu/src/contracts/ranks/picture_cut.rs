//! **The contracts of the picture's encoder of Gemma 3 27B cut by its patches**, over all ranks:
//! each of eight has 512 of the 4,096. What goes patch by patch alone has a row for 512 patches in
//! [`super::picture`]; here is what is made once for all ranks, or read by all of them.
use crate::binaries::ranks::picture::{
    PICTURE_ATTENDS_ROWS_16_72, PICTURE_BIASES_JOINED_1152, PICTURE_LAYER_NORMS_JOINED_1152,
    PICTURE_PATCHES_CUT,
};
use crate::contracts::ranks::parts::picture_cut::{
    picture_attends_rows, picture_biases_joined, picture_layer_norms_joined, picture_patches_cut,
};
use coral_kernel_contract_forms::kernel_contract;

/// The patches of a picture, made by rank 0 for all, and each rank's own 512.
#[kernel_contract(
    { build: each PICTURE_PATCHES_CUT, CHANNELS: 3, GRID: 64, PATCH: 14, UP: 2, LESS: 255, PARTS: 255, RANKS: 8, PLACES: 512, K: 588, on: MESH },
)]
pub fn all_picture_patches_cut<
    const CHANNELS: usize,
    const GRID: usize,
    const PATCH: usize,
    const UP: usize,
    const LESS: usize,
    const PARTS: usize,
    const RANKS: usize,
    const PLACES: usize,
    const K: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_patches_cut::Buffers<
        bf16,
        CHANNELS,
        GRID,
        PATCH,
        UP,
        LESS,
        PARTS,
        RANKS,
        PLACES,
        K,
        rows,
    >,
) {
    built(build {
        CHANNELS,
        GRID,
        PATCH,
        UP,
        LESS,
        PARTS,
        PLACES,
        K,
    });
    launch(
        [1],
        build {
            picture: &io.picture,
            all0: &mut io.all0,
            all1: &mut io.all1,
            all2: &mut io.all2,
            all3: &mut io.all3,
            all4: &mut io.all4,
            all5: &mut io.all5,
            all6: &mut io.all6,
            all7: &mut io.all7,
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
    picture_patches_cut(io);
    in_ranges![];
}

/// The keys, or the values: a product with its bias, each rank's own patches and those of all.
#[kernel_contract(
    { build: each PICTURE_BIASES_JOINED_1152, PLACES: 512, WIDTH: 1152, TERMS: 2, RANKS: 8, on: MESH },
)]
pub fn all_picture_biases_joined<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_biases_joined::Buffers<bf16, PLACES, WIDTH, TERMS, RANKS, rows>,
) {
    built(build {
        PLACES,
        WIDTH,
        RANKS,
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
            b0: &flat(io.b0, ROWS),
            b1: &flat(io.b1, ROWS),
            b2: &flat(io.b2, ROWS),
            b3: &flat(io.b3, ROWS),
            b4: &flat(io.b4, ROWS),
            b5: &flat(io.b5, ROWS),
            b6: &flat(io.b6, ROWS),
            b7: &flat(io.b7, ROWS),
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
            all0: &mut io.all0,
            all1: &mut io.all1,
            all2: &mut io.all2,
            all3: &mut io.all3,
            all4: &mut io.all4,
            all5: &mut io.all5,
            all6: &mut io.all6,
            all7: &mut io.all7,
        },
    );
    picture_biases_joined(io);
    in_ranges![];
}

/// The last norm: each rank's own patches and those of all.
#[kernel_contract(
    { build: each PICTURE_LAYER_NORMS_JOINED_1152, PLACES: 512, WIDTH: 1152, EPS_NUM: 1, EPS_DEN: 1_000_000, RANKS: 8, on: MESH },
)]
pub fn all_picture_layer_norms_joined<
    const PLACES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_layer_norms_joined::Buffers<bf16, PLACES, WIDTH, EPS_NUM, EPS_DEN, RANKS, rows>,
) {
    built(build {
        PLACES,
        WIDTH,
        EPS_NUM,
        EPS_DEN,
        RANKS,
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
            c0: &flat(io.c0, ROWS),
            c1: &flat(io.c1, ROWS),
            c2: &flat(io.c2, ROWS),
            c3: &flat(io.c3, ROWS),
            c4: &flat(io.c4, ROWS),
            c5: &flat(io.c5, ROWS),
            c6: &flat(io.c6, ROWS),
            c7: &flat(io.c7, ROWS),
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
            all0: &mut io.all0,
            all1: &mut io.all1,
            all2: &mut io.all2,
            all3: &mut io.all3,
            all4: &mut io.all4,
            all5: &mut io.all5,
            all6: &mut io.all6,
            all7: &mut io.all7,
        },
    );
    picture_layer_norms_joined(io);
    in_ranges![];
}

/// The attention of a layer: each rank's own 512 patches over the keys and values of all 4,096.
#[kernel_contract(
    { build: each PICTURE_ATTENDS_ROWS_16_72, OWN: 512, PLACES: 4096, HEADS: 16, HEAD: 72, on: MESH },
)]
pub fn all_picture_attends_rows<
    const OWN: usize,
    const PLACES: usize,
    const HEADS: usize,
    const HEAD: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_attends_rows::Buffers<bf16, OWN, PLACES, HEADS, HEAD, rows>,
) {
    built(build {
        OWN,
        PLACES,
        HEADS,
        HEAD,
    });
    launch(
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
    picture_attends_rows(io);
    in_ranges![];
}
