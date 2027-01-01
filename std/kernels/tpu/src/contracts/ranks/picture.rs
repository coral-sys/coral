//! **The contracts of the picture's encoder of Gemma 3 27B over all ranks**: each rank computes the
//! whole picture, a copy each. `ROWS` counts pictures, and the programs are made for one.
use crate::binaries::ranks::picture::{
    PICTURE_PRODUCTS_588_1152_CUT, PICTURE_PRODUCTS_1152_1152_CUT, PICTURE_PRODUCTS_1152_4304_CUT,
    PICTURE_PRODUCTS_4304_1152_CUT, PICTURE_BIASES_1152_CUT, PICTURE_BIASES_4304_CUT,
    PICTURE_BIASED_POSITIONS_1152_CUT, PICTURE_BIASED_SUMS_1152_CUT, PICTURE_LAYER_NORMS_1152_CUT,
    PICTURE_GELUS_4304_CUT, PICTURE_ATTENDS_16_72, PICTURE_BIASED_POSITIONS_1152,
    PICTURE_BIASED_SUMS_1152, PICTURE_BIASES_1152, PICTURE_BIASES_4304, PICTURE_GELUS_4304,
    PICTURE_LAYER_NORMS_1152, PICTURE_MEANS_16_4, PICTURE_NORMS_PLUS_ONE_1152, PICTURE_PATCHES,
    PICTURE_PRODUCTS_1152_1152, PICTURE_PRODUCTS_1152_4304, PICTURE_PRODUCTS_4304_1152,
    PICTURE_PRODUCTS_588_1152, PICTURE_PROJECTIONS_1152_5376,
};
use crate::contracts::ranks::parts::picture::{
    picture_patches, picture_products, picture_biases, picture_biased_positions,
    picture_biased_sums, picture_layer_norms, picture_attends, picture_gelus, picture_means,
    picture_norms_plus_one, picture_projections,
};
use coral_kernel_contract_forms::kernel_contract;

/// The patches of a picture.
#[kernel_contract(
    { build: each PICTURE_PATCHES, CHANNELS: 3, GRID: 64, PATCH: 14, UP: 2, LESS: 255, PARTS: 255, on: MESH },
)]
pub fn all_picture_patches<
    const CHANNELS: usize,
    const GRID: usize,
    const PATCH: usize,
    const UP: usize,
    const LESS: usize,
    const PARTS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_patches::Buffers<bf16, CHANNELS, GRID, PATCH, UP, LESS, PARTS, rows>,
) {
    built(build {
        CHANNELS,
        GRID,
        PATCH,
        UP,
        LESS,
        PARTS,
    });
    launch(
        [1],
        build {
            picture: &io.picture,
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
    picture_patches(io);
    in_ranges![];
}

/// The patches' product; those of q, k, v and of an attention's output; the wide one and the narrow
/// one.
#[kernel_contract(
    { build: each PICTURE_PRODUCTS_588_1152, PLACES: 4096, K: 588, N0: 1152, on: MESH },
    { build: each PICTURE_PRODUCTS_1152_1152, PLACES: 4096, K: 1152, N0: 1152, on: MESH },
    { build: each PICTURE_PRODUCTS_1152_4304, PLACES: 4096, K: 1152, N0: 4304, on: MESH },
    { build: each PICTURE_PRODUCTS_4304_1152, PLACES: 4096, K: 4304, N0: 1152, on: MESH },
    { build: each PICTURE_PRODUCTS_588_1152_CUT, PLACES: 512, K: 588, N0: 1152, on: MESH },
    { build: each PICTURE_PRODUCTS_1152_1152_CUT, PLACES: 512, K: 1152, N0: 1152, on: MESH },
    { build: each PICTURE_PRODUCTS_1152_4304_CUT, PLACES: 512, K: 1152, N0: 4304, on: MESH },
    { build: each PICTURE_PRODUCTS_4304_1152_CUT, PLACES: 512, K: 4304, N0: 1152, on: MESH },
)]
pub fn all_picture_products<
    const PLACES: usize,
    const K: usize,
    const N0: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_products::Buffers<bf16, PLACES, K, N0, rows>,
) {
    built(build { PLACES, K, N: N0 });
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
    picture_products(io);
    in_ranges![];
}

/// A product with its bias.
#[kernel_contract(
    { build: each PICTURE_BIASES_1152, PLACES: 4096, WIDTH: 1152, TERMS: 2, on: MESH },
    { build: each PICTURE_BIASES_4304, PLACES: 4096, WIDTH: 4304, TERMS: 2, on: MESH },
    { build: each PICTURE_BIASES_1152_CUT, PLACES: 512, WIDTH: 1152, TERMS: 2, on: MESH },
    { build: each PICTURE_BIASES_4304_CUT, PLACES: 512, WIDTH: 4304, TERMS: 2, on: MESH },
)]
pub fn all_picture_biases<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_biases::Buffers<bf16, PLACES, WIDTH, TERMS, rows>,
) {
    built(build { PLACES, WIDTH });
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
        },
    );
    picture_biases(io);
    in_ranges![];
}

/// The patches with their positions.
#[kernel_contract(
    { build: each PICTURE_BIASED_POSITIONS_1152, PLACES: 4096, WIDTH: 1152, TERMS: 2, on: MESH },
    { build: each PICTURE_BIASED_POSITIONS_1152_CUT, PLACES: 512, WIDTH: 1152, TERMS: 2, on: MESH },
)]
pub fn all_picture_biased_positions<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_biased_positions::Buffers<bf16, PLACES, WIDTH, TERMS, rows>,
) {
    built(build { PLACES, WIDTH });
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
            p0: &flat(io.p0, ROWS),
            p1: &flat(io.p1, ROWS),
            p2: &flat(io.p2, ROWS),
            p3: &flat(io.p3, ROWS),
            p4: &flat(io.p4, ROWS),
            p5: &flat(io.p5, ROWS),
            p6: &flat(io.p6, ROWS),
            p7: &flat(io.p7, ROWS),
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
    picture_biased_positions(io);
    in_ranges![];
}

/// A part of a layer, with its bias, on top of what it read.
#[kernel_contract(
    { build: each PICTURE_BIASED_SUMS_1152, PLACES: 4096, WIDTH: 1152, TERMS: 2, on: MESH },
    { build: each PICTURE_BIASED_SUMS_1152_CUT, PLACES: 512, WIDTH: 1152, TERMS: 2, on: MESH },
)]
pub fn all_picture_biased_sums<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_biased_sums::Buffers<bf16, PLACES, WIDTH, TERMS, rows>,
) {
    built(build { PLACES, WIDTH });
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
            a0: &io.a0,
            a1: &io.a1,
            a2: &io.a2,
            a3: &io.a3,
            a4: &io.a4,
            a5: &io.a5,
            a6: &io.a6,
            a7: &io.a7,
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
    picture_biased_sums(io);
    in_ranges![];
}

/// The norm before each part of a layer, and the last one.
#[kernel_contract(
    { build: each PICTURE_LAYER_NORMS_1152, PLACES: 4096, WIDTH: 1152, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
    { build: each PICTURE_LAYER_NORMS_1152_CUT, PLACES: 512, WIDTH: 1152, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn all_picture_layer_norms<
    const PLACES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_layer_norms::Buffers<bf16, PLACES, WIDTH, EPS_NUM, EPS_DEN, rows>,
) {
    built(build {
        PLACES,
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
        },
    );
    picture_layer_norms(io);
    in_ranges![];
}

/// The attention of a layer.
#[kernel_contract(
    { build: each PICTURE_ATTENDS_16_72, PLACES: 4096, HEADS: 16, HEAD: 72, on: MESH },
)]
pub fn all_picture_attends<
    const PLACES: usize,
    const HEADS: usize,
    const HEAD: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_attends::Buffers<bf16, PLACES, HEADS, HEAD, rows>,
) {
    built(build {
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
    picture_attends(io);
    in_ranges![];
}

/// The activation of a layer.
#[kernel_contract(
    { build: each PICTURE_GELUS_4304, PLACES: 4096, WIDTH: 4304, on: MESH },
    { build: each PICTURE_GELUS_4304_CUT, PLACES: 512, WIDTH: 4304, on: MESH },
)]
pub fn all_picture_gelus<
    const PLACES: usize,
    const WIDTH: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_gelus::Buffers<bf16, PLACES, WIDTH, rows>,
) {
    built(build { PLACES, WIDTH });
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
    picture_gelus(io);
    in_ranges![];
}

/// The rows of the text's places, each from a square of patches.
#[kernel_contract(
    { build: each PICTURE_MEANS_16_4, SIDE: 16, BLOCK: 4, WIDTH: 1152, on: MESH },
)]
pub fn all_picture_means<
    const SIDE: usize,
    const BLOCK: usize,
    const WIDTH: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_means::Buffers<bf16, SIDE, BLOCK, WIDTH, rows>,
) {
    built(build { SIDE, BLOCK, WIDTH });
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
    picture_means(io);
    in_ranges![];
}

/// The norm of the rows of the text's places.
#[kernel_contract(
    { build: each PICTURE_NORMS_PLUS_ONE_1152, PLACES: 256, WIDTH: 1152, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn all_picture_norms_plus_one<
    const PLACES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_norms_plus_one::Buffers<bf16, PLACES, WIDTH, EPS_NUM, EPS_DEN, rows>,
) {
    built(build {
        PLACES,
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
    picture_norms_plus_one(io);
    in_ranges![];
}

/// The rows of a picture as the text takes them.
#[kernel_contract(
    { build: each PICTURE_PROJECTIONS_1152_5376, PLACES: 256, K: 1152, N0: 5376, on: MESH },
)]
pub fn all_picture_projections<
    const PLACES: usize,
    const K: usize,
    const N0: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: picture_projections::Buffers<bf16, PLACES, K, N0, rows>,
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
    picture_projections(l, io);
    in_ranges![];
}
