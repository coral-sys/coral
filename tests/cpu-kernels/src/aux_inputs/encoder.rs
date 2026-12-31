//! What the CPU's kernels compute of the encoder of a text's pictures: the parts that the contracts
//! of the cards are made of (coral-kernel-contract-parts), at the sizes of the tiny model. So a
//! plan for the CPU asks the engine for the same tables, by the same facts.
use super::builds::*;
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::joint::{rows_of_first, whole_of_parts};
use coral_kernel_contract_parts::picture::*;

/// The bytes of one picture, scaled and laid out by patch.
#[kernel_contract(
    { binary: PATCHES, CHANNELS: 3, GRID: 8, PATCH: 2, UP: 2, LESS: 255, PARTS: 255, on: UNSERVED },
)]
pub fn patches_of<
    const CHANNELS: usize,
    const GRID: usize,
    const PATCH: usize,
    const UP: usize,
    const LESS: usize,
    const PARTS: usize,
    rows: Live<ROWS>,
>(
    io: patches::Buffers<f32, CHANNELS, GRID, PATCH, UP, LESS, PARTS, rows>,
) {
    launch(
        [ROWS],
        binary {
            picture: &io.picture,
            out: &mut io.y,
            channels: CHANNELS,
            grid: GRID,
            patch: PATCH,
            up: UP,
            less: LESS,
            parts: PARTS,
        },
    );
    in_ranges![];
    patches(io);
}

/// The products of the encoder: the patches; the queries, the keys, the values and the attention's
/// output; the wide one and the narrow one.
#[kernel_contract(
    { binary: PRODUCT, PLACES: 64, K: 12, N: 15, TURNED: 0, on: UNSERVED },
    { binary: PRODUCT, PLACES: 64, K: 15, N: 15, TURNED: 0, on: UNSERVED },
    { binary: PRODUCT, PLACES: 64, K: 15, N: 20, TURNED: 0, on: UNSERVED },
    { binary: PRODUCT, PLACES: 64, K: 20, N: 15, TURNED: 0, on: UNSERVED },
    { binary: PRODUCT, PLACES: 32, K: 15, N: 15, TURNED: 0, on: UNSERVED },
    { binary: PRODUCT, PLACES: 32, K: 15, N: 20, TURNED: 0, on: UNSERVED },
    { binary: PRODUCT, PLACES: 32, K: 20, N: 15, TURNED: 0, on: UNSERVED },
)]
pub fn product<
    const PLACES: usize,
    const K: usize,
    const N: usize,
    const TURNED: usize,
    rows: Live<ROWS>,
>(
    io: picture_product::Buffers<f32, PLACES, K, N, rows>,
) {
    launch(
        [ROWS * PLACES],
        binary {
            x: &io.x,
            w: reads(io.w, flat(io.w, ROWS)),
            d: &mut io.d,
            k: K,
            n: N,
            turned: TURNED,
        },
    );
    in_ranges![];
    picture_product(io);
}

/// The last product, whose weight is stored a row for each number that it reads.
#[kernel_contract(
    { binary: PRODUCT, PLACES: 4, K: 15, N: 24, TURNED: 1, on: UNSERVED },
)]
pub fn product_turned<
    const PLACES: usize,
    const K: usize,
    const N: usize,
    const TURNED: usize,
    rows: Live<ROWS>,
>(
    io: picture_product_turned::Buffers<f32, PLACES, K, N, rows>,
) {
    let l = launch(
        [ROWS * PLACES],
        binary {
            x: &io.x,
            w: reads(io.w, flat(io.w, ROWS)),
            d: io.d,
            k: K,
            n: N,
            turned: TURNED,
        },
    );
    requires![ROWS == 1];
    in_ranges![];
    picture_product_turned(l, io);
}

/// The bias of the queries, the keys and the values.
#[kernel_contract(
    { binary: BIAS, PLACES: 64, WIDTH: 15, TERMS: 2, GELU: 0, on: UNSERVED },
    { binary: BIAS, PLACES: 32, WIDTH: 15, TERMS: 2, GELU: 0, on: UNSERVED },
)]
pub fn bias<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const GELU: usize,
    rows: Live<ROWS>,
>(
    io: picture_bias::Buffers<f32, PLACES, WIDTH, TERMS, rows>,
) {
    launch(
        [ROWS * PLACES],
        binary {
            x: &io.x,
            b: reads(io.b, flat(io.b, ROWS)),
            y: &mut io.y,
            width: WIDTH,
            gelu: GELU,
        },
    );
    in_ranges![];
    picture_bias(io);
}

/// The bias of the wide product, and the GELU.
#[kernel_contract(
    { binary: BIAS, PLACES: 64, WIDTH: 20, TERMS: 2, GELU: 1, on: UNSERVED },
    { binary: BIAS, PLACES: 32, WIDTH: 20, TERMS: 2, GELU: 1, on: UNSERVED },
)]
pub fn bias_gelu<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const GELU: usize,
    rows: Live<ROWS>,
>(
    io: picture_bias_gelu_tanh::Buffers<f32, PLACES, WIDTH, TERMS, rows>,
) {
    launch(
        [ROWS * PLACES],
        binary {
            x: &io.x,
            b: reads(io.b, flat(io.b, ROWS)),
            y: &mut io.y,
            width: WIDTH,
            gelu: GELU,
        },
    );
    in_ranges![];
    picture_bias_gelu_tanh(io);
}

/// The end of one half of a layer and the norm that the next begins with.
#[kernel_contract(
    { binary: LAYER_NORM, PLACES: 64, WIDTH: 15, TERMS: 2, EPS_NUM: 1, EPS_DEN: 100_000, on: UNSERVED },
    { binary: LAYER_NORM, PLACES: 32, WIDTH: 15, TERMS: 2, EPS_NUM: 1, EPS_DEN: 100_000, on: UNSERVED },
)]
pub fn add_layer_norm<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
>(
    io: picture_bias_add_layer_norm::Buffers<f32, PLACES, WIDTH, TERMS, EPS_NUM, EPS_DEN, rows>,
) {
    launch(
        [ROWS * PLACES],
        binary {
            a: &io.a,
            b: reads(io.b, flat(io.b, ROWS)),
            r: &io.r,
            w: reads(io.w, flat(io.w, ROWS)),
            c: reads(io.c, flat(io.c, ROWS)),
            sum: &mut io.sum,
            y: &mut io.y,
            width: WIDTH,
            num: EPS_NUM,
            den: EPS_DEN,
        },
    );
    in_ranges![];
    picture_bias_add_layer_norm(io);
}

/// The same at the start of the tower, where the positions, a table of the model, stand in the
/// residual's place.
#[kernel_contract(
    { binary: LAYER_NORM, PLACES: 64, WIDTH: 15, TERMS: 2, EPS_NUM: 1, EPS_DEN: 100_000, on: UNSERVED },
    { binary: LAYER_NORM, PLACES: 32, WIDTH: 15, TERMS: 2, EPS_NUM: 1, EPS_DEN: 100_000, on: UNSERVED },
)]
pub fn add_table_layer_norm<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
>(
    io: picture_bias_add_table_layer_norm::Buffers<
        f32,
        PLACES,
        WIDTH,
        TERMS,
        EPS_NUM,
        EPS_DEN,
        rows,
    >,
) {
    launch(
        [PLACES],
        binary {
            a: &io.a,
            b: reads(io.b, flat(io.b, ROWS)),
            r: reads(io.r, flat(io.r, ROWS)),
            w: reads(io.w, flat(io.w, ROWS)),
            c: reads(io.c, flat(io.c, ROWS)),
            sum: &mut io.sum,
            y: &mut io.y,
            width: WIDTH,
            num: EPS_NUM,
            den: EPS_DEN,
        },
    );
    requires![ROWS == 1];
    in_ranges![];
    picture_bias_add_table_layer_norm(io);
}

/// Attention without an order: every row of a picture reads every row of it. `first[i]` is the
/// first row of picture `i`, `many[i]` its rows.
#[part]
pub fn picture_attention<
    F: Format,
    const PLACES: usize,
    const HEADS: usize,
    const HEAD: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    q: In![F; n, PLACES * HEADS * HEAD],
    k: In![F; n, PLACES * HEADS * HEAD],
    v: In![F; n, PLACES * HEADS * HEAD],
    first: In![i32; n],
    many: In![i32; n],
    out: Out![F; n, PLACES * HEADS * HEAD],
) {
    requires![
        at l:
        forall |i < ROWS| i * PLACES <= first[i] && first[i] <= i * PLACES,
        forall |i < ROWS| PLACES <= many[i] && many[i] <= PLACES,
    ];
    items![n];
    let [q, k, v] = ports![q, k, v];
    out = op(
        "coral/attention",
        [PLACES, HEADS, HEADS, HEAD, 0, 0, 0, code(F)],
        [q, k, v],
    );
}

/// Attention without an order.
#[kernel_contract(
    { binary: WHOLE_ATTENTION, PLACES: 64, HEADS: 3, HEAD: 5, on: UNSERVED },
)]
pub fn attend_picture<
    const PLACES: usize,
    const HEADS: usize,
    const HEAD: usize,
    rows: Live<ROWS>,
>(
    io: picture_attention::Buffers<f32, PLACES, HEADS, HEAD, rows>,
) {
    let l = launch(
        [ROWS],
        binary {
            q: &io.q,
            k: &io.k,
            v: &io.v,
            first: &io.first,
            many: &io.many,
            out: &mut io.out,
            heads: HEADS,
            dim: HEAD,
            own: PLACES,
        },
    );
    in_ranges![];
    picture_attention(l, io);
}

/// The attention of half the patches over all of them.
#[kernel_contract(
    { binary: WHOLE_ATTENTION, OWN: 32, PLACES: 64, HEADS: 3, HEAD: 5, on: UNSERVED },
)]
pub fn attend_picture_rows<
    const OWN: usize,
    const PLACES: usize,
    const HEADS: usize,
    const HEAD: usize,
    rows: Live<ROWS>,
>(
    io: picture_attention_rows::Buffers<f32, OWN, PLACES, HEADS, HEAD, rows>,
) {
    let l = launch(
        [ROWS],
        binary {
            q: &io.q,
            k: &io.k,
            v: &io.v,
            first: &io.first,
            many: &io.many,
            out: &mut io.out,
            heads: HEADS,
            dim: HEAD,
            own: OWN,
        },
    );
    in_ranges![];
    picture_attention_rows(l, io);
}

/// The first product of a card's half of the patches, out of all that the first card made.
#[kernel_contract(
    { binary: PRODUCT, WORLD: 2, CARD: 0, PLACES: 32, K: 12, N: 15, TURNED: 0, on: UNSERVED },
    { binary: PRODUCT, WORLD: 2, CARD: 1, PLACES: 32, K: 12, N: 15, TURNED: 0, on: UNSERVED },
)]
pub fn product_of_rows<
    const WORLD: usize,
    const CARD: usize,
    const PLACES: usize,
    const K: usize,
    const N: usize,
    const TURNED: usize,
    rows: Live<ROWS>,
>(
    io: picture_product_of_part::Buffers<f32, WORLD, CARD, PLACES, K, N, rows>,
) {
    launch(
        [ROWS * PLACES],
        binary {
            x: &io.x + size(f32) * CARD * PLACES * K,
            w: reads(io.w, flat(io.w, ROWS)),
            d: &mut io.d,
            k: K,
            n: N,
            turned: TURNED,
        },
    );
    requires![ROWS == 1];
    in_ranges![];
    picture_product_of_part(io);
}

/// The patches that the first card made, on both cards.
#[kernel_contract(
    ranks = WORLD,
    { binary: GATHER, WORLD: 2, CHANNELS: 3, GRID: 8, PATCH: 2, on: UNSERVED },
)]
pub fn patches_join<
    const WORLD: usize,
    const CHANNELS: usize,
    const GRID: usize,
    const PATCH: usize,
    rows: Live<ROWS>,
>(
    io: rows_of_first::Buffers<f32, WORLD, { CHANNELS * GRID * PATCH * GRID * PATCH }, rows>,
) {
    covers![gather(
        "coral/swap-axes",
        [GRID, CHANNELS * PATCH, GRID, PATCH]
    )];
    call(
        binary,
        each![q < WORLD: { send: &io.send.on(q), recv: writes(io.recv.on(q), blocks(io.recv.on(q), WORLD)), count: ROWS * CHANNELS * GRID * PATCH * GRID * PATCH }],
    );
    in_ranges![];
    rows_of_first(io);
}

/// The two halves of a norm's rows, on both cards.
#[kernel_contract(
    ranks = WORLD,
    { binary: GATHER, WORLD: 2, WIDTH: 480, on: UNSERVED },
)]
pub fn rows_join<const WORLD: usize, const WIDTH: usize, rows: Live<ROWS>>(
    io: whole_of_parts::Buffers<f32, WORLD, WIDTH, rows>,
) {
    call(
        binary,
        each![q < WORLD: { send: &io.part.on(q), recv: &mut io.whole.on(q), count: ROWS * WIDTH }],
    );
    requires![ROWS == 1];
    in_ranges![];
    whole_of_parts(io);
}

/// The mean of each 4 x 4 square of patches.
#[kernel_contract(
    { binary: MEAN, SIDE: 2, BLOCK: 4, WIDTH: 15, on: UNSERVED },
)]
pub fn mean<const SIDE: usize, const BLOCK: usize, const WIDTH: usize, rows: Live<ROWS>>(
    io: picture_mean::Buffers<f32, SIDE, BLOCK, WIDTH, rows>,
) {
    launch(
        [ROWS],
        binary {
            x: &io.x,
            y: &mut io.y,
            side: SIDE,
            block: BLOCK,
            width: WIDTH,
        },
    );
    in_ranges![];
    picture_mean(io);
}

/// The norm after the tower, by `1 + w`.
#[kernel_contract(
    { binary: RMS_NORM, PLACES: 4, WIDTH: 15, EPS_NUM: 1, EPS_DEN: 100_000, OFFSET: 1, on: UNSERVED },
)]
pub fn norm_plus_one<
    const PLACES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const OFFSET: usize,
    rows: Live<ROWS>,
>(
    io: picture_rms_norm_plus_one::Buffers<f32, PLACES, WIDTH, EPS_NUM, EPS_DEN, rows>,
) {
    launch(
        [ROWS * PLACES],
        binary {
            x: &io.x,
            w: reads(io.w, flat(io.w, ROWS)),
            y: &mut io.y,
            width: WIDTH,
            num: EPS_NUM,
            den: EPS_DEN,
            offset: OFFSET,
        },
    );
    in_ranges![];
    picture_rms_norm_plus_one(io);
}
