//! **The contracts of one operator over whole arrays**, against which the contracts over eight
//! ranks are held (`tests/ranks_alike`, `tests/ranks_layers`): a second text of the same operator.
//! No plan and no server has them, and nobody trusts them.
use crate::parts::{
    add_two, angle_rows, norm_first_halves, norm_heads, second_halves, turn_first_numbers,
};
use crate::takes;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::expert_sums::route;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::gate::gated_sigmoid;
use coral_kernel_contract_parts::product::times_one_weight;
use coral_kernel_contract_parts::row::rms_norm;
use coral_kernel_contract_parts::sampler::sample;
use coral_kernel_contract_parts::table::{gather_rows, lookup};

programs!(
    ADD_2048,
    takes::ADD,
    "add_w2048",
    [("WIDTH", 2048)],
    [32, 512]
);
programs!(
    ADD_4096,
    takes::ADD,
    "add_w4096",
    [("WIDTH", 4096)],
    [32, 512]
);
programs!(
    ADD_5376,
    takes::ADD,
    "add_w5376",
    [("WIDTH", 5376)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    ANGLE_ROWS,
    takes::ANGLES,
    "angles_t131072_h64",
    [("TABLE_ROWS", 131072), ("HALF", 64)],
    [32, 64, 128, 256, 512, 1024, 2048]
);
programs!(
    ANGLE_ROWS_64,
    takes::ANGLES,
    "angles_t262144_h32",
    [("TABLE_ROWS", 262144), ("HALF", 32)],
    [32, 512]
);
programs!(
    ATTENTION_GATE_4096,
    takes::ATTENTION_GATE,
    "attention_gate_w4096",
    [("WIDTH", 4096)],
    [32, 512]
);
programs!(
    CHOOSE_256_8,
    takes::CHOOSE,
    "choose_e256_k8",
    [("EXPERTS", 256), ("TOP_K", 8)],
    [32, 512]
);
programs!(
    CUT_GATES_16,
    takes::CUT_GATES,
    "cut_gates_h16_d256",
    [("HEADS", 16), ("HEAD", 256)],
    [32, 512]
);
programs!(
    EMBED_248320,
    takes::EMBED,
    "embed_v248320_w2048",
    [("VOCAB", 248320), ("WIDTH", 2048)],
    [32, 512]
);
programs!(
    EMBED_ROWS,
    takes::EMBED,
    "embed_v128256_w4096",
    [("VOCAB", 128256), ("WIDTH", 4096)],
    [32, 512]
);
programs!(
    NORM_4096,
    takes::NORM,
    "norm_w4096",
    [("WIDTH", 4096), ("EPS_NUM", 1), ("EPS_DEN", 100000)],
    [32, 512]
);
programs!(
    EMBED_102400,
    takes::EMBED,
    "embed_v102400_w2048",
    [("VOCAB", 102400), ("WIDTH", 2048)],
    [32, 512]
);
programs!(
    NORM_2048,
    takes::NORM,
    "norm_w2048",
    [("WIDTH", 2048), ("EPS_NUM", 1), ("EPS_DEN", 1000000)],
    [32, 512]
);
programs!(
    SAMPLE_102400,
    takes::SAMPLE,
    "sample_v102400",
    [("VOCAB", 102400)],
    [32]
);
programs!(
    CHOOSE_64_6,
    takes::CHOOSE,
    "choose_e64_k6",
    [("EXPERTS", 64), ("TOP_K", 6)],
    [32, 512]
);
programs!(
    NORM_PLUS_ONE_2048,
    takes::NORM_PLUS_ONE,
    "norm_plus_one_h1_d2048",
    [
        ("HEADS", 1),
        ("HEAD", 2048),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 512]
);
programs!(
    NORM_PLUS_ONE_2_256,
    takes::NORM_PLUS_ONE,
    "norm_plus_one_h2_d256",
    [
        ("HEADS", 2),
        ("HEAD", 256),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 512]
);
programs!(
    NORM_QUERIES_16_256,
    takes::NORM_QUERIES,
    "norm_queries_h16_d256",
    [
        ("HEADS", 16),
        ("HEAD", 256),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 512]
);
programs!(
    PRODUCT_2048_512,
    takes::PRODUCT,
    "product_k2048_n512",
    [("K", 2048), ("N", 512)],
    [32, 512]
);
programs!(
    PRODUCT_2048_8192,
    takes::PRODUCT,
    "product_k2048_n8192",
    [("K", 2048), ("N", 8192)],
    [32, 512]
);
programs!(
    PRODUCT_4096_2048,
    takes::PRODUCT,
    "product_k4096_n2048",
    [("K", 4096), ("N", 2048)],
    [32, 512]
);
programs!(
    SAMPLE_128256,
    takes::SAMPLE,
    "sample_v128256",
    [("VOCAB", 128256)],
    [32, 256]
);
programs!(
    SAMPLE_248320,
    takes::SAMPLE,
    "sample_v248320",
    [("VOCAB", 248320)],
    [32, 256]
);
programs!(
    SAMPLE_262208,
    takes::SAMPLE,
    "sample_v262208",
    [("VOCAB", 262208)],
    [32, 64]
);
programs!(
    TAKE_2048,
    takes::TAKE,
    "take_w2048_of512",
    [("WIDTH", 2048), ("OF_ROWS", 512)],
    [32, 256]
);
programs!(
    TAKE_4096,
    takes::TAKE,
    "take_w4096_of512",
    [("WIDTH", 4096), ("OF_ROWS", 512)],
    [32, 256]
);
programs!(
    TAKE_5376_OF_128,
    takes::TAKE,
    "take_w5376_of128",
    [("WIDTH", 5376), ("OF_ROWS", 128)],
    [64]
);
programs!(
    TAKE_5376_OF_256,
    takes::TAKE,
    "take_w5376_of256",
    [("WIDTH", 5376), ("OF_ROWS", 256)],
    [64]
);
programs!(
    TAKE_5376_OF_512,
    takes::TAKE,
    "take_w5376_of512",
    [("WIDTH", 5376), ("OF_ROWS", 512)],
    [64]
);
programs!(
    TAKE_5376_OF_1024,
    takes::TAKE,
    "take_w5376_of1024",
    [("WIDTH", 5376), ("OF_ROWS", 1024)],
    [64]
);
programs!(
    TURN_FIRST_16,
    takes::TURN_FIRST,
    "turn_first_h16_d256_t64",
    [("HEADS", 16), ("HEAD", 256), ("TURNED", 64)],
    [32, 512]
);
programs!(
    TURN_FIRST_2,
    takes::TURN_FIRST,
    "turn_first_h2_d256_t64",
    [("HEADS", 2), ("HEAD", 256), ("TURNED", 64)],
    [32, 512]
);

/// The embedding.
#[kernel_contract(
    { build: each EMBED_ROWS, VOCAB: 128_256, WIDTH: 4096, on: MESH },
    { build: each EMBED_248320, VOCAB: 248_320, WIDTH: 2048, on: MESH },
    { build: each EMBED_102400, VOCAB: 102_400, WIDTH: 2048, on: MESH },
)]
pub fn embed<const VOCAB: usize, const WIDTH: usize, tokens: Live<ROWS>, build: Each<ROWS>>(
    io: lookup::Buffers<bf16, VOCAB, WIDTH, tokens>,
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

/// The cosines and sines of a step's positions.
#[kernel_contract(
    { build: each ANGLE_ROWS, TABLE_ROWS: 131_072, HALF: 64, TIMES: 2, on: MESH },
    { build: each ANGLE_ROWS_64, TABLE_ROWS: 262_144, HALF: 32, TIMES: 2, on: MESH },
)]
pub fn angles<
    const TABLE_ROWS: usize,
    const HALF: usize,
    const TIMES: usize,
    tokens: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: angle_rows::Buffers<bf16, TABLE_ROWS, HALF, TIMES, tokens>,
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
    angle_rows(l, io);
    in_ranges![];
}

/// The RMS norm.
#[kernel_contract(
    { build: each NORM_4096, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 100_000, on: MESH },
    { build: each NORM_2048, WIDTH: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn norm<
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

/// The sum with a layer's input.
#[kernel_contract(
    { build: each ADD_4096, WIDTH: 4096, TERMS: 2, on: MESH },
    { build: each ADD_2048, WIDTH: 2048, TERMS: 2, on: MESH },
    { build: each ADD_5376, WIDTH: 5376, TERMS: 2, on: MESH },
)]
pub fn add<const WIDTH: usize, const TERMS: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: add_two::Buffers<bf16, WIDTH, TERMS, rows>,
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
    add_two(io);
    in_ranges![];
}

/// A product with one weight, at the sizes of Qwen3.6 that no rank's share has another text for:
/// the row `[q | k | v]` of a recurrent layer, and the queries of an attention with their gates; k
/// and v; the output of either layer.
#[kernel_contract(
    { build: each PRODUCT_2048_8192, K: 2048, N0: 8192, on: MESH },
    { build: each PRODUCT_2048_512, K: 2048, N0: 512, on: MESH },
    { build: each PRODUCT_4096_2048, K: 4096, N0: 2048, on: MESH },
)]
pub fn product<const K: usize, const N0: usize, emitted: Live<ROWS>, build: Each<ROWS>>(
    io: times_one_weight::Buffers<bf16, K, N0, emitted>,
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

/// The rows of the tokens that emit, gathered before the head. They are values of the last norm;
/// `PLUS_ONE` says that it multiplies by `1 + w`, which is an operation of its own.
#[kernel_contract(
    { build: each TAKE_4096, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 100_000, PLUS_ONE: false, on: MESH },
    { build: each TAKE_2048, WIDTH: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, PLUS_ONE: true, on: MESH },
    { build: each TAKE_5376_OF_128, WIDTH: 5376, EPS_NUM: 1, EPS_DEN: 1_000_000, PLUS_ONE: true, on: MESH },
    { build: each TAKE_5376_OF_256, WIDTH: 5376, EPS_NUM: 1, EPS_DEN: 1_000_000, PLUS_ONE: true, on: MESH },
    { build: each TAKE_5376_OF_512, WIDTH: 5376, EPS_NUM: 1, EPS_DEN: 1_000_000, PLUS_ONE: true, on: MESH },
    { build: each TAKE_5376_OF_1024, WIDTH: 5376, EPS_NUM: 1, EPS_DEN: 1_000_000, PLUS_ONE: true, on: MESH },
    { build: each TAKE_2048, WIDTH: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, PLUS_ONE: false, on: MESH },
)]
pub fn take_rows<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const PLUS_ONE: bool,
    picks: Live<PICKS>,
    tokens: Live<ROWS>,
    build: Each<PICKS>,
>(
    io: gather_rows::Buffers<bf16, WIDTH, picks, tokens>,
) {
    if PLUS_ONE {
        covers![gather(
            "coral/rms-norm-plus-one",
            [1, WIDTH, EPS_NUM, EPS_DEN, code(bf16)]
        )];
    } else {
        covers![gather(
            "coral/rms-norm",
            [1, WIDTH, EPS_NUM, EPS_DEN, code(bf16)]
        )];
    }
    built(build {
        WIDTH,
        OF_ROWS: ROWS,
    });
    let l = launch(
        [1],
        build {
            pick_rows: &io.pick_rows,
            x: &io.x,
            out: &mut io.out,
        },
    );
    gather_rows(l, io);
    in_ranges![];
}

/// The norm of a row by `1 + w`, and that of the key heads.
#[kernel_contract(
    { build: each NORM_PLUS_ONE_2048, HEADS: 1, HEAD: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
    { build: each NORM_PLUS_ONE_2_256, HEADS: 2, HEAD: 256, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn norm_plus_one<
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: norm_heads::Buffers<bf16, HEADS, HEAD, EPS_NUM, EPS_DEN, rows>,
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
            x: &io.x,
            w: &flat(io.w, ROWS),
            y: &mut io.y,
        },
    );
    norm_heads(io);
    in_ranges![];
}

/// The norm of the query heads.
#[kernel_contract(
    { build: each NORM_QUERIES_16_256, HEADS: 16, HEAD: 256, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn norm_queries<
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: norm_first_halves::Buffers<bf16, HEADS, HEAD, EPS_NUM, EPS_DEN, rows>,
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
            x: &io.x,
            w: &flat(io.w, ROWS),
            y: &mut io.y,
        },
    );
    norm_first_halves(io);
    in_ranges![];
}

/// The partial rotary turn of the queries, or of the keys.
#[kernel_contract(
    { build: each TURN_FIRST_16, HEADS: 16, HEAD: 256, TURNED: 64, on: MESH },
    { build: each TURN_FIRST_2, HEADS: 2, HEAD: 256, TURNED: 64, on: MESH },
)]
pub fn turn_first<
    const HEADS: usize,
    const HEAD: usize,
    const TURNED: usize,
    tokens: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: turn_first_numbers::Buffers<bf16, HEADS, HEAD, TURNED, tokens>,
) {
    built(build {
        HEADS,
        HEAD,
        TURNED,
    });
    launch(
        [1],
        build {
            x: &io.x,
            cos: &io.cos,
            sin: &io.sin,
            y: &mut io.y,
        },
    );
    turn_first_numbers(io);
    in_ranges![];
}

/// The gates, cut out of the row of the queries.
#[kernel_contract(
    { build: each CUT_GATES_16, HEADS: 16, HEAD: 256, on: MESH },
)]
pub fn cut_gates<const HEADS: usize, const HEAD: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: second_halves::Buffers<bf16, HEADS, HEAD, rows>,
) {
    built(build { HEADS, HEAD });
    launch(
        [1],
        build {
            x: &io.x,
            gate: &mut io.gate,
        },
    );
    second_halves(io);
    in_ranges![];
}

/// What the attention gives, times the sigmoid of the gates.
#[kernel_contract(
    { build: each ATTENTION_GATE_4096, WIDTH: 4096, on: MESH },
)]
pub fn attention_gate<const WIDTH: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: gated_sigmoid::Buffers<bf16, WIDTH, rows>,
) {
    built(build { WIDTH });
    launch(
        [1],
        build {
            x: &io.x,
            gate: &io.gate,
            y: &mut io.y,
        },
    );
    gated_sigmoid(io);
    in_ranges![];
}

/// The sampler. With `PICKED`, pick `j` is token `pick_rows[j]`, a table that the program is not
/// given.
#[kernel_contract(
    { build: each SAMPLE_128256, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: MESH },
    { build: each SAMPLE_128256, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: MESH },
    { build: each SAMPLE_248320, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: MESH },
    { build: each SAMPLE_248320, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: MESH },
    { build: each SAMPLE_262208, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: MESH },
    { build: each SAMPLE_262208, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: MESH },
    { build: each SAMPLE_102400, VOCAB: 102_400, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: MESH },
    { build: each SAMPLE_102400, VOCAB: 102_400, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: MESH },
)]
pub fn sampler<
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const PICKED: bool,
    emitted: Live<PICKS>,
    rows: Param,
    build: Each<PICKS>,
>(
    io: sample::Buffers<bf16, VOCAB, SETTINGS, TOP_P, MIN_P, ONE_BITS, REFUSALS, emitted>,
    #[when(PICKED)] pick_rows: Facts![i32; emitted],
) {
    built(build { VOCAB });
    let l = launch(
        [1],
        build {
            logits: &io.logits,
            words: &io.words,
            pos: &io.pos,
            out: &mut io.out,
        },
    );
    if PICKED {
        requires![picks::<emitted, rows>(pick_rows)];
    }
    sample(l, io);
    in_ranges![];
}

/// The choice of each row's experts. It is made once: chip 0's ids go to all chips, as the file's
/// head says.
#[kernel_contract(
    { build: each CHOOSE_256_8, EXPERTS: 256, TOP_K: 8, NORMALIZED: 1, on: MESH },
    { build: each CHOOSE_64_6, EXPERTS: 64, TOP_K: 6, NORMALIZED: 0, on: MESH },
)]
pub fn choose<
    const EXPERTS: usize,
    const TOP_K: usize,
    const NORMALIZED: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: route::Buffers<bf16, EXPERTS, TOP_K, NORMALIZED, rows>,
) {
    built(build { EXPERTS, TOP_K });
    let l = launch(
        [1],
        build {
            logits: &io.logits,
            weights: &mut io.weights,
            ids: &mut io.ids,
        },
    );
    in_ranges![];
    route(l, io);
}
