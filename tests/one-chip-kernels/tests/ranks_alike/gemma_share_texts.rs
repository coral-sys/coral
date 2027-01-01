//! **The operators of Gemma 3 27B for one of eight ranks, written from their definitions**
//! (`std/ops/dense`): the second source that the contracts over all ranks are held against. The
//! numbers of the model stand here as numbers. No plan runs these texts.
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::paged::{lengths, rows_by_request, slots_of};
use coral_kernel_contract_parts::product::times_one_weight;
use coral_kernel_tpu::binaries::ranks::pictures_5376::BUILT_FOR_PICTURES;
use coral_kernel_tpu::binaries::ranks::width_5376::BUILT_FOR;
use coral_kernel_tpu::pools::{WHOLE_TABLE_ROW, WINDOW_TABLE_ROW};
use coral_one_chip_kernels::{program, programs, takes, Binary};
use coral_plan_contract_builders::{add, mul, num::IntoNum, Buf, Coord, Num};

/// The programs of an attention, of so many rows and so many requests at the most.
macro_rules! attention_programs {
    ($list:ident, $takes:expr, $stem:literal, $consts:tt) => {
        attention_programs!(@ $list, $takes, $stem, $consts, [(32, 32), (64, 64), (128, 64), (256, 64), (512, 64), (1024, 64)]);
    };
    (@ $list:ident, $takes:expr, $stem:literal, $consts:tt, [$(($rows:literal, $requests:literal)),+]) => {
        const $list: &[&Binary] = &[$(attention_programs!(@one $takes, $stem, $rows, $requests, $consts)),+];
    };
    (@one $takes:expr, $stem:literal, $rows:literal, $requests:literal, [$(($name:literal, $value:expr)),*]) => {
        &program(
            concat!($stem, "_r", $rows, "_q", $requests, "_bf16"),
            &[("ROWS", $rows), $(($name, $value),)* ("REQUESTS", $requests)],
            $takes,
        )
    };
}

programs!(
    EMBED,
    takes::EMBED_ROWS,
    "embed_rows_v262208_h32776_w5376",
    [("VOCAB", 262208), ("HELD", 32776), ("WIDTH", 5376)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    FEED,
    takes::FEED,
    "feed_v262208",
    [("VOCAB", 262208), ("KEPT", 64)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    SCALE,
    takes::SCALE,
    "scale_w5376",
    [("WIDTH", 5376), ("NUM", 147), ("DEN", 2)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    NORM,
    takes::NORM_PLUS_ONE,
    "norm_plus_one_h1_d5376",
    [
        ("HEADS", 1),
        ("HEAD", 5376),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    NORM_4,
    takes::NORM_PLUS_ONE,
    "norm_plus_one_h4_d128",
    [
        ("HEADS", 4),
        ("HEAD", 128),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    NORM_2,
    takes::NORM_PLUS_ONE,
    "norm_plus_one_h2_d128",
    [
        ("HEADS", 2),
        ("HEAD", 128),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    TURN_2,
    takes::TURN,
    "turn_h2_d128",
    [("HEADS", 2), ("HEAD", 128)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    GELU,
    takes::GATE,
    "gelu_gate_w2688",
    [("WIDTH", 2688)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    PRODUCT_Q,
    takes::PRODUCT,
    "product_k5376_n512",
    [("K", 5376), ("N", 512)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    PRODUCT_KV,
    takes::PRODUCT,
    "product_k5376_n256",
    [("K", 5376), ("N", 256)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    PRODUCT_UP,
    takes::PRODUCT,
    "product_k5376_n2688",
    [("K", 5376), ("N", 2688)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    PRODUCT_O,
    takes::PRODUCT,
    "product_k512_n5376",
    [("K", 512), ("N", 5376)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    PRODUCT_DOWN,
    takes::PRODUCT,
    "product_k2688_n5376",
    [("K", 2688), ("N", 5376)],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    PRODUCT_HEAD,
    takes::PRODUCT,
    "product_k5376_n32776",
    [("K", 5376), ("N", 32776)],
    [32, 64]
);

programs!(
    KEEP,
    takes::KEEP,
    "keep_g2_d128_c128",
    [
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR[0])
    ],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    KEEP_BY_PICTURES,
    takes::KEEP,
    "keep_g2_d128_c128_p6144",
    [
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR_PICTURES[0])
    ],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    KEEP_SLID,
    takes::KEEP,
    "keep_slid_g2_d128_c128",
    [
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR[1])
    ],
    [32, 64, 128, 256, 512, 1024]
);
attention_programs!(
    ATTEND,
    takes::ATTEND,
    "attend_scaled_h4_g2_d128_c128_s168",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR[0]),
        ("TABLE_ROW", WHOLE_TABLE_ROW),
        ("DIVISOR", 168)
    ]
);
attention_programs!(
    ATTEND_BY_PICTURES,
    takes::ATTEND,
    "attend_scaled_h4_g2_d128_c128_s168_p6144",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR_PICTURES[0]),
        ("TABLE_ROW", WHOLE_TABLE_ROW),
        ("DIVISOR", 168)
    ]
);
attention_programs!(
    ATTEND_SLID,
    takes::ATTEND_SLID,
    "attend_slid_h4_g2_d128_c128_w1024_s168",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR[1]),
        ("TABLE_ROW", WINDOW_TABLE_ROW),
        ("WINDOW", 1024),
        ("DIVISOR", 168)
    ]
);

/// The longest request: as many pages of 128 positions as a request of the whole text may list.
pub(super) const LONGEST: usize = 128 * WHOLE_TABLE_ROW;

/// `coral/lookup-rows`: of a table of 262,208 rows a rank has the 32,776 from `FROM` on, as one run
/// of 176,203,776 numbers. It gives the row of a token that it has, and zeros for any other.
#[kernel_contract(
    { build: each EMBED, FROM: 0, on: MESH },
    { build: each EMBED, FROM: 32_776, on: MESH },
    { build: each EMBED, FROM: 65_552, on: MESH },
    { build: each EMBED, FROM: 98_328, on: MESH },
    { build: each EMBED, FROM: 131_104, on: MESH },
    { build: each EMBED, FROM: 163_880, on: MESH },
    { build: each EMBED, FROM: 196_656, on: MESH },
    { build: each EMBED, FROM: 229_432, on: MESH },
)]
pub fn embed_rows<const FROM: usize, tokens: Live<ROWS>, build: Each<ROWS>>(
    tok: In![i32; tokens],
    held: In![bf16; 176_203_776],
    out: Out![bf16; tokens, 5376],
) {
    built(build {
        VOCAB: 262_208,
        HELD: 32_776,
        WIDTH: 5376,
    });
    let l = launch(
        [1],
        build {
            tok: &tok,
            held: &flat(held, ROWS),
            out: &mut out,
        },
    );
    in_ranges![];
    requires![at l: forall |t < tokens| 0 <= tok[t] && tok[t] < 262_208];
    items![tokens];
    let [token, rows] = ports![tok, flat(held, tokens)];
    out = op("coral/lookup-rows", [1, 32_776, 5376, FROM], [token, rows]);
}

/// `coral/feed-word`: the token of the host, or the output of an earlier step if there is one. A
/// row has one exactly where `has[t]` is 1: pick `src[t]` of the `prev` that the earlier step made,
/// in an array of 64. A row that the host feeds has a token of the vocabulary in `leaf`, and what
/// its `src` holds says nothing, so the program looks at the array's first entry for it. What comes
/// out is a token of the vocabulary for every live row.
#[kernel_contract(
    { build: each FEED, VOCAB: 262_208, on: MESH },
)]
pub fn feed<const VOCAB: usize, tokens: Live<ROWS>, prev: Live<KEPT>, build: Each<ROWS>>(
    leaf: In![i32; tokens],
    last: In![i64; KEPT],
    has: In![i32; tokens],
    src: In![i32; tokens],
    tok: Out![i32; tokens],
) {
    built(build { VOCAB, KEPT });
    let l = launch(
        [1],
        build {
            leaf: &leaf,
            last: &last,
            has: &has,
            src: &src,
            tok: &mut tok,
        },
    );
    in_ranges![];
    // Every row says whether it is fed, those past the live ones too, for the program asks them
    // all.
    requires![at l: forall |t < ROWS| 0 <= has[t] && has[t] <= 1];
    requires![at l: forall |t < ROWS| 1 <= has[t] ==> 0 <= src[t] && src[t] < KEPT && src[t] < prev];
    requires![at l: forall |t < ROWS| least(i32) <= src[t]];
    requires![at l: forall |t < tokens| has[t] <= 0 ==> 0 <= leaf[t] && leaf[t] < VOCAB];
    reads![at l:
        last[8 * src[t]][t < ROWS] where 1 <= has[t],
        last[8 * e][t < ROWS, e < 1] where has[t] <= 0,
    ];
    items![tokens];
    let [host] = ports![leaf];
    let pick = port![
        last[8 * src[t]][t < tokens, _ < 1, _ < 1] when has[t] where 0 <= src[t] && src[t] < prev && src[t] < KEPT
        key(kept, src[t])
    ];
    tok = op("coral/feed-word", [VOCAB], [host, pick]);
    ensures![at l: forall |t < tokens| 0 <= tok[t] && tok[t] < 262_208];
}

/// `coral/scale`: `y = x * NUM / DEN`, by 73.5.
#[kernel_contract(
    { build: each SCALE, NUM: 147, DEN: 2, on: MESH },
)]
pub fn scale<const NUM: usize, const DEN: usize, tokens: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; tokens, 5376],
    y: Out![bf16; tokens, 5376],
) {
    built(build {
        WIDTH: 5376,
        NUM,
        DEN,
    });
    launch([1], build { x: &x, y: &mut y });
    in_ranges![];
    items![tokens];
    let [row] = ports![x];
    y = op("coral/scale", [5376, NUM, DEN, code(bf16)], [row]);
}

/// `coral/rms-norm-plus-one`: `y = x / sqrt(mean(x^2) + 1 / 1,000,000) * (1 + w)`, the mean over
/// each run of `LEN` numbers, of which a row has `RUNS`, and one weight of `LEN` for all.
#[kernel_contract(
    { build: each NORM, RUNS: 1, LEN: 5376, on: MESH },
    { build: each NORM_4, RUNS: 4, LEN: 128, on: MESH },
    { build: each NORM_2, RUNS: 2, LEN: 128, on: MESH },
)]
pub fn norm<const RUNS: usize, const LEN: usize, tokens: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; tokens, RUNS * LEN],
    w: In![bf16; LEN],
    y: Out![bf16; tokens, RUNS * LEN],
) {
    built(build {
        HEADS: RUNS,
        HEAD: LEN,
        EPS_NUM: 1,
        EPS_DEN: 1_000_000,
    });
    launch(
        [1],
        build {
            x: &x,
            w: &flat(w, ROWS),
            y: &mut y,
        },
    );
    in_ranges![];
    items![tokens];
    let [row, weight] = ports![x, flat(w, tokens)];
    y = op(
        "coral/rms-norm-plus-one",
        [RUNS, LEN, 1, 1_000_000, code(bf16)],
        [row, weight],
    );
}

/// `coral/rotate`: each of 2 heads of 128 numbers turned by the row's angles.
#[kernel_contract(
    { build: each TURN_2, HEADS: 2, on: MESH },
)]
pub fn turn<const HEADS: usize, tokens: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; tokens, HEADS * 128],
    cos: In![bf16; tokens, 128],
    sin: In![bf16; tokens, 128],
    y: Out![bf16; tokens, HEADS * 128],
) {
    built(build { HEADS, HEAD: 128 });
    launch(
        [1],
        build {
            x: &x,
            cos: &cos,
            sin: &sin,
            y: &mut y,
        },
    );
    in_ranges![];
    items![tokens];
    let [keys, by_cos, by_sin] = ports![x, cos, sin];
    y = op(
        "coral/rotate",
        [1, HEADS, 128, code(bf16)],
        [keys, by_cos, by_sin],
    );
}

/// `coral/gated-gelu-tanh`: `y = gelu(gate) * up`, number by number, the gate first.
#[kernel_contract(
    { build: each GELU, WIDTH: 2688, on: MESH },
)]
pub fn gelu_gate<const WIDTH: usize, tokens: Live<ROWS>, build: Each<ROWS>>(
    gate: In![bf16; tokens, WIDTH],
    up: In![bf16; tokens, WIDTH],
    y: Out![bf16; tokens, WIDTH],
) {
    built(build { WIDTH });
    launch(
        [1],
        build {
            gate: &gate,
            up: &up,
            y: &mut y,
        },
    );
    in_ranges![];
    items![tokens];
    let [opening, passed] = ports![gate, up];
    y = op(
        "coral/gated-gelu-tanh",
        [WIDTH, code(bf16)],
        [opening, passed],
    );
}

/// `coral/matmul` with a rank's part of a weight.
#[kernel_contract(
    { build: each PRODUCT_Q, K: 5376, N0: 512, on: MESH },
    { build: each PRODUCT_KV, K: 5376, N0: 256, on: MESH },
    { build: each PRODUCT_UP, K: 5376, N0: 2688, on: MESH },
    { build: each PRODUCT_O, K: 512, N0: 5376, on: MESH },
    { build: each PRODUCT_DOWN, K: 2688, N0: 5376, on: MESH },
    { build: each PRODUCT_HEAD, K: 5376, N0: 32_776, on: MESH },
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

/// The byte of number `el` of a position's two keys, or with `value` 1 of its two values, at
/// position `i` of page `page`: a page has 128 positions of 1,024 bytes, the 256 numbers of the
/// keys in the first 512 and those of the values in the others.
pub(super) fn byte<N: IntoNum>(page: N, i: Coord, value: usize, el: Coord) -> Num {
    add(
        add(mul(131_072, page), mul(1024, i)),
        add(512 * value, mul(2, el)),
    )
}

/// Entry `p` of request `r` in a table of `entries` a request.
pub(super) fn entry(table: Buf, entries: usize, r: Coord, p: Coord) -> Num {
    table.at(add(mul(r, entries), p))
}

/// The store where a request's table lists all of its pages.
#[kernel_contract(
    { build: each KEEP, HEADS: 2, on: MESH },
    { build: each KEEP_BY_PICTURES, HEADS: 2, on: MESH },
)]
pub fn keep<
    const HEADS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    k: In![bf16; tokens, 256],
    v: In![bf16; tokens, 256],
    kv: Pool![bf16; pages],
    slots: In![i64; tokens],
    table: Table![i32; REQS of held <= 64, WHOLE_TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    built(build {
        KV_HEADS: HEADS,
        HEAD: 128,
        PAGE: 128,
        PAGES,
    });
    let l = launch(
        [1],
        build {
            k: &k,
            v: &v,
            pool: kv,
            slots: &slots,
        },
    );
    requires![at l: slots_of::<128, WHOLE_TABLE_ROW, LONGEST, 64, tokens, requests, pages, held>(slots, table, lens, starts)];
    let keys = view![
        kv[byte(p, i, 0, el)][t < tokens, _ < 1, el < 256, p < pages, i < 128]
        live (0 <= slots[t]) where slots[t] <= 128 * p + i && 128 * p + i <= slots[t]
    ];
    let values = view![
        kv[byte(p, i, 1, el)][t < tokens, _ < 1, el < 256, p < pages, i < 128]
        live (0 <= slots[t]) where slots[t] <= 128 * p + i && 128 * p + i <= slots[t]
    ];
    writes![at l: keys, values];
    items![tokens];
    let [key, value] = ports![k, v];
    output![keys] = store("coral/rotate", [1, HEADS, 128, code(bf16)], key);
    output![values] = store("coral/matmul", [1, 256, 5376, code(bf16)], value);
    in_ranges![];
}

/// The store where a request's table begins at the page `first` of its pages. What a step may
/// write follows from the positions: row `t` of request `r` is at position
/// `lens[r] - starts[r + 1] + t`, which lies in row `i` of its page `first[r] + p`.
#[kernel_contract(
    { build: each KEEP_SLID, HEADS: 2, ENTRIES: WINDOW_TABLE_ROW, on: MESH },
    { build: each KEEP_BY_PICTURES, HEADS: 2, ENTRIES: WHOLE_TABLE_ROW, on: MESH },
)]
pub fn keep_slid<
    const HEADS: usize,
    const ENTRIES: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    k: In![bf16; tokens, 256],
    v: In![bf16; tokens, 256],
    kv: Pool![bf16; pages],
    slots: In![i64; tokens],
    table: Table![i32; REQS of held <= 64, ENTRIES],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
    first: Facts![i32; REQS],
) {
    built(build {
        KV_HEADS: HEADS,
        HEAD: 128,
        PAGE: 128,
        PAGES,
    });
    let l = launch(
        [1],
        build {
            k: &k,
            v: &v,
            pool: kv,
            slots: &slots,
        },
    );
    // Rows of the pool, each by one row of the step, and none by a row past the live ones.
    requires![at l:
        forall |t < tokens| 0 <= slots[t] ==> slots[t] < 128 * pages,
        distinct |t < tokens| 0 <= slots[t] ==> slots[t],
        forall |t < ROWS - tokens| slots[t + tokens] < 0,
    ];
    // The first listed page begins at the step's first position or before it.
    requires![at l: forall |r < requests| 0 <= first[r] && 128 * first[r] <= lens[r] - starts[r + 1] + starts[r]];
    // No row that a request has from before the step is written.
    requires![at l: apart(
        |t < tokens| 0 <= slots[t] ==> slots[t],
        |r < requests, p < ENTRIES, i < 128|
            128 * (first[r] + p) + i < lens[r] - starts[r + 1] + starts[r]
            ==> 128 * table[r * ENTRIES + p] + i,
    )];
    // Each row is written where its position lies.
    requires![at l: forall |t < tokens, r < requests, p < ENTRIES, i < 128|
        starts[r] <= t && t < starts[r + 1]
            && lens[r] - starts[r + 1] + t <= 128 * (first[r] + p) + i
            && 128 * (first[r] + p) + i <= lens[r] - starts[r + 1] + t
        ==> 128 * table[r * ENTRIES + p] + i <= slots[t] && slots[t] <= 128 * table[r * ENTRIES + p] + i];
    requires![at l: forall |r < REQS| 0 <= lens[r] && lens[r] <= LONGEST];
    requires![at l: forall |r < requests| starts[r + 1] <= tokens];
    let keys = view![
        kv[byte(p, i, 0, el)][t < tokens, _ < 1, el < 256, p < pages, i < 128]
        live (0 <= slots[t]) where slots[t] <= 128 * p + i && 128 * p + i <= slots[t]
    ];
    let values = view![
        kv[byte(p, i, 1, el)][t < tokens, _ < 1, el < 256, p < pages, i < 128]
        live (0 <= slots[t]) where slots[t] <= 128 * p + i && 128 * p + i <= slots[t]
    ];
    writes![at l: keys, values];
    items![tokens];
    let [key, value] = ports![k, v];
    output![keys] = store("coral/rotate", [1, HEADS, 128, code(bf16)], key);
    output![values] = store("coral/matmul", [1, 256, 5376, code(bf16)], value);
    in_ranges![];
}

/// `coral/attention-scaled` without a window: member `j` is position `j` of the request, up to the
/// row's own.
#[kernel_contract(
    { build: each ATTEND, DIVISOR: 168, on: MESH },
    { build: each ATTEND_BY_PICTURES, DIVISOR: 168, on: MESH },
)]
pub fn attend_scaled<
    const DIVISOR: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    out: Out![bf16; tokens, 512],
    q: In![bf16; tokens, 512],
    kv: Pool![bf16; pages],
    table: Table![i32; REQS of held <= 64, WHOLE_TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    masked![none];
    built(build {
        HEADS: 4,
        KV_HEADS: 2,
        HEAD: 128,
        PAGE: 128,
        PAGES,
        TABLE_ROW: WHOLE_TABLE_ROW,
        REQUESTS: REQS,
        DIVISOR,
    });
    let l = launch(
        [1],
        build {
            q: &q,
            pool: kv,
            table: &table,
            lens: &lens,
            starts: &starts,
            out: &mut out,
        },
    );
    in_ranges![];
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let at = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<tokens, requests>(starts),
        lengths::<LONGEST, requests>(lens, starts),
        forall |x < held * WHOLE_TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= held,
        held <= 64,
    ];
    reads![at l:
        kv[byte(entry(table, WHOLE_TABLE_ROW, r, p), i, 0, el)][t < ROWS, j < LONGEST, el < 256, r < REQS, (p, i) = split(j, 128)]
            where j < lens[r],
        kv[byte(entry(table, WHOLE_TABLE_ROW, r, p), i, 1, el)][t < ROWS, j < LONGEST, el < 256, r < REQS, (p, i) = split(j, 128)]
            where j < lens[r],
    ];
    items![tokens];
    let [query] = ports![q];
    let keys = port![
        kv[byte(entry(table, WHOLE_TABLE_ROW, r, p), i, 0, el)][t < tokens, j < LONGEST, el < 256, r < requests, (p, i) = split(j, 128)]
            pin r (own(t, r)) where j <= at(t, r) members at(t, r) + 1
    ];
    let values = port![
        kv[byte(entry(table, WHOLE_TABLE_ROW, r, p), i, 1, el)][t < tokens, j < LONGEST, el < 256, r < requests, (p, i) = split(j, 128)]
            pin r (own(t, r)) where j <= at(t, r) members at(t, r) + 1
    ];
    out = op(
        "coral/attention-scaled",
        [1, 4, 2, 128, any, 0, 0, code(bf16), DIVISOR],
        [query, keys, values],
    );
}

/// `coral/attention-scaled` with a window of 1,024: a row at position `P` of its request sees the
/// positions above `P - 1024` up to `P`, and member `j` is position `low[t] + j`, `low[t]` the
/// first of them. It lies on the page `low[t] + j` over 128 of the request, of which the table
/// lists those from `first[r]` on.
/// `NAMED` is the window in the operator's words: 0 for a graph that gives it no key outside.
#[kernel_contract(
    { build: each ATTEND_SLID, NAMED: 1024, DIVISOR: 168, on: MESH },
    { build: each ATTEND_SLID, NAMED: 0, DIVISOR: 168, on: MESH },
)]
pub fn attend_slid<
    const NAMED: usize,
    const DIVISOR: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    out: Out![bf16; tokens, 512],
    q: In![bf16; tokens, 512],
    kv: Pool![bf16; pages],
    table: Table![i32; REQS of held <= 64, WINDOW_TABLE_ROW],
    listed: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lens: Facts![i32; REQS],
    first: Facts![i32; REQS],
    low: Facts![i32; tokens],
) {
    masked![none];
    built(build {
        HEADS: 4,
        KV_HEADS: 2,
        HEAD: 128,
        PAGE: 128,
        PAGES,
        TABLE_ROW: WINDOW_TABLE_ROW,
        REQUESTS: REQS,
        WINDOW: 1024,
        DIVISOR,
    });
    let l = launch(
        [1],
        build {
            q: &q,
            pool: kv,
            table: &table,
            listed: &listed,
            starts: &starts,
            out: &mut out,
        },
    );
    in_ranges![];
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let at = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<tokens, requests>(starts),
        lengths::<LONGEST, requests>(lens, starts),
    ];
    // The program counts from the first listed page, and the table has room for what it lists.
    requires![at l:
        forall |r < REQS| 0 <= listed[r] && listed[r] <= 128 * WINDOW_TABLE_ROW,
        forall |r < requests| 0 <= first[r] && first[r] <= (LONGEST - 1024) / 128 && listed[r] == lens[r] - 128 * first[r],
        forall |r < requests| lens[r] - 128 * first[r] <= 128 * WINDOW_TABLE_ROW,
    ];
    // A row's window: at most 1,024 positions, all of them listed, and fewer only from position 0.
    requires![at l:
        forall |t < tokens| 0 <= low[t] && low[t] <= LONGEST - 1024,
        forall |t < tokens, r < requests| starts[r] <= t && t < starts[r + 1] ==> 128 * first[r] <= low[t] && at(t, r) - low[t] < 1024,
        forall |t < tokens, r < requests| starts[r] <= t && t < starts[r + 1] && 1 <= low[t] ==> low[t] + 1024 <= at(t, r) + 1,
    ];
    requires![at l:
        forall |x < held * WINDOW_TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= held,
        held <= 64,
    ];
    reads![at l:
        kv[byte(entry(table, WINDOW_TABLE_ROW, r, p), i, 0, el)][t < ROWS, j < 128 * WINDOW_TABLE_ROW, el < 256, r < REQS, (p, i) = split(j, 128)]
            where j < listed[r],
        kv[byte(entry(table, WINDOW_TABLE_ROW, r, p), i, 1, el)][t < ROWS, j < 128 * WINDOW_TABLE_ROW, el < 256, r < REQS, (p, i) = split(j, 128)]
            where j < listed[r],
    ];
    items![tokens];
    let [query] = ports![q];
    let keys = port![
        kv[byte(entry(table, WINDOW_TABLE_ROW, r, p), i, 0, el)][t < tokens, j < 1024, el < 256, r < requests, p < WINDOW_TABLE_ROW, i < 128]
            pin r (own(t, r)) where j <= at(t, r) - low[t]
                && 128 * (first[r] + p) + i <= low[t] + j && low[t] + j - 128 * (first[r] + p) - i <= 0
                && 128 * p + i < listed[r]
            members at(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let values = port![
        kv[byte(entry(table, WINDOW_TABLE_ROW, r, p), i, 1, el)][t < tokens, j < 1024, el < 256, r < requests, p < WINDOW_TABLE_ROW, i < 128]
            pin r (own(t, r)) where j <= at(t, r) - low[t]
                && 128 * (first[r] + p) + i <= low[t] + j && low[t] + j - 128 * (first[r] + p) - i <= 0
                && 128 * p + i < listed[r]
            members at(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    out = op(
        "coral/attention-scaled",
        [1, 4, 2, 128, any, NAMED, 0, code(bf16), DIVISOR],
        [query, keys, values],
    );
}
