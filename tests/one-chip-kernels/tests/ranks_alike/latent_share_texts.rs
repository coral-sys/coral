//! **The contracts of one chip for one of eight ranks of DeepSeek-V2-Lite**: what comes before an
//! attention over latents, with the store, and the attention, written out with the bytes in plain
//! numbers; and the products and the gate at a rank's sizes. No plan runs them: they are the second
//! source that the contracts over all ranks are held against.
use coral_one_chip_kernels::parts::gate_two;
use coral_one_chip_kernels::{programs, takes};
use coral_plan_contract_builders::{add, mul, num::IntoNum, Buf, Coord, Num};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::paged::{lengths, rows_by_request, slots_of};
use coral_kernel_contract_parts::product::times_one_weight;
use coral_plan_schema::binary::formats;
use coral_plan_schema::binary::{BinaryFormat, BinaryParam, BinaryParamKind::PtrTo};

const fn p(name: &'static str, format: BinaryFormat) -> BinaryParam {
    BinaryParam {
        name,
        kind: PtrTo(format),
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

const STORE_SLOTS: &[BinaryParam] = &[
    p("q", formats::bf16),
    p("kv", formats::bf16),
    p("w", formats::bf16),
    p("freq", formats::f32),
    p("pos", formats::i64),
    p("pool", formats::bf16),
    p("slots", formats::i64),
    p("out", formats::bf16),
];
const ATTEND_SLOTS: &[BinaryParam] = &[
    p("q", formats::bf16),
    p("w", formats::bf16),
    p("pool", formats::bf16),
    p("table", formats::i32),
    p("lens", formats::i32),
    p("starts", formats::i32),
    p("out", formats::bf16),
];
programs!(
    STORE,
    STORE_SLOTS,
    "latent_in_h2",
    [("HEADS", 2), ("PAGES", 5120)],
    [32, 512]
);
programs!(
    ATTEND,
    ATTEND_SLOTS,
    "attend_latent_h2",
    [("HEADS", 2), ("PAGES", 5120), ("REQUESTS", 32)],
    [32, 512]
);
programs!(
    PRODUCT_Q,
    takes::PRODUCT,
    "product_k2048_n384",
    [("K", 2048), ("N", 384)],
    [32, 512]
);
programs!(
    PRODUCT_KV,
    takes::PRODUCT,
    "product_k2048_n576",
    [("K", 2048), ("N", 576)],
    [32, 512]
);
programs!(
    PRODUCT_UP,
    takes::PRODUCT,
    "product_k2048_n1368",
    [("K", 2048), ("N", 1368)],
    [32, 512]
);
programs!(
    PRODUCT_O,
    takes::PRODUCT,
    "product_k256_n2048",
    [("K", 256), ("N", 2048)],
    [32, 512]
);
programs!(
    PRODUCT_DOWN,
    takes::PRODUCT,
    "product_k1368_n2048",
    [("K", 1368), ("N", 2048)],
    [32, 512]
);
programs!(
    PRODUCT_HEAD,
    takes::PRODUCT,
    "product_k2048_n12800",
    [("K", 2048), ("N", 12800)],
    [32]
);
programs!(
    GATE_1368,
    takes::GATE,
    "gate_w1368",
    [("WIDTH", 1368)],
    [32, 512]
);

/// The byte of number `el` of the value that begins at byte `at` of position `i` of page `page`: a
/// page has 128 positions of 1,280 bytes, the latent's 1,024, the key's 128, and 128 that are free.
fn byte<N: IntoNum>(page: N, i: Coord, at: usize, el: Coord) -> Num {
    add(add(mul(163_840, page), mul(1280, i)), add(at, mul(2, el)))
}

/// The page that entry `p` of request `r` names: a request has 1,024 entries.
fn page(table: Buf, r: Coord, p: Coord) -> Num {
    table.at(add(mul(r, 1024), p))
}

/// The latent normed, the queries of two heads and the key turned, and the latent and the key
/// stored.
#[kernel_contract(
    { build: each STORE, HEADS: 2, on: MESH },
)]
pub fn latent_in<
    const HEADS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    q: In![bf16; tokens, 384],
    kv: In![bf16; tokens, 576],
    w: In![bf16; 512],
    freq: In![f32; 32],
    pos: In![i64; tokens],
    pool: Pool![bf16; pages],
    out: Out![bf16; tokens, 384],
    slots: In![i64; tokens],
    table: Table![i32; REQS of held <= 32, 1024],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    built(build { HEADS, PAGES });
    let l = launch(
        [1],
        build {
            q: &q,
            kv: &kv,
            w: &flat(w, ROWS),
            freq: &flat(freq, ROWS),
            pos: &pos,
            pool: pool,
            slots: &slots,
            out: &mut out,
        },
    );
    requires![at l: forall |t < tokens| 0 <= pos[t] && pos[t] < 131_072];
    requires![at l: slots_of::<128, 1024, 131_072, 32, tokens, requests, pages, held>(slots, table, lens, starts)];
    let latent_cell = view![
        pool[byte(p, i, 0, el)][t < tokens, _ < 1, el < 512, p < pages, i < 128]
        live (0 <= slots[t]) where slots[t] <= 128 * p + i && 128 * p + i <= slots[t]
    ];
    let key_cell = view![
        pool[byte(p, i, 1024, el)][t < tokens, _ < 1, el < 64, p < pages, i < 128]
        live (0 <= slots[t]) where slots[t] <= 128 * p + i && 128 * p + i <= slots[t]
    ];
    writes![at l: latent_cell, key_cell];
    items![tokens];
    let [at, queries, row, weight, turns] = ports![pos, q, kv, flat(w, tokens), flat(freq, tokens)];
    let latent: [_; 512] = op("coral/slice", [1, 576, 0, 512], [row]);
    let normed: [_; 512] = op(
        "coral/rms-norm",
        [1, 512, 1, 1_000_000, code(bf16)],
        [latent, weight],
    );
    let cosines: [_; 32] = op("coral/turn-cos", [1, 32, code(f32)], [at, turns]);
    let sines: [_; 32] = op("coral/turn-sin", [1, 32, code(f32)], [at, turns]);
    let first: [_; 256] = op("coral/slice", [2, 192, 0, 128], [queries]);
    let last: [_; 128] = op("coral/slice", [2, 192, 128, 64], [queries]);
    let turned: [_; 128] = op(
        "coral/rotate-pairs",
        [1, 2, 64, code(bf16)],
        [last, cosines, sines],
    );
    out = op("coral/concat", [2, 128, 64], [first, turned]);
    let behind: [_; 64] = op("coral/slice", [1, 576, 512, 64], [row]);
    let key: [_; 64] = op(
        "coral/rotate-pairs",
        [1, 1, 64, code(bf16)],
        [behind, cosines, sines],
    );
    output![latent_cell] = store("coral/rms-norm", [1, 512, 1, 1_000_000, code(bf16)], normed);
    output![key_cell] = store("coral/rotate-pairs", [1, 1, 64, code(bf16)], key);
    in_ranges![];
}

/// The attention of two heads over the latents and keys of their pool.
#[kernel_contract(
    { build: each ATTEND, HEADS: 2, on: MESH },
)]
pub fn attend_latent<
    const HEADS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    q: In![bf16; tokens, 384],
    w: In![bf16; 262_144],
    pool: Pool![bf16; pages],
    out: Out![bf16; tokens, 256],
    table: Table![i32; REQS of held <= 32, 1024],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    masked![none];
    built(build {
        HEADS,
        PAGES,
        REQUESTS: REQS,
    });
    let l = launch(
        [1],
        build {
            q: &q,
            w: &flat(w, ROWS),
            pool: pool,
            table: &table,
            lens: &lens,
            starts: &starts,
            out: &mut out,
        },
    );
    in_ranges![];
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<tokens, requests>(starts),
        lengths::<131_072, requests>(lens, starts),
        forall |x < held * 1024| 0 <= table[x] && table[x] < pages,
        REQS <= held,
        held <= 32,
    ];
    // The 640 numbers of a position, the free ones too, of every page that a request has begun.
    reads![at l:
        pool[byte(page(table, r, p), i, 0, el)][r < REQS, j < 131_072, el < 640, (p, i) = split(j, 128)]
            where 128 * p < lens[r],
    ];
    items![tokens];
    let [queries, weight] = ports![q, flat(w, tokens)];
    let latents = port![
        pool[byte(page(table, r, p), i, 0, el)][t < tokens, j < 131_072, el < 512, r < requests, (p, i) = split(j, 128)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let keys = port![
        pool[byte(page(table, r, p), i, 1024, el)][t < tokens, j < 131_072, el < 64, r < requests, (p, i) = split(j, 128)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let first: [_; 256] = op("coral/slice", [2, 192, 0, 128], [queries]);
    let turned: [_; 128] = op("coral/slice", [2, 192, 128, 64], [queries]);
    out = op(
        "coral/mla-attend-latent",
        [
            1,
            2,
            128,
            64,
            512,
            128,
            1_419_538_855_528_081_usize,
            1_125_899_906_842_624_usize,
            code(bf16),
        ],
        [first, turned, weight, latents, keys],
    );
}

/// `product` of the mesh, with a rank's part of a weight.
#[kernel_contract(
    { build: each PRODUCT_Q, K: 2048, N0: 384, on: MESH },
    { build: each PRODUCT_KV, K: 2048, N0: 576, on: MESH },
    { build: each PRODUCT_UP, K: 2048, N0: 1368, on: MESH },
    { build: each PRODUCT_O, K: 256, N0: 2048, on: MESH },
    { build: each PRODUCT_DOWN, K: 1368, N0: 2048, on: MESH },
    { build: each PRODUCT_HEAD, K: 2048, N0: 12_800, on: MESH },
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

/// `gate` of the mesh, with a rank's share of the dense layer's inner numbers.
#[kernel_contract(
    { build: each GATE_1368, WIDTH: 1368, on: MESH },
)]
pub fn gate<const WIDTH: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: gate_two::Buffers<bf16, WIDTH, rows>,
) {
    built(build { WIDTH });
    launch(
        [1],
        build {
            gate: &io.gate,
            up: &io.up,
            y: &mut io.y,
        },
    );
    gate_two(io);
    in_ranges![];
}
