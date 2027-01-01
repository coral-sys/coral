//! **The contracts of one chip for the whole of DeepSeek-V2-Lite's attention**: what comes before
//! it, with the store, and the attention, for all 16 heads, written out with the bytes in plain
//! numbers; and the products that no chip has a part of. No plan runs them: they are the second
//! source that the contracts of the dealt form are held against.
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
    p("cos", formats::f32),
    p("sin", formats::f32),
    p("pool", formats::bf16),
    p("slots", formats::i64),
    p("out", formats::bf16),
];
const ANGLES_SLOTS: &[BinaryParam] = &[
    p("pos", formats::i64),
    p("table", formats::f32),
    p("cos", formats::f32),
    p("sin", formats::f32),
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
    "latent_in_h16",
    [("HEADS", 16), ("PAGES", 20480)],
    [32, 64, 128, 256, 512, 1024, 2048]
);
programs!(
    ANGLES,
    ANGLES_SLOTS,
    "angles_of_v2",
    [("TABLE_ROWS", 131072)],
    [32, 64, 128, 256, 512, 1024, 2048]
);
programs!(
    ATTEND,
    ATTEND_SLOTS,
    "attend_latent_h16",
    [("HEADS", 16), ("PAGES", 20480)],
    [32, 64, 128, 256, 512, 1024, 2048]
);
programs!(
    PRODUCT_Q,
    takes::PRODUCT,
    "product_k2048_n3072",
    [("K", 2048), ("N", 3072)],
    [32, 64, 128, 256, 512, 1024, 2048]
);
programs!(
    PRODUCT_KV,
    takes::PRODUCT,
    "product_k2048_n576",
    [("K", 2048), ("N", 576)],
    [32, 64, 128, 256, 512, 1024, 2048]
);
programs!(
    PRODUCT_O,
    takes::PRODUCT,
    "product_k2048_n2048",
    [("K", 2048), ("N", 2048)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

/// The byte of number `el` of the value that begins at byte `at` of position `i` of page `page`: a
/// page has 256 positions of 1,280 bytes, the latent's 1,024, the key's 128, and 128 that are free.
fn byte<N: IntoNum>(page: N, i: Coord, at: usize, el: Coord) -> Num {
    add(add(mul(327_680, page), mul(1280, i)), add(at, mul(2, el)))
}

/// The page that entry `p` of request `r` names: a request has 512 entries.
fn page(table: Buf, r: Coord, p: Coord) -> Num {
    table.at(add(mul(r, 512), p))
}

/// The latent normed, the queries of 16 heads and the key turned, and the latent and the key
/// stored.
#[kernel_contract(
    { build: each STORE, HEADS: 16, on: MESH },
)]
pub fn latent_in<
    const HEADS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    q: In![bf16; tokens, 3072],
    kv: In![bf16; tokens, 576],
    w: In![bf16; 512],
    cos: In![f32; tokens, 32],
    sin: In![f32; tokens, 32],
    pool: Pool![bf16; pages],
    out: Out![bf16; tokens, 3072],
    slots: In![i64; tokens],
    table: Table![i32; REQS of held <= 256, 512],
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
            cos: &cos,
            sin: &sin,
            pool: pool,
            slots: &slots,
            out: &mut out,
        },
    );
    requires![at l: slots_of::<256, 512, 131_072, 256, tokens, requests, pages, held>(slots, table, lens, starts)];
    let latent_cell = view![
        pool[byte(p, i, 0, el)][t < tokens, _ < 1, el < 512, p < pages, i < 256]
        live (0 <= slots[t]) where slots[t] <= 256 * p + i && 256 * p + i <= slots[t]
    ];
    let key_cell = view![
        pool[byte(p, i, 1024, el)][t < tokens, _ < 1, el < 64, p < pages, i < 256]
        live (0 <= slots[t]) where slots[t] <= 256 * p + i && 256 * p + i <= slots[t]
    ];
    writes![at l: latent_cell, key_cell];
    items![tokens];
    let [queries, row, weight, cosines, sines] = ports![q, kv, flat(w, tokens), cos, sin];
    let latent: [_; 512] = op("coral/slice", [1, 576, 0, 512], [row]);
    let normed: [_; 512] = op(
        "coral/rms-norm",
        [1, 512, 1, 1_000_000, code(bf16)],
        [latent, weight],
    );
    let first: [_; 2048] = op("coral/slice", [16, 192, 0, 128], [queries]);
    let last: [_; 1024] = op("coral/slice", [16, 192, 128, 64], [queries]);
    let turned: [_; 1024] = op(
        "coral/rotate-pairs",
        [1, 16, 64, code(bf16)],
        [last, cosines, sines],
    );
    out = op("coral/concat", [16, 128, 64], [first, turned]);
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

/// The angles of each row's position: the table's row, its first half and its second.
#[kernel_contract(
    { build: each ANGLES, TABLE_ROWS: 131_072, on: MESH },
)]
pub fn angles<const TABLE_ROWS: usize, tokens: Live<ROWS>, build: Each<ROWS>>(
    pos: In![i64; tokens],
    table: In![f32; 131_072, 64],
    cos: Out![f32; tokens, 32],
    sin: Out![f32; tokens, 32],
) {
    built(build { TABLE_ROWS });
    let l = launch(
        [1],
        build {
            pos: &pos,
            table: &table,
            cos: &mut cos,
            sin: &mut sin,
        },
    );
    requires![at l: forall |t < tokens| 0 <= pos[t] && pos[t] < 131_072];
    items![tokens];
    let [at, rows] = ports![pos, flat(table, tokens)];
    let row: [_; 64] = op("coral/lookup", [1, 131_072, 64], [at, rows]);
    cos = op("coral/repeat-slice", [64, 0, 32, 1], [row]);
    sin = op("coral/repeat-slice", [64, 32, 32, 1], [row]);
    in_ranges![];
}

/// The attention of 16 heads over the latents and keys of their pool.
#[kernel_contract(
    { build: each ATTEND, HEADS: 16, on: MESH },
)]
pub fn attend_latent<
    const HEADS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    q: In![bf16; tokens, 3072],
    w: In![bf16; 2_097_152],
    pool: Pool![bf16; pages],
    out: Out![bf16; tokens, 2048],
    table: Table![i32; REQS of held <= 256, 512],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    masked![none];
    built(build { HEADS, PAGES });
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
        forall |x < held * 512| 0 <= table[x] && table[x] < pages,
        REQS <= held,
        held <= 256,
    ];
    // The 640 numbers of a position, the free ones too, of every page that a request has begun.
    reads![at l:
        pool[byte(page(table, r, p), i, 0, el)][r < REQS, j < 131_072, el < 640, (p, i) = split(j, 256)]
            where 256 * p < lens[r],
    ];
    items![tokens];
    let [queries, weight] = ports![q, flat(w, tokens)];
    let latents = port![
        pool[byte(page(table, r, p), i, 0, el)][t < tokens, j < 131_072, el < 512, r < requests, (p, i) = split(j, 256)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let keys = port![
        pool[byte(page(table, r, p), i, 1024, el)][t < tokens, j < 131_072, el < 64, r < requests, (p, i) = split(j, 256)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let first: [_; 2048] = op("coral/slice", [16, 192, 0, 128], [queries]);
    let turned: [_; 1024] = op("coral/slice", [16, 192, 128, 64], [queries]);
    out = op(
        "coral/mla-attend-latent",
        [
            1,
            16,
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

/// `product` of the mesh, at the whole's sizes.
#[kernel_contract(
    { build: each PRODUCT_Q, K: 2048, N0: 3072, on: MESH },
    { build: each PRODUCT_KV, K: 2048, N0: 576, on: MESH },
    { build: each PRODUCT_O, K: 2048, N0: 2048, on: MESH },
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
