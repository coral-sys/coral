//! **The contracts of one chip for one of eight ranks of Qwen3.6 35B-A3B**: a product with a rank's
//! sizes, and the store and the attention of the one key head that a rank has, written out with the
//! bytes in plain numbers. No plan runs them: they are the second source that the contracts over
//! all ranks are held against.
use coral_one_chip_kernels::{program, programs, takes, Binary};
use coral_plan_contract_builders::{add, mul, num::IntoNum, Buf, Coord, Num};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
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

const KEEP_SLOTS: &[BinaryParam] = &[
    p("k", formats::bf16),
    p("v", formats::bf16),
    p("pool", formats::bf16),
    p("slots", formats::i64),
];
const ATTEND_SLOTS: &[BinaryParam] = &[
    p("q", formats::bf16),
    p("pool", formats::bf16),
    p("table", formats::i32),
    p("lens", formats::i32),
    p("starts", formats::i32),
    p("out", formats::bf16),
];
programs!(
    KEEP,
    KEEP_SLOTS,
    "keep_own_head_d256_c256_p6400",
    [
        ("KV_HEADS", 2),
        ("HEAD", 256),
        ("PAGE", 256),
        ("PAGES", 6400)
    ],
    [32, 512]
);
/// The attention at a step size: its rows and the most requests of it.
macro_rules! attend {
    ($rows:literal, $requests:literal) => {
        &program(
            concat!(
                "attend_own_heads_h2_g1_d256_c256_p6400_m512_r",
                $rows,
                "_q",
                $requests,
                "_bf16"
            ),
            &[
                ("ROWS", $rows),
                ("HEADS", 16),
                ("KV_HEADS", 2),
                ("HEAD", 256),
                ("PAGE", 256),
                ("PAGES", 6400),
                ("TABLE_ROW", 512),
                ("REQUESTS", $requests),
            ],
            ATTEND_SLOTS,
        )
    };
}
const ATTEND: &[&Binary] = &[attend!(32, 32), attend!(512, 256)];
programs!(
    PRODUCT_QKV,
    takes::PRODUCT,
    "product_k2048_n1024",
    [("K", 2048), ("N", 1024)],
    [32, 512]
);
programs!(
    PRODUCT_RATE,
    takes::PRODUCT,
    "product_k2048_n4",
    [("K", 2048), ("N", 4)],
    [32, 512]
);
programs!(
    PRODUCT_DOWN,
    takes::PRODUCT,
    "product_k512_n2048",
    [("K", 512), ("N", 2048)],
    [32, 512]
);
programs!(
    PRODUCT_HEAD,
    takes::PRODUCT,
    "product_k2048_n31040",
    [("K", 2048), ("N", 31040)],
    [32, 256]
);

/// The byte of number `el` of the key, or with `value` 1 of the value, at position `i` of page
/// `page` of a pool: a page has 256 positions of 1,024 bytes, the key's 512 and the value's 512.
fn byte<N: IntoNum>(page: N, i: Coord, value: usize, el: Coord) -> Num {
    add(
        add(mul(262_144, page), mul(1024, i)),
        add(512 * value, mul(2, el)),
    )
}

/// The page that entry `p` of request `r` names: a request has 512 entries.
fn page(table: Buf, r: Coord, p: Coord) -> Num {
    table.at(add(mul(r, 512), p))
}

/// The store of the key head whose first number in a row is `FIRST`.
#[kernel_contract(
    { build: each KEEP, FIRST: 0, on: MESH },
    { build: each KEEP, FIRST: 256, on: MESH },
)]
pub fn keep_own_head<
    const FIRST: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    k: In![bf16; tokens, 512],
    v: In![bf16; tokens, 512],
    kv: Pool![bf16; pages],
    slots: In![i64; tokens],
    table: Table![i32; REQS of held <= 256, 512],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    built(build {
        KV_HEADS: 2,
        HEAD: 256,
        PAGE: 256,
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
    requires![at l: slots_of::<256, 512, 131_072, 256, tokens, requests, pages, held>(slots, table, lens, starts)];
    let keys = view![
        kv[byte(p, i, 0, el)][t < tokens, _ < 1, el < 256, p < pages, i < 256]
        live (0 <= slots[t]) where slots[t] <= 256 * p + i && 256 * p + i <= slots[t]
    ];
    let values = view![
        kv[byte(p, i, 1, el)][t < tokens, _ < 1, el < 256, p < pages, i < 256]
        live (0 <= slots[t]) where slots[t] <= 256 * p + i && 256 * p + i <= slots[t]
    ];
    writes![at l: keys, values];
    items![tokens];
    let [both_keys, both_values] = ports![k, v];
    let key: [_; 256] = op("coral/slice", [1, 512, FIRST, 256], [both_keys]);
    let value: [_; 256] = op("coral/slice", [1, 512, FIRST, 256], [both_values]);
    output![keys] = store("coral/slice", [1, 512, FIRST, 256], key);
    output![values] = store("coral/slice", [1, 512, FIRST, 256], value);
    in_ranges![];
}

/// The attention of the two query heads whose first number is `OWN` in the half of the row that
/// begins at `HALF`. The row that comes out has this rank's part in every place: over all ranks
/// each place has its own rank's.
#[kernel_contract(
    { build: each ATTEND, HALF: 0, OWN: 0, on: MESH },
    { build: each ATTEND, HALF: 0, OWN: 512, on: MESH },
    { build: each ATTEND, HALF: 0, OWN: 1024, on: MESH },
    { build: each ATTEND, HALF: 0, OWN: 1536, on: MESH },
    { build: each ATTEND, HALF: 2048, OWN: 0, on: MESH },
    { build: each ATTEND, HALF: 2048, OWN: 512, on: MESH },
    { build: each ATTEND, HALF: 2048, OWN: 1024, on: MESH },
    { build: each ATTEND, HALF: 2048, OWN: 1536, on: MESH },
)]
pub fn attend_own_heads<
    const HALF: usize,
    const OWN: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    out: Out![bf16; tokens, 4096],
    q: In![bf16; tokens, 4096],
    kv: Pool![bf16; pages],
    table: Table![i32; REQS of held <= 256, 512],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    masked![none];
    built(build {
        HEADS: 16,
        KV_HEADS: 2,
        HEAD: 256,
        PAGE: 256,
        PAGES,
        TABLE_ROW: 512,
        REQUESTS: REQS,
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
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<tokens, requests>(starts),
        lengths::<131_072, requests>(lens, starts),
        forall |x < held * 512| 0 <= table[x] && table[x] < pages,
        REQS <= held,
        held <= 256,
    ];
    reads![at l:
        kv[byte(page(table, r, p), i, 0, el)][t < ROWS, j < 131_072, el < 256, r < REQS, (p, i) = split(j, 256)]
            where j < lens[r],
        kv[byte(page(table, r, p), i, 1, el)][t < ROWS, j < 131_072, el < 256, r < REQS, (p, i) = split(j, 256)]
            where j < lens[r],
    ];
    items![tokens];
    let [query] = ports![q];
    let half: [_; 2048] = op("coral/slice", [1, 4096, HALF, 2048], [query]);
    let mine: [_; 512] = op("coral/slice", [1, 2048, OWN, 512], [half]);
    let keys = port![
        kv[byte(page(table, r, p), i, 0, el)][t < tokens, j < 131_072, el < 256, r < requests, (p, i) = split(j, 256)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let values = port![
        kv[byte(page(table, r, p), i, 1, el)][t < tokens, j < 131_072, el < 256, r < requests, (p, i) = split(j, 256)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let part: [_; 512] = op(
        "coral/attention",
        [1, 2, 1, 256, any, 0, 0, code(bf16)],
        [mine, keys, values],
    );
    out = op(
        "coral/concat",
        [1, 512, 512, 512, 512, 512, 512, 512, 512],
        [part, part, part, part, part, part, part, part],
    );
}

/// `product` of the mesh, with a rank's part of a weight.
#[kernel_contract(
    { build: each PRODUCT_QKV, K: 2048, N0: 1024, PICKED: false, on: MESH },
    { build: each PRODUCT_RATE, K: 2048, N0: 4, PICKED: false, on: MESH },
    { build: each PRODUCT_DOWN, K: 512, N0: 2048, PICKED: false, on: MESH },
    { build: each PRODUCT_HEAD, K: 2048, N0: 31_040, PICKED: false, on: MESH },
    { build: each PRODUCT_HEAD, K: 2048, N0: 31_040, PICKED: true, on: MESH },
)]
pub fn product<
    const K: usize,
    const N0: usize,
    const PICKED: bool,
    emitted: Live<ROWS>,
    rows: Param,
    build: Each<ROWS>,
>(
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
    if PICKED {
        let pick_rows = facts![i32; emitted];
        requires![at l: picks::<emitted, rows>(pick_rows)];
    }
    times_one_weight(l, io);
}
