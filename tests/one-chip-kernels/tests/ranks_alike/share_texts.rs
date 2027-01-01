//! **The mesh's own contracts for one of eight ranks of Llama 3.1 8B**: the texts of
//! `coral-kernel-tpu` with the sizes of a rank's part. No plan runs them: they are the second
//! source that the contracts over all ranks are held against.
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::product::times_one_weight;
use coral_one_chip_kernels::parts::{attend_pairs, gate_two, keep_pairs, turn_heads};
use coral_one_chip_kernels::{programs, takes};
use coral_kernel_tpu::pools::PairedKv;
use coral_plan_schema::binary::BinaryParam;

const PRODUCT: &[BinaryParam] = takes::PRODUCT;
programs!(
    PRODUCT_Q,
    PRODUCT,
    "product_k4096_n512",
    [("K", 4096), ("N", 512)],
    [32, 512]
);
programs!(
    PRODUCT_KV,
    PRODUCT,
    "product_k4096_n128",
    [("K", 4096), ("N", 128)],
    [32, 512]
);
programs!(
    PRODUCT_UP,
    PRODUCT,
    "product_k4096_n1792",
    [("K", 4096), ("N", 1792)],
    [32, 512]
);
programs!(
    PRODUCT_DOWN,
    PRODUCT,
    "product_k1792_n4096",
    [("K", 1792), ("N", 4096)],
    [32, 512]
);
programs!(
    PRODUCT_O,
    PRODUCT,
    "product_k512_n4096",
    [("K", 512), ("N", 4096)],
    [32, 512]
);
programs!(
    PRODUCT_HEAD,
    PRODUCT,
    "product_k4096_n16032",
    [("K", 4096), ("N", 16032)],
    [32, 256]
);
programs!(
    TURN_4,
    takes::TURN,
    "turn_h4_d128",
    [("HEADS", 4), ("HEAD", 128)],
    [32, 64, 128, 256, 512, 1024, 2048]
);
programs!(
    TURN_1,
    takes::TURN,
    "turn_h1_d128",
    [("HEADS", 1), ("HEAD", 128)],
    [32, 512]
);
programs!(
    GATE_1792,
    takes::GATE,
    "gate_w1792",
    [("WIDTH", 1792)],
    [32, 512]
);
programs!(
    KEEP_1,
    takes::KEEP,
    "keep_g1_d128_c128_p2048",
    [
        ("KV_HEADS", 1),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", 2048)
    ],
    [32, 512]
);
programs!(
    ATTEND_4_1,
    takes::ATTEND,
    "attend_h4_g1_d128_c128_p2048_m64_q32",
    [
        ("HEADS", 4),
        ("KV_HEADS", 1),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", 2048),
        ("TABLE_ROW", 64),
        ("REQUESTS", 32)
    ],
    [32, 512]
);

/// A rank's pool: 4 query heads, 1 key and value head.
const HEADS_4_1: PairedKv = PairedKv {
    HEADS: 4,
    KV_HEADS: 1,
    HEAD: 128,
    PAGE: 128,
    Q: 512,
    KV: 128,
    ROW_BYTES: 512,
    PAGE_BYTES: 65_536,
    KV_BYTES: 256,
    MAX_LEN: 8_192,
    TABLE_ROW: 64,
    MAX_SLOTS: 32,
};

/// `product` of the mesh, with a rank's part of a weight.
#[kernel_contract(
    { build: each PRODUCT_Q, K: 4096, N0: 512, PICKED: false, on: MESH },
    { build: each PRODUCT_KV, K: 4096, N0: 128, PICKED: false, on: MESH },
    { build: each PRODUCT_UP, K: 4096, N0: 1792, PICKED: false, on: MESH },
    { build: each PRODUCT_DOWN, K: 1792, N0: 4096, PICKED: false, on: MESH },
    { build: each PRODUCT_O, K: 512, N0: 4096, PICKED: false, on: MESH },
    { build: each PRODUCT_HEAD, K: 4096, N0: 16_032, PICKED: false, on: MESH },
    { build: each PRODUCT_HEAD, K: 4096, N0: 16_032, PICKED: true, on: MESH },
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

/// `turn` of the mesh, with a rank's heads.
#[kernel_contract(
    { build: each TURN_4, HEADS: 4, HEAD: 128, on: MESH },
    { build: each TURN_1, HEADS: 1, HEAD: 128, on: MESH },
)]
pub fn turn<const HEADS: usize, const HEAD: usize, tokens: Live<ROWS>, build: Each<ROWS>>(
    io: turn_heads::Buffers<bf16, HEADS, HEAD, tokens>,
) {
    built(build { HEADS, HEAD });
    launch(
        [1],
        build {
            x: &io.x,
            cos: &io.cos,
            sin: &io.sin,
            y: &mut io.y,
        },
    );
    turn_heads(io);
    in_ranges![];
}

/// `gate` of the mesh, with a rank's share of the inner numbers.
#[kernel_contract(
    { build: each GATE_1792, WIDTH: 1792, on: MESH },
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

/// `keep` of the mesh, with a rank's key and value head.
#[kernel_contract(
    { build: each KEEP_1, S: HEADS_4_1, HIDDEN: 4096, TURNED: 128, JOINED: false, on: MESH },
)]
pub fn keep<
    const S: PairedKv,
    const HIDDEN: usize,
    const TURNED: usize,
    const JOINED: bool,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: keep_pairs::Buffers<bf16, S, HIDDEN, TURNED, JOINED, tokens, requests, pages, slots>,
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
            k: &io.k,
            v: &io.v,
            pool: io.kv,
            slots: &io.slots,
        },
    );
    keep_pairs(l, io);
    in_ranges![];
}

/// `attend` of the mesh, with a rank's heads.
#[kernel_contract(
    { build: each ATTEND_4_1, S: HEADS_4_1, on: MESH },
)]
pub fn attend<
    const S: PairedKv,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: attend_pairs::Buffers<bf16, S, tokens, requests, pages, slots>,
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
    });
    let l = launch(
        [1],
        build {
            q: &io.q,
            pool: io.kv,
            table: &io.table,
            lens: &io.lens,
            starts: &io.starts,
            out: &mut io.out,
        },
    );
    in_ranges![];
    attend_pairs(l, io);
}
