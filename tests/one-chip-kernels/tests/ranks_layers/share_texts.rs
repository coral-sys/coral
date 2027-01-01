//! **The mesh's own contracts for one of eight ranks of a layer of width 2,048**: the served texts
//! with the sizes of a rank's part. No plan runs them: they are the second reading of the contracts
//! over all ranks. The entries that they name exist nowhere.
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::expert_sums::folded_sum;
use coral_kernel_contract_parts::gate::gated_group_norm;
use coral_kernel_contract_parts::product::{product1_stored, times_one_weight};
use coral_one_chip_kernels::{programs, takes};
use coral_plan_schema::binary::formats;
use coral_plan_schema::binary::{BinaryFormat, BinaryParam, BinaryParamKind::PtrTo};

programs!(
    PRODUCT_SCORES,
    takes::PRODUCT,
    "product_k2048_n32",
    [("K", 2048), ("N", 32)],
    [32, 512]
);
programs!(
    EXPERTS_64,
    takes::EXPERTS,
    "experts_e256_k8_w2048_i64",
    [
        ("EXPERTS", 256),
        ("TOP_K", 8),
        ("HIDDEN", 2048),
        ("INNER", 64)
    ],
    [32, 512]
);
programs!(
    HEAD_NORM_4,
    takes::HEAD_NORM,
    "head_norm_h4_d128",
    [
        ("HEADS", 4),
        ("HEAD", 128),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 512]
);

/// `product` of the mesh, with a rank's part of the router.
#[kernel_contract(
    { build: each PRODUCT_SCORES, K: 2048, N0: 32, on: MESH },
)]
pub fn product<const K: usize, const N0: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: times_one_weight::Buffers<bf16, K, N0, rows>,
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

/// `experts` of the mesh, with a rank's inner numbers.
#[kernel_contract(
    { build: each EXPERTS_64, EXPERTS: 256, TOP_K: 8, HIDDEN: 2048, INNER: 64, TERMS: 2, on: MESH },
)]
pub fn experts<
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: folded_sum::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, TERMS, rows>,
) {
    built(build {
        EXPERTS,
        TOP_K,
        HIDDEN,
        INNER,
    });
    let l = launch(
        [1],
        build {
            x: &io.x,
            ids: &io.ids,
            weights: &io.weights,
            gate_up: io.gate_up,
            down: io.down,
            share: &flat(io.share, ROWS),
            out: &mut io.out,
        },
    );
    in_ranges![];
    folded_sum(l, l, l, io);
}

/// `head_norm` of the mesh, with a rank's value heads.
#[kernel_contract(
    { build: each HEAD_NORM_4, HEADS: 4, HEAD: 128, ROW: 512, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn head_norm<
    const HEADS: usize,
    const HEAD: usize,
    const ROW: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: gated_group_norm::Buffers<bf16, HEADS, HEAD, ROW, EPS_NUM, EPS_DEN, rows>,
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
            gate: &io.gate,
            y: &mut io.y,
        },
    );
    gated_group_norm(io);
    in_ranges![];
}

const fn p(name: &'static str, format: BinaryFormat) -> BinaryParam {
    BinaryParam {
        name,
        kind: PtrTo(format),
        field: None,
        range32: false,
        multiple_of: 1,
    }
}
const WIDE_PRODUCT: &[BinaryParam] = &[
    p("x", formats::bf16),
    p("w", formats::bf16),
    p("y", formats::f32),
];
const SHARED_SLOTS: &[BinaryParam] = &[
    p("x", formats::bf16),
    p("ids", formats::i32),
    p("weights", formats::f32),
    p("gate_up", formats::bf16),
    p("down", formats::bf16),
    p("shared_gate", formats::bf16),
    p("shared_up", formats::bf16),
    p("shared_down", formats::bf16),
    p("out", formats::bf16),
];
programs!(
    PRODUCT_WIDE,
    WIDE_PRODUCT,
    "product_f32_k2048_n8",
    [("K", 2048), ("N", 8)],
    [32, 512]
);
programs!(
    EXPERTS_176,
    SHARED_SLOTS,
    "experts_shared_e64_k6_i176_s352",
    [("EXPERTS", 64), ("TOP_K", 6)],
    [32, 512]
);

/// `product` of the mesh with a rank's part of a router of 64 experts, whose scores are f32.
#[kernel_contract(
    { build: each PRODUCT_WIDE, K: 2048, N0: 8, on: MESH },
)]
pub fn wide_product<const K: usize, const N0: usize, rows: Live<ROWS>, build: Each<ROWS>>(
    io: product1_stored::Buffers<bf16, f32, K, N0, rows>,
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
    product1_stored(l, io);
}

/// One rank's 176 inner numbers of each of 6 of 64 experts and its 352 of the shared block, in
/// plain numbers. An expert's gate is 176 rows of 2,048, 360,448 numbers, and its up stands behind
/// it.
#[kernel_contract(
    { build: each EXPERTS_176, EXPERTS: 64, TOP_K: 6, on: MESH },
)]
pub fn experts_shared<
    const EXPERTS: usize,
    const TOP_K: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    x: In![bf16; rows, 2048],
    ids: In![i32; rows, 6],
    weights: In![f32; rows, 6],
    gate_up: In![bf16; 46_137_344],
    down: In![bf16; 23_068_672],
    shared_gate: In![bf16; 720_896],
    shared_up: In![bf16; 720_896],
    shared_down: In![bf16; 720_896],
    out: Out![bf16; rows, 2048],
) {
    built(build { EXPERTS, TOP_K });
    let l = launch(
        [1],
        build {
            x: &x,
            ids: &ids,
            weights: &weights,
            gate_up: &flat(gate_up, ROWS),
            down: &flat(down, ROWS),
            shared_gate: &flat(shared_gate, ROWS),
            shared_up: &flat(shared_up, ROWS),
            shared_down: &flat(shared_down, ROWS),
            out: &mut out,
        },
    );
    in_ranges![];
    items![rows];
    requires![at l: forall |e < ROWS * 6| 0 <= ids[e] && ids[e] < 64];
    let [row, taken, shares, pairs, downs] =
        ports![x, ids, weights, flat(gate_up, rows), flat(down, rows)];
    let [by_gate, by_up, by_down] = ports![
        flat(shared_gate, rows),
        flat(shared_up, rows),
        flat(shared_down, rows)
    ];
    let gates: [_; 23_068_672] = op("coral/slice", [64, 720_896, 0, 360_448], [pairs]);
    let ups: [_; 23_068_672] = op("coral/slice", [64, 720_896, 360_448, 360_448], [pairs]);
    let gate: [_; 1056] = op(
        "coral/expert-product",
        [64, 6, 2048, 176, 0, 0, 64, 1, code(bf16)],
        [row, taken, gates],
    );
    let up: [_; 1056] = op(
        "coral/expert-product",
        [64, 6, 2048, 176, 0, 0, 64, 1, code(bf16)],
        [row, taken, ups],
    );
    let inner: [_; 1056] = op("coral/gated-silu", [1056, code(bf16)], [gate, up]);
    let each: [_; 12_288] = op(
        "coral/expert-product",
        [64, 6, 176, 2048, 1, 0, 64, 1, code(bf16)],
        [inner, taken, downs],
    );
    let routed: [_; 2048] = op("coral/expert-sum", [6, 2048, code(bf16)], [shares, each]);
    let block_gate: [_; 352] = op("coral/matmul", [1, 352, 2048, code(bf16)], [row, by_gate]);
    let block_up: [_; 352] = op("coral/matmul", [1, 352, 2048, code(bf16)], [row, by_up]);
    let block: [_; 352] = op(
        "coral/gated-silu",
        [352, code(bf16)],
        [block_gate, block_up],
    );
    let shared: [_; 2048] = op("coral/matmul", [1, 2048, 352, code(bf16)], [block, by_down]);
    out = op("coral/add", [2048, 2, code(bf16)], [routed, shared]);
}
