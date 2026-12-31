//! The FP8 contracts, each whole against one written here by hand from the kernels' sources and
//! manifests: where a row's codes and their scales lie, which scale belongs to which code, and
//! where the second and third weight of a product begin. Six rows are captured, so the scales have
//! two rows of padding.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
mod hand;

use coral_kernel_h100::declared::table_digest_of;
use coral_kernel_h100::contracts::products::fp8_many_rows::{fp8_many1, fp8_many2, fp8_many3};
use coral_kernel_h100::contracts::products::fp8_matmul::{fp8_matmul1, fp8_matmul2, fp8_matmul3};
use coral_kernel_h100::contracts::rows::quantize::quantize_by_group;
use coral_plan_schema::binary::{codec_place, formats, scaled_with};
use coral_plan_schema::data::*;
use hand::*;
use VarWire::Dim;

const N: i64 = 6;
/// The rows of scales: `N` rounded up to 4.
const PADDED: i64 = 8;
const B: i64 = 128;

/// The numbers of the formats before a plan gives its own: bf16, f32, codes with their scales.
fn codecs() -> [u64; 3] {
    [
        codec_place(formats::bf16),
        codec_place(formats::f32),
        scaled_with(formats::fp8_e4m3).expect("a pair").1,
    ]
}

fn at(constant: i64, terms: &[(i64, u64)]) -> AffineWire {
    with(
        sum(
            constant,
            &terms.iter().map(|(c, d)| (*c, Dim(*d))).collect::<Vec<_>>(),
        ),
        &[],
    )
}

/// `x == size * p + (p + 1)` for coordinates `x` and `p`, as two guards.
fn split(x: u64, size: i64, p: u64) -> [AffineWire; 2] {
    [
        at(0, &[(1, x), (-size, p), (-1, p + 1)]),
        at(0, &[(-1, x), (size, p), (1, p + 1)]),
    ]
}

/// A code of one byte at `code` of buffer `codes` and its scale of four at `scale` of `scales`: the
/// code alone is the element's own.
fn coded(
    bounds: &[LinearWire],
    guards: Vec<AffineWire>,
    codes: (u64, AffineWire),
    scales: (u64, AffineWire),
    written: bool,
) -> ViewWire {
    let mut out = view(codes.0, bounds, codes.1, 1, codecs()[2], written);
    out.cells
        .extend(view(scales.0, &[], scales.1, 4, 0, false).cells);
    out.guards = guards;
    out
}

/// `n` rows of `k` codes in buffer `codes`; the scales of a group stand together, `PADDED` of them.
fn rows_coded(n: &LinearWire, k: i64, codes: u64, scales: u64, written: bool) -> ViewWire {
    let bounds = [n.clone(), size(1), size(k), size(k / B), size(B)];
    let scale = at(0, &[(4 * PADDED, 3), (4, 0)]);
    coded(
        &bounds,
        split(2, B, 3).to_vec(),
        (codes, at(0, &[(k, 0), (1, 2)])),
        (scales, scale),
        written,
    )
}

/// Rows of buffer `b`, `a` of them with `len` f32 each, `apart` f32 from one to the next.
fn scales(b: u64, a: i64, len: i64, apart: i64, written: bool) -> ViewWire {
    view(
        b,
        &[size(a), size(1), size(len)],
        at(0, &[(4 * apart, 0), (4, 2)]),
        4,
        codecs()[1],
        written,
    )
}

fn port(view: ViewWire) -> PortWire {
    PortWire {
        view,
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

fn output(view: ViewWire, node: u64) -> OutputWire {
    OutputWire {
        view,
        source: OperandWire::Body(node),
        live: vec![],
        pin: None,
    }
}

/// One launch over `N` captured rows.
fn alone(
    blocks: i64,
    threads: i64,
    args: Vec<ArgWire>,
    reads: Vec<ViewWire>,
    writes: Vec<ViewWire>,
) -> Vec<EventWire> {
    let launch = LaunchWire {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: [blocks, 1, 1].map(number).to_vec(),
        block: [threads, 1, 1].map(number).to_vec(),
        peer: None,
        args,
        comm: None,
    };
    let int_pre = within(ROWS, 0, N).to_vec();
    vec![EventWire {
        launches: vec![launch],
        preds: vec![],
        reads,
        writes,
        int_pre,
        int_post: vec![],
    }]
}

/// The contract of row `$nth`, its build, its operations with their words, and its buffers' bytes.
macro_rules! said {
    ($contract:ident, $nth:expr) => {{
        let variant = $contract::variant($nth, ROWS, N as usize).expect("a row");
        let ops: Vec<_> = variant
            .ops()
            .expect("its operations")
            .into_iter()
            .map(|o| (o.1, o.2))
            .collect();
        let bytes: Vec<_> = variant
            .bytes()
            .expect("its buffers")
            .into_iter()
            .map(|b| b.1.unwrap_or(0))
            .collect();
        (
            variant.contract().expect("its contract"),
            variant.entries().expect("its build").join(" "),
            ops,
            bytes,
        )
    }};
}

type Ops = Vec<(&'static str, Vec<Option<u64>>)>;

fn ops(of: &[(&'static str, &[i64])]) -> Ops {
    of.iter()
        .map(|(op, words)| (*op, words.iter().map(|w| u64::try_from(*w).ok()).collect()))
        .collect()
}

fn bytes(of: &[i64]) -> Vec<u64> {
    of.iter()
        .map(|n| u64::try_from(*n).expect("a size"))
        .collect()
}

/// Input 0, codes 1, scales 2. The kernel writes the scales of its rows and leaves the padding.
#[test]
fn a_row_is_rounded_with_a_scale_a_group() {
    let [bf16, _, _] = codecs();
    for (nth, k, blocks) in [(0, 2048, 3), (1, 4096, 6)] {
        let (got, build, of, buffers) = said!(quantize_by_group, nth);
        let x = |n: LinearWire| rows_of(0, &n, k, 2 * k, (2, bf16), false);
        let numbers = [
            long(N * k / B),
            int(0x2EDB_E6FF),
            int(0xC3E0_0000),
            int(0x43E0_0000),
            int(k / B),
            int(PADDED),
        ];
        let hand = ContractWire {
            events: alone(
                blocks,
                256,
                (0..3).map(|b| pointer(b, 0)).chain(numbers).collect(),
                vec![x(size(N))],
                vec![
                    rows_coded(&size(N), k, 1, 2, true),
                    scales(2, k / B, N, PADDED, true),
                ],
            ),
            items: with(live(ROWS), &[]),
            inputs: vec![port(x(live(ROWS)))],
            body: vec![BodyNodeWire {
                op: 0,
                args: vec![OperandWire::Input(0)],
                len: number(k),
            }],
            outputs: vec![output(rows_coded(&live(ROWS), k, 1, 2, true), 0)],
        };
        assert_eq!(differ(&got, &hand), Vec::<String>::new(), "{k}");
        assert_eq!(
            (build.as_str(), of),
            (
                "act8_mn_bf16_e4m3_g128",
                ops(&[("coral/quant-fp8-e4m3", &[1, k, B, 0])])
            )
        );
        assert_eq!(
            buffers,
            bytes(&[2 * N * k, N * k, 4 * PADDED * (k / B)]),
            "{k}"
        );
    }
}

/// The rows' codes 0 and scales 1, the weights' codes 2 and scales 3, the result 4: a product of
/// rows of `k` with weights of `outs` outputs. The plan keeps several weights as one matrix, one
/// behind another, and cuts them out of it; `said` are the operations.
fn product(k: i64, outs: &[i64]) -> (ContractWire, Ops) {
    let ([bf16, _, _], all, groups) = (codecs(), outs.iter().sum::<i64>(), k / B);
    let before = |i: usize| outs[..i].iter().sum::<i64>();
    // The event reads the matrix row by row. For an item it is one list, whose place gives the row
    // and the column, and each of them its block.
    let read = coded(
        &[
            size(all),
            size(1),
            size(k),
            size(all / B),
            size(B),
            size(groups),
            size(B),
        ],
        [split(0, B, 3), split(2, B, 5)].concat(),
        (2, at(0, &[(k, 0), (1, 2)])),
        (3, at(0, &[(4 * groups, 3), (4, 5)])),
        false,
    );
    let weight = coded(
        &[
            live(ROWS),
            size(1),
            size(all * k),
            size(all),
            size(k),
            size(all / B),
            size(B),
            size(groups),
            size(B),
        ],
        [split(2, k, 3), split(3, B, 5), split(4, B, 7)].concat(),
        (2, at(0, &[(1, 2)])),
        (3, at(0, &[(4 * groups, 5), (4, 7)])),
        false,
    );
    let result = |n: &LinearWire, i: usize| {
        view(
            4,
            &[n.clone(), size(1), size(outs[i])],
            at(2 * before(i), &[(2 * all, 0), (2, 2)]),
            2,
            bf16,
            true,
        )
    };
    // The cuts, then the products, each an operation of its own, also where two have the same
    // words.
    let (mut said, mut body): (Vec<(&str, Vec<i64>)>, Vec<BodyNodeWire>) = (vec![], vec![]);
    let mut node = |op: (&'static str, Vec<i64>), args: Vec<OperandWire>, len: i64| {
        body.push(BodyNodeWire {
            op: said.len() as u64,
            args,
            len: number(len),
        });
        said.push(op);
    };
    let cuts = if outs.len() == 1 { 0 } else { outs.len() };
    for (i, out) in outs.iter().enumerate().take(cuts) {
        node(
            ("coral/slice", vec![1, all * k, before(i) * k, out * k]),
            vec![OperandWire::Input(1)],
            out * k,
        );
    }
    for (i, out) in outs.iter().enumerate() {
        let w = if cuts == 0 {
            OperandWire::Input(1)
        } else {
            OperandWire::Body(i as u64)
        };
        node(
            ("coral/matmul", vec![1, *out, k, 0]),
            vec![OperandWire::Input(0), w],
            *out,
        );
    }
    let args = [pointer(4, 0), pointer(3, 0), int(N), ArgWire::Null]
        .into_iter()
        .chain([2, 0, 1, 4].map(|b| pointer(b, 0)));
    let reads = vec![
        rows_coded(&size(N), k, 0, 1, false),
        scales(1, groups, PADDED, PADDED, false),
        read,
        scales(3, all / B, groups, groups, false),
    ];
    let contract = ContractWire {
        events: alone(
            132,
            384,
            args.collect(),
            reads,
            (0..outs.len()).map(|i| result(&size(N), i)).collect(),
        ),
        items: with(live(ROWS), &[]),
        inputs: vec![port(rows_coded(&live(ROWS), k, 0, 1, false)), port(weight)],
        body,
        outputs: (0..outs.len())
            .map(|i| output(result(&live(ROWS), i), (cuts + i) as u64))
            .collect(),
    };
    let words = |of: &[i64]| of.iter().map(|w| u64::try_from(*w).ok()).collect();
    (
        contract,
        said.iter().map(|(op, of)| (*op, words(of))).collect(),
    )
}

#[test]
fn a_product_reads_each_code_with_its_own_scale() {
    let mut all = vec![];
    all.push((said!(fp8_matmul1, 0), 4096, vec![2048]));
    all.push((said!(fp8_matmul2, 0), 2048, vec![8192, 4096]));
    all.push((said!(fp8_matmul3, 0), 2048, vec![8192, 512, 512]));
    // DeepSeek-V4-Flash's, on one of four GPUs: 16 heads of 512, and the row of 4,096.
    for (nth, k, out) in [(1, 1024, 16 * 512), (2, 2048, 4096)] {
        all.push((said!(fp8_matmul1, nth), k, vec![out]));
    }
    for (nth, outs) in [(1, vec![1024, 512]), (2, vec![512, 512])] {
        all.push((said!(fp8_matmul2, nth), 4096, outs));
    }
    for ((got, build, of, buffers), k, outs) in all {
        let whole = outs.iter().sum::<i64>();
        assert_eq!(build, format!("dgswab_n{whole}_k{k}_b128x16_s8_c1"));
        let (hand, said) = product(k, &outs);
        assert_eq!(differ(&got, &hand), Vec::<String>::new(), "{build}");
        assert_eq!(of, said, "{build}");
        let sizes = [
            N * k,
            4 * PADDED * (k / B),
            whole * k,
            4 * (whole / B) * (k / B),
            2 * N * whole,
        ];
        assert_eq!(buffers, bytes(&sizes), "{build}");
    }
}

/// The kernel for 32 rows and more: the contract is that of [`product`], so a plan finds the same
/// value, and its one launch is DeepGEMM's (`sm90_fp8_gemm_1d2d_impl`): the weight's scales, no
/// layout of groups, the three sizes, then the maps of the rows, of the weight, of the result and
/// of the rows' scales. `threads`: 384 where a tile has more than 128 rows or more than 128
/// outputs. The four builds of `c2a` and `c2b` take the same: that two blocks work as a cluster
/// stands in their manifests and in their launch digests, so each has another digest than any build
/// without one.
#[test]
fn a_product_of_many_rows_is_the_same_by_another_kernel() {
    type Case = (
        (ContractWire, String, Ops, Vec<u64>),
        i64,
        Vec<i64>,
        &'static str,
        i64,
    );
    let all: [Case; 9] = [
        (said!(fp8_many1, 0), 4096, vec![2048], "b32x16_s16_c1", 256),
        (said!(fp8_many1, 1), 4096, vec![2048], "b64x128_s8_c1", 256),
        (said!(fp8_many1, 2), 4096, vec![2048], "b256x128_s3_c1", 384),
        (
            said!(fp8_many2, 0),
            2048,
            vec![8192, 4096],
            "b32x96_s13_c1",
            256,
        ),
        (
            said!(fp8_many2, 1),
            2048,
            vec![8192, 4096],
            "b128x192_s4_c2b",
            384,
        ),
        (
            said!(fp8_many2, 2),
            2048,
            vec![8192, 4096],
            "b256x128_s3_c2a",
            384,
        ),
        (
            said!(fp8_many3, 0),
            2048,
            vec![8192, 512, 512],
            "b32x80_s15_c1",
            256,
        ),
        (
            said!(fp8_many3, 1),
            2048,
            vec![8192, 512, 512],
            "b128x144_s5_c2b",
            384,
        ),
        (
            said!(fp8_many3, 2),
            2048,
            vec![8192, 512, 512],
            "b128x192_s4_c2b",
            384,
        ),
    ];
    let mut digests = vec![];
    for ((got, build, of, buffers), k, outs, tile, threads) in all {
        digests.push(table_digest_of(&build).expect("a build of the table"));
        let whole = outs.iter().sum::<i64>();
        assert_eq!(build, format!("dg1d2d_n{whole}_k{k}_{tile}"));
        let (mut hand, said) = product(k, &outs);
        let launch = &mut hand.events[0].launches[0];
        launch.block = [threads, 1, 1].map(number).to_vec();
        launch.args = [pointer(3, 0), ArgWire::Null, int(N), int(whole), int(k)]
            .into_iter()
            .chain([0, 2, 4, 1].map(|b| pointer(b, 0)))
            .collect();
        assert_eq!(differ(&got, &hand), Vec::<String>::new(), "{build}");
        assert_eq!(of, said, "{build}");
        let sizes = [
            N * k,
            4 * PADDED * (k / B),
            whole * k,
            4 * (whole / B) * (k / B),
            2 * N * whole,
        ];
        assert_eq!(buffers, bytes(&sizes), "{build}");
    }
    digests.sort();
    digests.dedup();
    assert_eq!(
        digests.len(),
        9,
        "each build is launched by a digest of its own"
    );
}

/// DeepSeek-V4-Flash's products for 32 rows and more, on one of four GPUs: each says what the
/// kernel for fewer rows says of the same weights, and only the launch is the other kernel's. A
/// tile of 128 rows or more has 384 threads, any other 256 (the manifests' `block`).
#[test]
fn the_products_of_four_gpus_keep_their_value_from_32_rows_on() {
    let mut all = vec![];
    for (from, k, out, tiles) in [
        (
            7,
            1024,
            8192,
            &["b32x64_s16_c1", "b256x128_s3_c1", "b256x128_s3_c2a"][..],
        ),
        (
            10,
            2048,
            4096,
            &["b32x32_s16_c1", "b128x128_s5_c1", "b256x128_s3_c2a"],
        ),
        // The steps over draft tokens, then pieces of prompts of 128 rows and of 1,024.
        (13, 1024, 8192, &["b64x64_s13_c1", "b64x96_s10_c2b"]),
        (15, 2048, 4096, &["b64x32_s16_c1", "b64x96_s10_c1"]),
        (17, 1024, 8192, &["b64x128_s8_c1"]),
        (18, 2048, 4096, &["b64x64_s13_c1", "b256x128_s3_c1"]),
    ] {
        all.extend(
            (from..)
                .zip(tiles)
                .map(|(nth, tile)| (said!(fp8_many1, nth), k, vec![out], *tile)),
        );
    }
    for (from, outs, tiles) in [
        (
            5,
            vec![1024, 512],
            &["b32x16_s16_c1", "b64x96_s10_c1", "b128x192_s4_c1"][..],
        ),
        (
            8,
            vec![512, 512],
            &["b32x16_s16_c1", "b64x64_s13_c1", "b128x128_s5_c1"],
        ),
        (11, vec![1024, 512], &["b64x16_s16_c1", "b64x48_s15_c1"]),
        (13, vec![512, 512], &["b64x16_s16_c1", "b64x32_s16_c1"]),
        (15, vec![1024, 512], &["b64x32_s16_c1", "b128x96_s7_c1"]),
        (17, vec![512, 512], &["b64x128_s8_c1"]),
        // Pieces of 4,096 rows.
        (18, vec![1024, 512], &["b128x192_s4_c2b"]),
        (19, vec![512, 512], &["b256x128_s3_c1"]),
    ] {
        all.extend(
            (from..)
                .zip(tiles)
                .map(|(nth, tile)| (said!(fp8_many2, nth), 4096, outs.clone(), *tile)),
        );
    }
    let mut digests = vec![];
    for ((got, build, of, buffers), k, outs, tile) in all {
        let whole = outs.iter().sum::<i64>();
        assert_eq!(build, format!("dg1d2d_n{whole}_k{k}_{tile}"));
        digests.push(table_digest_of(&build).expect("a build of the table"));
        let (mut hand, said) = product(k, &outs);
        let launch = &mut hand.events[0].launches[0];
        let wide = tile.starts_with("b128") || tile.starts_with("b256");
        launch.block = [if wide { 384 } else { 256 }, 1, 1].map(number).to_vec();
        launch.args = [pointer(3, 0), ArgWire::Null, int(N), int(whole), int(k)]
            .into_iter()
            .collect();
        launch.args.extend([0, 2, 4, 1].map(|b| pointer(b, 0)));
        assert_eq!(differ(&got, &hand), Vec::<String>::new(), "{build}");
        assert_eq!(of, said, "{build}");
        let sizes = [
            N * k,
            4 * PADDED * (k / B),
            whole * k,
            4 * (whole / B) * (k / B),
            2 * N * whole,
        ];
        assert_eq!(buffers, bytes(&sizes), "{build}");
    }
    digests.sort();
    digests.dedup();
    assert_eq!(
        digests.len(),
        28,
        "each build is launched by a digest of its own"
    );
}

/// What the rounding stores is what the products read, cell for cell: a plan finds the value by the
/// view alone.
#[test]
fn a_product_reads_what_the_rounding_stored() {
    let of = |v: &ViewWire| {
        (
            v.bounds.clone(),
            v.guards.clone(),
            v.cells
                .iter()
                .map(|c| (c.offset.clone(), c.width))
                .collect::<Vec<_>>(),
            v.codec,
        )
    };
    for (rounded, read) in [
        (said!(quantize_by_group, 0).0, said!(fp8_matmul2, 0).0),
        (said!(quantize_by_group, 0).0, said!(fp8_matmul3, 0).0),
        (said!(quantize_by_group, 1).0, said!(fp8_matmul1, 0).0),
        // From 32 rows on, by the other kernel.
        (said!(quantize_by_group, 0).0, said!(fp8_many2, 0).0),
        (said!(quantize_by_group, 0).0, said!(fp8_many3, 1).0),
        (said!(quantize_by_group, 1).0, said!(fp8_many1, 2).0),
    ] {
        assert_eq!(of(&rounded.outputs[0].view), of(&read.inputs[0].view));
    }
}
