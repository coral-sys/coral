//! The matrix products on cuBLASLt, each contract whole and in every class of rows, against one
//! written here by hand from the manifests under `kernels/cublaslt/`: which build a class takes,
//! its workspace, and where each weight and each output lie.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;

use coral_kernel_h100::declared::table_digest_of;
use coral_kernel_h100::contracts::products::matmul::{matmul1, matmul1_f32, matmul2, matmul3};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::declared::DeclaredOpText;
use coral_plan_schema::plan_numbers::filled;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::*;
use coral_plan_schema::normal::normal;
use hand::*;
use AssertWire::Distinct;
use OpModeWire::Compute;
use StepsWire::{All, Emitting};
use VarWire::{Dim, Param};

/// A policy with each product's operation, `[count, outputs, inputs, format]`, after one that no
/// kernel here computes.
const OPS: [(&str, &[u64]); 30] = [
    ("coral/add", &[4096, 2, 0]),
    ("coral/matmul", &[1, 4096, 4096, 0]),
    ("coral/matmul", &[1, 1024, 4096, 0]),
    ("coral/matmul", &[1, 14_336, 4096, 0]),
    ("coral/matmul", &[1, 4096, 14_336, 0]),
    ("coral/matmul", &[1, 128_256, 4096, 0]),
    ("coral/gated-silu", &[14_336, 0]),
    ("coral/sample", &[128_256]),
    // Qwen3.6's. The logit of a gate is stored in f32, format 1.
    ("coral/matmul", &[1, 8192, 2048, 0]),
    ("coral/matmul", &[1, 4096, 2048, 0]),
    ("coral/matmul", &[1, 32, 2048, 0]),
    ("coral/matmul", &[1, 2048, 4096, 0]),
    ("coral/matmul", &[1, 512, 2048, 0]),
    ("coral/matmul", &[1, 256, 2048, 0]),
    ("coral/matmul", &[1, 2048, 512, 0]),
    ("coral/matmul", &[1, 1, 2048, 1]),
    ("coral/matmul", &[1, 248_320, 2048, 0]),
    // DeepSeek-V2-Lite's.
    ("coral/matmul", &[1, 3072, 2048, 0]),
    ("coral/matmul", &[1, 576, 2048, 0]),
    ("coral/matmul", &[1, 2048, 2048, 0]),
    ("coral/matmul", &[1, 10_944, 2048, 0]),
    ("coral/matmul", &[1, 2048, 10_944, 0]),
    ("coral/matmul", &[1, 102_400, 2048, 0]),
    // One of two GPUs' half.
    ("coral/matmul", &[1, 2048, 4096, 0]),
    ("coral/matmul", &[1, 512, 4096, 0]),
    ("coral/matmul", &[1, 7168, 4096, 0]),
    ("coral/matmul", &[1, 4096, 2048, 0]),
    ("coral/matmul", &[1, 4096, 7168, 0]),
    ("coral/matmul", &[1, 64_128, 4096, 0]),
    // DeepSeek-V2-Lite's router, in f32.
    ("coral/matmul", &[1, 64, 2048, 1]),
];

/// The classes, requests and rows: decode steps, then up to 32 requests with more rows, then one
/// request's prompt.
#[rustfmt::skip]
const CLASSES: [(u64, u64); 27] = [
    (1, 1), (2, 2), (4, 4), (8, 8), (12, 12), (16, 16), (24, 24), (32, 32),
    (32, 64), (32, 128), (32, 256), (32, 512), (32, 640), (32, 768), (32, 944), (32, 1280), (32, 1536), (32, 1872), (32, 2048),
    (1, 512), (1, 640), (1, 768), (1, 944), (1, 1280), (1, 1536), (1, 1872), (1, 2048),
];

/// The classes' row counts, and for each product the `lt-workspace-max` of the build that a class
/// takes.
const STEPS: [u64; 22] = [
    1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 256, 512, 640, 768, 944, 1280, 1536, 1872, 2048, 4096,
    8192, 16_384,
];
const QKV: [i64; 19] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 4, 4];
const O: [i64; 19] = [
    32_784, 65_552, 131_088, 262_160, 393_232, 524_304, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
const GATE_UP: [i64; 19] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4];
#[rustfmt::skip]
const DOWN: [i64; 19] = [
    32_784, 65_552, 131_088, 262_160, 393_232, 524_304, 786_448, 1_048_592, 2_097_168, 6_291_472, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
/// The head runs on at most 32 rows: every row of a decode step, or a step's picks.
const HEAD: [i64; 8] = [4, 4, 4, 4, 0, 0, 0, 0];
#[rustfmt::skip]
const HALF_QKV: [i64; 19] = [
    24_592, 49_168, 98_320, 196_624, 294_928, 393_232, 589_840, 786_448, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
const HALF_O: [i64; 19] = [0; 19];
const HALF_GATE_UP: [i64; 19] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4];
#[rustfmt::skip]
const HALF_DOWN: [i64; 19] = [
    32_784, 65_552, 131_088, 262_160, 393_232, 524_304, 786_448, 1_048_592, 2_097_168, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
const HALF_HEAD: [i64; 8] = [0; 8];

/// A product.
struct Product {
    /// Its entry, or what the test calls one that Llama's catalog lacks, and its builds' names
    /// without `_m<rows>_5cd9d979`.
    entry: &'static str,
    builds: &'static str,
    /// The values of an input row.
    k: i64,
    /// Each weight's operation in [`OPS`] and output values.
    parts: &'static [(u64, i64)],
    workspace: &'static [i64],
    classes: &'static [(u64, u64)],
    picked: bool,
    /// The bytes and the codec of an output value.
    stored: (i64, u64),
}

const fn every_row(
    entry: &'static str,
    k: i64,
    parts: &'static [(u64, i64)],
    workspace: &'static [i64],
) -> Product {
    Product {
        entry,
        builds: entry,
        k,
        parts,
        workspace,
        classes: &CLASSES,
        picked: false,
        stored: (2, BF16),
    }
}

const PRODUCTS: [Product; 6] = [
    every_row("lt_l31_qkv", 4096, &[(1, 4096), (2, 1024), (2, 1024)], &QKV),
    every_row("lt_l31_o", 4096, &[(1, 4096)], &O),
    every_row(
        "lt_l31_gate_up",
        4096,
        &[(3, 14_336), (3, 14_336)],
        &GATE_UP,
    ),
    every_row("lt_l31_down", 14_336, &[(4, 4096)], &DOWN),
    Product {
        classes: CLASSES.split_at(8).0,
        ..every_row("lt_l31_head", 4096, &[(5, 128_256)], &HEAD)
    },
    Product {
        entry: "lt_l31_head_emitting",
        classes: CLASSES.split_at(8).1,
        picked: true,
        ..every_row("lt_l31_head", 4096, &[(5, 128_256)], &HEAD)
    },
];

/// A row of a contract, asked for by itself and not through a catalog.
enum Of {
    One(usize),
    OneF32(usize),
    Two(usize),
    Three(usize),
}
use Of::{One, OneF32, Three, Two};

/// The classes of Qwen3.6: up to 32 rows, one a request, then up to 32 requests with prompts in
/// pieces.
const Q36: [(u64, u64); 7] = [
    (1, 1),
    (2, 2),
    (4, 4),
    (8, 8),
    (32, 32),
    (32, 512),
    (32, 2048),
];

/// The same and prompts of 4,096, of 8,192 and of 16,384 rows, for which two products that Qwen3.6
/// runs have builds.
const Q36_TO_16384: [(u64, u64); 10] = [
    (1, 1),
    (2, 2),
    (4, 4),
    (8, 8),
    (32, 32),
    (32, 512),
    (32, 2048),
    (32, 4096),
    (32, 8192),
    (32, 16_384),
];

/// Classes of DeepSeek-V2-Lite, not all: up to 32 rows, one a request, then up to 32 requests with
/// prompts in pieces.
const DSV2: [(u64, u64); 6] = [(1, 1), (2, 2), (8, 8), (32, 32), (32, 512), (32, 2048)];

/// The same with prompts of 4,096, 8,192 and 16,384 rows, for which the products that run on every
/// row of its prompts have builds.
const DSV2_TO_16384: [(u64, u64); 9] = [
    (1, 1),
    (2, 2),
    (8, 8),
    (32, 32),
    (32, 512),
    (32, 2048),
    (32, 4096),
    (32, 8192),
    (32, 16384),
];

/// The rows of its head's builds, where every row gives a token. 32 requests with up to 9 rows
/// each, a token and 8 draft tokens, have 288 beside a prompt on one GPU.
#[rustfmt::skip]
const Q36_EVERY_ROW: [(u64, u64); 10] =
    [(1, 1), (2, 2), (4, 4), (8, 8), (16, 16), (32, 32), (32, 64), (32, 128), (32, 256), (32, 512)];

/// A product of Qwen3.6 that runs on every row. The workspaces are those of 1, 2, 4, 8, 32, 512 and
/// 2,048 rows.
const fn q36(
    builds: &'static str,
    k: i64,
    parts: &'static [(u64, i64)],
    workspace: &'static [i64; 19],
) -> Product {
    Product {
        classes: &Q36,
        ..every_row(builds, k, parts, workspace)
    }
}

/// `few` for 1, 2, 4, 8 and 32 rows, then that of 512 and that of 2,048 at their places in
/// [`STEPS`]. No class has the others.
const fn spaces(few: [i64; 5], at_512: i64, at_2048: i64) -> [i64; 19] {
    let mut out = [i64::MIN; 19];
    (out[0], out[1], out[2], out[3], out[7]) = (few[0], few[1], few[2], few[3], few[4]);
    (out[11], out[18]) = (at_512, at_2048);
    out
}

/// The same with those of 4,096 rows, and of 8,192 and of 16,384, which need the same, behind them.
const fn and_longer(up_to_2048: [i64; 19], at_4096: i64, from_8192: i64) -> [i64; 22] {
    let mut out = [from_8192; 22];
    out[19] = at_4096;
    let mut n = 0;
    while n < up_to_2048.len() {
        out[n] = up_to_2048[n];
        n += 1;
    }
    out
}

/// A product of DeepSeek-V2-Lite that runs on every row. The workspaces are those of 1, 2, 4, 8,
/// 32, 512 and 2,048 rows; 4 is not asked.
const fn dsv2(
    builds: &'static str,
    k: i64,
    parts: &'static [(u64, i64)],
    workspace: &'static [i64; 19],
) -> Product {
    Product {
        classes: &DSV2,
        ..every_row(builds, k, parts, workspace)
    }
}

/// The same with builds for 4,096, 8,192 and 16,384 rows.
const fn to_16384(of: Product, workspace: &'static [i64; 22]) -> Product {
    Product {
        classes: &DSV2_TO_16384,
        workspace,
        ..of
    }
}

/// The same over the gathered rows.
const fn few_picks(entry: &'static str, of: Product) -> Product {
    Product {
        entry,
        picked: true,
        ..of
    }
}

/// 4 rows are not asked of DeepSeek-V2-Lite ([`DSV2`]).
const DSV2_NONE: [i64; 19] = spaces([0; 5], 0, 0);
const DSV2_GATE_UP: [i64; 19] = spaces([4, 4, i64::MIN, 0, 0], 4, 4);
const DSV2_DOWN: [i64; 19] = spaces([32_784, 65_552, i64::MIN, 262_160, 1_048_592], 0, 0);
const Q36_NONE: [i64; 19] = spaces([0; 5], 0, 0);
const DSV2_Q_TO_16384: [i64; 22] = and_longer(DSV2_NONE, 4, 4);
const DSV2_NONE_TO_16384: [i64; 22] = and_longer(DSV2_NONE, 0, 0);
const DSV2_O_TO_16384: [i64; 22] = and_longer(Q36_NONE, 0, 4);
const DSV2_GATE_UP_TO_16384: [i64; 22] = and_longer(DSV2_GATE_UP, 4, 4);
const DSV2_DOWN_TO_16384: [i64; 22] = and_longer(DSV2_DOWN, 0, 4);
const Q36_QKVZ: [i64; 19] = spaces([0; 5], 4, 4);
const Q36_QKV: [i64; 19] = spaces([0; 5], 0, 4);
const Q36_OUT: [i64; 22] = and_longer(
    spaces([16_400, 32_784, 65_552, 131_088, 524_304], 0, 0),
    0,
    4,
);
const Q36_GATE: [i64; 19] = spaces([1987, 259, 515, 1027, 4099], 0, 0);
const Q36_HEAD: Product = Product {
    classes: &Q36_EVERY_ROW,
    ..every_row("lt_q36_head", 2048, &[(16, 248_320)], &[4; 12])
};
/// The rows of the head's builds: above 32 those that give a token where requests have draft
/// tokens, and up to six of each of 32 requests beside a prompt.
const DSV2_EVERY_ROW: [(u64, u64); 7] = [
    (1, 1),
    (2, 2),
    (8, 8),
    (32, 32),
    (32, 64),
    (32, 128),
    (32, 256),
];
/// Its workspaces: 4 bytes from 128 rows on.
const DSV2_HEAD_SPACE: [i64; 11] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4];
const DSV2_HEAD: Product = Product {
    classes: &DSV2_EVERY_ROW,
    workspace: &DSV2_HEAD_SPACE,
    ..dsv2("lt_dsv2_head", 2048, &[(22, 102_400)], &DSV2_NONE)
};

/// The products of Qwen3.6 and DeepSeek-V2-Lite, each with its contract's row.
const UNSERVED: [(Of, Product); 19] = [
    (
        Two(1),
        q36("lt_q36_qkvz", 2048, &[(8, 8192), (9, 4096)], &Q36_QKVZ),
    ),
    (
        Two(2),
        q36("lt_q36_ba_dense", 2048, &[(10, 32), (10, 32)], &Q36_NONE),
    ),
    (
        One(4),
        Product {
            classes: &Q36_TO_16384,
            workspace: &Q36_OUT,
            ..q36("lt_q36_out", 4096, &[(11, 2048)], &Q36_NONE)
        },
    ),
    (
        Three(1),
        q36(
            "lt_q36_qkv",
            2048,
            &[(8, 8192), (12, 512), (12, 512)],
            &Q36_QKV,
        ),
    ),
    (One(5), q36("lt_q36_router", 2048, &[(13, 256)], &Q36_NONE)),
    (
        Two(3),
        q36("lt_q36_shared_gu", 2048, &[(12, 512), (12, 512)], &Q36_NONE),
    ),
    (
        One(6),
        q36("lt_q36_shared_down", 512, &[(14, 2048)], &Q36_NONE),
    ),
    (
        OneF32(0),
        Product {
            stored: (4, 0),
            ..q36("lt_q36_shared_gate", 2048, &[(15, 1)], &Q36_GATE)
        },
    ),
    (One(7), Q36_HEAD),
    (
        One(8),
        few_picks(
            "lt_q36_head on the picks",
            Product {
                classes: &Q36,
                ..Q36_HEAD
            },
        ),
    ),
    (
        One(9),
        to_16384(
            dsv2("lt_dsv2_q", 2048, &[(17, 3072)], &DSV2_NONE),
            &DSV2_Q_TO_16384,
        ),
    ),
    (
        Two(7),
        Product {
            classes: DSV2.split_at(5).0,
            ..dsv2(
                "lt_dsv2_q_kv_cat",
                2048,
                &[(17, 3072), (18, 576)],
                &DSV2_NONE,
            )
        },
    ),
    (
        One(10),
        to_16384(
            dsv2("lt_dsv2_kv_a", 2048, &[(18, 576)], &DSV2_NONE),
            &DSV2_NONE_TO_16384,
        ),
    ),
    // At Qwen3.6's rows: it is also the output product of that model on each of two GPUs.
    (
        One(11),
        Product {
            classes: &Q36_TO_16384,
            workspace: &DSV2_O_TO_16384,
            ..q36("lt_dsv2_o", 2048, &[(19, 2048)], &Q36_NONE)
        },
    ),
    (
        Two(4),
        to_16384(
            dsv2(
                "lt_dsv2_gate_up_cat",
                2048,
                &[(20, 10_944), (20, 10_944)],
                &DSV2_GATE_UP,
            ),
            &DSV2_GATE_UP_TO_16384,
        ),
    ),
    (
        One(12),
        to_16384(
            dsv2("lt_dsv2_down", 10_944, &[(21, 2048)], &DSV2_DOWN),
            &DSV2_DOWN_TO_16384,
        ),
    ),
    (
        OneF32(1),
        Product {
            stored: (4, 0),
            ..to_16384(
                dsv2("lt_dsv2_router_f32", 2048, &[(29, 64)], &DSV2_NONE),
                &DSV2_NONE_TO_16384,
            )
        },
    ),
    (One(13), DSV2_HEAD),
    (
        One(14),
        few_picks(
            "lt_dsv2_head on the picks",
            Product {
                classes: &DSV2,
                ..DSV2_HEAD
            },
        ),
    ),
];

/// What the row of a contract says at the sizes of a launch.
struct Said {
    contract: ContractWire,
    /// Its operations: how each is made, its family, its words and the length of its value.
    ops: Vec<DeclaredOpText>,
    buffers: Vec<(&'static str, Option<u64>)>,
    /// The buffers that are dead after the launch.
    scratch: Vec<&'static str>,
    /// How many pick tables name the items.
    tables: usize,
}

macro_rules! said {
    ($row:expr, $need:expr) => {{
        let (row, need) = ($row?, $need);
        let bytes = row.bytes()?;
        let of = |b| bytes.iter().find(|x| x.0 == b).and_then(|x| x.1);
        let all = row.buffers()?;
        Ok(Said {
            contract: filled(
                row.contract()?,
                &row.entries()?,
                table_digest_of,
                &row.formats()?,
                need,
            )?,
            ops: row.ops()?,
            buffers: all.iter().map(|b| (b.1, of(b.0))).collect(),
            scratch: all
                .iter()
                .filter(|b| b.2 == BinaryUse::Scratch)
                .map(|b| b.1)
                .collect(),
            tables: row.keyed()?.len(),
        })
    }};
}

impl Of {
    /// The row for `rows` rows, of which `live` run, with the numbers of `need`.
    fn said(
        &self,
        live: ParamIxWire,
        rows: usize,
        need: &NeedWire<'_>,
    ) -> Result<Said, &'static str> {
        match *self {
            One(row) => said!(matmul1::variant(row, live, rows, ROWS), need),
            OneF32(row) => said!(matmul1_f32::variant(row, live, rows), need),
            Two(row) => said!(matmul2::variant(row, live, rows), need),
            Three(row) => said!(matmul3::variant(row, live, rows), need),
        }
    }
}

/// One of two GPUs' half of each product of Llama with its contract's row: the half of the inputs
/// for `o` and `down`, of the outputs for the others.
const HALVES: [(Of, Product); 6] = [
    (
        Three(2),
        every_row(
            "lt_l31_tp2_qkv",
            4096,
            &[(23, 2048), (24, 512), (24, 512)],
            &HALF_QKV,
        ),
    ),
    (
        Two(5),
        every_row(
            "lt_l31_tp2_gate_up",
            4096,
            &[(25, 7168), (25, 7168)],
            &HALF_GATE_UP,
        ),
    ),
    (
        One(15),
        every_row("lt_l31_tp2_o", 2048, &[(26, 4096)], &HALF_O),
    ),
    (
        One(16),
        every_row("lt_l31_tp2_down", 7168, &[(27, 4096)], &HALF_DOWN),
    ),
    (
        One(17),
        Product {
            classes: CLASSES.split_at(8).0,
            ..every_row("lt_l31_tp2_head", 4096, &[(28, 64_128)], &HALF_HEAD)
        },
    ),
    (
        One(18),
        Product {
            classes: CLASSES.split_at(8).1,
            picked: true,
            ..every_row("lt_l31_tp2_head", 4096, &[(28, 64_128)], &HALF_HEAD)
        },
    ),
];

impl Product {
    /// The rows that the library is given in `class`, the live count they bound, and the
    /// workspace's bytes.
    fn at(&self, class: BatchBucketWire) -> (i64, ParamIxWire, i64) {
        let (rows, live) = if self.picked {
            (class.requests, PICKS)
        } else {
            (class.tokens, ROWS)
        };
        let n = STEPS
            .iter()
            .position(|s| *s == rows)
            .expect("a build for exactly these rows");
        (rows as i64, live, self.workspace[n])
    }

    /// Buffers: x, the weights one after another, d, the workspace, of 0 bytes where the build has
    /// none, and the pick table where the rows are gathered.
    fn contract(&self, class: BatchBucketWire) -> ContractWire {
        let (rows, n, space) = self.at(class);
        let wide: i64 = self.parts.iter().map(|p| p.1).sum();
        let x = |n: &LinearWire| rows_of(0, n, self.k, 2 * self.k, (2, BF16), false);
        let (bytes, codec) = self.stored;
        let (mut w, mut d) = (vec![], vec![]);
        for &(_, values) in self.parts {
            w.push((
                values * self.k,
                2 * w.iter().map(|w: &(i64, i64)| w.0).sum::<i64>(),
            ));
            d.push((
                values,
                bytes * d.iter().map(|d: &(i64, i64)| d.0).sum::<i64>(),
            ));
        }
        // A weight is one operand, whole, for every row. An output is some columns of d's row.
        let weight = |n: &LinearWire, (values, from): (i64, i64)| {
            view(
                1,
                &[n.clone(), size(1), size(values)],
                with(sum(from, &[(2, Dim(2))]), &[]),
                2,
                BF16,
                false,
            )
        };
        let out = |n: &LinearWire, (values, from): (i64, i64)| {
            let at = sum(from, &[(bytes * wide, Dim(0)), (bytes, Dim(2))]);
            view(
                2,
                &[n.clone(), size(1), size(values)],
                with(at, &[]),
                bytes as u64,
                codec,
                true,
            )
        };
        let mut reads = vec![x(&size(rows))];
        reads.extend(w.iter().map(|w| weight(&size(rows), *w)));
        let mut writes: Vec<ViewWire> = d.iter().map(|d| out(&size(rows), *d)).collect();
        if space > 0 {
            // In words of 4 bytes, rounded up.
            let words = size((space + 3) / 4);
            let cells = |written| {
                view(
                    3,
                    std::slice::from_ref(&words),
                    with(sum(0, &[(4, Dim(0))]), &[]),
                    4,
                    0,
                    written,
                )
            };
            reads.push(cells(false));
            writes.push(cells(true));
        }
        let mut int_pre = within(n, 0, rows).to_vec();
        if self.picked {
            let row = |by| (by, word(4, WordKindWire::I32, sum(0, &[(1, Dim(0))])));
            int_pre.push(all(&[live(PICKS)], &[], with(size(0), &[row(1)])));
            int_pre.push(all(
                &[live(PICKS)],
                &[],
                with(sum(-1, &[(1, Param(ROWS))]), &[row(-1)]),
            ));
            let value = with(size(0), &[row(1)]);
            int_pre.push(Distinct {
                rank: 1,
                bounds: vec![live(PICKS)],
                guards: vec![],
                value,
            });
        }
        let build = format!("{}_m{rows}_5cd9d979", self.builds);
        let launch = LaunchWire {
            kernel: 0,
            rank: 0,
            device: DEVICE,
            digest: table_digest_of(&build)
                .unwrap_or_else(|| panic!("{build} is not in the table"))
                .to_vec(),
            grid: [1, 1, 1].map(number).to_vec(),
            block: [1, 1, 1].map(number).to_vec(),
            peer: None,
            args: vec![
                pointer(1, 0),
                pointer(0, 0),
                pointer(2, 0),
                int(rows),
                if space > 0 {
                    pointer(3, 0)
                } else {
                    ArgWire::Null
                },
                long(space),
            ],
            comm: None,
        };
        let port = |view| PortWire {
            view,
            members: number(1),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        let node = |(j, &(op, values)): (u64, &(u64, i64))| BodyNodeWire {
            op,
            args: vec![OperandWire::Input(0), OperandWire::Input(j + 1)],
            len: number(values),
        };
        let output = |(j, d): (u64, &(i64, i64))| OutputWire {
            view: out(&live(n), *d),
            source: OperandWire::Body(j),
            live: vec![],
            pin: None,
        };
        ContractWire {
            events: vec![EventWire {
                launches: vec![launch],
                preds: vec![],
                reads,
                writes,
                int_pre,
                int_post: vec![],
            }],
            items: with(live(n), &[]),
            inputs: std::iter::once(x(&live(n)))
                .chain(w.iter().map(|w| weight(&live(n), *w)))
                .map(port)
                .collect(),
            body: (0..).zip(self.parts).map(node).collect(),
            outputs: (0..).zip(&d).map(output).collect(),
        }
    }

    /// The buffers' roles, each with its bytes in `class`.
    fn buffers(&self, class: BatchBucketWire) -> Vec<(&'static str, Option<u64>)> {
        let (rows, _, space) = self.at(class);
        let wide: i64 = self.parts.iter().map(|p| p.1).sum();
        let mut out = vec![
            ("x", 2 * rows * self.k),
            ("w", 2 * wide * self.k),
            ("d", self.stored.0 * rows * wide),
            ("workspace", (space + 3) / 4 * 4),
        ];
        out.extend(self.picked.then_some(("pick_rows", 4 * rows)));
        out.into_iter()
            .map(|(role, n)| (role, Some(n as u64)))
            .collect()
    }

    fn ops(&self) -> Vec<Op> {
        let steps = if self.picked { Emitting } else { All };
        // The row, node 1, and the operation's own weight.
        const INPUTS: [&[u64]; 3] = [&[1, 10], &[1, 11], &[1, 12]];
        self.parts
            .iter()
            .zip(INPUTS)
            .map(|(&(op, values), of)| (op, Compute, steps, of, values as u64))
            .collect()
    }
}

#[test]
fn each_product_is_the_one_written_by_hand_in_every_class() {
    let (catalog, policy) = (catalog(), policy(&OPS));
    for p in &PRODUCTS {
        let entry = catalog
            .by_id(&format!("coral.h100/{}", p.entry))
            .unwrap_or_else(|| panic!("no entry {}", p.entry));
        let classes: Vec<_> = entry
            .covers
            .buckets
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect();
        assert_eq!(classes, p.classes, "{}", p.entry);
        for class in &entry.covers.buckets {
            let at = format!("{} at {class:?}", p.entry);
            let need = need(&policy, &p.ops(), *class);
            assert!(entry.covers.matches(&need), "{at}: {:?}", entry.covers.ops);
            let built = entry
                .build
                .of(&need)
                .unwrap_or_else(|e| panic!("{at}: {e}"));
            let sorted = |c| normal(c).unwrap_or_else(|e| panic!("{at}: {e}"));
            assert_eq!(
                differ(&sorted(built.contract), &sorted(p.contract(*class))),
                [""; 0],
                "{at}"
            );
            let said: Vec<_> = built
                .buffers
                .iter()
                .map(|b| (b.role.as_str(), b.bytes))
                .collect();
            assert_eq!(said, p.buffers(*class), "{at}");
            for b in &built.buffers {
                assert_eq!(
                    (b.scratch, b.persistent, b.rank),
                    (b.role == "workspace", false, None),
                    "{at}: {}",
                    b.role
                );
            }
            // Port 0 is the row, each other port a weight; result `i` is the plan's operation `i`.
            let n = p.parts.len() as u64;
            let of = |all: &[TargetWire]| {
                all.iter()
                    .map(|t| (t.node.base.0, t.node.sub))
                    .collect::<Vec<_>>()
            };
            let results: Vec<_> = (0..n).map(|i| (100 + i, 0)).collect();
            let inputs: Vec<_> = std::iter::once((1, 0))
                .chain((0..n).map(|i| (10 + i, 0)))
                .collect();
            assert_eq!(
                (of(&built.binding.inputs), of(&built.binding.outputs)),
                (inputs, results.clone()),
                "{at}"
            );
            let nodes: Vec<_> = built
                .binding
                .body_nodes
                .iter()
                .map(|n| (n.base.0, n.sub))
                .collect();
            assert_eq!(nodes, results, "{at}");
            assert_eq!(
                built.binding.item_index.words.is_empty(),
                !p.picked,
                "{at}: the table names the items"
            );
        }
    }
}

#[test]
fn each_half_is_the_one_written_by_hand_in_every_class() {
    let policy = policy(&OPS);
    for (of, p) in &HALVES {
        for &(rows, steps) in p.classes {
            let class = BatchBucketWire {
                requests: rows,
                tokens: steps,
            };
            let (given, live, _) = p.at(class);
            let row = of
                .said(live, given as usize, &need(&policy, &p.ops(), class))
                .expect("a row");
            let sorted = |c| normal(c).expect("sorted");
            assert_eq!(
                differ(&sorted(row.contract), &sorted(p.contract(class))),
                [""; 0],
                "{} at {class:?}",
                p.entry
            );
        }
    }
}

/// The same for the products of Qwen3.6 and DeepSeek-V2-Lite: Llama's catalog has none of them, so
/// each row is asked for by itself, at every row count of its classes.
#[test]
fn each_unserved_product_is_the_one_written_by_hand_at_every_size() {
    let (catalog, policy) = (catalog(), policy(&OPS));
    for (of, p) in &UNSERVED {
        assert!(
            catalog.by_id(&format!("coral.h100/{}", p.builds)).is_none(),
            "{} is served",
            p.entry
        );
        for &(rows, steps) in p.classes {
            let (at, class) = (
                format!("{} at {steps} rows", p.entry),
                BatchBucketWire {
                    requests: rows,
                    tokens: steps,
                },
            );
            let (given, live, _) = p.at(class);
            let row = of
                .said(live, given as usize, &need(&policy, &p.ops(), class))
                .unwrap_or_else(|e| panic!("{at}: {e}"));
            let sorted = |c| normal(c).unwrap_or_else(|e| panic!("{at}: {e}"));
            assert_eq!(
                differ(&sorted(row.contract), &sorted(p.contract(class))),
                [""; 0],
                "{at}"
            );
            assert_eq!(row.buffers, p.buffers(class), "{at}");
            assert_eq!(
                (row.scratch, row.tables),
                (vec!["workspace"], usize::from(p.picked)),
                "{at}"
            );
            let word = |op: u64| {
                OPS[op as usize]
                    .1
                    .iter()
                    .map(|w| Some(*w))
                    .collect::<Vec<_>>()
            };
            let ops: Vec<_> = p
                .parts
                .iter()
                .map(|&(op, n)| (Compute, "coral/matmul", word(op), Some(n as u64)))
                .collect();
            assert_eq!(row.ops, ops, "{at}");
        }
        let past = p.classes.last().expect("a class").1 as usize + 1;
        let need = need(
            &policy,
            &p.ops(),
            BatchBucketWire {
                requests: 1,
                tokens: past as u64,
            },
        );
        assert!(
            of.said(ROWS, past, &need).is_err(),
            "{} has no build for {past} rows",
            p.entry
        );
    }
}

/// Between two classes no build takes a launch: the plan has to fill it up.
#[test]
fn a_row_count_between_two_classes_has_no_build() {
    let (catalog, policy) = (catalog(), policy(&OPS));
    let entry = catalog.by_id("coral.h100/lt_l31_o").expect("the product");
    for (steps, fits) in [
        (256, true),
        (384, false),
        (511, false),
        (512, true),
        (1024, false),
        (2048, true),
        (2049, false),
    ] {
        let need = need(
            &policy,
            &PRODUCTS[1].ops(),
            BatchBucketWire {
                requests: 1,
                tokens: steps,
            },
        );
        assert_eq!(entry.build.of(&need).is_ok(), fits, "{steps} rows");
    }
}
