//! The step sizes that the lists are asked at, and what a plan asks a kernel for, with numbers that
//! no default gives.
use coral_kernel_h100::catalog::TARGET;
use coral_plan_schema::data::*;
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::*;

/// Step sizes at which every kernel on 16-bit weights has one or more.
pub const QWEN36: [BatchBucketWire; 7] = [
    size(1, 1),
    size(2, 2),
    size(4, 4),
    size(8, 8),
    size(32, 32),
    size(32, 512),
    size(32, 2048),
];

/// The same for its kernels on FP8 weights.
#[rustfmt::skip]
pub const FP8: [BatchBucketWire; 21] = [
    size(1, 1), size(2, 2), size(3, 3), size(4, 4), size(7, 7), size(8, 8), size(16, 16), size(24, 24), size(32, 32),
    size(32, 64), size(32, 96), size(32, 512), size(32, 768), size(32, 1024), size(32, 1280), size(32, 2048), size(32, 4096),
    size(32, 6144), size(32, 8192), size(32, 12_288), size(32, 16_384),
];

/// Those of its server that tries draft tokens.
#[rustfmt::skip]
pub const FP8_DRAFTS: [BatchBucketWire; 20] = [
    size(1, 4), size(2, 8), size(4, 16), size(8, 32), size(32, 32), size(16, 64), size(32, 64), size(24, 96), size(32, 96), size(32, 128),
    size(32, 512), size(32, 768), size(32, 1024), size(32, 1280), size(32, 2048), size(32, 4096),
    size(32, 6144), size(32, 8192), size(32, 12_288), size(32, 16_384),
];

/// Qwen3.6's kernels on FP8 weights at those sizes, as its servers have them.
pub const FP8_KERNELS: KernelChoice<'static> = KernelChoice {
    classes: &FP8,
    preferences: &[
        ("recurrent_in, few rows", to(8)),
        ("recurrent_in, 32 rows", to(32)),
        ("recurrent_in, 64 rows", to(64)),
        ("recurrent_in, 96 rows", to(128)),
        ("recurrent_in, 512 rows", to(512)),
        ("recurrent_in, 4096 rows", BatchBucketRange::ANY),
        ("attention_in, few rows", to(8)),
        ("attention_in, 32 rows", to(32)),
        ("attention_in, 64 rows", to(64)),
        ("attention_in, 96 rows", to(128)),
        ("attention_in, 512 rows", to(512)),
        ("attention_in, 2048 rows", to(2_048)),
        ("attention_in, 4096 rows", BatchBucketRange::ANY),
        ("layer_out, few rows", to(8)),
        ("layer_out, 32 rows", to(32)),
        ("layer_out, 64 rows", to(64)),
        ("layer_out, 96 rows", to(128)),
        ("layer_out, 512 rows", to(512)),
        ("layer_out, 1024 rows", to(1_024)),
        ("layer_out, 2048 rows", to(2_048)),
        ("layer_out, 4096 rows", BatchBucketRange::ANY),
        ("experts, no order", to(7)),
        ("experts, 8 rows", to(8)),
        ("experts, 64 rows", to(64)),
        ("experts, more rows", BatchBucketRange::ANY),
        ("recurrent_norm, 1 row a block", to(264)),
        ("recurrent_norm, 2 rows a block", to(528)),
        ("recurrent_norm, 4 rows a block", BatchBucketRange::ANY),
        (
            "pieces beside draft tokens",
            BatchBucketRange::ANY.with_tokens(65, u64::MAX),
        ),
        (
            "flash_rows",
            BatchBucketRange::ANY.with_tokens(513, u64::MAX),
        ),
    ],
};

/// The same for the server that tries draft tokens.
pub const FP8_DRAFTS_KERNELS: KernelChoice<'static> = KernelChoice {
    classes: &FP8_DRAFTS,
    ..FP8_KERNELS
};

/// The steps of up to `rows` rows.
const fn to(rows: u64) -> BatchBucketRange {
    BatchBucketRange::ANY.with_tokens(1, rows)
}

const fn size(requests: u64, rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests,
        tokens: rows,
    }
}

pub const REQUESTS: ParamIxWire = ParamIxWire(6);
pub const ROWS: ParamIxWire = ParamIxWire(7);
pub const PREV: ParamIxWire = ParamIxWire(11);

/// A plan's tables, with these operations.
pub fn policy(ops: &[(&str, &[u64])]) -> PolicyWire {
    let row = |id: &str, words: &[u64]| RegisteredSpecWire {
        id: id.into(),
        attributes: words.to_vec(),
    };
    let codecs = ["f32", "bf16", "u32", "i32", "i64"];
    PolicyWire {
        ops: ops.iter().map(|(id, words)| row(id, words)).collect(),
        codecs: codecs.map(|c| row(&format!("coral/{c}"), &[])).to_vec(),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    }
}

/// What a plan asks for at a step of the size `rows`, but for its operations.
pub fn need(policy: &PolicyWire, rows: BatchBucketWire) -> NeedWire<'_> {
    let params = [
        ("requests", REQUESTS),
        ("rows", ROWS),
        ("pages", ParamIxWire(8)),
        ("picks", ParamIxWire(9)),
        ("slots", ParamIxWire(10)),
        ("prev", PREV),
    ];
    NeedWire {
        policy,
        leaves: &[],
        target: TARGET.into(),
        ops: vec![],
        bucket: rows,
        max_picked_tokens: rows.requests,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: 65_536,
            cells_per_unit: 16,
            layer: 0,
            max_requests: 32,
            store: 0,
            units: None,
            steps_read: None,
        }),
        params: params.map(|(role, p)| (role.into(), p)).to_vec(),
        rank: 0,
        device: 5,
        ranks: vec![5],
    }
}
