//! The CPU's kernels of a text that reads auxiliary inputs of a request, as the contracts name
//! them: each its parameters, in the order in which it takes them.
use coral_plan_schema::binary::formats::{f32, i32, u8};
use coral_plan_schema::binary::{
    Binary, BinaryBarrier, BinaryCall, BinaryCollective, BinaryParam, BinaryParamKind,
};
use BinaryParamKind::{Ptr, PtrTo, I64};

const fn param(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

const fn build(entry: &'static str, params: &'static [BinaryParam]) -> Binary {
    Binary {
        entry,
        call: BinaryCall::Code,
        block: [1, 1, 1],
        consts: &[],
        tune: &[],
        texts: &[],
        picks: &[],
        masks: &[],
        params,
        structs: &[],
    }
}

/// A word's row of the table, scaled, or a kept row.
pub const EMBED: Binary = build(
    "embed_brought_f32",
    &[
        param("at", PtrTo(i32)),
        param("kept", PtrTo(f32)),
        param("table", PtrTo(f32)),
        param("out", PtrTo(f32)),
        param("vocab", I64),
        param("many", I64),
        param("width", I64),
        param("num", I64),
        param("den", I64),
    ],
);

/// Attention over pages for rows of which some are computed together.
pub const ATTENTION: Binary = build(
    "attention_brought_f32",
    &[
        param("out", PtrTo(f32)),
        param("q", PtrTo(f32)),
        param("k", PtrTo(f32)),
        param("v", PtrTo(f32)),
        param("table", PtrTo(i32)),
        param("lens", PtrTo(i32)),
        param("starts", PtrTo(i32)),
        param("runs", PtrTo(i32)),
        param("requests", I64),
        param("heads", I64),
        param("kv_heads", I64),
        param("dim", I64),
        param("entries", I64),
        param("page", I64),
        param("page_bytes", I64),
        param("window", I64),
        param("most", I64),
        param("divisor", I64),
    ],
);

/// A picture's bytes as numbers, a row for each patch.
pub const PATCHES: Binary = build(
    "patches_f32",
    &[
        param("picture", PtrTo(u8)),
        param("out", PtrTo(f32)),
        param("channels", I64),
        param("grid", I64),
        param("patch", I64),
        param("up", I64),
        param("less", I64),
        param("parts", I64),
    ],
);

/// Rows times a weight.
pub const PRODUCT: Binary = build(
    "product_f32",
    &[
        param("x", PtrTo(f32)),
        param("w", PtrTo(f32)),
        param("d", PtrTo(f32)),
        param("k", I64),
        param("n", I64),
        param("turned", I64),
    ],
);

/// A row added to each row, with GELU after it or without.
pub const BIAS: Binary = build(
    "bias_f32",
    &[
        param("x", PtrTo(f32)),
        param("b", PtrTo(f32)),
        param("y", PtrTo(f32)),
        param("width", I64),
        param("gelu", I64),
    ],
);

/// Three terms added, and the layer norm of the sum.
pub const LAYER_NORM: Binary = build(
    "layer_norm_f32",
    &[
        param("a", PtrTo(f32)),
        param("b", PtrTo(f32)),
        param("r", PtrTo(f32)),
        param("w", PtrTo(f32)),
        param("c", PtrTo(f32)),
        param("sum", PtrTo(f32)),
        param("y", PtrTo(f32)),
        param("width", I64),
        param("num", I64),
        param("den", I64),
    ],
);

/// Attention without an order.
pub const WHOLE_ATTENTION: Binary = build(
    "whole_attention_f32",
    &[
        param("q", PtrTo(f32)),
        param("k", PtrTo(f32)),
        param("v", PtrTo(f32)),
        param("first", PtrTo(i32)),
        param("many", PtrTo(i32)),
        param("out", PtrTo(f32)),
        param("heads", I64),
        param("dim", I64),
        param("own", I64),
    ],
);

/// The mean of each square of patches.
pub const MEAN: Binary = build(
    "mean_f32",
    &[
        param("x", PtrTo(f32)),
        param("y", PtrTo(f32)),
        param("side", I64),
        param("block", I64),
        param("width", I64),
    ],
);

/// The RMS norm by the weight and 1.
pub const RMS_NORM: Binary = build(
    "rms_norm_f32",
    &[
        param("x", PtrTo(f32)),
        param("w", PtrTo(f32)),
        param("y", PtrTo(f32)),
        param("width", I64),
        param("num", I64),
        param("den", I64),
        param("offset", I64),
    ],
);

/// Each card's numbers on every card, those of card `k` in block `k`. No code of the CPU's: who
/// runs a plan with it has a memory for each card.
pub const GATHER: Binary = Binary {
    call: BinaryCall::Collective(BinaryCollective {
        code: 1,
        barrier: BinaryBarrier::Full,
    }),
    ..build(
        "all_gather_f32",
        &[param("send", Ptr), param("recv", Ptr), param("count", I64)],
    )
};
