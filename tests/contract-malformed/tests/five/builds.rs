//! Builds that no card has, for these texts.
use coral_plan_schema::binary::BinaryParamKind::{self, *};
use coral_plan_schema::binary::{Binary, BinaryCall, BinaryParam};

const fn p(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

const fn code(entry: &'static str, params: &'static [BinaryParam]) -> Binary {
    Binary {
        entry,
        call: BinaryCall::Code,
        block: [64, 1, 1],
        consts: &[],
        tune: &[],
        texts: &[],
        picks: &[],
        masks: &[],
        params,
        structs: &[],
    }
}

/// Reads `x`, writes `y`.
pub const SCALE: Binary = code(
    "scale",
    &[p("x", Ptr), p("y", Ptr), p("rows", I32), p("width", I32)],
);
/// Writes a list of rows and a mark for each.
pub const LIST: Binary = code("list", &[p("order", Ptr), p("mark", Ptr), p("rows", I32)]);
/// Reads `x` by the list, writes `y`.
pub const USE: Binary = code(
    "use",
    &[
        p("x", Ptr),
        p("order", Ptr),
        p("mark", Ptr),
        p("y", Ptr),
        p("rows", I32),
        p("width", I32),
    ],
);
/// Reads `x` as far as `len` says, writes `y`.
pub const TAKE: Binary = code(
    "take",
    &[
        p("x", Ptr),
        p("len", Ptr),
        p("y", Ptr),
        p("rows", I32),
        p("width", I32),
    ],
);
