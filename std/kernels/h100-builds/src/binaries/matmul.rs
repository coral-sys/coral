//! Library matmuls. Generated, never edited by hand.
use super::{by, p};
use coral_plan_schema::binary::BinaryParam;
use coral_plan_schema::binary::{all_laid_out, Binary, BinaryCall::*, BinaryParamKind::*};

#[rustfmt::skip] const MATMUL: &[BinaryParam] = &[by(16, p("weight", Ptr)), by(16, p("x", Ptr)), by(16, p("d", Ptr)), p("rows", I32), p("workspace", Ptr), p("workspace_bytes", I64)];

#[rustfmt::skip] const MATMUL_WITH_SPACE: &[BinaryParam] = &[by(16, p("weight", Ptr)), by(16, p("x", Ptr)), by(16, p("d", Ptr)), p("rows", I32), by(256, p("workspace", Ptr)), p("workspace_bytes", I64)];

/// `lt_dsv2_down_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M1024_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 2097168), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_down_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M16384_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 4), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_down_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 524304), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_down_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 32784), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_down_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M2048_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 65552), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_down_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1048592), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_down_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M4096_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 131088), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_down_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M512_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 2097168), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_down_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M8192_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 4), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_down_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_down_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 262160), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M1024_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M1536_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M16384_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M2048_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m3072_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M3072_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m3072_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 3072), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m384_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M384_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M4096_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3072), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M512_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m6144_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M6144_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m6144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 6144), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M768_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 768), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M8192_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6144), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_gate_up_cat_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_head_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_head_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_head_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_head_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_head_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_head_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_head_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_head_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_head_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_head_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_head_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M1024_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M16384_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M2048_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M4096_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M512_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M8192_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_kv_a_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M1024_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M16384_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 4), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_mla_uk_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M2048_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 4), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_mla_uk_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M4096_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 4), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_mla_uk_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M512_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M8192_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 4), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_mla_uk_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uk_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 192), ("D_STEP", 512)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M1024_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M16384_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 4), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_mla_uv_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M2048_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M4096_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M512_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M8192_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 4), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_mla_uv_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_mla_uv_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048), ("BATCH", 16), ("W_STEP", 131072), ("X_STEP", 512), ("D_STEP", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M1024_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M16384_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_o_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M2048_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M4096_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M512_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M8192_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_o_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_O_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_o_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M512_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_kv_cat_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_KV_CAT_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_kv_cat_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3648)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M1024_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M16384_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_q_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M2048_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M4096_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_q_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M512_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M8192_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_dsv2_q_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_Q_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_q_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M1024_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M128_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M16384_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M16_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M1_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M2048_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M256_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M2_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M32_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M4096_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M4_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M512_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M64_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M8192_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M8_5CD9D979: Binary = Binary { entry: "lt_dsv2_router_f32_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m1280_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M1280_5CD9D979: Binary = Binary { entry: "lt_l31_down_m1280_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1279), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M128_5CD9D979: Binary = Binary { entry: "lt_l31_down_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 6291472), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M12_5CD9D979: Binary = Binary { entry: "lt_l31_down_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 393232), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M144_5CD9D979: Binary = Binary { entry: "lt_l31_down_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 4718608), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M1536_5CD9D979: Binary = Binary { entry: "lt_l31_down_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1535), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M16_5CD9D979: Binary = Binary { entry: "lt_l31_down_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 524304), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m1872_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M1872_5CD9D979: Binary = Binary { entry: "lt_l31_down_m1872_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1871), ("ROWS_HI", 1872), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M192_5CD9D979: Binary = Binary { entry: "lt_l31_down_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M1_5CD9D979: Binary = Binary { entry: "lt_l31_down_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 32784), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M2048_5CD9D979: Binary = Binary { entry: "lt_l31_down_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2047), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M24_5CD9D979: Binary = Binary { entry: "lt_l31_down_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 786448), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M256_5CD9D979: Binary = Binary { entry: "lt_l31_down_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M2_5CD9D979: Binary = Binary { entry: "lt_l31_down_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 65552), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M32_5CD9D979: Binary = Binary { entry: "lt_l31_down_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1048592), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M36_5CD9D979: Binary = Binary { entry: "lt_l31_down_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 1179664), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M3_5CD9D979: Binary = Binary { entry: "lt_l31_down_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 98320), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M48_5CD9D979: Binary = Binary { entry: "lt_l31_down_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 1572880), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M4_5CD9D979: Binary = Binary { entry: "lt_l31_down_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 131088), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M512_5CD9D979: Binary = Binary { entry: "lt_l31_down_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 511), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m640_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M640_5CD9D979: Binary = Binary { entry: "lt_l31_down_m640_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 639), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M64_5CD9D979: Binary = Binary { entry: "lt_l31_down_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 2097168), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M6_5CD9D979: Binary = Binary { entry: "lt_l31_down_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 196624), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M72_5CD9D979: Binary = Binary { entry: "lt_l31_down_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 2359312), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M768_5CD9D979: Binary = Binary { entry: "lt_l31_down_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 767), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M8_5CD9D979: Binary = Binary { entry: "lt_l31_down_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 262160), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_down_m944_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M944_5CD9D979: Binary = Binary { entry: "lt_l31_down_m944_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 943), ("ROWS_HI", 944), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_down_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_DOWN_M96_5CD9D979: Binary = Binary { entry: "lt_l31_down_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 3145744), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_gate_up_m1280_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M1280_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m1280_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1279), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_gate_up_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M128_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M12_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M144_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M1536_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1535), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_gate_up_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M16_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m1872_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M1872_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m1872_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1871), ("ROWS_HI", 1872), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_gate_up_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M192_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M1_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M2048_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2047), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_gate_up_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M24_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M256_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M2_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M32_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M36_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M3_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M48_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M4_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M512_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 511), ("ROWS_HI", 512), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_gate_up_m640_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M640_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m640_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 639), ("ROWS_HI", 640), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_gate_up_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M64_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M6_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M72_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M768_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 767), ("ROWS_HI", 768), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_gate_up_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M8_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_gate_up_m944_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M944_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m944_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 943), ("ROWS_HI", 944), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_gate_up_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_GATE_UP_M96_5CD9D979: Binary = Binary { entry: "lt_l31_gate_up_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_head_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M128_5CD9D979: Binary = Binary { entry: "lt_l31_head_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M12_5CD9D979: Binary = Binary { entry: "lt_l31_head_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_head_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M144_5CD9D979: Binary = Binary { entry: "lt_l31_head_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M16_5CD9D979: Binary = Binary { entry: "lt_l31_head_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_head_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M192_5CD9D979: Binary = Binary { entry: "lt_l31_head_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M1_5CD9D979: Binary = Binary { entry: "lt_l31_head_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M24_5CD9D979: Binary = Binary { entry: "lt_l31_head_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_head_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M256_5CD9D979: Binary = Binary { entry: "lt_l31_head_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M2_5CD9D979: Binary = Binary { entry: "lt_l31_head_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M32_5CD9D979: Binary = Binary { entry: "lt_l31_head_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_head_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M36_5CD9D979: Binary = Binary { entry: "lt_l31_head_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_head_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M3_5CD9D979: Binary = Binary { entry: "lt_l31_head_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M48_5CD9D979: Binary = Binary { entry: "lt_l31_head_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_head_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M4_5CD9D979: Binary = Binary { entry: "lt_l31_head_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M64_5CD9D979: Binary = Binary { entry: "lt_l31_head_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_head_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M6_5CD9D979: Binary = Binary { entry: "lt_l31_head_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M72_5CD9D979: Binary = Binary { entry: "lt_l31_head_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_head_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M8_5CD9D979: Binary = Binary { entry: "lt_l31_head_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_head_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_HEAD_M96_5CD9D979: Binary = Binary { entry: "lt_l31_head_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_o_m1280_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M1280_5CD9D979: Binary = Binary { entry: "lt_l31_o_m1280_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1279), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M128_5CD9D979: Binary = Binary { entry: "lt_l31_o_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M12_5CD9D979: Binary = Binary { entry: "lt_l31_o_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 393232), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_o_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M144_5CD9D979: Binary = Binary { entry: "lt_l31_o_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M1536_5CD9D979: Binary = Binary { entry: "lt_l31_o_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1535), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M16_5CD9D979: Binary = Binary { entry: "lt_l31_o_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 524304), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_o_m1872_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M1872_5CD9D979: Binary = Binary { entry: "lt_l31_o_m1872_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1871), ("ROWS_HI", 1872), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M192_5CD9D979: Binary = Binary { entry: "lt_l31_o_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M1_5CD9D979: Binary = Binary { entry: "lt_l31_o_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 32784), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_o_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M2048_5CD9D979: Binary = Binary { entry: "lt_l31_o_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2047), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M24_5CD9D979: Binary = Binary { entry: "lt_l31_o_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M256_5CD9D979: Binary = Binary { entry: "lt_l31_o_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M2_5CD9D979: Binary = Binary { entry: "lt_l31_o_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 65552), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_o_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M32_5CD9D979: Binary = Binary { entry: "lt_l31_o_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M36_5CD9D979: Binary = Binary { entry: "lt_l31_o_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M3_5CD9D979: Binary = Binary { entry: "lt_l31_o_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 98320), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_o_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M48_5CD9D979: Binary = Binary { entry: "lt_l31_o_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M4_5CD9D979: Binary = Binary { entry: "lt_l31_o_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 131088), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_o_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M512_5CD9D979: Binary = Binary { entry: "lt_l31_o_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 511), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m640_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M640_5CD9D979: Binary = Binary { entry: "lt_l31_o_m640_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 639), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M64_5CD9D979: Binary = Binary { entry: "lt_l31_o_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M6_5CD9D979: Binary = Binary { entry: "lt_l31_o_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 196624), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_o_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M72_5CD9D979: Binary = Binary { entry: "lt_l31_o_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M768_5CD9D979: Binary = Binary { entry: "lt_l31_o_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 767), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M8_5CD9D979: Binary = Binary { entry: "lt_l31_o_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 262160), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_o_m944_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M944_5CD9D979: Binary = Binary { entry: "lt_l31_o_m944_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 943), ("ROWS_HI", 944), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_o_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_O_M96_5CD9D979: Binary = Binary { entry: "lt_l31_o_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m1280_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M1280_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m1280_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1279), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_qkv_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M128_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M12_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M144_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M1536_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1535), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M16_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m1872_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M1872_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m1872_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1871), ("ROWS_HI", 1872), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_qkv_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M192_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M1_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M2048_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2047), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_qkv_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M24_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M256_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M2_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M32_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M36_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M3_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M48_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M4_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M512_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 511), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m640_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M640_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m640_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 639), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M64_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M6_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M72_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M768_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 767), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M8_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m944_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M944_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m944_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 943), ("ROWS_HI", 944), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_qkv_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_QKV_M96_5CD9D979: Binary = Binary { entry: "lt_l31_qkv_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m1280_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M1280_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m1280_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1279), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M128_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M12_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 393232), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M144_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M1536_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1535), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M16_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 524304), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m1872_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M1872_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m1872_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1871), ("ROWS_HI", 1872), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M192_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M1_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 32784), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M2048_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2047), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M24_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 786448), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M256_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M2_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 65552), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M32_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1048592), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M36_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 1179664), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M3_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 98320), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M48_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 1572880), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M4_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 131088), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M512_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 511), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m640_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M640_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m640_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 639), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M64_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 2097168), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M6_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 196624), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M72_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 2359312), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M768_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 767), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M8_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 262160), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_down_m944_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M944_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m944_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 943), ("ROWS_HI", 944), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M96_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_down_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 3145744), ("K", 7168), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_gate_up_m1280_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M1280_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m1280_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1279), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_gate_up_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M128_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M12_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M144_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M1536_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1535), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_gate_up_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M16_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m1872_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M1872_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m1872_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1871), ("ROWS_HI", 1872), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_gate_up_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M192_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M1_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M2048_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2047), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_gate_up_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M24_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M256_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M2_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M32_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M36_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M3_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M48_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M4_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M512_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 511), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m640_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M640_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m640_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 639), ("ROWS_HI", 640), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_gate_up_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M64_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M6_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M72_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M768_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 767), ("ROWS_HI", 768), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_gate_up_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M8_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m944_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M944_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m944_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 943), ("ROWS_HI", 944), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_gate_up_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M96_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_gate_up_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M128_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M12_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M144_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M16_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M192_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_head_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M1_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M24_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M256_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_head_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M2_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M32_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M36_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M3_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M48_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M4_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M64_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M6_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M72_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M8_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M96_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_head_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m1280_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M1280_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m1280_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1279), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M128_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M12_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M144_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M1536_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1535), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M16_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m1872_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M1872_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m1872_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1871), ("ROWS_HI", 1872), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M192_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M1_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M2048_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2047), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M24_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M256_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M2_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M32_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M36_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M3_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M48_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M4_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M512_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 511), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m640_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M640_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m640_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 639), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M64_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M6_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M72_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M768_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 767), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M8_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m944_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M944_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m944_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 943), ("ROWS_HI", 944), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M96_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_o_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m1280_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M1280_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m1280_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1279), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M128_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 96), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m12_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M12_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m12_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 294928), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m144_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M144_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m144_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 144), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M1536_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1535), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M16_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 393232), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m1872_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M1872_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m1872_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1871), ("ROWS_HI", 1872), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m192_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M192_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 144), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M1_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 24592), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M2048_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2047), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M24_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 589840), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M256_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M2_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 49168), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M32_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 786448), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m36_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M36_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m36_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 36), ("WORKSPACE_MAX", 884752), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M3_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 73744), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m48_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M48_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m48_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 36), ("ROWS_HI", 48), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M4_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 98320), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M512_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 511), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m640_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M640_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m640_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 639), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M64_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 48), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m6_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M6_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m6_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 6), ("WORKSPACE_MAX", 147472), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m72_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M72_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m72_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 72), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M768_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 767), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M8_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 6), ("ROWS_HI", 8), ("WORKSPACE_MAX", 196624), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_l31_tp2_qkv_m944_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M944_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m944_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 943), ("ROWS_HI", 944), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m96_5cd9d979`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M96_5CD9D979: Binary = Binary { entry: "lt_l31_tp2_qkv_m96_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 72), ("ROWS_HI", 96), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M1024_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M128_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M16_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M1_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M2048_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M256_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M2_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M32_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M4_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M512_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M64_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_ba_dense_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_BA_DENSE_M8_5CD9D979: Binary = Binary { entry: "lt_q36_ba_dense_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_head_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M128_5CD9D979: Binary = Binary { entry: "lt_q36_head_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_head_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M16_5CD9D979: Binary = Binary { entry: "lt_q36_head_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_head_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M1_5CD9D979: Binary = Binary { entry: "lt_q36_head_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_head_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M256_5CD9D979: Binary = Binary { entry: "lt_q36_head_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_head_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M2_5CD9D979: Binary = Binary { entry: "lt_q36_head_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_head_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M32_5CD9D979: Binary = Binary { entry: "lt_q36_head_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_head_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M4_5CD9D979: Binary = Binary { entry: "lt_q36_head_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_head_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M512_5CD9D979: Binary = Binary { entry: "lt_q36_head_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_head_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M64_5CD9D979: Binary = Binary { entry: "lt_q36_head_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_head_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_HEAD_M8_5CD9D979: Binary = Binary { entry: "lt_q36_head_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_out_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M1024_5CD9D979: Binary = Binary { entry: "lt_q36_out_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_out_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M128_5CD9D979: Binary = Binary { entry: "lt_q36_out_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_out_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M16384_5CD9D979: Binary = Binary { entry: "lt_q36_out_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_out_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M16_5CD9D979: Binary = Binary { entry: "lt_q36_out_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 262160), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_out_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M1_5CD9D979: Binary = Binary { entry: "lt_q36_out_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 16400), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_out_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M2048_5CD9D979: Binary = Binary { entry: "lt_q36_out_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_out_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M256_5CD9D979: Binary = Binary { entry: "lt_q36_out_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_out_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M2_5CD9D979: Binary = Binary { entry: "lt_q36_out_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 32784), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_out_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M32_5CD9D979: Binary = Binary { entry: "lt_q36_out_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 524304), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_out_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M4096_5CD9D979: Binary = Binary { entry: "lt_q36_out_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_out_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M4_5CD9D979: Binary = Binary { entry: "lt_q36_out_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 65552), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_out_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M512_5CD9D979: Binary = Binary { entry: "lt_q36_out_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_out_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M64_5CD9D979: Binary = Binary { entry: "lt_q36_out_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 1048592), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_out_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M8192_5CD9D979: Binary = Binary { entry: "lt_q36_out_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_out_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_OUT_M8_5CD9D979: Binary = Binary { entry: "lt_q36_out_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 131088), ("K", 4096), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_qkv_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M1024_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_qkv_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M128_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkv_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M16_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkv_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M1_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkv_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M2048_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_qkv_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M256_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkv_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M2_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkv_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M32_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkv_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M4_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkv_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M512_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkv_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M64_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkv_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKV_M8_5CD9D979: Binary = Binary { entry: "lt_q36_qkv_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 9216)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M1024_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_qkvz_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M128_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M1536_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_qkvz_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M16_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M1_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M2048_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_qkvz_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M256_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M2_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M32_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m384_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M384_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M4_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M512_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_qkvz_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M64_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M768_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_qkvz_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_QKVZ_M8_5CD9D979: Binary = Binary { entry: "lt_q36_qkvz_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 12288)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M1024_5CD9D979: Binary = Binary { entry: "lt_q36_router_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M128_5CD9D979: Binary = Binary { entry: "lt_q36_router_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M16_5CD9D979: Binary = Binary { entry: "lt_q36_router_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M1_5CD9D979: Binary = Binary { entry: "lt_q36_router_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M2048_5CD9D979: Binary = Binary { entry: "lt_q36_router_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M256_5CD9D979: Binary = Binary { entry: "lt_q36_router_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M2_5CD9D979: Binary = Binary { entry: "lt_q36_router_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M32_5CD9D979: Binary = Binary { entry: "lt_q36_router_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M4_5CD9D979: Binary = Binary { entry: "lt_q36_router_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M512_5CD9D979: Binary = Binary { entry: "lt_q36_router_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M64_5CD9D979: Binary = Binary { entry: "lt_q36_router_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_router_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_ROUTER_M8_5CD9D979: Binary = Binary { entry: "lt_q36_router_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M1024_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M128_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M16_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M1_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M2048_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M256_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M2_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M32_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M4_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M512_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M64_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_down_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_DOWN_M8_5CD9D979: Binary = Binary { entry: "lt_q36_shared_down_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gate_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M1024_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gate_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M128_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gate_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M16_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 2051), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_shared_gate_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M1_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 1987), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_shared_gate_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M2048_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gate_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M256_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gate_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M2_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 259), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_shared_gate_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M32_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 4099), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_shared_gate_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M4_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 515), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_shared_gate_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M512_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gate_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M64_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 8195), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_shared_gate_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GATE_M8_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gate_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 1027), ("K", 2048), ("N", 1), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36_shared_gu_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M1024_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M128_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M16_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M1_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M2048_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M256_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M2_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M32_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M4_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M512_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M64_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36_shared_gu_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36_SHARED_GU_M8_5CD9D979: Binary = Binary { entry: "lt_q36_shared_gu_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M1024_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M128_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M16384_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M16_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M1_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M2048_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M24_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M2_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M32_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M4096_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M4_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M512_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M64_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M8192_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_ba_dense_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_BA_DENSE_M8_5CD9D979: Binary = Binary { entry: "lt_q36fp8_ba_dense_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_head_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_HEAD_M16_5CD9D979: Binary = Binary { entry: "lt_q36fp8_head_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36fp8_head_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_HEAD_M1_5CD9D979: Binary = Binary { entry: "lt_q36fp8_head_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36fp8_head_m24_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_HEAD_M24_5CD9D979: Binary = Binary { entry: "lt_q36fp8_head_m24_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36fp8_head_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_HEAD_M2_5CD9D979: Binary = Binary { entry: "lt_q36fp8_head_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36fp8_head_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_HEAD_M32_5CD9D979: Binary = Binary { entry: "lt_q36fp8_head_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36fp8_head_m3_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_HEAD_M3_5CD9D979: Binary = Binary { entry: "lt_q36fp8_head_m3_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 3), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36fp8_head_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_HEAD_M4_5CD9D979: Binary = Binary { entry: "lt_q36fp8_head_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 3), ("ROWS_HI", 4), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36fp8_head_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_HEAD_M8_5CD9D979: Binary = Binary { entry: "lt_q36fp8_head_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 4), ("K", 2048), ("N", 248320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_q36fp8_router_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M1024_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M128_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m1536_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M1536_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m1536_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m16384_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M16384_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m16384_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8192), ("ROWS_HI", 16384), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M16_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M1_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M2048_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M2_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M32_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M4096_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M4_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M512_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M64_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m768_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M768_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m768_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M8192_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_q36fp8_router_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_Q36FP8_ROUTER_M8_5CD9D979: Binary = Binary { entry: "lt_q36fp8_router_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };

/// Every binary of this file, sorted by entry.
#[rustfmt::skip]
pub const ALL: &[&Binary] = &[
    &LT_DSV2_DOWN_M1024_5CD9D979,
    &LT_DSV2_DOWN_M128_5CD9D979,
    &LT_DSV2_DOWN_M16384_5CD9D979,
    &LT_DSV2_DOWN_M16_5CD9D979,
    &LT_DSV2_DOWN_M1_5CD9D979,
    &LT_DSV2_DOWN_M2048_5CD9D979,
    &LT_DSV2_DOWN_M256_5CD9D979,
    &LT_DSV2_DOWN_M2_5CD9D979,
    &LT_DSV2_DOWN_M32_5CD9D979,
    &LT_DSV2_DOWN_M4096_5CD9D979,
    &LT_DSV2_DOWN_M4_5CD9D979,
    &LT_DSV2_DOWN_M512_5CD9D979,
    &LT_DSV2_DOWN_M64_5CD9D979,
    &LT_DSV2_DOWN_M8192_5CD9D979,
    &LT_DSV2_DOWN_M8_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M1024_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M128_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M1536_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M16384_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M16_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M1_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M2048_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M256_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M2_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M3072_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M32_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M384_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M4096_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M4_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M512_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M6144_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M64_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M768_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M8192_5CD9D979,
    &LT_DSV2_GATE_UP_CAT_M8_5CD9D979,
    &LT_DSV2_HEAD_M128_5CD9D979,
    &LT_DSV2_HEAD_M16_5CD9D979,
    &LT_DSV2_HEAD_M1_5CD9D979,
    &LT_DSV2_HEAD_M256_5CD9D979,
    &LT_DSV2_HEAD_M2_5CD9D979,
    &LT_DSV2_HEAD_M32_5CD9D979,
    &LT_DSV2_HEAD_M4_5CD9D979,
    &LT_DSV2_HEAD_M64_5CD9D979,
    &LT_DSV2_HEAD_M8_5CD9D979,
    &LT_DSV2_KV_A_M1024_5CD9D979,
    &LT_DSV2_KV_A_M128_5CD9D979,
    &LT_DSV2_KV_A_M16384_5CD9D979,
    &LT_DSV2_KV_A_M16_5CD9D979,
    &LT_DSV2_KV_A_M1_5CD9D979,
    &LT_DSV2_KV_A_M2048_5CD9D979,
    &LT_DSV2_KV_A_M256_5CD9D979,
    &LT_DSV2_KV_A_M2_5CD9D979,
    &LT_DSV2_KV_A_M32_5CD9D979,
    &LT_DSV2_KV_A_M4096_5CD9D979,
    &LT_DSV2_KV_A_M4_5CD9D979,
    &LT_DSV2_KV_A_M512_5CD9D979,
    &LT_DSV2_KV_A_M64_5CD9D979,
    &LT_DSV2_KV_A_M8192_5CD9D979,
    &LT_DSV2_KV_A_M8_5CD9D979,
    &LT_DSV2_MLA_UK_M1024_5CD9D979,
    &LT_DSV2_MLA_UK_M128_5CD9D979,
    &LT_DSV2_MLA_UK_M16384_5CD9D979,
    &LT_DSV2_MLA_UK_M16_5CD9D979,
    &LT_DSV2_MLA_UK_M1_5CD9D979,
    &LT_DSV2_MLA_UK_M2048_5CD9D979,
    &LT_DSV2_MLA_UK_M256_5CD9D979,
    &LT_DSV2_MLA_UK_M2_5CD9D979,
    &LT_DSV2_MLA_UK_M32_5CD9D979,
    &LT_DSV2_MLA_UK_M4096_5CD9D979,
    &LT_DSV2_MLA_UK_M4_5CD9D979,
    &LT_DSV2_MLA_UK_M512_5CD9D979,
    &LT_DSV2_MLA_UK_M64_5CD9D979,
    &LT_DSV2_MLA_UK_M8192_5CD9D979,
    &LT_DSV2_MLA_UK_M8_5CD9D979,
    &LT_DSV2_MLA_UV_M1024_5CD9D979,
    &LT_DSV2_MLA_UV_M128_5CD9D979,
    &LT_DSV2_MLA_UV_M16384_5CD9D979,
    &LT_DSV2_MLA_UV_M16_5CD9D979,
    &LT_DSV2_MLA_UV_M1_5CD9D979,
    &LT_DSV2_MLA_UV_M2048_5CD9D979,
    &LT_DSV2_MLA_UV_M256_5CD9D979,
    &LT_DSV2_MLA_UV_M2_5CD9D979,
    &LT_DSV2_MLA_UV_M32_5CD9D979,
    &LT_DSV2_MLA_UV_M4096_5CD9D979,
    &LT_DSV2_MLA_UV_M4_5CD9D979,
    &LT_DSV2_MLA_UV_M512_5CD9D979,
    &LT_DSV2_MLA_UV_M64_5CD9D979,
    &LT_DSV2_MLA_UV_M8192_5CD9D979,
    &LT_DSV2_MLA_UV_M8_5CD9D979,
    &LT_DSV2_O_M1024_5CD9D979,
    &LT_DSV2_O_M128_5CD9D979,
    &LT_DSV2_O_M16384_5CD9D979,
    &LT_DSV2_O_M16_5CD9D979,
    &LT_DSV2_O_M1_5CD9D979,
    &LT_DSV2_O_M2048_5CD9D979,
    &LT_DSV2_O_M256_5CD9D979,
    &LT_DSV2_O_M2_5CD9D979,
    &LT_DSV2_O_M32_5CD9D979,
    &LT_DSV2_O_M4096_5CD9D979,
    &LT_DSV2_O_M4_5CD9D979,
    &LT_DSV2_O_M512_5CD9D979,
    &LT_DSV2_O_M64_5CD9D979,
    &LT_DSV2_O_M8192_5CD9D979,
    &LT_DSV2_O_M8_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M128_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M16_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M1_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M256_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M2_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M32_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M4_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M512_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M64_5CD9D979,
    &LT_DSV2_Q_KV_CAT_M8_5CD9D979,
    &LT_DSV2_Q_M1024_5CD9D979,
    &LT_DSV2_Q_M128_5CD9D979,
    &LT_DSV2_Q_M16384_5CD9D979,
    &LT_DSV2_Q_M16_5CD9D979,
    &LT_DSV2_Q_M1_5CD9D979,
    &LT_DSV2_Q_M2048_5CD9D979,
    &LT_DSV2_Q_M256_5CD9D979,
    &LT_DSV2_Q_M2_5CD9D979,
    &LT_DSV2_Q_M32_5CD9D979,
    &LT_DSV2_Q_M4096_5CD9D979,
    &LT_DSV2_Q_M4_5CD9D979,
    &LT_DSV2_Q_M512_5CD9D979,
    &LT_DSV2_Q_M64_5CD9D979,
    &LT_DSV2_Q_M8192_5CD9D979,
    &LT_DSV2_Q_M8_5CD9D979,
    &LT_DSV2_ROUTER_F32_M1024_5CD9D979,
    &LT_DSV2_ROUTER_F32_M128_5CD9D979,
    &LT_DSV2_ROUTER_F32_M16384_5CD9D979,
    &LT_DSV2_ROUTER_F32_M16_5CD9D979,
    &LT_DSV2_ROUTER_F32_M1_5CD9D979,
    &LT_DSV2_ROUTER_F32_M2048_5CD9D979,
    &LT_DSV2_ROUTER_F32_M256_5CD9D979,
    &LT_DSV2_ROUTER_F32_M2_5CD9D979,
    &LT_DSV2_ROUTER_F32_M32_5CD9D979,
    &LT_DSV2_ROUTER_F32_M4096_5CD9D979,
    &LT_DSV2_ROUTER_F32_M4_5CD9D979,
    &LT_DSV2_ROUTER_F32_M512_5CD9D979,
    &LT_DSV2_ROUTER_F32_M64_5CD9D979,
    &LT_DSV2_ROUTER_F32_M8192_5CD9D979,
    &LT_DSV2_ROUTER_F32_M8_5CD9D979,
    &LT_L31_DOWN_M1280_5CD9D979,
    &LT_L31_DOWN_M128_5CD9D979,
    &LT_L31_DOWN_M12_5CD9D979,
    &LT_L31_DOWN_M144_5CD9D979,
    &LT_L31_DOWN_M1536_5CD9D979,
    &LT_L31_DOWN_M16_5CD9D979,
    &LT_L31_DOWN_M1872_5CD9D979,
    &LT_L31_DOWN_M192_5CD9D979,
    &LT_L31_DOWN_M1_5CD9D979,
    &LT_L31_DOWN_M2048_5CD9D979,
    &LT_L31_DOWN_M24_5CD9D979,
    &LT_L31_DOWN_M256_5CD9D979,
    &LT_L31_DOWN_M2_5CD9D979,
    &LT_L31_DOWN_M32_5CD9D979,
    &LT_L31_DOWN_M36_5CD9D979,
    &LT_L31_DOWN_M3_5CD9D979,
    &LT_L31_DOWN_M48_5CD9D979,
    &LT_L31_DOWN_M4_5CD9D979,
    &LT_L31_DOWN_M512_5CD9D979,
    &LT_L31_DOWN_M640_5CD9D979,
    &LT_L31_DOWN_M64_5CD9D979,
    &LT_L31_DOWN_M6_5CD9D979,
    &LT_L31_DOWN_M72_5CD9D979,
    &LT_L31_DOWN_M768_5CD9D979,
    &LT_L31_DOWN_M8_5CD9D979,
    &LT_L31_DOWN_M944_5CD9D979,
    &LT_L31_DOWN_M96_5CD9D979,
    &LT_L31_GATE_UP_M1280_5CD9D979,
    &LT_L31_GATE_UP_M128_5CD9D979,
    &LT_L31_GATE_UP_M12_5CD9D979,
    &LT_L31_GATE_UP_M144_5CD9D979,
    &LT_L31_GATE_UP_M1536_5CD9D979,
    &LT_L31_GATE_UP_M16_5CD9D979,
    &LT_L31_GATE_UP_M1872_5CD9D979,
    &LT_L31_GATE_UP_M192_5CD9D979,
    &LT_L31_GATE_UP_M1_5CD9D979,
    &LT_L31_GATE_UP_M2048_5CD9D979,
    &LT_L31_GATE_UP_M24_5CD9D979,
    &LT_L31_GATE_UP_M256_5CD9D979,
    &LT_L31_GATE_UP_M2_5CD9D979,
    &LT_L31_GATE_UP_M32_5CD9D979,
    &LT_L31_GATE_UP_M36_5CD9D979,
    &LT_L31_GATE_UP_M3_5CD9D979,
    &LT_L31_GATE_UP_M48_5CD9D979,
    &LT_L31_GATE_UP_M4_5CD9D979,
    &LT_L31_GATE_UP_M512_5CD9D979,
    &LT_L31_GATE_UP_M640_5CD9D979,
    &LT_L31_GATE_UP_M64_5CD9D979,
    &LT_L31_GATE_UP_M6_5CD9D979,
    &LT_L31_GATE_UP_M72_5CD9D979,
    &LT_L31_GATE_UP_M768_5CD9D979,
    &LT_L31_GATE_UP_M8_5CD9D979,
    &LT_L31_GATE_UP_M944_5CD9D979,
    &LT_L31_GATE_UP_M96_5CD9D979,
    &LT_L31_HEAD_M128_5CD9D979,
    &LT_L31_HEAD_M12_5CD9D979,
    &LT_L31_HEAD_M144_5CD9D979,
    &LT_L31_HEAD_M16_5CD9D979,
    &LT_L31_HEAD_M192_5CD9D979,
    &LT_L31_HEAD_M1_5CD9D979,
    &LT_L31_HEAD_M24_5CD9D979,
    &LT_L31_HEAD_M256_5CD9D979,
    &LT_L31_HEAD_M2_5CD9D979,
    &LT_L31_HEAD_M32_5CD9D979,
    &LT_L31_HEAD_M36_5CD9D979,
    &LT_L31_HEAD_M3_5CD9D979,
    &LT_L31_HEAD_M48_5CD9D979,
    &LT_L31_HEAD_M4_5CD9D979,
    &LT_L31_HEAD_M64_5CD9D979,
    &LT_L31_HEAD_M6_5CD9D979,
    &LT_L31_HEAD_M72_5CD9D979,
    &LT_L31_HEAD_M8_5CD9D979,
    &LT_L31_HEAD_M96_5CD9D979,
    &LT_L31_O_M1280_5CD9D979,
    &LT_L31_O_M128_5CD9D979,
    &LT_L31_O_M12_5CD9D979,
    &LT_L31_O_M144_5CD9D979,
    &LT_L31_O_M1536_5CD9D979,
    &LT_L31_O_M16_5CD9D979,
    &LT_L31_O_M1872_5CD9D979,
    &LT_L31_O_M192_5CD9D979,
    &LT_L31_O_M1_5CD9D979,
    &LT_L31_O_M2048_5CD9D979,
    &LT_L31_O_M24_5CD9D979,
    &LT_L31_O_M256_5CD9D979,
    &LT_L31_O_M2_5CD9D979,
    &LT_L31_O_M32_5CD9D979,
    &LT_L31_O_M36_5CD9D979,
    &LT_L31_O_M3_5CD9D979,
    &LT_L31_O_M48_5CD9D979,
    &LT_L31_O_M4_5CD9D979,
    &LT_L31_O_M512_5CD9D979,
    &LT_L31_O_M640_5CD9D979,
    &LT_L31_O_M64_5CD9D979,
    &LT_L31_O_M6_5CD9D979,
    &LT_L31_O_M72_5CD9D979,
    &LT_L31_O_M768_5CD9D979,
    &LT_L31_O_M8_5CD9D979,
    &LT_L31_O_M944_5CD9D979,
    &LT_L31_O_M96_5CD9D979,
    &LT_L31_QKV_M1280_5CD9D979,
    &LT_L31_QKV_M128_5CD9D979,
    &LT_L31_QKV_M12_5CD9D979,
    &LT_L31_QKV_M144_5CD9D979,
    &LT_L31_QKV_M1536_5CD9D979,
    &LT_L31_QKV_M16_5CD9D979,
    &LT_L31_QKV_M1872_5CD9D979,
    &LT_L31_QKV_M192_5CD9D979,
    &LT_L31_QKV_M1_5CD9D979,
    &LT_L31_QKV_M2048_5CD9D979,
    &LT_L31_QKV_M24_5CD9D979,
    &LT_L31_QKV_M256_5CD9D979,
    &LT_L31_QKV_M2_5CD9D979,
    &LT_L31_QKV_M32_5CD9D979,
    &LT_L31_QKV_M36_5CD9D979,
    &LT_L31_QKV_M3_5CD9D979,
    &LT_L31_QKV_M48_5CD9D979,
    &LT_L31_QKV_M4_5CD9D979,
    &LT_L31_QKV_M512_5CD9D979,
    &LT_L31_QKV_M640_5CD9D979,
    &LT_L31_QKV_M64_5CD9D979,
    &LT_L31_QKV_M6_5CD9D979,
    &LT_L31_QKV_M72_5CD9D979,
    &LT_L31_QKV_M768_5CD9D979,
    &LT_L31_QKV_M8_5CD9D979,
    &LT_L31_QKV_M944_5CD9D979,
    &LT_L31_QKV_M96_5CD9D979,
    &LT_L31_TP2_DOWN_M1280_5CD9D979,
    &LT_L31_TP2_DOWN_M128_5CD9D979,
    &LT_L31_TP2_DOWN_M12_5CD9D979,
    &LT_L31_TP2_DOWN_M144_5CD9D979,
    &LT_L31_TP2_DOWN_M1536_5CD9D979,
    &LT_L31_TP2_DOWN_M16_5CD9D979,
    &LT_L31_TP2_DOWN_M1872_5CD9D979,
    &LT_L31_TP2_DOWN_M192_5CD9D979,
    &LT_L31_TP2_DOWN_M1_5CD9D979,
    &LT_L31_TP2_DOWN_M2048_5CD9D979,
    &LT_L31_TP2_DOWN_M24_5CD9D979,
    &LT_L31_TP2_DOWN_M256_5CD9D979,
    &LT_L31_TP2_DOWN_M2_5CD9D979,
    &LT_L31_TP2_DOWN_M32_5CD9D979,
    &LT_L31_TP2_DOWN_M36_5CD9D979,
    &LT_L31_TP2_DOWN_M3_5CD9D979,
    &LT_L31_TP2_DOWN_M48_5CD9D979,
    &LT_L31_TP2_DOWN_M4_5CD9D979,
    &LT_L31_TP2_DOWN_M512_5CD9D979,
    &LT_L31_TP2_DOWN_M640_5CD9D979,
    &LT_L31_TP2_DOWN_M64_5CD9D979,
    &LT_L31_TP2_DOWN_M6_5CD9D979,
    &LT_L31_TP2_DOWN_M72_5CD9D979,
    &LT_L31_TP2_DOWN_M768_5CD9D979,
    &LT_L31_TP2_DOWN_M8_5CD9D979,
    &LT_L31_TP2_DOWN_M944_5CD9D979,
    &LT_L31_TP2_DOWN_M96_5CD9D979,
    &LT_L31_TP2_GATE_UP_M1280_5CD9D979,
    &LT_L31_TP2_GATE_UP_M128_5CD9D979,
    &LT_L31_TP2_GATE_UP_M12_5CD9D979,
    &LT_L31_TP2_GATE_UP_M144_5CD9D979,
    &LT_L31_TP2_GATE_UP_M1536_5CD9D979,
    &LT_L31_TP2_GATE_UP_M16_5CD9D979,
    &LT_L31_TP2_GATE_UP_M1872_5CD9D979,
    &LT_L31_TP2_GATE_UP_M192_5CD9D979,
    &LT_L31_TP2_GATE_UP_M1_5CD9D979,
    &LT_L31_TP2_GATE_UP_M2048_5CD9D979,
    &LT_L31_TP2_GATE_UP_M24_5CD9D979,
    &LT_L31_TP2_GATE_UP_M256_5CD9D979,
    &LT_L31_TP2_GATE_UP_M2_5CD9D979,
    &LT_L31_TP2_GATE_UP_M32_5CD9D979,
    &LT_L31_TP2_GATE_UP_M36_5CD9D979,
    &LT_L31_TP2_GATE_UP_M3_5CD9D979,
    &LT_L31_TP2_GATE_UP_M48_5CD9D979,
    &LT_L31_TP2_GATE_UP_M4_5CD9D979,
    &LT_L31_TP2_GATE_UP_M512_5CD9D979,
    &LT_L31_TP2_GATE_UP_M640_5CD9D979,
    &LT_L31_TP2_GATE_UP_M64_5CD9D979,
    &LT_L31_TP2_GATE_UP_M6_5CD9D979,
    &LT_L31_TP2_GATE_UP_M72_5CD9D979,
    &LT_L31_TP2_GATE_UP_M768_5CD9D979,
    &LT_L31_TP2_GATE_UP_M8_5CD9D979,
    &LT_L31_TP2_GATE_UP_M944_5CD9D979,
    &LT_L31_TP2_GATE_UP_M96_5CD9D979,
    &LT_L31_TP2_HEAD_M128_5CD9D979,
    &LT_L31_TP2_HEAD_M12_5CD9D979,
    &LT_L31_TP2_HEAD_M144_5CD9D979,
    &LT_L31_TP2_HEAD_M16_5CD9D979,
    &LT_L31_TP2_HEAD_M192_5CD9D979,
    &LT_L31_TP2_HEAD_M1_5CD9D979,
    &LT_L31_TP2_HEAD_M24_5CD9D979,
    &LT_L31_TP2_HEAD_M256_5CD9D979,
    &LT_L31_TP2_HEAD_M2_5CD9D979,
    &LT_L31_TP2_HEAD_M32_5CD9D979,
    &LT_L31_TP2_HEAD_M36_5CD9D979,
    &LT_L31_TP2_HEAD_M3_5CD9D979,
    &LT_L31_TP2_HEAD_M48_5CD9D979,
    &LT_L31_TP2_HEAD_M4_5CD9D979,
    &LT_L31_TP2_HEAD_M64_5CD9D979,
    &LT_L31_TP2_HEAD_M6_5CD9D979,
    &LT_L31_TP2_HEAD_M72_5CD9D979,
    &LT_L31_TP2_HEAD_M8_5CD9D979,
    &LT_L31_TP2_HEAD_M96_5CD9D979,
    &LT_L31_TP2_O_M1280_5CD9D979,
    &LT_L31_TP2_O_M128_5CD9D979,
    &LT_L31_TP2_O_M12_5CD9D979,
    &LT_L31_TP2_O_M144_5CD9D979,
    &LT_L31_TP2_O_M1536_5CD9D979,
    &LT_L31_TP2_O_M16_5CD9D979,
    &LT_L31_TP2_O_M1872_5CD9D979,
    &LT_L31_TP2_O_M192_5CD9D979,
    &LT_L31_TP2_O_M1_5CD9D979,
    &LT_L31_TP2_O_M2048_5CD9D979,
    &LT_L31_TP2_O_M24_5CD9D979,
    &LT_L31_TP2_O_M256_5CD9D979,
    &LT_L31_TP2_O_M2_5CD9D979,
    &LT_L31_TP2_O_M32_5CD9D979,
    &LT_L31_TP2_O_M36_5CD9D979,
    &LT_L31_TP2_O_M3_5CD9D979,
    &LT_L31_TP2_O_M48_5CD9D979,
    &LT_L31_TP2_O_M4_5CD9D979,
    &LT_L31_TP2_O_M512_5CD9D979,
    &LT_L31_TP2_O_M640_5CD9D979,
    &LT_L31_TP2_O_M64_5CD9D979,
    &LT_L31_TP2_O_M6_5CD9D979,
    &LT_L31_TP2_O_M72_5CD9D979,
    &LT_L31_TP2_O_M768_5CD9D979,
    &LT_L31_TP2_O_M8_5CD9D979,
    &LT_L31_TP2_O_M944_5CD9D979,
    &LT_L31_TP2_O_M96_5CD9D979,
    &LT_L31_TP2_QKV_M1280_5CD9D979,
    &LT_L31_TP2_QKV_M128_5CD9D979,
    &LT_L31_TP2_QKV_M12_5CD9D979,
    &LT_L31_TP2_QKV_M144_5CD9D979,
    &LT_L31_TP2_QKV_M1536_5CD9D979,
    &LT_L31_TP2_QKV_M16_5CD9D979,
    &LT_L31_TP2_QKV_M1872_5CD9D979,
    &LT_L31_TP2_QKV_M192_5CD9D979,
    &LT_L31_TP2_QKV_M1_5CD9D979,
    &LT_L31_TP2_QKV_M2048_5CD9D979,
    &LT_L31_TP2_QKV_M24_5CD9D979,
    &LT_L31_TP2_QKV_M256_5CD9D979,
    &LT_L31_TP2_QKV_M2_5CD9D979,
    &LT_L31_TP2_QKV_M32_5CD9D979,
    &LT_L31_TP2_QKV_M36_5CD9D979,
    &LT_L31_TP2_QKV_M3_5CD9D979,
    &LT_L31_TP2_QKV_M48_5CD9D979,
    &LT_L31_TP2_QKV_M4_5CD9D979,
    &LT_L31_TP2_QKV_M512_5CD9D979,
    &LT_L31_TP2_QKV_M640_5CD9D979,
    &LT_L31_TP2_QKV_M64_5CD9D979,
    &LT_L31_TP2_QKV_M6_5CD9D979,
    &LT_L31_TP2_QKV_M72_5CD9D979,
    &LT_L31_TP2_QKV_M768_5CD9D979,
    &LT_L31_TP2_QKV_M8_5CD9D979,
    &LT_L31_TP2_QKV_M944_5CD9D979,
    &LT_L31_TP2_QKV_M96_5CD9D979,
    &LT_Q36_BA_DENSE_M1024_5CD9D979,
    &LT_Q36_BA_DENSE_M128_5CD9D979,
    &LT_Q36_BA_DENSE_M16_5CD9D979,
    &LT_Q36_BA_DENSE_M1_5CD9D979,
    &LT_Q36_BA_DENSE_M2048_5CD9D979,
    &LT_Q36_BA_DENSE_M256_5CD9D979,
    &LT_Q36_BA_DENSE_M2_5CD9D979,
    &LT_Q36_BA_DENSE_M32_5CD9D979,
    &LT_Q36_BA_DENSE_M4_5CD9D979,
    &LT_Q36_BA_DENSE_M512_5CD9D979,
    &LT_Q36_BA_DENSE_M64_5CD9D979,
    &LT_Q36_BA_DENSE_M8_5CD9D979,
    &LT_Q36_HEAD_M128_5CD9D979,
    &LT_Q36_HEAD_M16_5CD9D979,
    &LT_Q36_HEAD_M1_5CD9D979,
    &LT_Q36_HEAD_M256_5CD9D979,
    &LT_Q36_HEAD_M2_5CD9D979,
    &LT_Q36_HEAD_M32_5CD9D979,
    &LT_Q36_HEAD_M4_5CD9D979,
    &LT_Q36_HEAD_M512_5CD9D979,
    &LT_Q36_HEAD_M64_5CD9D979,
    &LT_Q36_HEAD_M8_5CD9D979,
    &LT_Q36_OUT_M1024_5CD9D979,
    &LT_Q36_OUT_M128_5CD9D979,
    &LT_Q36_OUT_M16384_5CD9D979,
    &LT_Q36_OUT_M16_5CD9D979,
    &LT_Q36_OUT_M1_5CD9D979,
    &LT_Q36_OUT_M2048_5CD9D979,
    &LT_Q36_OUT_M256_5CD9D979,
    &LT_Q36_OUT_M2_5CD9D979,
    &LT_Q36_OUT_M32_5CD9D979,
    &LT_Q36_OUT_M4096_5CD9D979,
    &LT_Q36_OUT_M4_5CD9D979,
    &LT_Q36_OUT_M512_5CD9D979,
    &LT_Q36_OUT_M64_5CD9D979,
    &LT_Q36_OUT_M8192_5CD9D979,
    &LT_Q36_OUT_M8_5CD9D979,
    &LT_Q36_QKV_M1024_5CD9D979,
    &LT_Q36_QKV_M128_5CD9D979,
    &LT_Q36_QKV_M16_5CD9D979,
    &LT_Q36_QKV_M1_5CD9D979,
    &LT_Q36_QKV_M2048_5CD9D979,
    &LT_Q36_QKV_M256_5CD9D979,
    &LT_Q36_QKV_M2_5CD9D979,
    &LT_Q36_QKV_M32_5CD9D979,
    &LT_Q36_QKV_M4_5CD9D979,
    &LT_Q36_QKV_M512_5CD9D979,
    &LT_Q36_QKV_M64_5CD9D979,
    &LT_Q36_QKV_M8_5CD9D979,
    &LT_Q36_QKVZ_M1024_5CD9D979,
    &LT_Q36_QKVZ_M128_5CD9D979,
    &LT_Q36_QKVZ_M1536_5CD9D979,
    &LT_Q36_QKVZ_M16_5CD9D979,
    &LT_Q36_QKVZ_M1_5CD9D979,
    &LT_Q36_QKVZ_M2048_5CD9D979,
    &LT_Q36_QKVZ_M256_5CD9D979,
    &LT_Q36_QKVZ_M2_5CD9D979,
    &LT_Q36_QKVZ_M32_5CD9D979,
    &LT_Q36_QKVZ_M384_5CD9D979,
    &LT_Q36_QKVZ_M4_5CD9D979,
    &LT_Q36_QKVZ_M512_5CD9D979,
    &LT_Q36_QKVZ_M64_5CD9D979,
    &LT_Q36_QKVZ_M768_5CD9D979,
    &LT_Q36_QKVZ_M8_5CD9D979,
    &LT_Q36_ROUTER_M1024_5CD9D979,
    &LT_Q36_ROUTER_M128_5CD9D979,
    &LT_Q36_ROUTER_M16_5CD9D979,
    &LT_Q36_ROUTER_M1_5CD9D979,
    &LT_Q36_ROUTER_M2048_5CD9D979,
    &LT_Q36_ROUTER_M256_5CD9D979,
    &LT_Q36_ROUTER_M2_5CD9D979,
    &LT_Q36_ROUTER_M32_5CD9D979,
    &LT_Q36_ROUTER_M4_5CD9D979,
    &LT_Q36_ROUTER_M512_5CD9D979,
    &LT_Q36_ROUTER_M64_5CD9D979,
    &LT_Q36_ROUTER_M8_5CD9D979,
    &LT_Q36_SHARED_DOWN_M1024_5CD9D979,
    &LT_Q36_SHARED_DOWN_M128_5CD9D979,
    &LT_Q36_SHARED_DOWN_M16_5CD9D979,
    &LT_Q36_SHARED_DOWN_M1_5CD9D979,
    &LT_Q36_SHARED_DOWN_M2048_5CD9D979,
    &LT_Q36_SHARED_DOWN_M256_5CD9D979,
    &LT_Q36_SHARED_DOWN_M2_5CD9D979,
    &LT_Q36_SHARED_DOWN_M32_5CD9D979,
    &LT_Q36_SHARED_DOWN_M4_5CD9D979,
    &LT_Q36_SHARED_DOWN_M512_5CD9D979,
    &LT_Q36_SHARED_DOWN_M64_5CD9D979,
    &LT_Q36_SHARED_DOWN_M8_5CD9D979,
    &LT_Q36_SHARED_GATE_M1024_5CD9D979,
    &LT_Q36_SHARED_GATE_M128_5CD9D979,
    &LT_Q36_SHARED_GATE_M16_5CD9D979,
    &LT_Q36_SHARED_GATE_M1_5CD9D979,
    &LT_Q36_SHARED_GATE_M2048_5CD9D979,
    &LT_Q36_SHARED_GATE_M256_5CD9D979,
    &LT_Q36_SHARED_GATE_M2_5CD9D979,
    &LT_Q36_SHARED_GATE_M32_5CD9D979,
    &LT_Q36_SHARED_GATE_M4_5CD9D979,
    &LT_Q36_SHARED_GATE_M512_5CD9D979,
    &LT_Q36_SHARED_GATE_M64_5CD9D979,
    &LT_Q36_SHARED_GATE_M8_5CD9D979,
    &LT_Q36_SHARED_GU_M1024_5CD9D979,
    &LT_Q36_SHARED_GU_M128_5CD9D979,
    &LT_Q36_SHARED_GU_M16_5CD9D979,
    &LT_Q36_SHARED_GU_M1_5CD9D979,
    &LT_Q36_SHARED_GU_M2048_5CD9D979,
    &LT_Q36_SHARED_GU_M256_5CD9D979,
    &LT_Q36_SHARED_GU_M2_5CD9D979,
    &LT_Q36_SHARED_GU_M32_5CD9D979,
    &LT_Q36_SHARED_GU_M4_5CD9D979,
    &LT_Q36_SHARED_GU_M512_5CD9D979,
    &LT_Q36_SHARED_GU_M64_5CD9D979,
    &LT_Q36_SHARED_GU_M8_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M1024_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M128_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M16384_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M16_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M1_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M2048_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M24_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M2_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M32_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M4096_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M4_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M512_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M64_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M8192_5CD9D979,
    &LT_Q36FP8_BA_DENSE_M8_5CD9D979,
    &LT_Q36FP8_HEAD_M16_5CD9D979,
    &LT_Q36FP8_HEAD_M1_5CD9D979,
    &LT_Q36FP8_HEAD_M24_5CD9D979,
    &LT_Q36FP8_HEAD_M2_5CD9D979,
    &LT_Q36FP8_HEAD_M32_5CD9D979,
    &LT_Q36FP8_HEAD_M3_5CD9D979,
    &LT_Q36FP8_HEAD_M4_5CD9D979,
    &LT_Q36FP8_HEAD_M8_5CD9D979,
    &LT_Q36FP8_ROUTER_M1024_5CD9D979,
    &LT_Q36FP8_ROUTER_M128_5CD9D979,
    &LT_Q36FP8_ROUTER_M1536_5CD9D979,
    &LT_Q36FP8_ROUTER_M16384_5CD9D979,
    &LT_Q36FP8_ROUTER_M16_5CD9D979,
    &LT_Q36FP8_ROUTER_M1_5CD9D979,
    &LT_Q36FP8_ROUTER_M2048_5CD9D979,
    &LT_Q36FP8_ROUTER_M2_5CD9D979,
    &LT_Q36FP8_ROUTER_M32_5CD9D979,
    &LT_Q36FP8_ROUTER_M4096_5CD9D979,
    &LT_Q36FP8_ROUTER_M4_5CD9D979,
    &LT_Q36FP8_ROUTER_M512_5CD9D979,
    &LT_Q36FP8_ROUTER_M64_5CD9D979,
    &LT_Q36FP8_ROUTER_M768_5CD9D979,
    &LT_Q36FP8_ROUTER_M8192_5CD9D979,
    &LT_Q36FP8_ROUTER_M8_5CD9D979,
];

const _: () = all_laid_out(ALL);
