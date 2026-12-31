//! Library matmuls. Generated, never edited by hand.
use super::p;
use coral_plan_schema::binary::BinaryParam;
use coral_plan_schema::binary::{all_laid_out, Binary, BinaryCall::*, BinaryParamKind::*};

#[rustfmt::skip] const MATMUL: &[BinaryParam] = &[p("weight", Ptr), p("x", Ptr), p("d", Ptr), p("rows", I32), p("workspace", Ptr), p("workspace_bytes", I64)];

/// `lt_dsv2_down_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_down_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 2621440), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_down_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 2621440), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_down_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 2621440), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_down_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 3784704), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_down_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 2621440), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_down_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 3784704), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_down_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 2621440), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_down_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_DOWN_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_down_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 2621440), ("K", 10944), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_gate_up_cat_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_GATE_UP_CAT_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_gate_up_cat_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 21888)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_head_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_head_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_head_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_head_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_head_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_head_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_head_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_head_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_HEAD_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_head_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 102400)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_kv_a_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_kv_a_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_kv_a_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_kv_a_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_kv_a_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_kv_a_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_kv_a_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_kv_a_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_KV_A_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_kv_a_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 576)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uk_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uk_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uk_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uk_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uk_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uk_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uk_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uk_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UK_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uk_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 128), ("N", 512), ("X_ROW", 3072), ("D_ROW", 8192), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uv_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uv_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uv_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uv_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uv_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uv_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uv_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_mla_uv_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_MLA_UV_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_mla_uv_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 512), ("N", 128), ("X_ROW", 8192), ("D_ROW", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_O_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_o_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_O_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_o_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_O_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_o_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_O_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_o_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_O_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_o_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_O_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_o_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_O_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_o_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_o_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_O_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_o_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_Q_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_q_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_Q_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_q_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_Q_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_q_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_Q_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_q_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_Q_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_q_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_Q_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_q_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_Q_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_q_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_q_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_Q_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_q_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 3072)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_router_f32_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_router_f32_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_router_f32_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_router_f32_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_router_f32_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_router_f32_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_router_f32_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_router_f32_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_ROUTER_F32_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_router_f32_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 64), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_down_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_DOWN_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_down_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 2816), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_down_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_DOWN_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_down_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2816), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_down_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_DOWN_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_down_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2816), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_down_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_DOWN_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_down_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2816), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_down_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_DOWN_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_down_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2816), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_down_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_DOWN_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_down_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2816), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_down_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_DOWN_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_down_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2816), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_down_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_DOWN_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_down_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2816), ("N", 2048)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_gu_cat_m12_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_GU_CAT_M12_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_gu_cat_m12_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5632)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_gu_cat_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_GU_CAT_M16_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_gu_cat_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5632)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_gu_cat_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_GU_CAT_M1_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_gu_cat_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5632)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_gu_cat_m24_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_GU_CAT_M24_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_gu_cat_m24_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 24), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5632)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_gu_cat_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_GU_CAT_M2_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_gu_cat_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5632)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_gu_cat_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_GU_CAT_M32_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_gu_cat_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 24), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5632)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_gu_cat_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_GU_CAT_M4_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_gu_cat_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5632)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_dsv2_shared_gu_cat_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_DSV2_SHARED_GU_CAT_M8_8C4E3458: Binary = Binary { entry: "lt_dsv2_shared_gu_cat_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5632)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M1024_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 704), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M128_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M1536_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M16_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 1376256), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m192_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M192_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m192_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M1_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 3096576), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M2048_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M2432_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M256_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M2_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 3096576), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m320_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M320_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m320_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 320), ("WORKSPACE_MAX", 13762560), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M32_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1376256), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M384_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 320), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M4_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M512_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m576_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M576_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m576_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 576), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M64_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m704_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M704_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m704_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 576), ("ROWS_HI", 704), ("WORKSPACE_MAX", 0), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_down_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_DOWN_M8_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_down_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 3096576), ("K", 10752), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M1024_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 704), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M128_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M1536_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M16_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m192_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M192_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m192_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M1_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M2048_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M2432_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M256_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M2_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m320_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M320_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m320_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 320), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M32_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M384_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 320), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M4_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M512_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m576_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M576_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m576_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 576), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M64_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m704_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M704_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m704_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 576), ("ROWS_HI", 704), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_gate_up_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_GATE_UP_M8_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_gate_up_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 21504), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_head_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_HEAD_M128_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_head_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 131104)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_head_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_HEAD_M16_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_head_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 131104)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_head_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_HEAD_M1_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_head_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 131104)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_head_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_HEAD_M256_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_head_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 131104)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_head_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_HEAD_M2_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_head_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 131104)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_head_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_HEAD_M32_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_head_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 131104)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_head_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_HEAD_M4_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_head_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 131104)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_head_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_HEAD_M64_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_head_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 131104)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_head_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_HEAD_M8_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_head_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 131104)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M1024_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 704), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M128_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M1536_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M16_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m192_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M192_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m192_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M1_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M2048_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M2432_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M256_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M2_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m320_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M320_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m320_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 320), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M32_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M384_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 320), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M4_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M512_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m576_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M576_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m576_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 576), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M64_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m704_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M704_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m704_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 576), ("ROWS_HI", 704), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_o_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_O_M8_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_o_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M1024_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 704), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M128_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M1536_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M16_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 1310720), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m192_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M192_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m192_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 192), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M1_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M2048_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M2432_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M256_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 192), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M2_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m320_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M320_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m320_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 320), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M32_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1572864), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M384_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 320), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M4_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M512_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m576_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M576_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m576_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 576), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M64_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 5242880), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m704_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M704_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m704_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 576), ("ROWS_HI", 704), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3_tp2_qkv_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_G3_TP2_QKV_M8_8C4E3458: Binary = Binary { entry: "lt_g3_tp2_qkv_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 5376), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3v_fc1_m4096_8c4e3458`.
#[rustfmt::skip] pub const LT_G3V_FC1_M4096_8C4E3458: Binary = Binary { entry: "lt_g3v_fc1_m4096_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 1152), ("N", 4304)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3v_fc2_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_G3V_FC2_M2048_8C4E3458: Binary = Binary { entry: "lt_g3v_fc2_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4304), ("N", 1152)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3v_fc2_m4096_8c4e3458`.
#[rustfmt::skip] pub const LT_G3V_FC2_M4096_8C4E3458: Binary = Binary { entry: "lt_g3v_fc2_m4096_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 4304), ("N", 1152)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3v_o_m4096_8c4e3458`.
#[rustfmt::skip] pub const LT_G3V_O_M4096_8C4E3458: Binary = Binary { entry: "lt_g3v_o_m4096_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 1152), ("N", 1152)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3v_patch_m4096_8c4e3458`.
#[rustfmt::skip] pub const LT_G3V_PATCH_M4096_8C4E3458: Binary = Binary { entry: "lt_g3v_patch_m4096_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 588), ("N", 1152)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_g3v_proj_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_G3V_PROJ_M256_8C4E3458: Binary = Binary { entry: "lt_g3v_proj_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 1152), ("N", 5376), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M128_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 6291456), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M16_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 786432), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M1_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 786432), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M2432_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M256_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 14155776), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M2_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 786432), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M32_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1572864), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M384_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M4_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 1572864), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M512_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M64_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 4718592), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M768_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_start_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_START_M8_8C4E3458: Binary = Binary { entry: "lt_l31_draft_start_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 786432), ("K", 12288), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_head_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_HEAD_M16_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_head_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 16000), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_head_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_HEAD_M1_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_head_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 16000), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_head_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_HEAD_M2_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_head_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 16000), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_head_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_HEAD_M32_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_head_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 16000), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_head_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_HEAD_M4_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_head_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 16000), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_head_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_HEAD_M8_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_head_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 16000), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 12582912), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M128_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 1572864), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 18874368), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M16_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 655360), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M2432_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M256_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 3649536), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M32_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 655360), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M384_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 384), ("WORKSPACE_MAX", 4718592), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M512_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 6291456), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M64_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 1310720), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M768_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_kv_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_KV_M8_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_kv_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 8), ("WORKSPACE_MAX", 655360), ("K", 8192), ("N", 1024)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_qkv_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_QKV_M16_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_qkv_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 983040), ("K", 8192), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_qkv_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_QKV_M1_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_qkv_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 1376256), ("K", 8192), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_qkv_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_QKV_M2_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_qkv_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 1376256), ("K", 8192), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_qkv_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_QKV_M32_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_qkv_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1179648), ("K", 8192), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_qkv_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_QKV_M4_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_qkv_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 1376256), ("K", 8192), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_draft_tp2_qkv_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_DRAFT_TP2_QKV_M8_8C4E3458: Binary = Binary { entry: "lt_l31_draft_tp2_qkv_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 1376256), ("K", 8192), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 896), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m1280_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M1280_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m1280_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 10485760), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m1408_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M1408_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m1408_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1280), ("ROWS_HI", 1408), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1408), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 1056768), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m1792_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M1792_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m1792_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 1792), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 3932160), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1792), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 1056768), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m320_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M320_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m320_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 320), ("WORKSPACE_MAX", 10813440), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1056768), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M384_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 320), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m4096_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M4096_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m4096_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m448_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M448_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m448_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 448), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 3698688), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M512_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 448), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m640_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M640_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m640_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 10485760), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m704_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M704_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m704_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 640), ("ROWS_HI", 704), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M768_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 704), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m896_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M896_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m896_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 896), ("WORKSPACE_MAX", 0), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_down_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_DOWN_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_down_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 1056768), ("K", 14336), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 896), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m1280_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M1280_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m1280_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m1408_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M1408_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m1408_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1280), ("ROWS_HI", 1408), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1408), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m1792_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M1792_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m1792_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 1792), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1792), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m320_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M320_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m320_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 320), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M384_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 320), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m4096_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M4096_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m4096_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m448_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M448_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m448_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 448), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M512_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 448), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m640_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M640_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m640_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m704_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M704_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m704_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 640), ("ROWS_HI", 704), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M768_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 704), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m896_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M896_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m896_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 896), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_gate_up_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_GATE_UP_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_gate_up_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 28672)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_head_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_HEAD_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_head_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_head_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_HEAD_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_head_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_head_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_HEAD_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_head_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_head_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_HEAD_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_head_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_head_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_HEAD_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_head_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_head_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_HEAD_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_head_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_head_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_HEAD_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_head_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_head_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_HEAD_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_head_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_head_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_HEAD_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_head_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 128256)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 896), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m1280_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M1280_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m1280_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m1408_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M1408_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m1408_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1280), ("ROWS_HI", 1408), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1408), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m1792_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M1792_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m1792_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 1792), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1792), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m320_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M320_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m320_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 320), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M384_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 320), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m4096_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M4096_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m4096_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m448_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M448_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m448_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 448), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 2359296), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M512_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 448), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m640_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M640_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m640_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m704_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M704_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m704_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 640), ("ROWS_HI", 704), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M768_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 704), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m896_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M896_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m896_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 896), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_o_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_O_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_o_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 4096)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 896), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m1280_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M1280_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m1280_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1280), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m1408_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M1408_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m1408_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1280), ("ROWS_HI", 1408), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1408), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m1792_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M1792_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m1792_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 1792), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1792), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m320_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M320_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m320_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 320), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M384_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 320), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m4096_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M4096_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m4096_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m448_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M448_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m448_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 448), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M512_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 448), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m640_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M640_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m640_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 640), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m704_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M704_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m704_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 640), ("ROWS_HI", 704), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M768_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 704), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m896_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M896_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m896_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 896), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp1_qkv_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP1_QKV_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp1_qkv_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 6144)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 2621440), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 1310720), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M2432_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 1572864), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1572864), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M384_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m4864_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M4864_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m4864_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2432), ("ROWS_HI", 4864), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 1310720), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M512_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 5242880), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M768_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_down_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_DOWN_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_down_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 1310720), ("K", 7168), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M2432_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 2752512), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M384_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m4864_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M4864_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m4864_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2432), ("ROWS_HI", 4864), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M512_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M768_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_gate_up_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_GATE_UP_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_gate_up_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 14336), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_head_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_head_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_head_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_head_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_head_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_head_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_head_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_head_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_head_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_HEAD_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_head_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 64128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 2621440), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 1310720), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M2432_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 1572864), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1572864), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M384_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m4864_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M4864_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m4864_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2432), ("ROWS_HI", 4864), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 1310720), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M512_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M768_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_o_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_O_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_o_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 1310720), ("K", 2048), ("N", 4096), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m1024_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M1024_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m1024_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 768), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m128_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M128_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m128_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 3145728), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m1536_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M1536_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m1536_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 1536), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m16_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M16_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m16_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 2752512), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m1_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M1_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m1_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 983040), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m2048_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M2048_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m2048_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1536), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m2432_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M2432_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m2432_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 2432), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m256_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M256_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m256_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m2_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M2_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m2_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 1376256), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m32_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M32_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m32_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 1179648), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m384_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M384_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m384_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 384), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m4864_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M4864_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m4864_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2432), ("ROWS_HI", 4864), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m4_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M4_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m4_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 1376256), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m512_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M512_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m512_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 384), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m64_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M64_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m64_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 1572864), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m768_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M768_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m768_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 768), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_l31_tp2_qkv_m8_8c4e3458`.
#[rustfmt::skip] pub const LT_L31_TP2_QKV_M8_8C4E3458: Binary = Binary { entry: "lt_l31_tp2_qkv_m8_8c4e3458", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 1376256), ("K", 4096), ("N", 3072), ("WEIGHT_TRANSPOSED", 0)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };

/// Every binary of this file, sorted by entry.
#[rustfmt::skip]
pub const ALL: &[&Binary] = &[
    &LT_DSV2_DOWN_M12_8C4E3458,
    &LT_DSV2_DOWN_M16_8C4E3458,
    &LT_DSV2_DOWN_M1_8C4E3458,
    &LT_DSV2_DOWN_M24_8C4E3458,
    &LT_DSV2_DOWN_M2_8C4E3458,
    &LT_DSV2_DOWN_M32_8C4E3458,
    &LT_DSV2_DOWN_M4_8C4E3458,
    &LT_DSV2_DOWN_M8_8C4E3458,
    &LT_DSV2_GATE_UP_CAT_M12_8C4E3458,
    &LT_DSV2_GATE_UP_CAT_M16_8C4E3458,
    &LT_DSV2_GATE_UP_CAT_M1_8C4E3458,
    &LT_DSV2_GATE_UP_CAT_M24_8C4E3458,
    &LT_DSV2_GATE_UP_CAT_M2_8C4E3458,
    &LT_DSV2_GATE_UP_CAT_M32_8C4E3458,
    &LT_DSV2_GATE_UP_CAT_M4_8C4E3458,
    &LT_DSV2_GATE_UP_CAT_M8_8C4E3458,
    &LT_DSV2_HEAD_M12_8C4E3458,
    &LT_DSV2_HEAD_M16_8C4E3458,
    &LT_DSV2_HEAD_M1_8C4E3458,
    &LT_DSV2_HEAD_M24_8C4E3458,
    &LT_DSV2_HEAD_M2_8C4E3458,
    &LT_DSV2_HEAD_M32_8C4E3458,
    &LT_DSV2_HEAD_M4_8C4E3458,
    &LT_DSV2_HEAD_M8_8C4E3458,
    &LT_DSV2_KV_A_M12_8C4E3458,
    &LT_DSV2_KV_A_M16_8C4E3458,
    &LT_DSV2_KV_A_M1_8C4E3458,
    &LT_DSV2_KV_A_M24_8C4E3458,
    &LT_DSV2_KV_A_M2_8C4E3458,
    &LT_DSV2_KV_A_M32_8C4E3458,
    &LT_DSV2_KV_A_M4_8C4E3458,
    &LT_DSV2_KV_A_M8_8C4E3458,
    &LT_DSV2_MLA_UK_M12_8C4E3458,
    &LT_DSV2_MLA_UK_M16_8C4E3458,
    &LT_DSV2_MLA_UK_M1_8C4E3458,
    &LT_DSV2_MLA_UK_M24_8C4E3458,
    &LT_DSV2_MLA_UK_M2_8C4E3458,
    &LT_DSV2_MLA_UK_M32_8C4E3458,
    &LT_DSV2_MLA_UK_M4_8C4E3458,
    &LT_DSV2_MLA_UK_M8_8C4E3458,
    &LT_DSV2_MLA_UV_M12_8C4E3458,
    &LT_DSV2_MLA_UV_M16_8C4E3458,
    &LT_DSV2_MLA_UV_M1_8C4E3458,
    &LT_DSV2_MLA_UV_M24_8C4E3458,
    &LT_DSV2_MLA_UV_M2_8C4E3458,
    &LT_DSV2_MLA_UV_M32_8C4E3458,
    &LT_DSV2_MLA_UV_M4_8C4E3458,
    &LT_DSV2_MLA_UV_M8_8C4E3458,
    &LT_DSV2_O_M12_8C4E3458,
    &LT_DSV2_O_M16_8C4E3458,
    &LT_DSV2_O_M1_8C4E3458,
    &LT_DSV2_O_M24_8C4E3458,
    &LT_DSV2_O_M2_8C4E3458,
    &LT_DSV2_O_M32_8C4E3458,
    &LT_DSV2_O_M4_8C4E3458,
    &LT_DSV2_O_M8_8C4E3458,
    &LT_DSV2_Q_M12_8C4E3458,
    &LT_DSV2_Q_M16_8C4E3458,
    &LT_DSV2_Q_M1_8C4E3458,
    &LT_DSV2_Q_M24_8C4E3458,
    &LT_DSV2_Q_M2_8C4E3458,
    &LT_DSV2_Q_M32_8C4E3458,
    &LT_DSV2_Q_M4_8C4E3458,
    &LT_DSV2_Q_M8_8C4E3458,
    &LT_DSV2_ROUTER_F32_M12_8C4E3458,
    &LT_DSV2_ROUTER_F32_M16_8C4E3458,
    &LT_DSV2_ROUTER_F32_M1_8C4E3458,
    &LT_DSV2_ROUTER_F32_M24_8C4E3458,
    &LT_DSV2_ROUTER_F32_M2_8C4E3458,
    &LT_DSV2_ROUTER_F32_M32_8C4E3458,
    &LT_DSV2_ROUTER_F32_M4_8C4E3458,
    &LT_DSV2_ROUTER_F32_M8_8C4E3458,
    &LT_DSV2_SHARED_DOWN_M12_8C4E3458,
    &LT_DSV2_SHARED_DOWN_M16_8C4E3458,
    &LT_DSV2_SHARED_DOWN_M1_8C4E3458,
    &LT_DSV2_SHARED_DOWN_M24_8C4E3458,
    &LT_DSV2_SHARED_DOWN_M2_8C4E3458,
    &LT_DSV2_SHARED_DOWN_M32_8C4E3458,
    &LT_DSV2_SHARED_DOWN_M4_8C4E3458,
    &LT_DSV2_SHARED_DOWN_M8_8C4E3458,
    &LT_DSV2_SHARED_GU_CAT_M12_8C4E3458,
    &LT_DSV2_SHARED_GU_CAT_M16_8C4E3458,
    &LT_DSV2_SHARED_GU_CAT_M1_8C4E3458,
    &LT_DSV2_SHARED_GU_CAT_M24_8C4E3458,
    &LT_DSV2_SHARED_GU_CAT_M2_8C4E3458,
    &LT_DSV2_SHARED_GU_CAT_M32_8C4E3458,
    &LT_DSV2_SHARED_GU_CAT_M4_8C4E3458,
    &LT_DSV2_SHARED_GU_CAT_M8_8C4E3458,
    &LT_G3_TP2_DOWN_M1024_8C4E3458,
    &LT_G3_TP2_DOWN_M128_8C4E3458,
    &LT_G3_TP2_DOWN_M1536_8C4E3458,
    &LT_G3_TP2_DOWN_M16_8C4E3458,
    &LT_G3_TP2_DOWN_M192_8C4E3458,
    &LT_G3_TP2_DOWN_M1_8C4E3458,
    &LT_G3_TP2_DOWN_M2048_8C4E3458,
    &LT_G3_TP2_DOWN_M2432_8C4E3458,
    &LT_G3_TP2_DOWN_M256_8C4E3458,
    &LT_G3_TP2_DOWN_M2_8C4E3458,
    &LT_G3_TP2_DOWN_M320_8C4E3458,
    &LT_G3_TP2_DOWN_M32_8C4E3458,
    &LT_G3_TP2_DOWN_M384_8C4E3458,
    &LT_G3_TP2_DOWN_M4_8C4E3458,
    &LT_G3_TP2_DOWN_M512_8C4E3458,
    &LT_G3_TP2_DOWN_M576_8C4E3458,
    &LT_G3_TP2_DOWN_M64_8C4E3458,
    &LT_G3_TP2_DOWN_M704_8C4E3458,
    &LT_G3_TP2_DOWN_M8_8C4E3458,
    &LT_G3_TP2_GATE_UP_M1024_8C4E3458,
    &LT_G3_TP2_GATE_UP_M128_8C4E3458,
    &LT_G3_TP2_GATE_UP_M1536_8C4E3458,
    &LT_G3_TP2_GATE_UP_M16_8C4E3458,
    &LT_G3_TP2_GATE_UP_M192_8C4E3458,
    &LT_G3_TP2_GATE_UP_M1_8C4E3458,
    &LT_G3_TP2_GATE_UP_M2048_8C4E3458,
    &LT_G3_TP2_GATE_UP_M2432_8C4E3458,
    &LT_G3_TP2_GATE_UP_M256_8C4E3458,
    &LT_G3_TP2_GATE_UP_M2_8C4E3458,
    &LT_G3_TP2_GATE_UP_M320_8C4E3458,
    &LT_G3_TP2_GATE_UP_M32_8C4E3458,
    &LT_G3_TP2_GATE_UP_M384_8C4E3458,
    &LT_G3_TP2_GATE_UP_M4_8C4E3458,
    &LT_G3_TP2_GATE_UP_M512_8C4E3458,
    &LT_G3_TP2_GATE_UP_M576_8C4E3458,
    &LT_G3_TP2_GATE_UP_M64_8C4E3458,
    &LT_G3_TP2_GATE_UP_M704_8C4E3458,
    &LT_G3_TP2_GATE_UP_M8_8C4E3458,
    &LT_G3_TP2_HEAD_M128_8C4E3458,
    &LT_G3_TP2_HEAD_M16_8C4E3458,
    &LT_G3_TP2_HEAD_M1_8C4E3458,
    &LT_G3_TP2_HEAD_M256_8C4E3458,
    &LT_G3_TP2_HEAD_M2_8C4E3458,
    &LT_G3_TP2_HEAD_M32_8C4E3458,
    &LT_G3_TP2_HEAD_M4_8C4E3458,
    &LT_G3_TP2_HEAD_M64_8C4E3458,
    &LT_G3_TP2_HEAD_M8_8C4E3458,
    &LT_G3_TP2_O_M1024_8C4E3458,
    &LT_G3_TP2_O_M128_8C4E3458,
    &LT_G3_TP2_O_M1536_8C4E3458,
    &LT_G3_TP2_O_M16_8C4E3458,
    &LT_G3_TP2_O_M192_8C4E3458,
    &LT_G3_TP2_O_M1_8C4E3458,
    &LT_G3_TP2_O_M2048_8C4E3458,
    &LT_G3_TP2_O_M2432_8C4E3458,
    &LT_G3_TP2_O_M256_8C4E3458,
    &LT_G3_TP2_O_M2_8C4E3458,
    &LT_G3_TP2_O_M320_8C4E3458,
    &LT_G3_TP2_O_M32_8C4E3458,
    &LT_G3_TP2_O_M384_8C4E3458,
    &LT_G3_TP2_O_M4_8C4E3458,
    &LT_G3_TP2_O_M512_8C4E3458,
    &LT_G3_TP2_O_M576_8C4E3458,
    &LT_G3_TP2_O_M64_8C4E3458,
    &LT_G3_TP2_O_M704_8C4E3458,
    &LT_G3_TP2_O_M8_8C4E3458,
    &LT_G3_TP2_QKV_M1024_8C4E3458,
    &LT_G3_TP2_QKV_M128_8C4E3458,
    &LT_G3_TP2_QKV_M1536_8C4E3458,
    &LT_G3_TP2_QKV_M16_8C4E3458,
    &LT_G3_TP2_QKV_M192_8C4E3458,
    &LT_G3_TP2_QKV_M1_8C4E3458,
    &LT_G3_TP2_QKV_M2048_8C4E3458,
    &LT_G3_TP2_QKV_M2432_8C4E3458,
    &LT_G3_TP2_QKV_M256_8C4E3458,
    &LT_G3_TP2_QKV_M2_8C4E3458,
    &LT_G3_TP2_QKV_M320_8C4E3458,
    &LT_G3_TP2_QKV_M32_8C4E3458,
    &LT_G3_TP2_QKV_M384_8C4E3458,
    &LT_G3_TP2_QKV_M4_8C4E3458,
    &LT_G3_TP2_QKV_M512_8C4E3458,
    &LT_G3_TP2_QKV_M576_8C4E3458,
    &LT_G3_TP2_QKV_M64_8C4E3458,
    &LT_G3_TP2_QKV_M704_8C4E3458,
    &LT_G3_TP2_QKV_M8_8C4E3458,
    &LT_G3V_FC1_M4096_8C4E3458,
    &LT_G3V_FC2_M2048_8C4E3458,
    &LT_G3V_FC2_M4096_8C4E3458,
    &LT_G3V_O_M4096_8C4E3458,
    &LT_G3V_PATCH_M4096_8C4E3458,
    &LT_G3V_PROJ_M256_8C4E3458,
    &LT_L31_DRAFT_START_M1024_8C4E3458,
    &LT_L31_DRAFT_START_M128_8C4E3458,
    &LT_L31_DRAFT_START_M1536_8C4E3458,
    &LT_L31_DRAFT_START_M16_8C4E3458,
    &LT_L31_DRAFT_START_M1_8C4E3458,
    &LT_L31_DRAFT_START_M2048_8C4E3458,
    &LT_L31_DRAFT_START_M2432_8C4E3458,
    &LT_L31_DRAFT_START_M256_8C4E3458,
    &LT_L31_DRAFT_START_M2_8C4E3458,
    &LT_L31_DRAFT_START_M32_8C4E3458,
    &LT_L31_DRAFT_START_M384_8C4E3458,
    &LT_L31_DRAFT_START_M4_8C4E3458,
    &LT_L31_DRAFT_START_M512_8C4E3458,
    &LT_L31_DRAFT_START_M64_8C4E3458,
    &LT_L31_DRAFT_START_M768_8C4E3458,
    &LT_L31_DRAFT_START_M8_8C4E3458,
    &LT_L31_DRAFT_TP2_HEAD_M16_8C4E3458,
    &LT_L31_DRAFT_TP2_HEAD_M1_8C4E3458,
    &LT_L31_DRAFT_TP2_HEAD_M2_8C4E3458,
    &LT_L31_DRAFT_TP2_HEAD_M32_8C4E3458,
    &LT_L31_DRAFT_TP2_HEAD_M4_8C4E3458,
    &LT_L31_DRAFT_TP2_HEAD_M8_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M1024_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M128_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M1536_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M16_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M2048_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M2432_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M256_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M32_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M384_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M512_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M64_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M768_8C4E3458,
    &LT_L31_DRAFT_TP2_KV_M8_8C4E3458,
    &LT_L31_DRAFT_TP2_QKV_M16_8C4E3458,
    &LT_L31_DRAFT_TP2_QKV_M1_8C4E3458,
    &LT_L31_DRAFT_TP2_QKV_M2_8C4E3458,
    &LT_L31_DRAFT_TP2_QKV_M32_8C4E3458,
    &LT_L31_DRAFT_TP2_QKV_M4_8C4E3458,
    &LT_L31_DRAFT_TP2_QKV_M8_8C4E3458,
    &LT_L31_TP1_DOWN_M1024_8C4E3458,
    &LT_L31_TP1_DOWN_M1280_8C4E3458,
    &LT_L31_TP1_DOWN_M128_8C4E3458,
    &LT_L31_TP1_DOWN_M1408_8C4E3458,
    &LT_L31_TP1_DOWN_M1536_8C4E3458,
    &LT_L31_TP1_DOWN_M16_8C4E3458,
    &LT_L31_TP1_DOWN_M1792_8C4E3458,
    &LT_L31_TP1_DOWN_M1_8C4E3458,
    &LT_L31_TP1_DOWN_M2048_8C4E3458,
    &LT_L31_TP1_DOWN_M256_8C4E3458,
    &LT_L31_TP1_DOWN_M2_8C4E3458,
    &LT_L31_TP1_DOWN_M320_8C4E3458,
    &LT_L31_TP1_DOWN_M32_8C4E3458,
    &LT_L31_TP1_DOWN_M384_8C4E3458,
    &LT_L31_TP1_DOWN_M4096_8C4E3458,
    &LT_L31_TP1_DOWN_M448_8C4E3458,
    &LT_L31_TP1_DOWN_M4_8C4E3458,
    &LT_L31_TP1_DOWN_M512_8C4E3458,
    &LT_L31_TP1_DOWN_M640_8C4E3458,
    &LT_L31_TP1_DOWN_M64_8C4E3458,
    &LT_L31_TP1_DOWN_M704_8C4E3458,
    &LT_L31_TP1_DOWN_M768_8C4E3458,
    &LT_L31_TP1_DOWN_M896_8C4E3458,
    &LT_L31_TP1_DOWN_M8_8C4E3458,
    &LT_L31_TP1_GATE_UP_M1024_8C4E3458,
    &LT_L31_TP1_GATE_UP_M1280_8C4E3458,
    &LT_L31_TP1_GATE_UP_M128_8C4E3458,
    &LT_L31_TP1_GATE_UP_M1408_8C4E3458,
    &LT_L31_TP1_GATE_UP_M1536_8C4E3458,
    &LT_L31_TP1_GATE_UP_M16_8C4E3458,
    &LT_L31_TP1_GATE_UP_M1792_8C4E3458,
    &LT_L31_TP1_GATE_UP_M1_8C4E3458,
    &LT_L31_TP1_GATE_UP_M2048_8C4E3458,
    &LT_L31_TP1_GATE_UP_M256_8C4E3458,
    &LT_L31_TP1_GATE_UP_M2_8C4E3458,
    &LT_L31_TP1_GATE_UP_M320_8C4E3458,
    &LT_L31_TP1_GATE_UP_M32_8C4E3458,
    &LT_L31_TP1_GATE_UP_M384_8C4E3458,
    &LT_L31_TP1_GATE_UP_M4096_8C4E3458,
    &LT_L31_TP1_GATE_UP_M448_8C4E3458,
    &LT_L31_TP1_GATE_UP_M4_8C4E3458,
    &LT_L31_TP1_GATE_UP_M512_8C4E3458,
    &LT_L31_TP1_GATE_UP_M640_8C4E3458,
    &LT_L31_TP1_GATE_UP_M64_8C4E3458,
    &LT_L31_TP1_GATE_UP_M704_8C4E3458,
    &LT_L31_TP1_GATE_UP_M768_8C4E3458,
    &LT_L31_TP1_GATE_UP_M896_8C4E3458,
    &LT_L31_TP1_GATE_UP_M8_8C4E3458,
    &LT_L31_TP1_HEAD_M128_8C4E3458,
    &LT_L31_TP1_HEAD_M16_8C4E3458,
    &LT_L31_TP1_HEAD_M1_8C4E3458,
    &LT_L31_TP1_HEAD_M256_8C4E3458,
    &LT_L31_TP1_HEAD_M2_8C4E3458,
    &LT_L31_TP1_HEAD_M32_8C4E3458,
    &LT_L31_TP1_HEAD_M4_8C4E3458,
    &LT_L31_TP1_HEAD_M64_8C4E3458,
    &LT_L31_TP1_HEAD_M8_8C4E3458,
    &LT_L31_TP1_O_M1024_8C4E3458,
    &LT_L31_TP1_O_M1280_8C4E3458,
    &LT_L31_TP1_O_M128_8C4E3458,
    &LT_L31_TP1_O_M1408_8C4E3458,
    &LT_L31_TP1_O_M1536_8C4E3458,
    &LT_L31_TP1_O_M16_8C4E3458,
    &LT_L31_TP1_O_M1792_8C4E3458,
    &LT_L31_TP1_O_M1_8C4E3458,
    &LT_L31_TP1_O_M2048_8C4E3458,
    &LT_L31_TP1_O_M256_8C4E3458,
    &LT_L31_TP1_O_M2_8C4E3458,
    &LT_L31_TP1_O_M320_8C4E3458,
    &LT_L31_TP1_O_M32_8C4E3458,
    &LT_L31_TP1_O_M384_8C4E3458,
    &LT_L31_TP1_O_M4096_8C4E3458,
    &LT_L31_TP1_O_M448_8C4E3458,
    &LT_L31_TP1_O_M4_8C4E3458,
    &LT_L31_TP1_O_M512_8C4E3458,
    &LT_L31_TP1_O_M640_8C4E3458,
    &LT_L31_TP1_O_M64_8C4E3458,
    &LT_L31_TP1_O_M704_8C4E3458,
    &LT_L31_TP1_O_M768_8C4E3458,
    &LT_L31_TP1_O_M896_8C4E3458,
    &LT_L31_TP1_O_M8_8C4E3458,
    &LT_L31_TP1_QKV_M1024_8C4E3458,
    &LT_L31_TP1_QKV_M1280_8C4E3458,
    &LT_L31_TP1_QKV_M128_8C4E3458,
    &LT_L31_TP1_QKV_M1408_8C4E3458,
    &LT_L31_TP1_QKV_M1536_8C4E3458,
    &LT_L31_TP1_QKV_M16_8C4E3458,
    &LT_L31_TP1_QKV_M1792_8C4E3458,
    &LT_L31_TP1_QKV_M1_8C4E3458,
    &LT_L31_TP1_QKV_M2048_8C4E3458,
    &LT_L31_TP1_QKV_M256_8C4E3458,
    &LT_L31_TP1_QKV_M2_8C4E3458,
    &LT_L31_TP1_QKV_M320_8C4E3458,
    &LT_L31_TP1_QKV_M32_8C4E3458,
    &LT_L31_TP1_QKV_M384_8C4E3458,
    &LT_L31_TP1_QKV_M4096_8C4E3458,
    &LT_L31_TP1_QKV_M448_8C4E3458,
    &LT_L31_TP1_QKV_M4_8C4E3458,
    &LT_L31_TP1_QKV_M512_8C4E3458,
    &LT_L31_TP1_QKV_M640_8C4E3458,
    &LT_L31_TP1_QKV_M64_8C4E3458,
    &LT_L31_TP1_QKV_M704_8C4E3458,
    &LT_L31_TP1_QKV_M768_8C4E3458,
    &LT_L31_TP1_QKV_M896_8C4E3458,
    &LT_L31_TP1_QKV_M8_8C4E3458,
    &LT_L31_TP2_DOWN_M1024_8C4E3458,
    &LT_L31_TP2_DOWN_M128_8C4E3458,
    &LT_L31_TP2_DOWN_M1536_8C4E3458,
    &LT_L31_TP2_DOWN_M16_8C4E3458,
    &LT_L31_TP2_DOWN_M1_8C4E3458,
    &LT_L31_TP2_DOWN_M2048_8C4E3458,
    &LT_L31_TP2_DOWN_M2432_8C4E3458,
    &LT_L31_TP2_DOWN_M256_8C4E3458,
    &LT_L31_TP2_DOWN_M2_8C4E3458,
    &LT_L31_TP2_DOWN_M32_8C4E3458,
    &LT_L31_TP2_DOWN_M384_8C4E3458,
    &LT_L31_TP2_DOWN_M4864_8C4E3458,
    &LT_L31_TP2_DOWN_M4_8C4E3458,
    &LT_L31_TP2_DOWN_M512_8C4E3458,
    &LT_L31_TP2_DOWN_M64_8C4E3458,
    &LT_L31_TP2_DOWN_M768_8C4E3458,
    &LT_L31_TP2_DOWN_M8_8C4E3458,
    &LT_L31_TP2_GATE_UP_M1024_8C4E3458,
    &LT_L31_TP2_GATE_UP_M128_8C4E3458,
    &LT_L31_TP2_GATE_UP_M1536_8C4E3458,
    &LT_L31_TP2_GATE_UP_M16_8C4E3458,
    &LT_L31_TP2_GATE_UP_M1_8C4E3458,
    &LT_L31_TP2_GATE_UP_M2048_8C4E3458,
    &LT_L31_TP2_GATE_UP_M2432_8C4E3458,
    &LT_L31_TP2_GATE_UP_M256_8C4E3458,
    &LT_L31_TP2_GATE_UP_M2_8C4E3458,
    &LT_L31_TP2_GATE_UP_M32_8C4E3458,
    &LT_L31_TP2_GATE_UP_M384_8C4E3458,
    &LT_L31_TP2_GATE_UP_M4864_8C4E3458,
    &LT_L31_TP2_GATE_UP_M4_8C4E3458,
    &LT_L31_TP2_GATE_UP_M512_8C4E3458,
    &LT_L31_TP2_GATE_UP_M64_8C4E3458,
    &LT_L31_TP2_GATE_UP_M768_8C4E3458,
    &LT_L31_TP2_GATE_UP_M8_8C4E3458,
    &LT_L31_TP2_HEAD_M128_8C4E3458,
    &LT_L31_TP2_HEAD_M16_8C4E3458,
    &LT_L31_TP2_HEAD_M1_8C4E3458,
    &LT_L31_TP2_HEAD_M256_8C4E3458,
    &LT_L31_TP2_HEAD_M2_8C4E3458,
    &LT_L31_TP2_HEAD_M32_8C4E3458,
    &LT_L31_TP2_HEAD_M4_8C4E3458,
    &LT_L31_TP2_HEAD_M64_8C4E3458,
    &LT_L31_TP2_HEAD_M8_8C4E3458,
    &LT_L31_TP2_O_M1024_8C4E3458,
    &LT_L31_TP2_O_M128_8C4E3458,
    &LT_L31_TP2_O_M1536_8C4E3458,
    &LT_L31_TP2_O_M16_8C4E3458,
    &LT_L31_TP2_O_M1_8C4E3458,
    &LT_L31_TP2_O_M2048_8C4E3458,
    &LT_L31_TP2_O_M2432_8C4E3458,
    &LT_L31_TP2_O_M256_8C4E3458,
    &LT_L31_TP2_O_M2_8C4E3458,
    &LT_L31_TP2_O_M32_8C4E3458,
    &LT_L31_TP2_O_M384_8C4E3458,
    &LT_L31_TP2_O_M4864_8C4E3458,
    &LT_L31_TP2_O_M4_8C4E3458,
    &LT_L31_TP2_O_M512_8C4E3458,
    &LT_L31_TP2_O_M64_8C4E3458,
    &LT_L31_TP2_O_M768_8C4E3458,
    &LT_L31_TP2_O_M8_8C4E3458,
    &LT_L31_TP2_QKV_M1024_8C4E3458,
    &LT_L31_TP2_QKV_M128_8C4E3458,
    &LT_L31_TP2_QKV_M1536_8C4E3458,
    &LT_L31_TP2_QKV_M16_8C4E3458,
    &LT_L31_TP2_QKV_M1_8C4E3458,
    &LT_L31_TP2_QKV_M2048_8C4E3458,
    &LT_L31_TP2_QKV_M2432_8C4E3458,
    &LT_L31_TP2_QKV_M256_8C4E3458,
    &LT_L31_TP2_QKV_M2_8C4E3458,
    &LT_L31_TP2_QKV_M32_8C4E3458,
    &LT_L31_TP2_QKV_M384_8C4E3458,
    &LT_L31_TP2_QKV_M4864_8C4E3458,
    &LT_L31_TP2_QKV_M4_8C4E3458,
    &LT_L31_TP2_QKV_M512_8C4E3458,
    &LT_L31_TP2_QKV_M64_8C4E3458,
    &LT_L31_TP2_QKV_M768_8C4E3458,
    &LT_L31_TP2_QKV_M8_8C4E3458,
];

const _: () = all_laid_out(ALL);
