//! DeepSeek-V4's library matmuls. Generated, never edited by hand.
use super::{by, p};
use coral_plan_schema::binary::BinaryParam;
use coral_plan_schema::binary::{all_laid_out, Binary, BinaryCall::*, BinaryParamKind::*};

#[rustfmt::skip] const MATMUL: &[BinaryParam] = &[by(16, p("weight", Ptr)), by(16, p("x", Ptr)), by(16, p("d", Ptr)), p("rows", I32), p("workspace", Ptr), p("workspace_bytes", I64)];

#[rustfmt::skip] const MATMUL_WITH_SPACE: &[BinaryParam] = &[by(16, p("weight", Ptr)), by(16, p("x", Ptr)), by(16, p("d", Ptr)), p("rows", I32), by(256, p("workspace", Ptr)), p("workspace_bytes", I64)];

/// `lt_v4_blocks128_f32_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M1024_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks128_f32_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M128_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 1048592), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks128_f32_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M16_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 196624), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks128_f32_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M1_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 12304), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks128_f32_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M2048_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks128_f32_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M256_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks128_f32_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M2_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 24592), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks128_f32_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M32_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 393232), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks128_f32_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M4096_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks128_f32_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M4_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 49168), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks128_f32_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M512_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks128_f32_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M64_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 524304), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks128_f32_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M8192_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks128_f32_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS128_F32_M8_5CD9D979: Binary = Binary { entry: "lt_v4_blocks128_f32_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 98320), ("K", 4096), ("N", 1024), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks4_f32_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M1024_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks4_f32_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M128_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks4_f32_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M16_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 262160), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks4_f32_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M1_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 16400), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks4_f32_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M2048_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks4_f32_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M256_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks4_f32_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M2_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 32784), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks4_f32_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M32_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 524304), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks4_f32_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M4096_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks4_f32_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M4_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 65552), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks4_f32_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M512_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_blocks4_f32_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M64_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 1048592), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks4_f32_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M8192_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_blocks4_f32_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_BLOCKS4_F32_M8_5CD9D979: Binary = Binary { entry: "lt_v4_blocks4_f32_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 131088), ("K", 4096), ("N", 2048), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_head_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M1024_5CD9D979: Binary = Binary { entry: "lt_v4_head_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_head_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M128_5CD9D979: Binary = Binary { entry: "lt_v4_head_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M16_5CD9D979: Binary = Binary { entry: "lt_v4_head_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M1_5CD9D979: Binary = Binary { entry: "lt_v4_head_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M256_5CD9D979: Binary = Binary { entry: "lt_v4_head_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M2_5CD9D979: Binary = Binary { entry: "lt_v4_head_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M32_5CD9D979: Binary = Binary { entry: "lt_v4_head_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M4_5CD9D979: Binary = Binary { entry: "lt_v4_head_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M512_5CD9D979: Binary = Binary { entry: "lt_v4_head_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_head_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M64_5CD9D979: Binary = Binary { entry: "lt_v4_head_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_M8_5CD9D979: Binary = Binary { entry: "lt_v4_head_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 32320)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_whole_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_WHOLE_M128_5CD9D979: Binary = Binary { entry: "lt_v4_head_whole_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_head_whole_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_WHOLE_M16_5CD9D979: Binary = Binary { entry: "lt_v4_head_whole_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_whole_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_WHOLE_M1_5CD9D979: Binary = Binary { entry: "lt_v4_head_whole_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_head_whole_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_WHOLE_M256_5CD9D979: Binary = Binary { entry: "lt_v4_head_whole_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_head_whole_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_WHOLE_M2_5CD9D979: Binary = Binary { entry: "lt_v4_head_whole_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_head_whole_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_WHOLE_M32_5CD9D979: Binary = Binary { entry: "lt_v4_head_whole_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_whole_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_WHOLE_M4_5CD9D979: Binary = Binary { entry: "lt_v4_head_whole_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_head_whole_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_WHOLE_M64_5CD9D979: Binary = Binary { entry: "lt_v4_head_whole_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_head_whole_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_HEAD_WHOLE_M8_5CD9D979: Binary = Binary { entry: "lt_v4_head_whole_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_markov_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_MARKOV_M16_5CD9D979: Binary = Binary { entry: "lt_v4_markov_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 0), ("K", 256), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_markov_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_MARKOV_M1_5CD9D979: Binary = Binary { entry: "lt_v4_markov_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 4), ("K", 256), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_markov_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_MARKOV_M2_5CD9D979: Binary = Binary { entry: "lt_v4_markov_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 4), ("K", 256), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_markov_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_MARKOV_M32_5CD9D979: Binary = Binary { entry: "lt_v4_markov_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 0), ("K", 256), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_markov_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_MARKOV_M4_5CD9D979: Binary = Binary { entry: "lt_v4_markov_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 4), ("K", 256), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_markov_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_MARKOV_M8_5CD9D979: Binary = Binary { entry: "lt_v4_markov_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 4), ("K", 256), ("N", 129280)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M1024_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_router_f32_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M128_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 393232), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M16_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 49168), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M1_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 3088), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M2048_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_router_f32_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M256_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 524304), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M2_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 6160), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M32_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 98320), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M4096_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_router_f32_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M4_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 12304), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M512_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 1048592), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M64_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 196624), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_router_f32_m8192_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M8192_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m8192_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4096), ("ROWS_HI", 8192), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_router_f32_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_ROUTER_F32_M8_5CD9D979: Binary = Binary { entry: "lt_v4_router_f32_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 24592), ("K", 4096), ("N", 256), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m1024_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M1024_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m1024_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 512), ("ROWS_HI", 1024), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m128_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M128_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m128_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 64), ("ROWS_HI", 128), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m16_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M16_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m16_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 16), ("WORKSPACE_MAX", 335888), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m1_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M1_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m1_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 1), ("WORKSPACE_MAX", 21008), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m2048_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M2048_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m2048_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1024), ("ROWS_HI", 2048), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m256_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M256_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m256_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 128), ("ROWS_HI", 256), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m2_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M2_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m2_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 1), ("ROWS_HI", 2), ("WORKSPACE_MAX", 42000), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m32_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M32_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m32_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 16), ("ROWS_HI", 32), ("WORKSPACE_MAX", 671760), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m4096_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M4096_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m4096_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2048), ("ROWS_HI", 4096), ("WORKSPACE_MAX", 4), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m4_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M4_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m4_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 2), ("ROWS_HI", 4), ("WORKSPACE_MAX", 83984), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m512_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M512_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m512_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 256), ("ROWS_HI", 512), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m64_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M64_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m64_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 32), ("ROWS_HI", 64), ("WORKSPACE_MAX", 0), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL, structs: &[] };
/// `lt_v4_three_of_a_row_f32_m8_5cd9d979`.
#[rustfmt::skip] pub const LT_V4_THREE_OF_A_ROW_F32_M8_5CD9D979: Binary = Binary { entry: "lt_v4_three_of_a_row_f32_m8_5cd9d979", call: MatmulLib, block: [1, 1, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("WORKSPACE_MAX", 167952), ("K", 4096), ("N", 2624), ("D_BITS", 32)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[], params: MATMUL_WITH_SPACE, structs: &[] };

/// Every binary of this file, sorted by entry.
#[rustfmt::skip]
pub const ALL: &[&Binary] = &[
    &LT_V4_BLOCKS128_F32_M1024_5CD9D979,
    &LT_V4_BLOCKS128_F32_M128_5CD9D979,
    &LT_V4_BLOCKS128_F32_M16_5CD9D979,
    &LT_V4_BLOCKS128_F32_M1_5CD9D979,
    &LT_V4_BLOCKS128_F32_M2048_5CD9D979,
    &LT_V4_BLOCKS128_F32_M256_5CD9D979,
    &LT_V4_BLOCKS128_F32_M2_5CD9D979,
    &LT_V4_BLOCKS128_F32_M32_5CD9D979,
    &LT_V4_BLOCKS128_F32_M4096_5CD9D979,
    &LT_V4_BLOCKS128_F32_M4_5CD9D979,
    &LT_V4_BLOCKS128_F32_M512_5CD9D979,
    &LT_V4_BLOCKS128_F32_M64_5CD9D979,
    &LT_V4_BLOCKS128_F32_M8192_5CD9D979,
    &LT_V4_BLOCKS128_F32_M8_5CD9D979,
    &LT_V4_BLOCKS4_F32_M1024_5CD9D979,
    &LT_V4_BLOCKS4_F32_M128_5CD9D979,
    &LT_V4_BLOCKS4_F32_M16_5CD9D979,
    &LT_V4_BLOCKS4_F32_M1_5CD9D979,
    &LT_V4_BLOCKS4_F32_M2048_5CD9D979,
    &LT_V4_BLOCKS4_F32_M256_5CD9D979,
    &LT_V4_BLOCKS4_F32_M2_5CD9D979,
    &LT_V4_BLOCKS4_F32_M32_5CD9D979,
    &LT_V4_BLOCKS4_F32_M4096_5CD9D979,
    &LT_V4_BLOCKS4_F32_M4_5CD9D979,
    &LT_V4_BLOCKS4_F32_M512_5CD9D979,
    &LT_V4_BLOCKS4_F32_M64_5CD9D979,
    &LT_V4_BLOCKS4_F32_M8192_5CD9D979,
    &LT_V4_BLOCKS4_F32_M8_5CD9D979,
    &LT_V4_HEAD_M1024_5CD9D979,
    &LT_V4_HEAD_M128_5CD9D979,
    &LT_V4_HEAD_M16_5CD9D979,
    &LT_V4_HEAD_M1_5CD9D979,
    &LT_V4_HEAD_M256_5CD9D979,
    &LT_V4_HEAD_M2_5CD9D979,
    &LT_V4_HEAD_M32_5CD9D979,
    &LT_V4_HEAD_M4_5CD9D979,
    &LT_V4_HEAD_M512_5CD9D979,
    &LT_V4_HEAD_M64_5CD9D979,
    &LT_V4_HEAD_M8_5CD9D979,
    &LT_V4_HEAD_WHOLE_M128_5CD9D979,
    &LT_V4_HEAD_WHOLE_M16_5CD9D979,
    &LT_V4_HEAD_WHOLE_M1_5CD9D979,
    &LT_V4_HEAD_WHOLE_M256_5CD9D979,
    &LT_V4_HEAD_WHOLE_M2_5CD9D979,
    &LT_V4_HEAD_WHOLE_M32_5CD9D979,
    &LT_V4_HEAD_WHOLE_M4_5CD9D979,
    &LT_V4_HEAD_WHOLE_M64_5CD9D979,
    &LT_V4_HEAD_WHOLE_M8_5CD9D979,
    &LT_V4_MARKOV_M16_5CD9D979,
    &LT_V4_MARKOV_M1_5CD9D979,
    &LT_V4_MARKOV_M2_5CD9D979,
    &LT_V4_MARKOV_M32_5CD9D979,
    &LT_V4_MARKOV_M4_5CD9D979,
    &LT_V4_MARKOV_M8_5CD9D979,
    &LT_V4_ROUTER_F32_M1024_5CD9D979,
    &LT_V4_ROUTER_F32_M128_5CD9D979,
    &LT_V4_ROUTER_F32_M16_5CD9D979,
    &LT_V4_ROUTER_F32_M1_5CD9D979,
    &LT_V4_ROUTER_F32_M2048_5CD9D979,
    &LT_V4_ROUTER_F32_M256_5CD9D979,
    &LT_V4_ROUTER_F32_M2_5CD9D979,
    &LT_V4_ROUTER_F32_M32_5CD9D979,
    &LT_V4_ROUTER_F32_M4096_5CD9D979,
    &LT_V4_ROUTER_F32_M4_5CD9D979,
    &LT_V4_ROUTER_F32_M512_5CD9D979,
    &LT_V4_ROUTER_F32_M64_5CD9D979,
    &LT_V4_ROUTER_F32_M8192_5CD9D979,
    &LT_V4_ROUTER_F32_M8_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M1024_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M128_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M16_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M1_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M2048_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M256_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M2_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M32_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M4096_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M4_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M512_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M64_5CD9D979,
    &LT_V4_THREE_OF_A_ROW_F32_M8_5CD9D979,
];

const _: () = all_laid_out(ALL);
