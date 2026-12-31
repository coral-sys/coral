//! Collectives. Generated, never edited by hand.
use super::p;
use coral_plan_schema::binary::{BinaryBarrier::*, BinaryCollective, BinaryParam};
use coral_plan_schema::binary::{all_laid_out, Binary, BinaryCall::*, BinaryParamKind::*};

#[rustfmt::skip] const ALL_REDUCE: &[BinaryParam] = &[p("buffer", Ptr), p("count", I64)];

#[rustfmt::skip] const ALL_GATHER: &[BinaryParam] = &[p("send", Ptr), p("recv", Ptr), p("count", I64)];

#[rustfmt::skip] const REDUCE_SCATTER: &[BinaryParam] = &[p("send", Ptr), p("recv", Ptr), p("count", I64)];

/// `nccl_all_gather_w2_vh64128_bf16`.
#[rustfmt::skip] pub const NCCL_ALL_GATHER_W2_VH64128_BF16: Binary = Binary { entry: "nccl_all_gather_w2_vh64128_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `nccl_all_gather_w4_h4096_bf16`.
#[rustfmt::skip] pub const NCCL_ALL_GATHER_W4_H4096_BF16: Binary = Binary { entry: "nccl_all_gather_w4_h4096_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `nccl_all_gather_w4_vh1024_f32`.
#[rustfmt::skip] pub const NCCL_ALL_GATHER_W4_VH1024_F32: Binary = Binary { entry: "nccl_all_gather_w4_vh1024_f32", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `nccl_all_gather_w4_vh2_i32`.
#[rustfmt::skip] pub const NCCL_ALL_GATHER_W4_VH2_I32: Binary = Binary { entry: "nccl_all_gather_w4_vh2_i32", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `nccl_all_gather_w4_vh32320_bf16`.
#[rustfmt::skip] pub const NCCL_ALL_GATHER_W4_VH32320_BF16: Binary = Binary { entry: "nccl_all_gather_w4_vh32320_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `nccl_all_gather_w4_vh6_i32`.
#[rustfmt::skip] pub const NCCL_ALL_GATHER_W4_VH6_I32: Binary = Binary { entry: "nccl_all_gather_w4_vh6_i32", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `nccl_all_reduce_sum_h4096_bf16`.
#[rustfmt::skip] pub const NCCL_ALL_REDUCE_SUM_H4096_BF16: Binary = Binary { entry: "nccl_all_reduce_sum_h4096_bf16", call: Collective(BinaryCollective { code: 0, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_REDUCE, structs: &[] };
/// `nccl_all_reduce_sum_w4_h4096_bf16`.
#[rustfmt::skip] pub const NCCL_ALL_REDUCE_SUM_W4_H4096_BF16: Binary = Binary { entry: "nccl_all_reduce_sum_w4_h4096_bf16", call: Collective(BinaryCollective { code: 0, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_REDUCE, structs: &[] };
/// `nccl_reduce_scatter_sum_w4_h4096_bf16`.
#[rustfmt::skip] pub const NCCL_REDUCE_SCATTER_SUM_W4_H4096_BF16: Binary = Binary { entry: "nccl_reduce_scatter_sum_w4_h4096_bf16", call: Collective(BinaryCollective { code: 3, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: REDUCE_SCATTER, structs: &[] };

/// Every binary of this file, sorted by entry.
#[rustfmt::skip]
pub const ALL: &[&Binary] = &[
    &NCCL_ALL_GATHER_W2_VH64128_BF16,
    &NCCL_ALL_GATHER_W4_H4096_BF16,
    &NCCL_ALL_GATHER_W4_VH1024_F32,
    &NCCL_ALL_GATHER_W4_VH2_I32,
    &NCCL_ALL_GATHER_W4_VH32320_BF16,
    &NCCL_ALL_GATHER_W4_VH6_I32,
    &NCCL_ALL_REDUCE_SUM_H4096_BF16,
    &NCCL_ALL_REDUCE_SUM_W4_H4096_BF16,
    &NCCL_REDUCE_SCATTER_SUM_W4_H4096_BF16,
];

const _: () = all_laid_out(ALL);
