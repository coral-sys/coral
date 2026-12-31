//! Collectives. Generated, never edited by hand.
use super::p;
use coral_plan_schema::binary::{BinaryBarrier::*, BinaryCollective, BinaryParam};
use coral_plan_schema::binary::{all_laid_out, Binary, BinaryCall::*, BinaryParamKind::*};

#[rustfmt::skip] const ALL_REDUCE: &[BinaryParam] = &[p("buffer", Ptr), p("count", I64)];

#[rustfmt::skip] const ALL_GATHER: &[BinaryParam] = &[p("send", Ptr), p("recv", Ptr), p("count", I64)];

#[rustfmt::skip] const BROADCAST: &[BinaryParam] = &[p("buffer", Ptr), p("count", I64)];

/// `rccl_all_gather_w2_vh124160_bf16`.
#[rustfmt::skip] pub const RCCL_ALL_GATHER_W2_VH124160_BF16: Binary = Binary { entry: "rccl_all_gather_w2_vh124160_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `rccl_all_gather_w2_vh2_i32`.
#[rustfmt::skip] pub const RCCL_ALL_GATHER_W2_VH2_I32: Binary = Binary { entry: "rccl_all_gather_w2_vh2_i32", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `rccl_all_gather_w2_vh64128_bf16`.
#[rustfmt::skip] pub const RCCL_ALL_GATHER_W2_VH64128_BF16: Binary = Binary { entry: "rccl_all_gather_w2_vh64128_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `rccl_all_reduce_sum_h2048_bf16`.
#[rustfmt::skip] pub const RCCL_ALL_REDUCE_SUM_H2048_BF16: Binary = Binary { entry: "rccl_all_reduce_sum_h2048_bf16", call: Collective(BinaryCollective { code: 0, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_REDUCE, structs: &[] };
/// `rccl_all_reduce_sum_h4096_bf16`.
#[rustfmt::skip] pub const RCCL_ALL_REDUCE_SUM_H4096_BF16: Binary = Binary { entry: "rccl_all_reduce_sum_h4096_bf16", call: Collective(BinaryCollective { code: 0, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_REDUCE, structs: &[] };
/// `rccl_broadcast_h1_i32`.
#[rustfmt::skip] pub const RCCL_BROADCAST_H1_I32: Binary = Binary { entry: "rccl_broadcast_h1_i32", call: Collective(BinaryCollective { code: 2, barrier: OneWay }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: BROADCAST, structs: &[] };
/// `rccl_tree_all_gather_w2_vh131104_bf16`.
#[rustfmt::skip] pub const RCCL_TREE_ALL_GATHER_W2_VH131104_BF16: Binary = Binary { entry: "rccl_tree_all_gather_w2_vh131104_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `rccl_tree_all_gather_w2_vh16000_bf16`.
#[rustfmt::skip] pub const RCCL_TREE_ALL_GATHER_W2_VH16000_BF16: Binary = Binary { entry: "rccl_tree_all_gather_w2_vh16000_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `rccl_tree_all_gather_w2_vh2359296_bf16`.
#[rustfmt::skip] pub const RCCL_TREE_ALL_GATHER_W2_VH2359296_BF16: Binary = Binary { entry: "rccl_tree_all_gather_w2_vh2359296_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `rccl_tree_all_gather_w2_vh2408448_bf16`.
#[rustfmt::skip] pub const RCCL_TREE_ALL_GATHER_W2_VH2408448_BF16: Binary = Binary { entry: "rccl_tree_all_gather_w2_vh2408448_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `rccl_tree_all_gather_w2_vh2_i32`.
#[rustfmt::skip] pub const RCCL_TREE_ALL_GATHER_W2_VH2_I32: Binary = Binary { entry: "rccl_tree_all_gather_w2_vh2_i32", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `rccl_tree_all_gather_w2_vh64128_bf16`.
#[rustfmt::skip] pub const RCCL_TREE_ALL_GATHER_W2_VH64128_BF16: Binary = Binary { entry: "rccl_tree_all_gather_w2_vh64128_bf16", call: Collective(BinaryCollective { code: 1, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_GATHER, structs: &[] };
/// `rccl_tree_all_reduce_sum_h4096_bf16`.
#[rustfmt::skip] pub const RCCL_TREE_ALL_REDUCE_SUM_H4096_BF16: Binary = Binary { entry: "rccl_tree_all_reduce_sum_h4096_bf16", call: Collective(BinaryCollective { code: 0, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_REDUCE, structs: &[] };
/// `rccl_tree_all_reduce_sum_h5376_bf16`.
#[rustfmt::skip] pub const RCCL_TREE_ALL_REDUCE_SUM_H5376_BF16: Binary = Binary { entry: "rccl_tree_all_reduce_sum_h5376_bf16", call: Collective(BinaryCollective { code: 0, barrier: Full }), block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: ALL_REDUCE, structs: &[] };

/// Every binary of this file, sorted by entry.
#[rustfmt::skip]
pub const ALL: &[&Binary] = &[
    &RCCL_ALL_GATHER_W2_VH124160_BF16,
    &RCCL_ALL_GATHER_W2_VH2_I32,
    &RCCL_ALL_GATHER_W2_VH64128_BF16,
    &RCCL_ALL_REDUCE_SUM_H2048_BF16,
    &RCCL_ALL_REDUCE_SUM_H4096_BF16,
    &RCCL_BROADCAST_H1_I32,
    &RCCL_TREE_ALL_GATHER_W2_VH131104_BF16,
    &RCCL_TREE_ALL_GATHER_W2_VH16000_BF16,
    &RCCL_TREE_ALL_GATHER_W2_VH2359296_BF16,
    &RCCL_TREE_ALL_GATHER_W2_VH2408448_BF16,
    &RCCL_TREE_ALL_GATHER_W2_VH2_I32,
    &RCCL_TREE_ALL_GATHER_W2_VH64128_BF16,
    &RCCL_TREE_ALL_REDUCE_SUM_H4096_BF16,
    &RCCL_TREE_ALL_REDUCE_SUM_H5376_BF16,
];

const _: () = all_laid_out(ALL);
