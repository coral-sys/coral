//! What the catalog says of a plan on two GPUs, against a list written here by hand: which entries
//! stand there, the part of the operation that each GPU computes, and in how many classes, for
//! Llama 3.1 8B.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_h100::catalog::catalog_for;
use coral_plan_schema::data::AxisWire;
use coral_plan_schema::kernel::*;
use std::collections::BTreeSet;
mod sizes;
use sizes::LLAMA_KERNELS;

const COPY: PartPatternWire = PartPatternWire::Copy { count: 2 };

const HALF: PartPatternWire = PartPatternWire::Split {
    axis: AxisWire::Output,
    count: 2,
};

const SUM: PartPatternWire = PartPatternWire::Split {
    axis: AxisWire::Reduction,
    count: 2,
};

/// Every entry in which a GPU of two computes a part or a copy, and its number of classes: 27, the
/// 8 decode classes, the 19 others, the 15 with fewer than 32 requests or the 12 with 32.
const PARTS: [(&str, PartPatternWire, usize); 17] = [
    ("ind_2e3ec014_sm90.copy", COPY, 27),
    ("embed_gather_bf16.copy", COPY, 27),
    ("rope_rows_gather_bf16.copy", COPY, 27),
    ("ind_86034d73_sm90.copy", COPY, 27),
    ("ind_5727e995_sm90.copy", COPY, 27),
    ("head_rows_bf16.copy", COPY, 19),
    ("lt_l31_tp2_qkv", HALF, 27),
    ("lt_l31_tp2_gate_up", HALF, 27),
    ("lt_l31_tp2_o", SUM, 27),
    ("lt_l31_tp2_down", SUM, 27),
    ("lt_l31_tp2_head", HALF, 8),
    ("lt_l31_tp2_head_emitting", HALF, 19),
    ("ind_e0025047_sm90", HALF, 27),
    ("ind_10d35b16", HALF, 27),
    ("vllm_kv_write_flash_bf16_b512_half", HALF, 27),
    ("fa3_prepare_varlen_w1_half", HALF, 15),
    ("fa3_prepare_varlen_w2_half", HALF, 12),
];

/// The joins, each one launch over both: the sum of both halves, and the logits side by side, of
/// the picks or of every row.
const JOINS: [(&str, usize); 3] = [
    ("nccl_all_reduce_sum_h4096_bf16", 27),
    (
        "nccl_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128",
        19,
    ),
    (
        "nccl_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128.rows",
        8,
    ),
];

#[test]
fn the_entries_of_two_gpus_are_these() {
    let catalog = catalog_for(2, LLAMA_KERNELS);
    let said: BTreeSet<_> = catalog.entries.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(said.len(), catalog.entries.len(), "two entries of one name");
    let parts = PARTS
        .iter()
        .copied()
        .chain(JOINS.map(|(id, n)| (id, PartPatternWire::Whole, n)));
    let want: BTreeSet<_> = parts
        .map(|(id, part, n)| (format!("coral.h100/{id}"), format!("{part:?}"), n))
        .collect();
    let is = |e: &&KernelEntryWire| {
        e.covers.parts != [PartPatternWire::Whole] || e.id.contains("/nccl_")
    };
    let of = |e: &KernelEntryWire| {
        let [part] = &e.covers.parts[..] else {
            return (e.id.clone(), "several parts".into(), 0);
        };
        (e.id.clone(), format!("{part:?}"), e.covers.buckets.len())
    };
    assert_eq!(
        catalog
            .entries
            .iter()
            .filter(is)
            .map(of)
            .collect::<BTreeSet<_>>(),
        want
    );
}
