//! Each variant of the list gives its entry, asked for by name, since the catalog leaves out what
//! gives an error; and which kernel computes a product on each side of every border, with the
//! numbers written out.
use super::*;
use crate::catalog::served::Served;
use crate::places::bucket;
use coral_plan_schema::borders::{moved, ExpectedFamilyRanges, ExpectedKernelRanges};
use coral_plan_schema::family::KernelApplicability;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::ids::ParamIxWire;

/// Step sizes of both kinds, those of no model.
const SIZES: &[BatchBucketWire] = &[
    bucket(1, 1),
    bucket(2, 2),
    bucket(8, 8),
    bucket(4, 8),
    bucket(32, 256),
    bucket(32, 2_048),
];

/// The entry of `served` at `sizes`.
fn id(served: &Served, sizes: &[BatchBucketWire]) -> Result<String, &'static str> {
    Ok(served
        .entry_at(served.places[0].part, sizes)?
        .id
        .trim_start_matches("coral.mi210/")
        .to_string())
}

/// Whether a contract has a build for so many rows.
type Has = fn(usize) -> bool;

macro_rules! has {
    ($contract:ident, $nth:literal, one) => {
        |rows| $contract::variant($nth, ParamIxWire(0), rows, ParamIxWire(1)).is_ok()
    };
    ($contract:ident, $nth:literal, several) => {
        |rows| $contract::variant($nth, ParamIxWire(0), rows).is_ok()
    };
}

/// Each variant gives the entries that are named here, and no variant gives none.
#[test]
fn each_row_gives_its_entries() {
    let expected: [&str; 21] = [
        "ind_2e3ec014.copy",
        "embed_gather_bf16.copy",
        "rope_rows_gather_bf16.copy",
        "ind_86034d73.copy",
        "ind_5727e995.copy",
        "ind_da55bf16",
        "ind_e0025047",
        "kv_write_bf16_kvh4_d128_p16",
        "lt_l31_tp2_qkv",
        "lt_l31_tp2_o",
        "lt_l31_tp2_gate_up",
        "lt_l31_tp2_down",
        "head_rows_bf16.copy",
        "lt_l31_tp2_head",
        "lt_l31_tp2_head_emitting",
        "sample_bf16",
        "rccl_tree_all_reduce_sum_h4096_bf16",
        "rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128",
        "rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128.rows",
        "rccl_tree_all_gather_w2_vh2_i32",
        "rccl_tree_all_gather_w2_vh2_i32.rows",
    ];
    let of = |k: &Kernel| {
        let sizes: Vec<_> = SIZES.iter().copied().filter(|c| (k.right)(*c)).collect();
        id(&k.served, &sizes)
    };
    assert_eq!(
        TWO_GPUS
            .alone
            .iter()
            .copied()
            .flatten()
            .map(of)
            .collect::<Vec<_>>(),
        expected.map(|n| Ok(n.to_string()))
    );
}

/// **Each kernel of the draft head gives its entry at every size of its passes**, three rows among
/// them: a step of three requests is followed by passes of three rows, though no plan of the model
/// has three.
#[test]
fn each_row_of_the_draft_head_gives_its_entry() {
    let sizes: Vec<_> = (1..=32)
        .map(|n| bucket(n, n))
        .chain(SIZES.iter().copied())
        .collect();
    let of_a_pass = [
        draft_head::THREE_ROWS,
        draft_head::START,
        draft_head::START_ROWS,
        draft_head::INPUT,
        draft_head::KEPT,
        draft_head::KEPT_TURN,
        draft_head::KV_WRITE,
        draft_head::QUERY,
        draft_head::ATTENTION,
        draft_head::LOGITS,
        draft_head::LOGITS_JOIN,
        draft_head::PICK,
        draft_head::TOKEN_JOIN,
    ];
    let lacking: Vec<_> = of_a_pass
        .iter()
        .enumerate()
        .filter_map(|(n, k)| {
            let of: Vec<_> = sizes.iter().copied().filter(|c| (k.right)(*c)).collect();
            id(&k.served, &of).err().map(|why| (n, why))
        })
        .collect();
    assert!(lacking.is_empty(), "{lacking:?}");
}

/// **A kernel of a product is right for the rows for which its contract has a build, and for no
/// others**, at every number of rows up to one more than the longest list has.
#[test]
fn a_product_is_right_where_its_contract_has_a_build() {
    let families: [(&str, &[KernelApplicability], &[Has]); 6] = [
        (
            "qkv",
            &QKV.kernels,
            &[
                has!(skinny3, 2, several),
                has!(matmul3_by_input, 1, several),
            ],
        ),
        (
            "o",
            &O.kernels,
            &[has!(skinny1, 8, one), has!(matmul1_by_input, 2, several)],
        ),
        (
            "gate_up",
            &GATE_UP.kernels,
            &[
                has!(skinny2, 1, several),
                has!(matmul2_by_input, 1, several),
            ],
        ),
        (
            "down",
            &DOWN.kernels,
            &[has!(skinny1, 9, one), has!(matmul1_by_input, 3, several)],
        ),
        (
            "head",
            &HEAD.kernels,
            &[has!(skinny1, 4, one), has!(matmul1, 4, one)],
        ),
        (
            "head of picks",
            &HEAD_EMITTING.kernels,
            &[has!(matmul1, 5, one)],
        ),
    ];
    for (name, kernels, contracts) in families {
        assert_eq!(kernels.len(), contracts.len(), "{name}");
        for (kernel, has) in kernels.iter().zip(contracts) {
            // One row a request, so that the rows and the picks are the same number.
            let wrong: Vec<usize> = (1..=4865)
                .filter(|n| kernel.is_supported(bucket(*n as u64, *n as u64)) != has(*n))
                .collect();
            assert!(
                wrong.is_empty(),
                "{name}, {}: {} numbers of rows, from {}",
                kernel.name,
                wrong.len(),
                wrong[0]
            );
        }
    }
}

/// Which kernel runs on each side of every border. A list of builds that gets a new one moves a
/// border, and is red here.
#[test]
fn the_products_change_kernels_at_these_rows() {
    let rows = |f: &KernelFamily<2>, n: u64| f.at(bucket(n, n)).unwrap_or("none");
    for f in [QKV, O, GATE_UP, DOWN] {
        assert_eq!(
            [1, 2, 3, 4, 5].map(|n| rows(f, n)),
            ["small", "small", "small", "small", "library"]
        );
        assert_eq!([4864, 4865].map(|n| rows(f, n)), ["library", "none"]);
    }
    assert_eq!(
        [1, 2, 3, 4, 5].map(|n| rows(HEAD, n)),
        ["small", "small", "library", "small", "library"]
    );
    assert_eq!(
        [31, 32, 256, 257].map(|n| rows(HEAD, n)),
        ["library", "library", "library", "none"]
    );
    // Over the picks the rows of the step say nothing.
    let picks = |n| HEAD_EMITTING.at(bucket(n, 2048)).unwrap_or("none");
    assert_eq!(
        [1, 32, 256, 257].map(picks),
        ["library", "library", "library", "none"]
    );
}

/// **Every family of this file: the steps at which each kernel is right**, by the rows of its
/// builds, or by the requests where it is over the gathered rows, and those of them at which it is
/// taken. A family that the table lacks is red too.
#[test]
fn every_family_has_the_borders_written_here() {
    const ANY: BatchBucketRange = BatchBucketRange::ANY;
    const SMALL: ExpectedKernelRanges<'_> = (
        "small",
        &[ANY.with_tokens(1, 2), ANY.with_tokens(4, 4)],
        ANY,
    );
    const SMALL_TWICE: ExpectedKernelRanges<'_> = ("small", &[ANY.with_tokens(1, 4)], ANY);
    const BY_INPUT: ExpectedKernelRanges<'_> = ("library", &[ANY.with_tokens(1, 4_864)], ANY);
    const OF_HEAD: ExpectedKernelRanges<'_> = ("library", &[ANY.with_tokens(1, 256)], ANY);
    const OF_PICKS: ExpectedKernelRanges<'_> = ("library", &[ANY.with_requests(1, 256)], ANY);
    let families: [ExpectedFamilyRanges<'_>; 6] = [
        ("QKV", &QKV.kernels, &[SMALL_TWICE, BY_INPUT]),
        ("O", &O.kernels, &[SMALL_TWICE, BY_INPUT]),
        ("GATE_UP", &GATE_UP.kernels, &[SMALL_TWICE, BY_INPUT]),
        ("DOWN", &DOWN.kernels, &[SMALL_TWICE, BY_INPUT]),
        ("HEAD", &HEAD.kernels, &[SMALL, OF_HEAD]),
        ("HEAD_EMITTING", &HEAD_EMITTING.kernels, &[OF_PICKS]),
    ];
    assert_eq!(moved(include_str!("drafts_two.rs"), &families), [""; 0]);
}
